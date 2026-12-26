"""逐条复核本次任务的车载请求、模型框和 RGB-D 测量。仅限离线评分。"""
from hashlib import sha256
from io import BytesIO
import math
import os
from pathlib import Path
import re
from typing import NamedTuple

import cv2
import numpy as np

from brain.agent import NavigationAgent
from navigation.mission_vision import BINS, CART, bin_zoom, detect, measure
from perception.instances import _appearance, _measure
from perception.rgbd import optical_to_map


class _Exposure(NamedTuple):
    requested: Path
    rgb: np.ndarray
    depth: np.ndarray
    k: np.ndarray
    tf: np.ndarray
    sent_shape: tuple


def _recorded_folder(images, recorded_root):
    """原路径仅参与逐字符核对。所有文件均取可信调用方指定的本地目录。"""
    if not images.is_absolute() or '..' in images.parts or images.resolve(strict=True) != images:
        raise ValueError('要求本局的绝对目录，不能经过符号链接')
    if recorded_root is None:
        recorded_root = os.getenv('VLN_RECORDED_PROJECT_ROOT')
    if recorded_root is None:
        return images
    origin = Path(recorded_root)
    if not origin.is_absolute() or '..' in origin.parts:
        raise ValueError('原工程根目录必须是规范绝对路径')
    if (images.parts[-4:-1] != ('outputs','runs','navigation') or
            not re.fullmatch(r'[A-Za-z0-9_-]+_semantic', images.name)):
        raise ValueError('迁移回放需要完整的本局语义图像目录')
    return origin.joinpath(*images.parts[-4:])


def _checked(path, digest):
    if path.is_symlink() or not path.is_file():
        raise ValueError('缺少本局普通文件')
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError('车载观测摘要不符')
    return data


def _decode(image):
    bgr = cv2.imdecode(np.frombuffer(image,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError('车载图像无效')
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)


def _exposure(row, images, recorded_root):
    frame = row['rendering_frame']
    if type(frame) is not int or frame < 0:
        raise ValueError('渲染帧号无效')
    local = Path(images)
    recorded = _recorded_folder(local, recorded_root)
    source = local / f'rgb_{frame}.png'
    zoom = row.get('zoom')
    if 'zoom' in row and (not isinstance(zoom,dict) or not zoom or row['kind'] not in BINS
                          or row['stage'] != 'initial'):
        raise ValueError('不允许该请求使用裁图')
    sent = local / f'zoom_{frame}.png' if zoom else source
    if row['request']['image_path'] != str(recorded / sent.name):
        raise ValueError('原始请求的路径、标签或帧号不符')
    if zoom and zoom['source_path'] != str(recorded / source.name):
        raise ValueError('裁图来源与原始目录、帧号不符')

    digest = zoom['source_sha256'] if zoom else row['image_sha256']
    rgb = _decode(_checked(source,digest))
    data = _checked(source.with_suffix('.npz'),row['rgbd_sha256'])
    with np.load(BytesIO(data),allow_pickle=False) as a:
        k, depth, tf = a['intrinsics'], a['depth'], a['map_from_optical']
    if rgb.shape[:2] != depth.shape:
        raise ValueError('车载 RGB 和深度尺寸不符')
    shape = rgb.shape
    if zoom:
        crop, expected = bin_zoom(row['kind'],rgb,depth,k,tf)
        expected.update(source_path=str(recorded / source.name),source_sha256=digest)
        if zoom != expected or not np.array_equal(_decode(_checked(sent,row['image_sha256'])),crop):
            raise ValueError('裁图与本帧 RGB-D 重算结果不符')
        shape = crop.shape
    return _Exposure(sent,rgb,depth,k,tf,shape)


def verified_request_image(row, images, *, recorded_root=None):
    """渲染器传入当前工程的 outputs/runs/navigation/<标签>_semantic。
    异地恢复时显式传入录制时工程根目录，或设置 VLN_RECORDED_PROJECT_ROOT。
    返回已核验的本地实际请求帧，日志中的原路径始终只作比对。
    """
    return _exposure(row,images,recorded_root).requested


def _cart_pixels(candidate, position, rgb, depth, k, tf, crop):
    """复算所有蓝车候选的轮饰和色相，入选实例还须逐像素对应原图。"""
    box = list(map(round, candidate['vlm_grounding']['bbox_xyxy_pixels']))
    appearance = _appearance(rgb, depth, k, tf, box, position, 12.)
    if candidate['appearance'] != appearance:
        return False
    if appearance is None:
        return candidate.get('reason') == 'INSUFFICIENT_APPEARANCE'
    if candidate.get('reason') != 'ACCEPT':
        return 'crop' not in candidate and 'crop_sha256' not in candidate
    if candidate['crop'] != crop.name:
        return False
    x, y, right, bottom = box
    saved = _decode(_checked(crop,candidate['crop_sha256']))
    return np.array_equal(saved, rgb[y:bottom, x:right])


def _close_verification(row, measured_xy):
    """复算本帧判据，允许如实记录超距重试，不能用超距帧凑齐三帧。"""
    checks = row['checks']
    if not 1 <= len(checks) <= 3:
        return False
    latest = checks[-1]
    if (latest['rendering_frame'] != row['rendering_frame'] or
            latest['candidate_count'] != int(measured_xy is not None)):
        return False
    if measured_xy is None:
        return latest['ok'] is False and row['verification_ready'] is False
    dist = float(np.linalg.norm(np.asarray(measured_xy) - row['pose'][:2]))
    if not math.isclose(dist,latest['surface_distance_m'],rel_tol=0.,abs_tol=1.e-10):
        return False
    limit = .40 if row['kind'] in CART else .50
    for check in checks:
        ok = (check['candidate_count']==1 and check['association_distance_m']<=limit
              and .40<=check['surface_distance_m']<=.50)
        if check['ok'] is not ok:
            return False
    ready = len(checks)==3 and all(c['ok'] for c in checks)
    return row['verification_ready'] is ready and (not latest['ok'] or .40<=dist<=.50)


def replay_row(row, images, mount, *, recorded_root=None, close_stop=False):
    try:
        path,rgb,depth,k,tf,shape = _exposure(row,images,recorded_root)
        zoom = row.get('zoom')
        if not np.allclose(tf,optical_to_map(row['pose'],mount)):
            return False
        verify_close = close_stop and row['stage']=='verification'
        if row['decision']=='API_ERROR':
            return (row['xy'] is None and not row['verification_ready'] and
                    (not verify_close or _close_verification(row,None)))
        if row['response']['backend'] != 'api':
            return False

        def logged(payload, stage):
            # _exposure 已逐字符核验原路径。在内存中比对请求的其余所有字段。
            expected = dict(row['request'], image_path=str(path))
            if payload != expected or stage != row['stage']:
                raise ValueError('模型请求与当帧数据不符')
            return row['response']

        boxes = detect(NavigationAgent(logged), row['kind'], path, shape, row['stage'], zoom)
        measured_xy = None
        if row['kind'] in CART:
            for label, key in [('carts','candidates'),('forklifts','forklifts')]:
                if boxes[label] != [c['vlm_grounding'] for c in row[key]]:
                    return False
                for c in row[key]:
                    p = _measure(c['vlm_grounding'],depth,k,tf,12.)
                    if 'position' not in p:
                        if c != p:
                            return False
                        continue
                    if not np.allclose(c['position'],p['position']):
                        return False
                    if label == 'carts':
                        if c.get('reason')=='ACCEPT':
                            measured_xy = p['position'][:2]
                        crop = Path(images) / f"instance_{row['rendering_frame']}.png"
                        if not _cart_pixels(c,p['position'],rgb,depth,k,tf,crop):
                            return False
        else:
            if len(boxes) != len(row['candidates']):
                return False
            for box,c in zip(boxes,row['candidates']):
                point = measure(box,rgb,depth,k,tf)
                if not all(c.get(key)==v for key,v in point.items()):
                    return False
                if c.get('reason')=='ACCEPT':
                    if point.get('observed_kind')!=row['kind']:
                        return False
                    measured_xy = point['position'][:2]
        targets = [c['position'][:2] for c in row['candidates'] if c.get('reason')=='ACCEPT']
        return (targets == ([row['xy']] if row['xy'] else []) and
                (not verify_close or (measured_xy==row['xy'] and _close_verification(row,measured_xy))))
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, cv2.error):
        return False
