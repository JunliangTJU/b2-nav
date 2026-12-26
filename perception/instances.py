"""蓝车实例的 RGB-D 证据。只消费当前传感器、视觉框和本次任务的已验证观测。"""
from hashlib import sha256
import math

import cv2
import numpy as np

from perception.grounding import localize_bbox
from perception.rgbd import backproject

# 画面中的点落在可见表面，同一车从不同方向观测会有偏差。
BESIDE_M = 2.2
REVISIT_M = 1.05
TRIM_CONTRAST_DELTA = .48


def _appearance(rgb, depth, intrinsics, transform, box, point, max_depth):
    """从前景点云取车架颜色与轮罩相对亮度，降低远近、照明和背景的影响。"""
    x, y, right, bottom = box
    crop = rgb[y:bottom, x:right, :3]
    z = depth[y:bottom, x:right]
    v, u = np.where(np.isfinite(z) & (z > .1) & (z < max_depth))
    cloud = backproject(np.column_stack((u+x, v+y)), z[v, u], intrinsics, transform)
    near = np.linalg.norm(cloud[:, :2] - point[:2], axis=1) < .85
    height = cloud[:, 2]
    hue, saturation, value = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[v, u].T
    body = (near & (height > .4) & (height < 1.1) & (hue >= 95) & (hue <= 133)
            & (saturation >= 65) & (value > 30))
    # 车轮上方的窄带。同一带也包括黑色轮胎，取亮端分位数，忽略少量高光。
    trim = near & (height >= .30) & (height <= .36)
    if body.sum() < 30 or trim.sum() < 12:
        return None
    return dict(body_samples=int(body.sum()), trim_samples=int(trim.sum()),
                blue_hue=float(np.median(hue[body])),
                trim_contrast=float(np.percentile(value[trim], 80) / np.median(value[body])))


def _compare(candidate, reference, limit):
    delta = math.dist(candidate['position'][:2], reference['position'][:2])
    a, b = candidate['appearance'], reference['appearance']
    hue = abs(a['blue_hue'] - b['blue_hue'])
    trim = abs(a['trim_contrast'] - b['trim_contrast'])
    return dict(distance_m=delta, hue_delta=hue, trim_contrast_delta=trim,
                position_ok=delta <= limit, appearance_ok=hue <= 10 and trim <= TRIM_CONTRAST_DELTA)


def _measure(item, depth, intrinsics, transform, max_depth):
    try:
        point = localize_bbox(item['bbox_xyxy_pixels'], depth, intrinsics, transform,
                              max_depth=max_depth, foreground_mode=True)
    except ValueError:
        return dict(vlm_grounding=item, reason='INSUFFICIENT_DEPTH')
    if not .03 <= point['position'][2] <= 3.:
        return dict(vlm_grounding=item, reason='INVALID_HEIGHT')
    return dict(point, vlm_grounding=item)


def match_instances(task, boxes, rgb, depth, intrinsics, transform, frame, phase):
    """候选逐一验收，返回唯一有证据的目标或空列表。多个合格候选也必须换视角。"""
    data = task.data
    mode = data['instance_mode']
    ref = data.get('instance_reference')
    spec = data['task_spec']
    if mode == 'revisit' and (not ref or ref['source_step'] != spec['same_instance_as_step']):
        raise ValueError('复认缺少本次任务已确认的实例')
    last_frame = max(data.get('observe_after_frame', -1), ref['rendering_frames'][-1] if ref else -1)
    if frame <= last_frame:
        raise ValueError('实例任务需要晚于已完成站点的新画面')
    verification = phase == 'verification'
    if verification and not data['selected']:
        raise ValueError('缺少待复核目标')
    relation = spec.get('relation') == 'beside_forklift' and not verification
    max_depth = task.config['max_depth_m']
    trucks = [_measure(b, depth, intrinsics, transform, max_depth) for b in boxes['forklifts']] if relation else []
    log = dict(rendering_frame=int(frame), phase=phase, mode=mode,
               source_step=spec.get('same_instance_as_step'), forklifts=trucks, candidates=[])
    data['instance_observations'].append(log)
    eligible = []
    for box in boxes['carts']:
        candidate = _measure(box, depth, intrinsics, transform, max_depth)
        log['candidates'].append(candidate)
        if 'reason' in candidate:
            continue
        point = candidate['position']
        pixels = list(map(round, box['bbox_xyxy_pixels']))
        candidate['appearance'] = _appearance(rgb, depth, intrinsics, transform, pixels, point, max_depth)
        if not candidate['appearance']:
            candidate['reason'] = 'INSUFFICIENT_APPEARANCE'
            continue
        if relation:
            distances = [math.dist(point[:2], t['position'][:2]) for t in trucks if 'position' in t]
            if not distances:
                candidate['reason'] = 'NO_FORKLIFT_EVIDENCE'
                continue
            candidate['forklift_distance_m'] = min(distances)
            if not .25 <= min(distances) <= BESIDE_M:
                candidate['reason'] = 'NOT_BESIDE_FORKLIFT'
                continue
        if ref:
            candidate['memory_match'] = _compare(candidate, ref, REVISIT_M)
        if verification:
            candidate['selected_match'] = _compare(candidate, data['selected'],
                                                    task.config['verification_association_m'])
        comparisons = [candidate[key] for key in ('memory_match', 'selected_match') if key in candidate]
        if not all(c['position_ok'] for c in comparisons):
            candidate['reason'] = 'POSITION_MISMATCH'
        elif not all(c['appearance_ok'] for c in comparisons):
            candidate['reason'] = 'APPEARANCE_MISMATCH'
        else:
            eligible.append(candidate)

    # 另一个候选无法量测时，不能把缺失信息当作排除依据。
    unresolved = any(c.get('reason') in {'INSUFFICIENT_DEPTH', 'INVALID_HEIGHT', 'INSUFFICIENT_APPEARANCE'}
                     for c in log['candidates'])
    if len(eligible) != 1 or unresolved:
        for item in eligible:
            item['reason'] = 'AMBIGUOUS'
        log['decision'] = 'AMBIGUOUS' if eligible else 'NO_MATCH'
        return []
    best = eligible[0]
    best['reason'] = log['decision'] = 'ACCEPT'
    x, y, r, b = map(round, best['vlm_grounding']['bbox_xyxy_pixels'])
    crop = task.output / f'instance_{int(frame)}.png'
    if not cv2.imwrite(str(crop), cv2.cvtColor(rgb[y:b, x:r], cv2.COLOR_RGB2BGR)):
        raise OSError('无法保存实例裁图')
    best.update(crop=crop.name, crop_sha256=sha256(crop.read_bytes()).hexdigest())
    return [dict(best, category='dolly', attributes={'color': 'blue'}, bbox_xywh=[x, y, r-x, b-y],
                 source_step=spec.get('same_instance_as_step'))]


def confirmed_instance(task):
    """提取完整的六帧视觉证据。只有 Mission 对导航和停车验收后才写入会话记忆。"""
    d = task.data
    initial, verification = d['initial'][-3:], d['verification'][-3:]
    frames = initial + verification
    if len(frames) != 6 or not task.initial_ready() or not task.verification_ready():
        raise ValueError('缺少稳定的接近或复核观测')
    ids = [f['rendering_frame'] for f in frames]
    times = [f['sim_time'] for f in frames]
    if (ids[0] <= d.get('observe_after_frame', -1) or any(a >= b for a, b in zip(ids, ids[1:]))
            or not all(math.isfinite(t) for t in times) or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError('视觉证据帧重复或失序')
    matches = [f['matches'][0] for f in frames]
    if d['selected'] != matches[2]:
        raise ValueError('首轮观测与接近目标不符')
    ref = d.get('instance_reference')
    if d['instance_mode'] == 'revisit' and (not ref or ids[0] <= ref['rendering_frames'][-1]):
        raise ValueError('不是首站之后的新观测')
    for i, obs in enumerate(matches):
        if (obs.get('reason') != 'ACCEPT' or not obs.get('appearance')
                or obs.get('category') != 'dolly' or obs['attributes'].get('color') != 'blue'):
            raise ValueError('未经实例筛选的观测')
        if i < 3 and d['task_spec'].get('relation') and not .25 <= obs.get('forklift_distance_m', 0) <= BESIDE_M:
            raise ValueError('缺少首站空间关系')
        if ref and (obs.get('source_step') != ref['source_step']
                    or obs.get('memory_match') != _compare(obs, ref, REVISIT_M)
                    or not all(obs['memory_match'][k] for k in ('position_ok', 'appearance_ok'))):
            raise ValueError('复认与记忆不符')
        check = _compare(obs, d['selected'], task.config['verification_association_m'])
        if (not check['position_ok'] or not check['appearance_ok']
                or i >= 3 and obs.get('selected_match') != check):
            raise ValueError('观测与接近目标不符')
    for obs in (matches[2], matches[-1]):
        if sha256((task.output / obs['crop']).read_bytes()).hexdigest() != obs['crop_sha256']:
            raise ValueError('裁图与观测不符')
    return dict(source_step=d['step_index'], source_task_id=d['task_id'],
                target_category=d['target_category'], target_color=d['color'],
                rendering_frames=ids, sim_times=times,
                observed_poses=[initial[-1]['robot_pose'], verification[-1]['robot_pose']],
                position=np.median([m['position'] for m in matches], axis=0).tolist(),
                appearance={k: float(np.median([m['appearance'][k] for m in matches]))
                            for k in ('blue_hue', 'trim_contrast')},
                views=[dict(rendering_frame=ids[i], crop=matches[i]['crop'], crop_sha256=matches[i]['crop_sha256'],
                            bbox_xywh=matches[i]['bbox_xywh']) for i in (2, 5)])
