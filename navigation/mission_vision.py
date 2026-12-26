"""三站任务的会话视觉。导航只用本局模型框、RGB-D、SLAM 位姿和本局证据。"""
from hashlib import sha256
import json
import math
import time

import cv2
import numpy as np

from brain.agent import _response_object
from brain.mission import configure_target
from navigation.online_vision import OnlineVision, _write
from perception.instances import confirmed_instance
from perception.navigation_task import SemanticNavigationTask
from perception.rgbd import backproject
from vlm.client import parse_grounding

CART = ('beside', 'revisit')
BINS = ('single', 'stack')
PALLETS = ('loaded', 'empty')


def _purple(rgb):
    h,s,v = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    return (h >= 132) & (h <= 175) & (s >= 37) & (v > 22)


def bin_zoom(kind, rgb, depth, k, transform):
    """Choose context only, from a new exposure. The new API boxes still have to pass RGB-D checks."""
    height,width = depth.shape
    j,i = np.nonzero(_purple(rgb) & np.isfinite(depth) & (depth>.1) & (depth<12.))
    xyz = backproject(np.column_stack((i,j)), depth[j,i], k, transform)
    valid = (xyz[:,2]>.025)&(xyz[:,2]<.80)
    mask = np.zeros_like(depth,dtype=np.uint8)
    mask[j[valid],i[valid]] = 1
    closed = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,labels,stats,_ = cv2.connectedComponentsWithStats(closed)
    ids = labels[j,i]
    choices = []
    for label,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<12 or min(w,h)<3:
            continue
        pts = xyz[valid & (ids==label)]
        if len(pts)<12:
            continue
        base,top = np.percentile(pts[:,2],[9,96])
        # Reject elevated bins on a rack and groups spanning several adjacent loads.
        if base>.20 or top<.16 or np.ptp(np.percentile(pts[:,:2],[5,95],axis=0),axis=0).max()>1.20:
            continue
        cx,cy = x+w/2,y+h/2
        score = abs(cx/width-.5) + 2*abs(top-(.32 if kind=='single' else .64))
        choices.append((score,cx,cy, max(96, 4*w, 5*h)))
    if choices:
        _,cx,cy,span = min(choices)
        reason = 'purple_ground_cluster'
    else:
        # Horizon from this frame's optical calibration, with some floor below it.
        cx = k[0,2]
        cy = k[1,2] - k[1,1]*transform[2,2]/transform[2,1] + height*.04
        span = width*.40
        reason = 'central_distance'
    unit = int(min(width//4,height//3,max(1,round(span/4))))
    w,h = 4*unit,3*unit
    x = int(np.clip(round(cx-w/2),0,width-w))
    y = int(np.clip(round(cy-h/2),0,height-h))
    crop = cv2.resize(rgb[y:y+h,x:x+w],(640,480),interpolation=cv2.INTER_LINEAR_EXACT)
    return crop, dict(roi_xyxy=[x,y,x+w,y+h], reason=reason)


def detect(agent, kind, path, shape, stage, zoom=None):
    """每次请求一帧，模型只给像素框。入口左右由本地地图系判定。"""
    if kind in CART:
        return agent.ground_instances(path, shape[1], shape[0], phase=stage,
                                      include_forklifts=kind == 'beside' and stage == 'initial')
    if kind in BINS:
        keys = BINS
        description = ('只找落地的紫色或紫红色塑料周转料箱，仔细看货架之间的远处地面，近大远小。'
                       'single 列出单独落地的一个料箱；stack 列出上下堆叠的两个料箱，每叠只用一个框，'
                       '框住两个箱的整体。仔细看上下箱沿，避免把两个相邻的箱子判断为堆叠。'
                       '不要框蓝色推车、纸箱、货架和架子上、车上的箱子。')
    else:
        keys = PALLETS
        description = ('逐个检查近处地面上独立摆放的木托盘，特别注意画面两侧及下方的扁平木板。'
                       'loaded 列出装有纸箱的木托盘，每组连同纸箱和底部木托盘整体框住。'
                       'empty 列出没有任何货物的空木托盘。不要框货架中的托盘或无木托盘的纸箱。')
    prompt = (description + '只依据本图可见部分，紧贴物体外沿，每个物体只框一次。'
              '只输出 JSON，两个字段均为数组，每个框为 [x1,y1,x2,y2] 从左上到右下，宽高分别归一化到0至1000。'
              '没有可辨认目标则输出' + json.dumps(dict.fromkeys(keys, [])))
    result = _response_object(agent.infer(dict(prompt=prompt, max_new_tokens=512, image_path=str(path)),stage))
    if set(result) != set(keys):
        raise ValueError('候选类型不符')
    detections = []
    for label in keys:
        objects = result[label]
        if not isinstance(objects, list) or len(objects) > 8:
            raise ValueError('候选数组无效')
        for box in objects:
            parsed = parse_grounding(json.dumps(dict(found=True, bbox=box)), shape[1], shape[0])
            item = dict(api_kind=label, vlm_grounding=parsed)
            if zoom:
                x,y,r,b = zoom['roi_xyxy']
                lo,top,hi,bottom = box
                item['sensor_bbox_xyxy_pixels'] = [x+lo*(r-x)/1000,y+top*(b-y)/1000,
                                                    x+hi*(r-x)/1000,y+bottom*(b-y)/1000]
            detections.append(item)
    return detections


def measure(item, rgb, depth, intrinsics, transform):
    """从候选框内有支撑的前景点估测可见面，保留形状复查用的局部高度。"""
    x, y, r, b = map(round, item.get('sensor_bbox_xyxy_pixels',item['vlm_grounding']['bbox_xyxy_pixels']))
    z = depth[y:b, x:r]
    is_bin = item['api_kind'] in BINS
    valid = np.isfinite(z) & (z > .10) & (z < 12.)
    if is_bin:
        purple = _purple(rgb)
        valid &= purple[y:b,x:r]
    j,i = np.nonzero(valid)
    pts = backproject(np.column_stack((i+x,j+y)), z[j,i], intrinsics, transform)
    mask = (pts[:,2] > .045) & (pts[:,2] < (.90 if is_bin else 1.7))
    pts, dz = pts[mask], z[j,i][mask]
    if len(pts) < (12 if is_bin else 30):
        return dict(item, reason='INSUFFICIENT_DEPTH_OR_COLOR')
    near = np.percentile(dz, 12)
    front = pts[abs(dz-near) < (.18 if is_bin else .25)]
    if len(front)<8:
        return dict(item, reason='INSUFFICIENT_FOREGROUND')
    point = np.median(front,axis=0)
    if is_bin:
        # 若仅框到了其中一层，也检查与之叠放的紫色点。按三维邻近性排除旁边的其他箱。
        j,i = np.nonzero(purple & np.isfinite(depth) & (depth>.1) & (depth<12.))
        pts = backproject(np.column_stack((i,j)), depth[j,i], intrinsics, transform)
    local = pts[np.linalg.norm(pts[:,:2]-point[:2],axis=1)<(.45 if is_bin else .9)]
    if len(local)<8:
        return dict(item, reason='INSUFFICIENT_GEOMETRY')
    height = float(np.percentile(local[:,2],96))
    # 用小型周转箱与常用木托盘的粗略高度区间排除错框，保留不确定状态。
    if is_bin:
        observed = 'single' if .17<=height<=.41 else 'stack' if .47<=height<=.84 else None
    else:
        observed = 'empty' if .065<=height<=.27 else 'loaded' if height>.34 else None
    return dict(item, position=point.tolist(), frame_id='map', position_kind='visible_surface',
                depth_pixel_count=len(front), height_m=height, observed_kind=observed,
                bbox_xywh=[x,y,r-x,b-y])


class MissionVision(OnlineVision):
    def __init__(self, tag, folder, intrinsics, mount, instruction, *, close_stop=False):
        self.close_stop = close_stop
        self.step = 0
        self.kind = 'plan'
        self.retry_after = 0.
        self.memory = None
        self.hints = {}
        self._start(tag,folder,intrinsics,mount,instruction)

    def _configure(self, steps):
        self.steps = steps
        types = [s['target_category'] for s in steps]
        desc = [s['target_description'] for s in steps]
        if (types == ['dolly','bin','dolly'] and steps[0].get('relation') == 'beside_forklift'
                and steps[2].get('same_instance_as_step') == 1 and '单' in desc[1]):
            self.kinds = ('beside','single','revisit')
        elif (types == ['pallet','bin','pallet'] and '右' in desc[0] and '纸箱' in desc[0]
              and '左' in desc[2] and '空' in desc[2] and any(k in desc[1] for k in ('叠','上下'))):
            self.kinds = ('loaded','stack','empty')
        else:
            raise ValueError('VLM大脑的计划丢失了目标关系、入口方位或摆放限定')
        if steps[1]['target_color'] != 'purple':
            raise ValueError('未保留紫色料箱要求')
        self._begin(1)

    def _begin(self, step):
        self.step = step
        self.kind = self.kinds[step-1]
        self.zoom_pose = None
        self.confirmed = False
        self.task = SemanticNavigationTask('pending', {'approach': {}}, None, self.output)
        configure_target(self.task, self.steps[step-1], remember=self.kind=='beside',
                         reference=self.memory if self.kind=='revisit' else None)
        if getattr(self,'close_stop',False):
            self.task.config.update(verification_min_distance_m=.40,verification_max_distance_m=.50)
            self.task.config['approach']['standoff_m']=.45
        self.task.data.update(step_index=step, step_count=len(self.steps), detector='api_rgbd_mission',
                              observe_after_frame=self.last_frame)
        if self.kind in PALLETS:
            # 从入口看见的正面和掉头后看见的侧面可以是同一托盘的不同边。
            self.task.config.update(initial_association_m=.30, verification_association_m=.85)
        if self.kind in BINS:
            self.task.config.update(initial_association_m=.22, verification_association_m=.50)

    def advance(self):
        if not self.confirmed or self.step == len(self.steps):
            raise ValueError('当前站尚未确认或已是末站')
        self._begin(self.step+1)

    def _infer(self, payload, stage):
        self.row.update(step=self.step,kind=self.kind)
        # After throttling, do not immediately resubmit. The caller must
        # provide a fresh frame; the failed request remains in vision.jsonl.
        wait = max(0., self.retry_after - time.monotonic())
        if wait:
            time.sleep(wait)
            self.row['backoff_s'] = wait
        try:
            return super()._infer(payload,stage)
        except (RuntimeError, OSError) as exc:
            if 'HTTP 429' in str(exc):
                self.retry_after = time.monotonic() + 25.
            raise

    def _detect(self, path, shape, stage):
        pose = self.row['pose']
        if (self.kind in BINS and stage=='initial' and self.zoom_pose is not None
                and math.dist(pose[:2],self.zoom_pose[:2])<.25
                and abs(math.remainder(pose[2]-self.zoom_pose[2],math.tau))<.20):
            # Use only this new frame's pixels and axial depths. No image from a previous call.
            rgb = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as a:
                crop, zoom = bin_zoom(self.kind,rgb,a['depth'],a['intrinsics'],a['map_from_optical'])
            zoom.update(source_path=str(path),source_sha256=self.row['image_sha256'])
            path = self.output / f"zoom_{self.last_frame}.png"
            if not cv2.imwrite(str(path),cv2.cvtColor(crop,cv2.COLOR_RGB2BGR)):
                raise OSError('无法保存当前车载裁图')
            self.row.update(zoom=zoom,image_sha256=sha256(path.read_bytes()).hexdigest())
            shape = crop.shape
        else:
            self.zoom_pose = None
        return detect(self.agent,self.kind,path,shape,stage,self.row.get('zoom'))

    def _stable(self):
        if self.kind in CART:
            return super()._stable()
        rows = self.task.data['initial'][-3:]
        return len(rows)==3 and all(len(r['matches'])==1 for r in rows) and all(
            math.dist(r['matches'][0]['position'][:2],rows[-1]['matches'][0]['position'][:2])
            <= self.task.config['initial_association_m'] for r in rows[:-1])

    def _matches(self, boxes, rgb, depth, transform, frame, stage):
        if self.kind in CART:
            return super()._matches(boxes,rgb,depth,transform,frame,stage)
        passed = []
        for box in boxes:
            c = measure(box,rgb,depth,self.intrinsics,transform)
            self.row['candidates'].append(c)
            if 'position' not in c:
                continue
            xy = c['position'][:2]
            kind = c['observed_kind']
            if kind in PALLETS:
                c['entrance_side'] = 'left' if xy[1]>0 else 'right'
                if (kind=='empty') != (xy[1]>0):
                    c['reason'] = 'WRONG_ENTRANCE_SIDE'
                    continue
                if self.step == 1 and kind=='empty' and c['api_kind']==kind:
                    if 'empty' not in self.hints or math.hypot(*xy)<math.hypot(*self.hints['empty']):
                        self.hints['empty'] = xy
            if kind != self.kind:
                c['reason'] = 'DIFFERENT_OBJECT' if kind else 'UNCERTAIN_HEIGHT'
                continue
            if kind in PALLETS and c['api_kind'] != kind:
                c['reason'] = 'INCONSISTENT_LOAD'
                continue
            if stage == 'verification':
                delta = math.dist(xy,self.task.data['selected']['position'][:2])
                ok = delta <= self.task.config['verification_association_m']
                c['selected_match'] = dict(distance_m=delta,position_ok=ok,appearance_ok=kind==self.kind)
                if not ok:
                    c['reason']='POSITION_MISMATCH'
                    continue
            passed.append(c)
        if len(passed)>1 and self.kind in PALLETS:
            # “入口”限定在本局局部原点附近，而不是相机图像左、右。
            passed.sort(key=lambda c:math.hypot(*c['position'][:2]))
            if math.dist(passed[0]['position'][:2],passed[1]['position'][:2]) > .50:
                for other in passed[1:]:
                    other['reason']='FARTHER_FROM_ENTRANCE'
                passed=passed[:1]
        self.row.update(hints=dict(self.hints))
        if len(passed)!=1:
            if self.kind in BINS and stage=='initial' and 'zoom' not in self.row:
                self.zoom_pose = self.row['pose']
                self.row['retry_zoom'] = True
            for c in passed:
                c['reason']='AMBIGUOUS'
            self.row.update(decision='AMBIGUOUS' if passed else 'NO_MATCH')
            return []
        c = passed[0]
        x,y,w,h = c['bbox_xywh']
        path = self.output / f'instance_{frame}.png'
        if not cv2.imwrite(str(path),cv2.cvtColor(rgb[y:y+h,x:x+w],cv2.COLOR_RGB2BGR)):
            raise OSError('无法保存目标裁图')
        c.update(crop=path.name,crop_sha256=sha256(path.read_bytes()).hexdigest(),reason='ACCEPT')
        self.row.update(decision='ACCEPT')
        return [dict(c,category=self.task.target_category,attributes={'color':self.task.color})]

    def _save_confirmation(self):
        if self.kind in CART:
            evidence = confirmed_instance(self.task)
        else:
            rows = self.task.data['initial'][-3:]+self.task.data['verification'][-3:]
            obs = [r['matches'][0] for r in rows]
            if not self.task.initial_ready() or not all(c['observed_kind']==self.kind for c in obs):
                raise ValueError('需要连续三帧同一目标的初识及复核')
            evidence = dict(source_step=self.step,source_task_id=self.task.data['task_id'],
                target_category=self.task.target_category,target_color=self.task.color,
                rendering_frames=[r['rendering_frame'] for r in rows],
                sim_times=[r['sim_time'] for r in rows],
                observed_poses=[rows[i]['robot_pose'] for i in (2,5)],
                position=np.median([c['position'] for c in obs],axis=0).tolist(),
                views=[dict(rendering_frame=rows[i]['rendering_frame'],crop=obs[i]['crop'],
                            crop_sha256=obs[i]['crop_sha256'],bbox_xywh=obs[i]['bbox_xywh']) for i in (2,5)])
        evidence.update(kind=self.kind, call_ids=[r['call_id'] for r in
            self.task.data['initial'][-3:]+self.task.data['verification'][-3:]])
        _write(self.folder/f'instance_{self.step}.json',evidence)
        if self.step==1:
            self.memory=evidence
