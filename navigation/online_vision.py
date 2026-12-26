"""U3 的单站视觉。只接收本次车载 RGB-D、标定和对应的 SLAM 位姿。

网关在独立启动器中。每帧同步调用，仿真时钟暂停，墙钟时间独立计量。
由在线规划端提交可达接近点，本模块不构造或加载离线地图。
"""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np

from brain.agent import NavigationAgent
from brain.mission import configure_target
from perception.instances import confirmed_instance, match_instances, _compare
from perception.navigation_task import SemanticNavigationTask
from perception.rgbd import optical_to_map
from vlm.client import InferenceClient


INSTRUCTION = '先找到停在叉车旁边的那辆蓝色运输小车，靠近停下。'
RUNS = Path(__file__).resolve().parents[1] / 'outputs/runs/navigation'


def _write(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


class OnlineVision:
    def __init__(self, tag, folder, intrinsics, mount):
        self._start(tag, folder, intrinsics, mount, INSTRUCTION)

    def _start(self, tag, folder, intrinsics, mount, instruction):
        if not re.fullmatch(r'[\w-][\w.-]{0,127}', tag) or os.getenv('VLN_U3_TAG') != tag:
            raise ValueError('标签与当前VLM gateway不匹配，请使用 with_vlm_gateway.py')
        self.client = InferenceClient(os.environ['VLN_U3_ENDPOINT'],
                                      token=os.environ.pop('VLN_GATEWAY_TOKEN'))
        self.timeout = float(os.environ['VLN_U3_TIMEOUT'])
        self.folder = Path(folder)
        self.output = RUNS / f'{tag}_semantic'
        self.output.mkdir(parents=True, exist_ok=False)
        self.intrinsics = np.asarray(intrinsics, dtype=float)
        self.mount = mount
        self.call_id = 0
        self.last_frame = -1
        self.last_time = -1.
        self.confirmed = False
        self.agent = NavigationAgent(self._infer)
        self.log = (self.folder / 'vision.jsonl').open('x', encoding='utf-8')
        self.row = dict(sim_time=0., instruction=instruction)
        try:
            if tag.startswith('inc_oneway_'):
                self.row['instance_locations']=True
            steps = self.agent.plan(instruction, multi_step=True, active_search=True,
                                    instance_locations=self.row.get('instance_locations',False))
            self.row.update(steps=steps)
            self._configure(steps)
        except (RuntimeError, ValueError, OSError) as exc:
            self.row.update(error=str(exc))
            self._record()
            self.close()
            raise
        self._record()

    def _configure(self, steps):
        if len(steps) != 1 or steps[0].get('relation') != 'beside_forklift':
            raise ValueError('首站计划未保留唯一的叉车相邻关系')
        self.task = SemanticNavigationTask('pending', {'approach': {}}, None, self.output)
        configure_target(self.task, steps[0], remember=True)
        self.task.data.update(step_index=1, step_count=1, detector='api_rgbd_instances')

    def _infer(self, payload, stage):
        self.call_id += 1
        self.row.update(call_id=self.call_id, stage=stage, request=payload)
        start = time.monotonic()
        try:
            self.row['response'] = self.client.infer(payload, self.timeout)
            return self.row['response']
        finally:
            self.row.update(wall_s=time.monotonic() - start, sim_time_end=self.row['sim_time'])

    def _record(self):
        self.log.write(json.dumps(self.row, allow_nan=False, ensure_ascii=False) + '\n')
        self.log.flush()
        return self.row

    def _stable(self):
        """先检查观测一致性。接近点需等规划端在本局 SLAM 上给出。"""
        frames = self.task.data['initial'][-3:]
        if len(frames) < 3 or any(len(f['matches']) != 1 for f in frames):
            return False
        last = frames[-1]['matches'][0]
        for frame in frames[:-1]:
            match = _compare(frame['matches'][0], last, self.task.config['initial_association_m'])
            if not match['position_ok'] or not match['appearance_ok']:
                return False
        return True

    def select(self, approach_xy):
        """锁定观测实例及在线规划器给出的接近点。"""
        if self.task.data['selected'] or not self._stable():
            raise ValueError('需要三帧连续稳定的目标观测')
        x, y = map(float, approach_xy[:2])
        if not math.isfinite(x + y):
            raise ValueError('接近点无效')
        match = self.task.data['initial'][-1]['matches'][0]
        match['approach'] = dict(frame_id='map', position=[x, y],
                                 standoff_from_surface_m=math.dist([x, y], match['position'][:2]))
        approach = self.task.select()
        if approach is None:
            raise ValueError('接近目标未通过语义任务检查')
        _write(self.output / f'selected_{self.last_frame}.json', self.task.data['initial'][-3:])
        return approach

    def reset_selection(self):
        """换位置重新获取三帧。已采集的原始图像和逐帧判据始终保留。"""
        if self.confirmed:
            raise ValueError('已复核实例不能重置')
        self.task.data.update(initial=[], verification=[], selected=None, state='OBSERVE', reason=None)

    def _detect(self, path, shape, stage):
        return self.agent.ground_instances(path, shape[1], shape[0],
            phase=stage, include_forklifts=stage == 'initial')

    def _matches(self, boxes, rgb, depth, transform, frame, stage):
        matches = match_instances(self.task, boxes, rgb, depth, self.intrinsics,
                                  transform, frame, stage)
        self.row.update(self.task.data['instance_observations'][-1])
        return matches

    def _save_confirmation(self):
        _write(self.folder / 'instance.json', confirmed_instance(self.task))

    def observe(self, now, pose, rgb, depth, verify=False, *, rendering_frame):
        if self.confirmed or bool(self.task.data['selected']) != bool(verify):
            raise ValueError('请先为初识候选选定接近点或重置选择，再切换观察阶段')
        frame = int(rendering_frame)
        if frame <= self.last_frame or now <= self.last_time or not math.isfinite(now):
            raise ValueError('需要新渲染帧和递增的仿真时间')
        if (rgb is None or depth is None or rgb.ndim != 3 or rgb.shape[2] != 3
                or rgb.dtype != np.uint8 or depth.shape != rgb.shape[:2] or not np.ptp(rgb)
                or not np.any(np.isfinite(depth) & (depth > .1))):
            raise ValueError('缺少有效的同步 RGB-D 图像')
        pose = list(map(float, pose))
        if not all(map(math.isfinite, pose)):
            raise ValueError('缺少有效的 SLAM 位姿')
        transform = optical_to_map(pose, self.mount)
        stage = 'verification' if verify else 'initial'
        self.last_frame, self.last_time = frame, now
        path = self.output / f'rgb_{frame}.png'
        if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError('保存车载 RGB 失败')
        rgbd = path.with_suffix('.npz')
        np.savez_compressed(rgbd, depth=depth, intrinsics=self.intrinsics, map_from_optical=transform)
        row = self.row = dict(rendering_frame=frame, sim_time=float(now), pose=pose,
                              image_sha256=sha256(path.read_bytes()).hexdigest(),
                              rgbd_sha256=sha256(rgbd.read_bytes()).hexdigest(),
                              candidates=[], forklifts=[], xy=None,
                              initial_ready=False, verification_ready=False, checks=[])
        try:
            boxes = self._detect(path, rgb.shape, stage)
        except (ValueError, RuntimeError, OSError) as exc:
            # 请求失败不能算成“未找到”，也不能跨过该帧拼接三帧连续证据。
            row.update(decision='API_ERROR', error=str(exc))
            matches = []
        else:
            matches = self._matches(boxes, rgb, depth, transform, frame, stage)
        if matches:
            row['xy'] = matches[0]['position'][:2]
        self.task.data[stage].append(dict(rendering_frame=frame, sim_time=float(now),
                                          robot_pose=pose, matches=matches, call_id=self.call_id))
        if verify:
            row['checks'] = self.task.verification_checks()
            if self.task.verification_ready():
                self._save_confirmation()
                row['verification_ready'] = self.confirmed = True
        else:
            row['initial_ready'] = self._stable()
        return self._record()

    def close(self):
        self.log.close()
