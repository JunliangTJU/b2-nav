"""20 Hz JetBot V3 control on a validated, live map-frame path.

No file-based map, world pose or scene input. Only the caller can actuate the
robot. The caller owns localization validity, footprint checks and replanning.
"""
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from learning.jetbot_policy import NUM_RAYS, SCAN_RANGE
from navigation.ppo_controller import DepthInput, PpoPolicy, local_target, scan_sectors
from perception.rgbd import optical_to_map

SHA256 = '8952c6aad9a67ecdb187fea5d57fd119466bf61cd8be793e3314573342ededf2'


class ObservedScanner:
    """Bin only positive obstacle evidence. Unknown cells are blocked by the planner."""
    map_id = None

    def update(self, grid, meta):
        if abs(meta['origin'][2]) > 1e-6 or not meta['resolution'] > 0:
            raise ValueError('Expected axis-aligned SLAM grid')
        self.map_id = meta['map_id']
        rows, cols = np.nonzero(grid >= 50)
        self.xy = np.column_stack((cols + .5, rows + .5)) * meta['resolution'] + meta['origin'][:2]

    def ranges(self, pose):
        if self.map_id is None:
            raise RuntimeError('No live occupancy grid')
        dx, dy = (self.xy - pose[:2]).T
        distances = np.hypot(dx, dy)
        angles = np.arctan2(dy, dx) - pose[2]
        bins = np.floor(angles * NUM_RAYS / math.tau + .5).astype(int) % NUM_RAYS
        self.last = np.full(NUM_RAYS, SCAN_RANGE, dtype=np.float32)
        np.minimum.at(self.last, bins, distances)
        return self.last


class OnlinePolicy:
    def __init__(self, folder, weights, rig):
        if hashlib.sha256(Path(weights).read_bytes()).hexdigest() != SHA256:
            raise ValueError('Expected JetBot PPO V3 temporal 2700 export')
        self.scanner = ObservedScanner()
        self.policy = PpoPolicy(weights, scanner=self.scanner)
        meta = self.policy.metadata
        if (meta.get('checkpoint_iteration') != 2700 or not meta['adaptation']['temporal']
                or not hasattr(self.policy.model, 'decide')):
            raise ValueError('Missing V3 temporal branch or metadata')
        self.sensor = DepthInput(rig, self.policy.depth)
        # Fixed camera calibration. The rays refer to DepthInput's 5x5 pixel centers.
        transform = optical_to_map((0., 0., 0.), rig.cfg_camera['camera']['mount'])
        v, u = np.mgrid[2:480:5, 2:640:5]
        rays = np.column_stack((u.ravel(), v.ravel(), np.ones(u.size)))
        self.rays = rays @ np.linalg.inv(rig.get_intrinsics()).T @ transform[:3, :3].T
        self.offset = transform[:3, 3]
        self.scan_time = self.front = self.scan = self.depth_front = None
        self.points = []
        self.plan_id = None
        self.stats = dict(meta, control_steps=0, yield_steps=0, depth_frames=0, heading_steps=0)
        self.files = ExitStack()
        folder = Path(folder)
        self.controls = self.files.enter_context((folder/'controls.jsonl').open('x', buffering=1))
        self.depth_log = self.files.enter_context((folder/'depth.jsonl').open('x', buffering=1))
        self.binary = self.files.enter_context((folder/'depth.f32').open('xb'))
        self.saved_stamp = self.checked_stamp = None
        self.stop()

    def close(self):
        self.files.close()

    def laser(self, msg):
        self.scan_msg = msg
        ranges = np.asarray(msg.ranges)
        a = msg.angle_min + msg.angle_increment * np.arange(len(ranges))
        valid = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
        if valid.sum() < 100:
            self.scan_time = self.front = self.scan = None
            self.points = []
            return
        x = ranges[valid]*np.cos(a[valid])
        y = ranges[valid]*np.sin(a[valid]) - .0058
        self.scan_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        ahead = x[(x > 0.) & (np.abs(y) < .16)]
        self.front = float(ahead.min()) if len(ahead) else None
        self.points = np.column_stack((x[::3], y[::3])).round(3).tolist()
        self.scan = scan_sectors(msg)

    def set_map(self, grid, meta):
        if meta['map_id'] != self.scanner.map_id:
            self.scanner.update(grid, meta)

    def stop(self, reason=None):
        self.policy.reset()
        self.reset = True
        self.last_control = -math.inf
        self.last = (0., 0.), dict(mode='stop', control_id=None, interlock=reason)
        return self.last

    def _guard(self, now, pose):
        if self.scanner.map_id is None or pose is None or not np.isfinite(pose).all():
            return 'localization'
        if self.scan_time is None or not 0 <= now-self.scan_time <= .35:
            return 'laser'
        if self.scan.min() < .13:
            return 'close_laser'
        try:
            values = self.sensor.read(now)
        except RuntimeError:
            return 'depth'
        if self.checked_stamp != self.sensor.stamp:
            self.checked_stamp = self.sensor.stamp
            axial = values.numpy().reshape(-1, 1) * self.sensor.config['max_range_m']
            x, y, z = (self.rays * axial + self.offset).T
            ahead = x[(z >= .035) & (z <= .72) & (np.abs(y) < .16) & (x > 0.)]
            self.depth_front = float(ahead.min()) if len(ahead) else None
        return None

    def _rotate(self, now, error, mode):
        # In-place alignment has no forward component and no model inference.
        self.policy.reset()
        self.reset = True
        self.stats['heading_steps'] += 1
        self.last_control = now
        angular = max(-.85, min(.85, 2.5 * error))
        self.last = (0., angular), dict(mode=mode, control_id=None, interlock=None)
        return self.last

    def turn(self, now, pose, target_yaw, depth, vel):
        fault = self._guard(now, pose)
        if fault:
            return self.stop(fault)
        error = math.remainder(target_yaw-pose[2], math.tau)
        if abs(error) < .03:
            return self.stop()
        if self.last[1]['mode'] == 'terminal_heading' and now - self.last_control < .05-1e-7:
            return self.last
        return self._rotate(now, error, 'terminal_heading')

    def follow(self, now, pose, path, depth, vel):
        """Read depth directly via DepthInput, preserving its frame ID and age."""
        fault = self._guard(now, pose)
        if fault:
            return self.stop(fault)
        if path is None or len(path) < 2:
            return self.stop('path')
        mode = self.last[1]['mode']
        danger = ((self.front is not None and self.front < .29)
                  or (self.depth_front is not None and self.depth_front < getattr(self,'terminal_depth_limit',.43)))
        if danger and mode == 'ppo':
            return self.stop('obstacle')
        if mode in ('ppo', 'path_alignment') and now - self.last_control < .05-1e-7:
            return self.last
        target, index = local_target(path, pose)
        error = math.remainder(math.atan2(target[1]-pose[1], target[0]-pose[0])-pose[2], math.tau)
        if abs(error) > (.20 if mode == 'path_alignment' else .75):
            return self._rotate(now, error, 'path_alignment')
        if mode == 'path_alignment':
            return self.stop()
        if danger:
            return self.stop('obstacle')
        self.last_control = now
        sensor = self.sensor
        if self.saved_stamp != sensor.stamp:
            self._save_depth()
        command, fused, actions = self.policy.command(pose, target, vel, self.scan, sensor.values)
        control_id = self.stats['control_steps']
        row = dict(control_id=control_id, sim_time=now, map_id=self.scanner.map_id,
                   pose=list(pose), plan_id=self.plan_id, path_index=index,
                   goal_distance=math.dist(pose[:2], path[-1]), local_goal=target.tolist(),
                   velocity=list(vel), scan_time=self.scan_time, ranges=fused,
                   laser_ranges=self.scan.tolist(), map_ranges=self.scanner.last.tolist(),
                   front_m=self.front, depth_front_m=self.depth_front,
                   depth_id=self.stats['depth_frames']-1, depth_frame=sensor.frame_id,
                   depth_age_s=now-sensor.stamp, depth_valid_fraction=sensor.valid_fraction,
                   depth_mean=float(sensor.values.mean()), policy_reset=self.reset,
                   policy_state=self.policy.last_policy_state.tolist(),
                   action=actions, requested_command=self.policy.last_requested,
                   command=command, executed_action=self.policy.previous[0].tolist(),
                   yield_active=self.policy.yield_active, yield_probability=self.policy.yield_probability,
                   yield_hold=int(self.policy.yield_hold.item()))
        self.controls.write(json.dumps(row, allow_nan=False)+'\n')
        self.stats['control_steps'] += 1
        self.stats['yield_steps'] += int(self.policy.yield_active)
        self.reset = False
        self.last = tuple(command), dict(mode='ppo', control_id=control_id, interlock=None)
        return self.last

    def _save_depth(self):
        sensor = self.sensor
        data = np.asarray(sensor.values.numpy(), dtype='<f4').tobytes()
        record = dict(depth_id=self.stats['depth_frames'], sim_time=sensor.stamp,
                      depth_frame=sensor.frame_id, valid_fraction=sensor.valid_fraction,
                      shape=[96,128], offset=self.binary.tell(), sha256=hashlib.sha256(data).hexdigest())
        self.binary.write(data)
        self.depth_log.write(json.dumps(record, allow_nan=False)+'\n')
        self.saved_stamp = sensor.stamp
        self.stats['depth_frames'] += 1
