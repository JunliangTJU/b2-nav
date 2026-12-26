"""NavFn global path + trained PPO local driving, without RPP fallback.

Policy input: live ROS LaserScan combined with a static or live occupancy scanner.
No USD object/robot ground truth is read by this module.
"""
import hashlib
import json
import math
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
import yaml

from learning.jetbot_policy import (SCAN_RANGE, NUM_RAYS, contract, depth_contract, observation, velocity_command,
                                    normalized_command,apply_command)
from perception.approach import ApproachMap


def ready(value):
    future = Future()
    future.set_result(value)
    return future


def scan_sectors(message, offset=(0.0, -0.0058)):
    """Root-centered, counterclockwise 10-degree sectors, forward at index 0."""
    ranges = np.asarray(message.ranges, dtype=float)
    angles = message.angle_min + np.arange(len(ranges)) * message.angle_increment
    valid = np.isfinite(ranges) & (ranges >= message.range_min) & (ranges <= message.range_max)
    x = ranges[valid]*np.cos(angles[valid]) + offset[0]
    y = ranges[valid]*np.sin(angles[valid]) + offset[1]
    indices = np.floor((np.arctan2(y, x) % (2*math.pi)) * NUM_RAYS/(2*math.pi) + .5).astype(int) % NUM_RAYS
    result = np.full(NUM_RAYS, SCAN_RANGE, dtype=np.float32)
    np.minimum.at(result, indices, np.minimum(np.hypot(x,y), SCAN_RANGE))
    return result


class MapScanner:
    def __init__(self, path):
        self.grid = ApproachMap.load(path, robot_radius_m=.1)
        self.distances = np.arange(0, SCAN_RANGE + self.grid.resolution/2,
                                   self.grid.resolution, dtype=float)

    def ranges(self, pose):
        angles = pose[2] + np.arange(NUM_RAYS)*(2*math.pi/NUM_RAYS)
        directions = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        xy = np.asarray(pose[:2])[None,None,:] + directions[:,None,:]*self.distances[None,:,None]
        cells = np.floor((xy-self.grid.origin[:2])/self.grid.resolution).astype(int)
        cols, rows = cells[...,0], cells[...,1]
        inside = (rows>=0)&(cols>=0)&(rows<self.grid.occupied.shape[0])&(cols<self.grid.occupied.shape[1])
        blocked = np.ones(inside.shape, dtype=bool)
        blocked[inside] = self.grid.occupied[rows[inside],cols[inside]]
        return np.where(blocked, self.distances[None,:], SCAN_RANGE).min(axis=-1).astype(np.float32)


def local_target(path, pose, lookahead=1.2):
    """Nearest polyline projection followed by a metric arc-length lookahead."""
    points = np.asarray(path, dtype=float)
    if len(points) == 1:
        return points[0], 0
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=-1)
    t = np.sum((np.asarray(pose[:2])-points[:-1])*segments,axis=-1)/np.maximum(lengths**2,1e-12)
    t = t.clip(0,1)
    projected = points[:-1]+t[:,None]*segments
    index = int(np.argmin(np.linalg.norm(projected-np.asarray(pose[:2]),axis=-1)))
    remaining = lookahead
    current = projected[index]
    for j in range(index, len(segments)):
        endpoint = points[j+1]
        distance = float(np.linalg.norm(endpoint-current))
        if distance >= remaining and distance > 1e-9:
            return current+(endpoint-current)*(remaining/distance), index
        remaining -= distance
        current = endpoint
    return points[-1], index


class DepthInput:
    """Sample the robot's axial depth at training pixel centers and cadence."""
    def __init__(self, rig, config):
        if rig is None or rig.camera is None:
            raise ValueError('PPO V3 requires a robot RGB-D camera')
        self.rig, self.config = rig, config
        camera = rig.cfg_camera['camera']
        mount, optics = camera['mount'], camera['optics']
        if (not np.allclose(mount['translate'], config['translation_m'])
                or not math.isclose(mount['pitch_deg'], config['pitch_deg'])
                or not math.isclose(optics['focal_length']/optics['horizontal_aperture'],
                                    config['focal_length_mm']/config['horizontal_aperture_mm'], rel_tol=1e-5)):
            raise ValueError('PPO V3 camera mount or field of view differs from training')
        self.period = config['camera_period_steps'] * .05
        self.frames = 0
        self.reset()

    def reset(self):
        self.frame_id, self.values, self.stamp = None, None, -math.inf

    def read(self, now):
        if now - self.stamp >= self.period - 1e-7:
            frame = self.rig.camera.get_current_frame(clone=False)
            number = frame.get('rendering_frame')
            raw = frame.get('distance_to_image_plane')
            if number and number != self.frame_id and raw is not None and raw.size:
                h, w = self.config['height'], self.config['width']
                if raw.ndim == 3 and raw.shape[-1] == 1:
                    raw = raw[..., 0]
                if raw.shape != (5*h, 5*w):
                    raise ValueError(f'Unexpected V3 camera resolution {raw.shape}')
                # Select the center of each 5x5 block. Keep foreground and background separate.
                depth = np.array(raw[2::5, 2::5], dtype=np.float32, order='C', copy=True)
                valid = np.isfinite(depth) & (depth > 0)
                if not valid.any():
                    raise RuntimeError('PPO V3 invalid depth frame')
                self.valid_fraction = float(valid.mean())
                depth[~valid] = self.config['max_range_m']
                np.minimum(depth / self.config['max_range_m'], 1., out=depth)
                self.values = torch.from_numpy(depth.reshape(1, -1))
                self.frame_id, self.stamp = int(number), now
                self.frames += 1
        if self.values is None or now - self.stamp > .25:
            raise RuntimeError('PPO V3 missing or stale robot depth')
        return self.values


class PpoPolicy:
    def __init__(self, policy, map_path=None, *, scanner=None):
        if (map_path is None) == (scanner is None):
            raise ValueError('Specify exactly one map file or occupancy scanner')
        path = Path(policy).resolve()
        saved=json.loads((path.parent.parent/'policy_contract.json').read_text())
        self.version=saved.get('version',1)
        self.depth = None
        if self.version == 3:
            config = Path(__file__).resolve().parents[1]/'configs/learning/jetbot_ppo_v3.yaml'
            self.depth = yaml.safe_load(config.read_text())['depth']
        if saved != (depth_contract(self.depth) if self.depth else contract(self.version)):
            raise ValueError('PPO observation/action contract mismatch')
        self.control_version = saved.get('actuation_version', self.version)
        self.model = torch.jit.load(str(path), map_location='cpu').eval()
        self.scanner = scanner if scanner is not None else MapScanner(map_path)
        self.previous = torch.tensor([[-1.,0.]])
        self.last_requested=[0.,0.]
        self.metadata = dict(policy=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             inference_device='cpu', observation_source='live_laser_and_static_occupancy_map',
                             map=str(Path(map_path).resolve()) if map_path is not None else None,
                             rpp_fallback=False,
                             policy_version=self.version, control_version=self.control_version,
                             actuation=saved.get('actuation'))
        if self.depth:
            self.metadata.update(observation_source='live_laser_and_static_occupancy_map_and_robot_depth',
                                 depth=self.depth, observations=saved['observations'])
            manifest = path.parent.parent/'metadata.json'
            if manifest.exists():
                info = json.loads(manifest.read_text())
                if info['policy_sha256'] != self.metadata['sha256']:
                    raise ValueError('PPO V3 export hash mismatch')
                self.metadata['checkpoint_iteration'] = int(info['checkpoint_iteration'])
                self.metadata['checkpoint_sha256'] = info['checkpoint_sha256']
                if 'adaptation' in info:
                    self.metadata['adaptation'] = info['adaptation']
                    self.yield_probability = 0.
                    self.yield_history = None
                    self.yield_hold = torch.zeros(1, dtype=torch.long)
                    self.yield_active = False
        if scanner is not None:
            self.metadata['observation_source'] = 'live_laser_and_slam_occupancy' + (
                '_and_robot_depth' if self.depth else '')

    def reset(self):
        self.previous[:] = self.previous.new_tensor([-1,0])
        if hasattr(self, 'yield_probability'):
            self.yield_history = None
            self.yield_hold = torch.zeros(1, dtype=torch.long)
            self.yield_active = False
            self.yield_probability = 0.

    def command(self, pose, target, velocity, scan, depth=None):
        dx,dy = target[0]-pose[0], target[1]-pose[1]
        c,s = math.cos(pose[2]), math.sin(pose[2])
        goal = torch.tensor([[c*dx+s*dy, -s*dx+c*dy]],dtype=torch.float32)
        ranges = np.minimum(scan, self.scanner.ranges(pose))
        obs = observation(torch.from_numpy(ranges.copy())[None], goal,
                          torch.tensor([velocity], dtype=torch.float32), self.previous)
        # observation() has already copied the previous command into this tensor.
        # Retain its exact 43 values before appending depth and advancing feedback.
        self.last_policy_state = obs[0]
        if self.depth:
            if depth is None:
                raise RuntimeError('PPO V3 requires live depth')
            obs = torch.cat((obs, depth), dim=1)
        with torch.inference_mode():
            if hasattr(self, 'yield_probability') and hasattr(self.model, 'decide'):
                if self.yield_history is None:
                    self.yield_history = obs[:, None, :36].repeat(1, self.model.history_length, 1)
                held = self.yield_hold.item() > 0
                actions, prob, self.yield_history, self.yield_hold = self.model.decide(
                    obs, self.yield_history, self.yield_hold)
                self.yield_probability = prob.item()
                self.yield_active = held or self.yield_probability >= self.model.confidence
            else:
                actions = self.model(obs)
                if hasattr(self, 'yield_probability'):
                    self.yield_probability = self.model.yield_probability(obs).item()
                    self.yield_active = self.yield_probability >= self.model.confidence
            actions = actions.clamp(-1, 1)
            if not torch.isfinite(actions).all() or not torch.isfinite(obs).all():
                raise RuntimeError('Nonfinite PPO inference')
            self.last_requested=velocity_command(actions)[0].tolist()
            executed=apply_command(actions,velocity_command(self.previous),.05,self.control_version)
            command = executed[0].tolist()
        self.previous.copy_(normalized_command(executed) if self.control_version==2 else actions)
        return command, ranges.tolist(), actions[0].tolist()


class PpoGoalHandle:
    accepted = True

    def __init__(self, client):
        self.client = client
        self.result = Future()

    def get_result_async(self):
        return self.result

    def cancel_goal_async(self):
        self.client.finish(5, 'CANCELED')
        return ready(NS(goals_canceling=[True]))


class PpoNavigationClient:
    """Action-compatible executor for NavigationExecution, ticked by the sim loop."""
    capture = None
    plan_id = depth_id = detour = raw_scan = None
    policy_reset = True

    def __init__(self, node, bridge, policy, map_path, trace_path, lookahead=1.2, rig=None, capture=None):
        from nav2_msgs.action import ComputePathToPose
        from rclpy.action import ActionClient
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import LaserScan
        self.node, self.bridge = node, bridge
        self.capture = capture
        self.policy = PpoPolicy(policy, map_path)
        self.depth_input = DepthInput(rig, self.policy.depth) if self.policy.depth else None
        self.planner = ActionClient(node, ComputePathToPose, 'compute_path_to_pose')
        self.plan_type = ComputePathToPose
        self.subscription = node.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.scan = None
        self.scan_time = -math.inf
        self.handle = None
        self.path = None
        self.pending_plan = self.pending_result = None
        self.lookahead = float(lookahead)
        self.last_control = -math.inf
        self.last_plan = -math.inf
        self.plan_started = -math.inf
        self.trace = open(trace_path, 'w', encoding='utf-8')
        self.stats = dict(self.policy.metadata, control_steps=0, plans=0, heading_steps=0, outcome=None)

    def close(self):
        self.trace.close()
        self.planner.destroy()

    def wait_for_server(self, timeout_sec=30):
        return self.planner.wait_for_server(timeout_sec=timeout_sec)

    def on_scan(self, message):
        self.raw_scan = message
        self.scan = scan_sectors(message)
        stamp = message.header.stamp
        self.scan_time = stamp.sec + stamp.nanosec*1e-9

    def send_goal_async(self, goal, feedback_callback):
        if self.handle is not None and not self.handle.result.done():
            raise RuntimeError('PPO goal is still active')
        self.goal = goal.pose
        if self.detour:
            p, q = self.goal.pose.position, self.goal.pose.orientation
            self.detour.begin([p.x, p.y, math.atan2(2*q.w*q.z, 1-2*q.z*q.z)])
        self.feedback = feedback_callback
        self.handle = PpoGoalHandle(self)
        self.path = None
        self.plan_id = self.depth_id = None
        self.pending_plan = self.pending_result = None
        self.policy.reset()
        self.policy_reset = True
        if self.depth_input is not None:
            self.depth_input.reset()
        self.last_plan = self.last_control = -math.inf
        self.stats['outcome'] = None
        return ready(self.handle)

    def _idle(self, reason):
        if self.capture is not None:
            self.capture.idle(reason)

    def finish(self, status, reason):
        self.bridge.apply_velocity(0.,0.,source='ppo')
        self._idle('finish')
        if self.handle and not self.handle.result.done():
            self.stats['outcome'] = reason
            self.handle.result.set_result(NS(status=status, result=NS(reason=reason)))
            print(f'[ppo] Goal finished: {reason}',flush=True)

    def tick(self, sim_time, pose):
        if not self.handle or self.handle.result.done():
            return
        if not self.bridge.motion_enabled:
            self._idle('motion_disabled')
            return
        if sim_time-self.last_control < .05-1e-7:
            return
        self.last_control = sim_time
        try:
            self._tick(sim_time, pose)
        except Exception as exc:
            self.stats['error'] = str(exc)
            self.finish(6, 'PPO_CONTROL_ERROR')

    def _tick(self, sim_time, pose):
        p,q = self.goal.pose.position,self.goal.pose.orientation
        distance = math.hypot(p.x-pose[0],p.y-pose[1])
        self.feedback(NS(feedback=NS(distance_remaining=distance)))
        watch = self.detour
        if watch:
            watch.data['trajectory'].append([sim_time, *pose, watch.leg, *self.bridge.last_cmd])
            action = watch.sample(sim_time, pose, self.path, self.raw_scan, self.scan_time, self.depth_input.rig)
            if action != 'drive':
                self.bridge.apply_velocity(0., 0., source='ppo')
                self._idle('detour_'+action)
                self.policy.reset()
                self.policy_reset = True
                if action == 'replan':
                    self.path = None
                    self.last_plan = -math.inf
                return
        if distance <= .20:
            desired = math.atan2(2*q.w*q.z, 1-2*q.z*q.z)
            error = math.atan2(math.sin(desired-pose[2]), math.cos(desired-pose[2]))
            if abs(error) < .15:
                self.finish(4,'PPO_GOAL_REACHED')
            else:
                self.stats['heading_steps'] += 1
                angular = max(-.8,min(.8,2*error))
                if getattr(self.policy,'control_version',1)==2:
                    desired=torch.tensor([[0.,angular]])
                    angular=apply_command(normalized_command(desired),velocity_command(self.policy.previous),.05,2)[0,1].item()
                self.bridge.apply_velocity(0.,angular,source='ppo')
                self.policy.previous[:] = self.policy.previous.new_tensor([-1.,angular/1.5])
                self._idle('terminal_heading')
            return
        if self.pending_plan is not None and self.pending_plan.done():
            handle = self.pending_plan.result()
            self.pending_plan = None
            if not handle.accepted:
                self.finish(6,'GLOBAL_PLAN_REJECTED')
                return
            self.pending_result = handle.get_result_async()
        if self.pending_result is not None and self.pending_result.done():
            result = self.pending_result.result()
            self.pending_result = None
            points = [(s.pose.position.x,s.pose.position.y) for s in result.result.path.poses]
            if watch:
                points, source = watch.plan(sim_time, pose, points if result.status == 4 else [])
                if not points:
                    self.finish(6,'NO_SAFE_DETOUR')
                    return
                self.plan_id = len(watch.data['plans']) - 1
            elif result.status != 4 or len(points) < 2:
                self.finish(6,'GLOBAL_PLAN_FAILED')
                return
            self.path = points
            self.stats['plans'] += 1
            if self.capture is not None:
                header = getattr(result.result.path, 'header', None)
                metadata = dict(source=source) if watch else {}
                if getattr(header, 'frame_id', None) is not None:
                    metadata['frame_id'] = header.frame_id
                stamp = getattr(header, 'stamp', None)
                if stamp is not None:
                    metadata['header_stamp_s'] = stamp.sec + stamp.nanosec * 1e-9
                self.plan_id = self.capture.plan(sim_time, points, (p.x, p.y), self.plan_started, **metadata)
        if (self.pending_plan is None and self.pending_result is None
                and (self.path is None if watch else sim_time-self.last_plan >= 3.0)):
            request = self.plan_type.Goal()
            request.goal = self.goal
            request.planner_id = 'GridBased'
            request.use_start = False
            self.pending_plan = self.planner.send_goal_async(request)
            self.last_plan = self.plan_started = sim_time
        if (self.pending_plan is not None or self.pending_result is not None) and sim_time-self.plan_started > 10:
            self.finish(6,'GLOBAL_PLAN_TIMEOUT')
            return
        if self.scan is None or sim_time-self.scan_time > .6 or self.path is None:
            self.bridge.apply_velocity(0.,0.,source='ppo')
            self.policy.reset()
            self.policy_reset = True
            self._idle('wait_plan' if self.path is None else 'wait_scan')
            return
        target,index = local_target(self.path,pose,self.lookahead)
        if watch and watch.align:
            # Align to the newly validated tangent from rest, never a scripted turn.
            delta = math.atan2(target[1]-pose[1], target[0]-pose[0]) - pose[2]
            error = math.atan2(math.sin(delta), math.cos(delta))
            if abs(error) > .28:
                self.bridge.apply_velocity(0., max(-.95, min(.95, 2*error)), source='ppo')
                watch.turn_stamp = sim_time
                self._idle('path_alignment')
                return
            if watch.turn_stamp is not None and watch.data['observations'][-1]['aligning']:
                self.bridge.apply_velocity(0., 0., source='ppo')
                self._idle('post_turn_scan')
                return
            watch.turn_stamp = None
            watch.align = False
        # NavFn may terminate within its own tolerance; the task still uses the
        # original VLM-derived approach goal for final position acceptance.
        if np.linalg.norm(np.asarray(self.path[-1])-np.asarray(pose[:2])) < .3:
            target = np.array([p.x,p.y])
        sensor = getattr(self, 'depth_input', None)
        frames_before = sensor.frames if sensor else 0
        depth = sensor.read(sim_time) if sensor else None
        extra = {}
        if sensor:
            self.stats['depth_frames'] = sensor.frames
            if self.capture is not None and sensor.frames != frames_before:
                image = depth.detach().cpu().numpy().reshape(sensor.config['height'], sensor.config['width'])
                self.depth_id = self.capture.depth(sensor.stamp, sensor.frame_id, image.copy(), sensor.valid_fraction)
            extra = dict(depth_frame=sensor.frame_id, depth_age_s=sim_time-sensor.stamp,
                         depth_valid_fraction=sensor.valid_fraction, depth_mean=float(depth.mean()))
        command,ranges,actions = self.policy.command(pose,target,(self.bridge.v,self.bridge.w),self.scan,depth)
        if hasattr(self.policy, 'yield_probability'):
            extra['yield_probability'] = self.policy.yield_probability
            extra['yield_active'] = self.policy.yield_active
            self.stats['yield_steps'] = self.stats.get('yield_steps', 0) + int(self.policy.yield_active)
        self.bridge.apply_velocity(*command,source='ppo')
        self.stats['control_steps'] += 1
        row = dict(sim_time=sim_time, pose=list(pose), local_goal=target.tolist(),
                   path_index=index, command=command, action=actions, ranges=ranges,
                   requested_command=getattr(self.policy,'last_requested',command),
                   executed_action=self.policy.previous[0].tolist(),
                   policy_version=getattr(self.policy,'version',1),
                   control_version=getattr(self.policy,'control_version',1), **extra,
                   velocity=[self.bridge.v,self.bridge.w], goal_distance=distance)
        if self.capture is not None:
            row.update(plan_id=self.plan_id, depth_id=self.depth_id, scan_time=self.scan_time,
                       policy_state=self.policy.last_policy_state.tolist(), policy_reset=self.policy_reset,
                       control_id=self.stats['control_steps'] - 1)
            self.capture.control(row)
            self.policy_reset = False
        self.trace.write(json.dumps(row)+'\n')
        self.trace.flush()
