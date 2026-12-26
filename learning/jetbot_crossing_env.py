"""Depth-policy training with a single moving warehouse forklift."""
import math

import torch

from learning.jetbot_env import ASSETS
from learning.jetbot_policy import ROBOT_RADIUS, analytic_scan
from learning.jetbot_training_forklift import make_training_truck
from learning.jetbot_v3_env import JetbotDepthEnv


SIZE = (1.957, .68, 1.207)
HALF_L, HALF_W, HALF_H = (v / 2 for v in SIZE)


class JetbotCrossingEnv(JetbotDepthEnv):
    def _setup_sensors(self):
        self.truck = make_training_truck(ASSETS, '/World/envs/env_.*/Truck', SIZE)
        self.scene.rigid_objects['truck'] = self.truck
        super()._setup_sensors()

    def __init__(self, cfg, depth, **kwargs):
        super().__init__(cfg, depth, **kwargs)
        self.truck_pose = self.truck.data.default_root_state[:, :7].clone()
        self.truck_xy = torch.zeros_like(self.goals)
        self.truck_active = torch.zeros_like(self.failed)
        self.truck_time = torch.zeros_like(self.prev_distance)
        self.truck_cross = torch.zeros_like(self.truck_time)
        self.truck_velocity = torch.zeros_like(self.truck_time)
        self.fork_trim = torch.zeros_like(self.truck_time)
        self.truck_half = self.goals.new_tensor([HALF_L, HALF_W])

    def _navigation(self, xy):
        delta = self.goals - xy
        distance = torch.linalg.vector_norm(delta, dim=-1)
        return xy + delta * (1.2 / distance.clamp_min(1.2))[:, None], distance

    def _reset_idx(self, env_ids):
        ids = self.robot._ALL_INDICES if env_ids is None else env_ids
        if len(ids) == 0:
            return
        super()._reset_idx(ids)
        u = torch.rand((9, len(ids)), device=self.device)
        start = torch.stack((.16 * (u[0] - .5), -1.3 - .65 * u[1]), dim=-1)
        yaw = math.pi / 2 + .16 * (u[2] - .5)
        pose = self.robot.data.default_root_state[ids, :7].clone()
        pose[:, :2] = start + self.scene.env_origins[ids, :2]
        pose[:, 2] = self.scene.env_origins[ids, 2] + .05
        pose[:, 3:7] = 0
        pose[:, 3], pose[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
        self.robot.write_root_pose_to_sim(pose, ids)
        self.goals[ids] = start.new_tensor([0., 1.3])
        self.last_xy[ids] = start
        self.paths[ids] = self.goals[ids, None, :]
        distance = torch.linalg.vector_norm(self.goals[ids] - start, dim=-1)
        self.prev_potential[ids] = self.prev_distance[ids] = distance

        self.truck_time[ids] = 0.
        self.truck_active[ids] = u[3] < .85
        direction = torch.where(u[4] < .5, -1., 1.)
        lane = .24 * (u[5] - .5)
        self.truck_xy[ids, 1] = lane
        # Plan a center crossing near expected arrival, or well after the robot.
        arrival = (lane - start[:, 1]) / .32 + .35
        crossing = arrival + torch.where(u[3] < .7, 1.4 * u[6] - 1., 4. + 2. * u[6])
        slowest = (3.3 / crossing).clamp(.6, 1.2)
        speed = slowest + (1.2 - slowest) * u[7]
        self.truck_cross[ids] = torch.maximum(crossing, 3.3 / speed)
        self.truck_velocity[ids] = direction * speed
        self.fork_trim[ids] = .4 * u[8]
        self.truck_pose[ids, 3:7] = 0.
        self.truck_pose[ids, 3] = (direction > 0).float()
        self.truck_pose[ids, 6] = (direction < 0).float()
        self._move_truck(ids)

    def _move_truck(self, ids=None):
        idx = slice(None) if ids is None else ids
        x = (self.truck_time[idx] - self.truck_cross[idx]) * self.truck_velocity[idx]
        self.truck_xy[idx, 0] = x.clamp(-3.3, 3.3)
        origins = self.scene.env_origins[idx]
        self.truck_pose[idx, :2] = origins[:, :2] + self.truck_xy[idx]
        self.truck_pose[idx, 2] = origins[:, 2] + torch.where(self.truck_active[idx], HALF_H, -2.)
        self.truck.write_root_pose_to_sim(self.truck_pose[idx], ids)

    def _apply_action(self):
        super()._apply_action()
        self.truck_time += self.cfg.sim.dt
        self._move_truck()

    def _scan(self, xy, yaw):
        due = self.common_step_counter - self.scan_step >= 2
        if due.any():
            # Only the apparent leading edge is shortened. Collision uses full length.
            center = self.truck_xy[due].clone()
            trim = self.fork_trim[due] * .5
            center[:, 0] -= self.truck_velocity[due].sign() * trim
            half = self.truck_half.expand_as(center).clone()
            half[:, 0] -= trim
            origin, active = xy[due], self.truck_active[due]
            scan = analytic_scan(origin, yaw[due], center[:, None], active[:, None],
                                 half[:, None, None], self.cfg.arena_half, 360, -math.pi / 36)
            # A nearly axis-aligned ray can round to a negative zero wall distance.
            # Keep actual zero returns inside a truck, ignore isolated invalid rays.
            inside = active & ((origin - center).abs() <= half).all(-1)
            scan.masked_fill_((scan == 0) & ~inside[:, None], 5.)
            scan = (scan.reshape(-1, 36, 10).amin(-1) / .05).ceil() * .05
            if self.cfg.scan_noise_m:
                scan += (torch.rand_like(scan) * 2 - 1) * self.cfg.scan_noise_m
            self.scan_buffer[due] = scan.clamp(0, 5)
            self.scan_step[due] = self.common_step_counter
        return self.scan_buffer

    def _get_dones(self):
        _, timeout = super()._get_dones()
        xy, _ = self.local_pose()
        delta = (xy - self.truck_xy).abs() - self.truck_half
        gap = torch.linalg.vector_norm(delta.clamp_min(0), dim=-1) - ROBOT_RADIUS
        self.truck_gap = gap.masked_fill(~self.truck_active, float('inf'))
        self.collided |= self.truck_gap <= 0
        self.failed |= self.collided
        self.succeeded &= ~self.failed
        return self.failed | self.succeeded, timeout

    def _get_rewards(self):
        reward = super()._get_rewards()
        cost = -.08 * ((.30 - self.truck_gap) / .30).clamp(0, 1).square()
        self.episode_return += cost
        if 'truck_proximity' not in self.reward_sums:
            self.reward_sums['truck_proximity'] = torch.zeros_like(cost)
        self.reward_sums['truck_proximity'] += cost
        return reward + cost

    def teacher_brake(self, lookahead_s=.8):
        """Privileged training label only. Check the swept truck over a short horizon."""
        xy, yaw = self.local_pose()
        forward = yaw.sin()
        distance = (self.truck_xy[:, 1] - HALF_W - xy[:, 1]) / forward.clamp_min(.1)
        path_x = xy[:, 0] + yaw.cos() * distance.clamp_min(0)
        future_x = ((self.truck_time + lookahead_s - self.truck_cross) * self.truck_velocity).clamp(-3.3, 3.3)
        x = self.truck_xy[:, 0]
        margin = HALF_L + ROBOT_RADIUS
        blocked = ((path_x >= torch.minimum(x, future_x) - margin)
                   & (path_x <= torch.maximum(x, future_x) + margin))
        return self.truck_active & (forward > .1) & (distance < .58) & (distance > -ROBOT_RADIUS) & blocked
