"""Physical differential-drive JetBot with vectorized local goal navigation."""
from pathlib import Path
from collections import deque
import math
import torch
import yaml

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from learning.jetbot_policy import (OBS_SIZE, ROBOT_RADIUS, analytic_scan, clearance,
                                   observation, velocity_command, apply_command, normalized_command,
                                   MAX_V, MAX_W, MAX_YAW_ACCEL)
from learning.jetbot_paths import plan_path, path_target

PROJECT = Path(__file__).resolve().parents[1]
ROBOT = yaml.safe_load((PROJECT / 'configs/robots/jetbot.yaml').read_text())
ASSETS = PROJECT / '.runtime/assets/Assets/Isaac/4.5'
ASSET = ASSETS / ROBOT['robot']['asset'].lstrip('/')
EPISODE_RECORD_COLUMNS = ['env_id','success','collision','timeout','return','length_steps','failure',
                          'executed_yaw_sign_flips','requested_yaw_sign_flips','mean_abs_yaw_accel',
                          'max_abs_yaw_accel','path_length_m','mean_linear_command']


@configclass
class JetbotEnvCfg(DirectRLEnvCfg):
    decimation = 3
    episode_length_s = 25.0
    action_space = 2
    observation_space = OBS_SIZE
    state_space = 0
    sim = sim_utils.SimulationCfg(dt=1 / 60, render_interval=3)
    scene = InteractiveSceneCfg(num_envs=64, env_spacing=7.0, replicate_physics=True)
    robot_cfg = ArticulationCfg(
        prim_path='/World/envs/env_.*/Robot',
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ASSET),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8,
                solver_velocity_iteration_count=2)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0, 0, 0.05)),
        actuators={'wheels': ImplicitActuatorCfg(
            joint_names_expr=['left_wheel_hinge', 'right_wheel_hinge'],
            stiffness=0.0, damping=10.0, effort_limit_sim=2.0, velocity_limit_sim=30.0)},
    )
    arena_half = 2.5
    box_half = 0.30
    wall_height = 0.5
    goal_tolerance = 0.25
    difficulty = 'curriculum'
    curriculum_easy_iterations = 200
    curriculum_mixed_iterations = 700
    rollout_steps = 32
    control_version = 1
    path_targets = False
    path_lookahead = 1.2
    scan_sector_min = False
    scan_period_steps = 1
    scan_noise_m = 0.0
    reward_scales = {}


class JetbotEnv(DirectRLEnv):
    cfg: JetbotEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        if not ASSET.is_file():
            raise FileNotFoundError(ASSET)
        super().__init__(cfg, render_mode, **kwargs)
        self.wheel_ids, _ = self.robot.find_joints(['left_wheel_hinge', 'right_wheel_hinge'], preserve_order=True)
        self.radius = ROBOT['geometry']['wheel_radius_m']
        self.separation = ROBOT['geometry']['wheel_separation_m']
        self.actions = torch.zeros((self.num_envs, 2), device=self.device)
        self.previous_actions = torch.zeros_like(self.actions)
        self.command = torch.zeros_like(self.actions)
        self.previous_command = torch.zeros_like(self.actions)
        self.requested_actions = torch.zeros_like(self.actions)
        self.paths = torch.zeros((self.num_envs,128,2),device=self.device)
        self.prev_potential = torch.zeros(self.num_envs,device=self.device)
        self.scan_buffer = torch.full((self.num_envs,36),5.,device=self.device)
        self.scan_step = torch.full((self.num_envs,),-100,device=self.device,dtype=torch.long)
        self.goals = torch.zeros_like(self.actions)
        self.box_xy = torch.zeros((self.num_envs, 4, 2), device=self.device)
        self.active = torch.zeros((self.num_envs, 4), dtype=torch.bool, device=self.device)
        self.prev_distance = torch.zeros(self.num_envs, device=self.device)
        self.succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.collided = torch.zeros_like(self.succeeded)
        self.failed = torch.zeros_like(self.succeeded)
        self.iteration_offset = 0
        self.episode_return = torch.zeros(self.num_envs, device=self.device)
        self.last_xy = torch.zeros_like(self.actions)
        self.control_sums = torch.zeros((self.num_envs,6),device=self.device)
        self.last_sign = torch.zeros(self.num_envs,device=self.device)
        self.last_raw_sign = torch.zeros_like(self.last_sign)
        self.max_yaw_accel = torch.zeros_like(self.last_sign)
        self.reward_sums = {}
        self.completed = deque(maxlen=8192)
        self.goal_markers = None
        if self.sim.has_gui() or render_mode == 'rgb_array':
            self.goal_markers = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path='/World/Goals', markers={'goal': sim_utils.CylinderCfg(
                    radius=cfg.goal_tolerance, height=0.015,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.9, 0.25)))}))

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.boxes = []
        for i in range(4):
            box = RigidObject(RigidObjectCfg(
                prim_path=f'/World/envs/env_.*/Box{i}',
                spawn=sim_utils.CuboidCfg(
                    size=(2 * self.cfg.box_half, 2 * self.cfg.box_half, 0.65),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.65, 0.38 + i * 0.1, 0.16))),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(i - 1.5, 1, 0.325))))
            self.boxes.append(box)
        # Physical walls match the inner boundary used by the scanner.
        h = self.cfg.arena_half
        height = self.cfg.wall_height
        for i, (position, size) in enumerate([
            ((h + .05, 0, height/2), (.1, 2*h+.2, height)),
            ((-h - .05, 0, height/2), (.1, 2*h+.2, height)),
            ((0, h + .05, height/2), (2*h, .1, height)),
            ((0, -h - .05, height/2), (2*h, .1, height)),
        ]):
            wall = sim_utils.CuboidCfg(size=size, collision_props=sim_utils.CollisionPropertiesCfg(),
                                       visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.25,.32,.4)))
            wall.func(f'/World/envs/env_0/Wall{i}', wall, translation=position)
        sim_utils.spawn_ground_plane('/World/ground', sim_utils.GroundPlaneCfg(
            usd_path=str(ASSETS / 'Isaac/Environments/Grid/default_environment.usd'),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)))
        self._setup_sensors()
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=['/World/ground'])
        self.scene.articulations['robot'] = self.robot
        for i, box in enumerate(self.boxes):
            self.scene.rigid_objects[f'box{i}'] = box
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(.85, .85, .85))
        light.func('/World/Light', light)

    def _setup_sensors(self):
        """V1/V2 use only the analytic scanner. Subclasses attach sensors before cloning."""

    def local_pose(self):
        xy = self.robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
        q = self.robot.data.root_quat_w
        yaw = torch.atan2(2*(q[:, 0]*q[:, 3] + q[:, 1]*q[:, 2]), 1-2*(q[:, 2]**2+q[:, 3]**2))
        return xy, yaw

    def _pre_physics_step(self, actions):
        self.previous_actions.copy_(self.actions)
        self.previous_command.copy_(self.command)
        self.requested_actions.copy_(actions.clamp(-1,1))
        self.command = apply_command(self.requested_actions,self.previous_command,self.step_dt,self.cfg.control_version)
        self.actions.copy_(normalized_command(self.command) if self.cfg.control_version==2 else self.requested_actions)
        yaw_accel=(self.command[:,1]-self.previous_command[:,1]).abs()/self.step_dt
        sign=torch.where(self.command[:,1].abs()>.3,self.command[:,1].sign(),0.)
        raw_sign=torch.where((self.requested_actions[:,1]*MAX_W).abs()>.3,self.requested_actions[:,1].sign(),0.)
        self.control_sums[:,0] += ((sign*self.last_sign)<0).float()
        self.control_sums[:,1] += ((raw_sign*self.last_raw_sign)<0).float()
        self.last_sign = torch.where(sign!=0,sign,self.last_sign)
        self.last_raw_sign = torch.where(raw_sign!=0,raw_sign,self.last_raw_sign)
        self.control_sums[:,2] += yaw_accel
        self.max_yaw_accel = torch.maximum(self.max_yaw_accel,yaw_accel)
        self.control_sums[:,4] += self.command[:,0]
        self.control_sums[:,5] += (self.requested_actions.abs()>.95).any(-1).float()
        # Avoid stale episode metrics being replayed on steps with no resets.
        self.extras.pop('log', None)

    def _apply_action(self):
        v, w = self.command.unbind(-1)
        wheel = torch.stack(((v-w*self.separation/2)/self.radius,
                             (v+w*self.separation/2)/self.radius), dim=-1)
        self.robot.set_joint_velocity_target(wheel, joint_ids=self.wheel_ids)

    def _get_observations(self):
        xy, yaw = self.local_pose()
        target,_ = self._navigation(xy)
        delta = target - xy
        c, s = yaw.cos(), yaw.sin()
        body_goal = torch.stack((c*delta[:, 0]+s*delta[:, 1], -s*delta[:, 0]+c*delta[:, 1]), dim=-1)
        scan = self._scan(xy,yaw)
        vel = torch.stack((self.robot.data.root_lin_vel_b[:, 0], self.robot.data.root_ang_vel_b[:, 2]), dim=-1)
        return {'policy': observation(scan, body_goal, vel, self.actions)}

    def _navigation(self,xy):
        if self.cfg.path_targets:
            return path_target(self.paths,xy,self.cfg.path_lookahead)
        return self.goals,torch.linalg.vector_norm(self.goals-xy,dim=-1)

    def _scan(self,xy,yaw):
        due=self.common_step_counter-self.scan_step>=self.cfg.scan_period_steps
        if due.any():
            count=360 if self.cfg.scan_sector_min else 36
            offset=-math.pi/36 if self.cfg.scan_sector_min else 0.
            scan=analytic_scan(xy[due],yaw[due],self.box_xy[due],self.active[due],
                               self.cfg.box_half,self.cfg.arena_half,ray_count=count,angle_offset=offset)
            if self.cfg.scan_sector_min:
                scan=scan.reshape(-1,36,10).amin(-1)
                scan=(scan/.05).ceil()*.05
            if self.cfg.scan_noise_m:
                scan += (torch.rand_like(scan)*2-1)*self.cfg.scan_noise_m
            self.scan_buffer[due]=scan.clamp(0,5)
            self.scan_step[due]=self.common_step_counter
        return self.scan_buffer

    def _get_dones(self):
        xy, _ = self.local_pose()
        distance = torch.linalg.vector_norm(self.goals - xy, dim=-1)
        self.collided = clearance(xy, self.box_xy, self.active, self.cfg.box_half, self.cfg.arena_half) <= 0
        z = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        tipped = self.robot.data.projected_gravity_b[:, 2] > -0.6
        self.failed = self.collided | tipped | (z < -0.1) | (z > .5)
        self.succeeded = (distance <= self.cfg.goal_tolerance) & ~self.failed
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        return self.failed | self.succeeded, timeout

    def _get_rewards(self):
        xy, _ = self.local_pose()
        distance = torch.linalg.vector_norm(self.goals - xy, dim=-1)
        gap = clearance(xy, self.box_xy, self.active, self.cfg.box_half, self.cfg.arena_half)
        if self.cfg.control_version == 1:
            reward = (5.0 * (self.prev_distance - distance) - .005
                  - .01 * (self.actions-self.previous_actions).square().sum(-1)
                  - .02 * ((.25-gap).clamp(0, .25)/.25)
                  + 15.0*self.succeeded.float() - 12.0*self.failed.float())
        else:
            _,potential=self._navigation(xy)
            k=self.cfg.reward_scales
            near_speed=MAX_V*((distance-self.cfg.goal_tolerance)/(.8-self.cfg.goal_tolerance)).clamp(0,1)
            _,yaw=self.local_pose()
            front=self._scan(xy,yaw)[:,[34,35,0,1,2]].amin(-1)-ROBOT_RADIUS
            obstacle_speed=MAX_V*((front-.12)/.65).clamp(0,1)
            terms={
                'progress':k['progress']*(self.prev_potential-potential).clamp(-.05,.05),
                'goal':k['goal']*self.succeeded.float(),
                'failure':-k['failure']*self.failed.float(),
                'time':torch.full_like(distance,-k['time']),
                'request_change':-k['request_change']*(self.requested_actions-self.previous_actions).square().sum(-1),
                'yaw_rate':-k['yaw_rate']*(self.command[:,1]/MAX_W).square(),
                'yaw_acceleration':-k['yaw_acceleration']*((self.command[:,1]-self.previous_command[:,1])/(MAX_YAW_ACCEL*self.step_dt)).square(),
                'goal_overspeed':-k['goal_overspeed']*((self.command[:,0]-near_speed).clamp_min(0)/MAX_V).square(),
                'obstacle_overspeed':-k['obstacle_overspeed']*((self.command[:,0]-obstacle_speed).clamp_min(0)/MAX_V).square(),
                'proximity':-k['proximity']*((.25-gap).clamp(0,.25)/.25),
            }
            reward=sum(terms.values())
            for name,value in terms.items():
                if name not in self.reward_sums:
                    self.reward_sums[name]=torch.zeros_like(value)
                self.reward_sums[name]+=value
            self.prev_potential.copy_(potential)
        self.prev_distance.copy_(distance)
        self.episode_return += reward
        self.control_sums[:,3] += torch.linalg.vector_norm(xy-self.last_xy,dim=-1)
        self.last_xy.copy_(xy)
        return reward

    def _level(self):
        if self.cfg.difficulty != 'curriculum':
            return {'easy': 0, 'mixed': 1, 'clutter': 2}[self.cfg.difficulty]
        iteration = self.iteration_offset + self.common_step_counter // self.cfg.rollout_steps
        return int(iteration >= self.cfg.curriculum_easy_iterations) + int(iteration >= self.cfg.curriculum_mixed_iterations)

    def _sample_free(self, ids):
        result = torch.empty((len(ids), 2), device=self.device)
        pending = torch.ones(len(ids), dtype=torch.bool, device=self.device)
        for _ in range(128):
            positions = (torch.rand((len(ids), 2), device=self.device)*2-1) * (self.cfg.arena_half-.45)
            valid = clearance(positions, self.box_xy[ids], self.active[ids], self.cfg.box_half, self.cfg.arena_half) > .25
            accept = pending & valid
            result[accept] = positions[accept]
            pending &= ~valid
            if not pending.any():
                return result
        raise RuntimeError('Cannot sample collision-free positions')

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        if len(env_ids) == 0:
            return
        # Save terminal outcomes before Isaac Lab clears the episode counters.
        finished = env_ids[self.episode_length_buf[env_ids] > 0]
        if len(finished):
            timeout = ~(self.succeeded[finished] | self.failed[finished])
            steps=self.episode_length_buf[finished].float().clamp_min(1)
            records = torch.stack((finished.float(), self.succeeded[finished].float(),
                                   self.collided[finished].float(), timeout.float(),
                                   self.episode_return[finished], self.episode_length_buf[finished].float(),
                                   self.failed[finished].float(),self.control_sums[finished,0],
                                   self.control_sums[finished,1],self.control_sums[finished,2]/steps,
                                   self.max_yaw_accel[finished],self.control_sums[finished,3],
                                   self.control_sums[finished,4]/steps), dim=-1).cpu().tolist()
            self.completed.extend(records)
            self.extras['log'] = {
                'Episode/success_rate': self.succeeded[finished].float().mean(),
                'Episode/collision_rate': self.collided[finished].float().mean(),
                'Episode/failure_rate': self.failed[finished].float().mean(),
                'Episode/timeout_rate': timeout.float().mean(),
                'Episode/return': self.episode_return[finished].mean(),
                'Curriculum/level': float(self._level()),
                'Control/executed_yaw_sign_flips':self.control_sums[finished,0].mean(),
                'Control/requested_yaw_sign_flips':self.control_sums[finished,1].mean(),
                'Control/mean_abs_yaw_accel':(self.control_sums[finished,2]/steps).mean(),
                'Control/near_action_bound_fraction':(self.control_sums[finished,5]/steps).mean(),
            }
            for name,value in self.reward_sums.items():
                self.extras['log']['Reward/'+name+'_per_step']=(value[finished]/steps).mean()
        super()._reset_idx(env_ids)
        n = len(env_ids)
        level = self._level()
        count = [0, 2, 4][level]
        self.active[env_ids] = torch.arange(4, device=self.device)[None] < count
        anchors = self.actions.new_tensor([[-.9, -.85], [.9, .85], [-.9, .85], [.9, -.85]])
        self.box_xy[env_ids] = anchors + (torch.rand((n, 4, 2), device=self.device)*2-1)*.25
        for i, box in enumerate(self.boxes):
            state = box.data.default_root_state[env_ids].clone()
            state[:, :2] = self.box_xy[env_ids, i] + self.scene.env_origins[env_ids, :2]
            state[:, 2] = self.scene.env_origins[env_ids, 2] + torch.where(self.active[env_ids, i], .325, -2.0)
            state[:, 3:7] = state.new_tensor([1, 0, 0, 0])
            state[:, 7:] = 0
            box.write_root_state_to_sim(state, env_ids)
        start = self._sample_free(env_ids)
        goal = start.clone()
        pending = torch.ones(n, dtype=torch.bool, device=self.device)
        minimum, maximum = [(0.5, 1.6), (1.0, 3.5), (1.0, 4.0)][level]
        for _ in range(256):
            proposal = self._sample_free(env_ids)
            distance = torch.linalg.vector_norm(proposal-start, dim=-1)
            valid = (distance >= minimum) & (distance <= maximum)
            accept = pending & valid
            goal[accept] = proposal[accept]
            pending &= ~valid
            if not pending.any():
                break
        if pending.any():
            raise RuntimeError('Cannot sample start/goal distance constraints')
        state = self.robot.data.default_root_state[env_ids].clone()
        state[:, :2] = start + self.scene.env_origins[env_ids, :2]
        state[:, 2] = self.scene.env_origins[env_ids, 2] + .05
        yaw = (torch.rand(n, device=self.device)*2-1)*math.pi
        state[:, 3:7] = 0
        state[:, 3], state[:, 6] = (yaw/2).cos(), (yaw/2).sin()
        state[:, 7:] = 0
        self.robot.write_root_pose_to_sim(state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(state[:, 7:], env_ids)
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self.robot.set_joint_velocity_target(joint_vel, env_ids=env_ids)
        self.goals[env_ids] = goal
        self.paths[env_ids]=goal[:,None,:]
        if self.cfg.path_targets:
            for i,env_id in enumerate(env_ids.cpu().tolist()):
                path=plan_path(start[i].cpu().numpy(),goal[i].cpu().numpy(),
                               self.box_xy[env_id].cpu().numpy(),self.active[env_id].cpu().numpy(),
                               self.cfg.arena_half,self.cfg.box_half)
                if len(path)>self.paths.shape[1]:
                    raise RuntimeError('Training path buffer is too short')
                self.paths[env_id,:len(path)]=torch.as_tensor(path,device=self.device)
        self.prev_distance[env_ids] = torch.linalg.vector_norm(goal-start, dim=-1)
        if self.cfg.path_targets:
            _,potential=path_target(self.paths[env_ids],start,self.cfg.path_lookahead)
            self.prev_potential[env_ids]=potential
        else:
            self.prev_potential[env_ids]=self.prev_distance[env_ids]
        self.scan_step[env_ids]=-100
        self.actions[env_ids] = 0
        self.actions[env_ids, 0] = -1  # normalized command for a stopped robot
        self.previous_actions[env_ids] = 0
        self.previous_actions[env_ids, 0] = -1
        self.command[env_ids] = 0
        self.previous_command[env_ids] = 0
        self.requested_actions[env_ids] = self.actions[env_ids]
        self.last_xy[env_ids]=start
        self.control_sums[env_ids]=0
        self.max_yaw_accel[env_ids]=0
        self.last_sign[env_ids]=self.last_raw_sign[env_ids]=0
        for value in self.reward_sums.values():
            value[env_ids]=0
        self.episode_return[env_ids] = 0
        self.succeeded[env_ids] = self.collided[env_ids] = self.failed[env_ids] = False
        if self.goal_markers is not None:
            pos = torch.cat((self.goals + self.scene.env_origins[:, :2], self.scene.env_origins[:, 2:3]+.01), dim=-1)
            self.goal_markers.visualize(translations=pos)
