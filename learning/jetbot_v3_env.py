"""Tiled, robot-mounted pinhole depth for the JetBot V3 training environment."""
import math

import torch
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sim import PinholeCameraCfg

from learning.jetbot_env import JetbotEnv
from learning.jetbot_policy import OBS_SIZE, depth_contract


def configure_depth(cfg, config):
    depth = config['depth']
    policy = config['runner']['policy']
    if policy['class_name'] != 'JetbotDepthActorCritic' or cfg.control_version != 2:
        raise ValueError('V3 requires JetbotDepthActorCritic and V2 actuation')
    for key in ('height', 'width', 'camera_period_steps'):
        if type(depth[key]) is not int or depth[key] < 1:
            raise ValueError(f'Invalid depth {key}')
    if not 0 < depth['min_range_m'] < depth['max_range_m']:
        raise ValueError('Invalid depth range')
    cfg.observation_space = OBS_SIZE + depth['height'] * depth['width']
    cfg.sim.render_interval = cfg.decimation * depth['camera_period_steps']
    cfg.rerender_on_reset = True
    policy.update(depth_height=depth['height'], depth_width=depth['width'])


class JetbotDepthEnv(JetbotEnv):
    def __init__(self, cfg, depth, **kwargs):
        self.depth_cfg = depth
        super().__init__(cfg, **kwargs)

    def _setup_sensors(self):
        d = self.depth_cfg
        # Isaac Lab's world convention looks along +X, with +Z up.
        half_pitch = -math.radians(d['pitch_deg']) / 2
        camera = TiledCameraCfg(
            prim_path='/World/envs/env_.*/Robot/base_link/V3Depth',
            update_period=self.cfg.sim.dt * self.cfg.sim.render_interval,
            offset=TiledCameraCfg.OffsetCfg(pos=tuple(d['translation_m']),
                rot=(math.cos(half_pitch), 0.0, math.sin(half_pitch), 0.0), convention='world'),
            data_types=['distance_to_image_plane'],
            width=d['width'], height=d['height'],
            spawn=PinholeCameraCfg(focal_length=d['focal_length_mm'],
                horizontal_aperture=d['horizontal_aperture_mm'],
                clipping_range=(d['min_range_m'], d['max_range_m'])))
        self.depth_camera = TiledCamera(camera)
        self.scene.sensors['depth'] = self.depth_camera

    def _get_observations(self):
        state = super()._get_observations()['policy']
        raw = self.depth_camera.data.output['distance_to_image_plane']
        limit = self.depth_cfg['max_range_m']
        # Do not mutate the camera buffer. A frame is held for two control ticks.
        normalized = torch.where(torch.isfinite(raw) & (raw > 0), raw / limit, 1.0).clamp_max_(1.0)
        return {'policy': torch.cat((state, normalized.flatten(start_dim=1)), dim=1)}
