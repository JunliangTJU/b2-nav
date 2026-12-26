"""JetBot local navigation policy contract; SI units, body +X forward, +yaw left.

The training scanner is analytic 2-D ray/AABB geometry, not a simulated lidar.
Keep this module independent of Isaac Lab for later ROS/depth-map adapters.
"""
import math
import torch

CONTRACT_VERSION = 1
NUM_RAYS = 36
OBS_SIZE = NUM_RAYS + 7
SCAN_RANGE = 5.0
GOAL_SCALE = 6.0
MAX_V = 0.35
MAX_W = 1.5
MAX_LINEAR_ACCEL = 0.5
MAX_YAW_ACCEL = 2.0
ROBOT_RADIUS = 0.10


def velocity_command(actions):
    """Normalized actions [-1,1]^2 -> forward [0,.35] m/s, yaw ±1.5 rad/s."""
    bounded = actions.clamp(-1.0, 1.0)
    return torch.stack(((bounded[..., 0] + 1.0) * MAX_V / 2,
                        bounded[..., 1] * MAX_W), dim=-1)


def normalized_command(command):
    return torch.stack((2*command[..., 0]/MAX_V-1, command[..., 1]/MAX_W), dim=-1).clamp(-1,1)


def apply_command(actions, previous_command, dt=0.05, version=2):
    """Shared training/deployment actuator contract. Emergency stops bypass this."""
    desired = velocity_command(actions)
    if version == 1:
        return desired
    if version != 2 or not 0 < dt <= .2:
        raise ValueError('Unsupported command version or control timestep')
    limits = desired.new_tensor([MAX_LINEAR_ACCEL, MAX_YAW_ACCEL])*dt
    return previous_command + (desired-previous_command).clamp(-limits, limits)


def observation(scan, goal_xy_body, velocity_body, previous_action):
    distance = torch.linalg.vector_norm(goal_xy_body, dim=-1, keepdim=True)
    unit = goal_xy_body / distance.clamp_min(1e-6)
    return torch.cat((scan.clamp(0, SCAN_RANGE) / SCAN_RANGE,
                      distance.clamp_max(GOAL_SCALE) / GOAL_SCALE, unit,
                      velocity_body / velocity_body.new_tensor([MAX_V, MAX_W]),
                      previous_action.clamp(-1, 1)), dim=-1)


def clearance(xy, boxes_xy, active, box_half, arena_half):
    """Signed clearance for a circular footprint against AABBs and arena walls."""
    delta = (xy[:, None] - boxes_xy).abs() - box_half
    box_distance = torch.linalg.vector_norm(delta.clamp_min(0), dim=-1)
    # Inside a box, treat clearance as zero before subtracting footprint radius.
    box_distance = box_distance.masked_fill(~active, float('inf')).amin(dim=-1)
    wall_distance = (arena_half - xy.abs()).amin(dim=-1)
    return torch.minimum(box_distance, wall_distance) - ROBOT_RADIUS


def analytic_scan(xy, yaw, boxes_xy, active, box_half, arena_half, ray_count=NUM_RAYS, angle_offset=0.):
    """36 horizontal rays: index 0 = forward; increments of +10°, no duplicate 360°.

    Distances originate at the root XY, not the edge of the footprint. Only walls
    and the known training boxes are represented; no camera or mesh ray tracing.
    """
    angles = yaw[:, None] + torch.arange(ray_count, device=xy.device) * (2 * math.pi / ray_count) + angle_offset
    directions = torch.stack((angles.cos(), angles.sin()), dim=-1)
    safe_dir = torch.where(directions.abs() < 1e-7, torch.full_like(directions, 1e-7), directions)
    wall_t = (torch.where(directions >= 0, arena_half, -arena_half) - xy[:, None]) / safe_dir
    wall_t = wall_t.clamp_min(0).amin(dim=-1)
    lower = boxes_xy[:, None] - box_half - xy[:, None, None]
    upper = boxes_xy[:, None] + box_half - xy[:, None, None]
    t1, t2 = lower / safe_dir[:, :, None], upper / safe_dir[:, :, None]
    entry = torch.minimum(t1, t2).amax(dim=-1)
    exit = torch.maximum(t1, t2).amin(dim=-1)
    valid = (exit >= entry.clamp_min(0)) & active[:, None]
    box_t = entry.clamp_min(0).masked_fill(~valid, float('inf')).amin(dim=-1)
    return torch.minimum(wall_t, box_t).clamp(0, SCAN_RANGE)


def contract(version=1):
    result = dict(version=CONTRACT_VERSION, observations=OBS_SIZE,
                scan=dict(count=NUM_RAYS, range_m=SCAN_RANGE, first_ray='body +X',
                          increment_degrees=10, order='counterclockwise', source='ideal 2D training geometry'),
                observation_order=['36 ranges / 5m', 'goal distance / 6m clipped at 1',
                                   'cos(goal bearing)', 'sin(goal bearing)',
                                   'body vx / .35', 'body yaw rate / 1.5', 'previous clipped action[0:2]'],
                actions=['v=(clip(a0,-1,1)+1)*.175 m/s', 'w=clip(a1,-1,1)*1.5 rad/s'],
                control_hz=20, footprint_radius_m=ROBOT_RADIUS)
    if version == 1:
        return result
    if version != 2:
        raise ValueError('Unsupported policy contract version')
    result['version'] = 2
    result['scan']['source'] = '10-degree sector minima; training analytic geometry, deployment live lidar plus map'
    result['observation_order'][-1] = 'previous EXECUTED normalized command[0:2]'
    result['actions'] = ['tanh-Gaussian desired action in [-1,1]^2',
                         'desired v=(a0+1)*.175 m/s; desired w=a1*1.5 rad/s',
                         'executed command after shared acceleration limits']
    result['actuation'] = dict(max_linear_accel_m_s2=MAX_LINEAR_ACCEL,
                                max_yaw_accel_rad_s2=MAX_YAW_ACCEL,
                                nominal_dt_s=.05, emergency_stop_bypasses_limits=True,
                                terminal_stop_bypasses_limits=True)
    result['goal_input'] = 'local target 1.2m along planned path, final target at path end'
    return result


def depth_contract(depth):
    spec = contract(2)
    spec.update(version=3, observations=OBS_SIZE + depth['height'] * depth['width'],
                actuation_version=2, depth=dict(depth, source='Isaac Lab TiledCamera',
                data_type='distance_to_image_plane', layout='row-major HW',
                encoding='axial meters / max_range_m clipped to [0,1], invalid or no return = 1'))
    spec['scan']['source'] = 'analytic scan of training walls and box footprints'
    spec['observation_order'].append('normalized depth [H,W] flattened')
    return spec
