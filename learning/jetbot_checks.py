"""Physics and episode semantics checks used by the short --smoke run."""
import torch

from learning.jetbot_policy import analytic_scan, clearance, observation, OBS_SIZE


def validate_task(env):
    old = env.cfg.difficulty
    old_path_targets=env.cfg.path_targets
    env.cfg.path_targets=False
    env.cfg.difficulty = 'easy'
    env.reset(seed=123)
    # Controlled pose, unobstructed path, goal in front of the robot.
    state = env.robot.data.default_root_state.clone()
    state[:, :3] = env.scene.env_origins
    state[:, 2] += .05
    state[:, 3:7] = state.new_tensor([1, 0, 0, 0])
    state[:, 7:] = 0
    env.robot.write_root_state_to_sim(state)
    env.goals[:] = env.actions.new_tensor([1.5, 0])
    env.prev_distance[:] = 1.5
    env.sim.forward()
    env.scene.update(env.physics_dt)
    start, _ = env.local_pose()
    start = start.clone()
    action = torch.zeros_like(env.actions)
    action[:, 0] = 2*.2/.35 - 1
    for _ in range(20):
        previous=env.command.clone()
        obs, reward, terminated, timeout, _ = env.step(action)
        if env.cfg.control_version==2:
            assert ((env.command-previous).abs() <= env.command.new_tensor([.5,2.])*env.step_dt+1e-6).all()
        assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
        assert not (terminated | timeout).any(), 'Unexpected reset on the clear forward path'
    xy, yaw = env.local_pose()
    displacement = (xy-start)[:, 0]
    assert ((displacement > .10) & (displacement < .30)).all(), f'Forward motion calibration failed: {displacement}'
    action[:, 0], action[:, 1] = -1, 1/1.5
    before_yaw = yaw.clone()
    for _ in range(20):
        env.step(action)
    _, yaw = env.local_pose()
    turn = torch.atan2((yaw-before_yaw).sin(), (yaw-before_yaw).cos())
    assert ((turn > .3) & (turn < 1.4)).all(), f'Left turn calibration failed: {turn}'
    # Success, timeout and obstacle footprint collision exercise actual step/reset.
    stop = torch.zeros_like(action)
    stop[:, 0] = -1
    xy, _ = env.local_pose()
    env.goals[:] = xy
    _, reward, terminated, _, _ = env.step(stop)
    assert terminated.all() and (reward > 10).all(), 'Goal termination/reward failed'
    env.episode_length_buf[:] = env.max_episode_length - 1
    _, _, _, timeout, _ = env.step(stop)
    assert timeout.all(), 'Timeout/reset failed'
    xy, _ = env.local_pose()
    env.active[:, 0] = True
    env.box_xy[:, 0] = xy
    _, reward, terminated, _, _ = env.step(stop)
    assert terminated.all() and (reward < -10).all(), 'Collision termination/reward failed'
    # Known geometry: wall 2.5m, box front face at .7m, masked box ignored.
    zero = torch.zeros((1, 2), device=env.device)
    boxes = torch.tensor([[[1., 0.]]], device=env.device)
    active = torch.ones((1, 1), dtype=torch.bool, device=env.device)
    scan = analytic_scan(zero, zero[:, 0], boxes, active, .3, 2.5)
    assert abs(scan[0, 0].item()-.7) < 1e-4
    assert abs(scan[0, 18].item()-2.5) < 1e-4
    assert clearance(boxes[:, 0], boxes, active, .3, 2.5).item() < 0
    assert observation(scan, zero+1, zero, zero).shape[-1] == OBS_SIZE
    env.cfg.difficulty = old
    env.cfg.path_targets=old_path_targets
    env.reset(seed=42)
    # Check each curriculum transition independently of a long training run.
    env.cfg.difficulty = 'curriculum'
    for offset, count in [(0, 0), (env.cfg.curriculum_easy_iterations, 2),
                          (env.cfg.curriculum_mixed_iterations, 4)]:
        env.iteration_offset = offset
        env.common_step_counter = 0
        env.reset()
        assert (env.active.sum(-1) == count).all(), 'Curriculum obstacle count failed'
    env.iteration_offset = env.common_step_counter = 0
    env.cfg.difficulty = old
    # Repeated resets must keep start/goal separated and free of active boxes.
    for _ in range(5):
        obs, _ = env.reset()
        xy, _ = env.local_pose()
        assert torch.isfinite(obs['policy']).all()
        assert (clearance(xy, env.box_xy, env.active, env.cfg.box_half, env.cfg.arena_half) > .20).all()
        assert (clearance(env.goals, env.box_xy, env.active, env.cfg.box_half, env.cfg.arena_half) > .20).all()
    env.completed.clear()
    return dict(forward_distance_m=displacement.cpu().tolist(), left_turn_rad=turn.cpu().tolist(),
                success_reset=True, timeout_reset=True, collision_reset=True,
                analytic_scan=True, curriculum_transitions=True, repeated_resets=5,
                rate_limits=env.cfg.control_version==2, path_targets=old_path_targets)
