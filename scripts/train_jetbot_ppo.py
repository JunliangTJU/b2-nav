#!/usr/bin/env python3
"""Train / resume / evaluate the local JetBot PPO small brain.

Run via scripts/isaaclab_python.sh. A smoke run does not train a usable policy.
"""
import argparse
import copy
from datetime import datetime
import hashlib
import importlib.metadata as metadata
import json
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Bind the training venv's CUDA build before Kit prepends its bundled cu118 packages.
import torch
import numpy as np
import yaml
import torchvision  # noqa: F401

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config', type=Path, default=None)
parser.add_argument('--num-envs', type=int)
parser.add_argument('--iterations', type=int, help='Additional PPO iterations, also when resuming')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--difficulty', choices=['curriculum', 'easy', 'mixed', 'clutter'])
parser.add_argument('--checkpoint', type=Path, help='Exact model_N.pt or final_model.pt path')
parser.add_argument('--eval', action='store_true')
parser.add_argument('--episodes', type=int, default=30)
parser.add_argument('--video', action='store_true', help='Render actual Isaac Sim frames to evaluation.mp4 (evaluation only)')
parser.add_argument('--video-steps', type=int, default=600)
parser.add_argument('--smoke', action='store_true', help='Physics checks, 2 PPO iterations and reload check (V3 defaults to 4 environments)')
parser.add_argument('--output', type=Path)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.eval and not args.checkpoint:
    parser.error('--eval requires --checkpoint')
if args.checkpoint and args.config and args.config.resolve()!=args.checkpoint.resolve().parent/'run_config.yaml':
    parser.error('--checkpoint restores its own run_config.yaml. Start a new policy version without a checkpoint.')
if args.video and not args.eval:
    parser.error('--video is only for evaluation with an observer camera')
if args.smoke and (args.eval or args.checkpoint):
    parser.error('--smoke cannot be combined with --eval or --checkpoint')
if args.num_envs is not None and args.num_envs < 1:
    parser.error('--num-envs must be positive')
if args.iterations is not None and args.iterations < 1:
    parser.error('--iterations must be positive')
if args.episodes < 1 or args.video_steps < 1:
    parser.error('--episodes and --video-steps must be positive')
config_path = (args.checkpoint.resolve().parent / 'run_config.yaml' if args.checkpoint
               else (args.config or ROOT/'configs/learning/jetbot_ppo.yaml').resolve())
base_config = yaml.safe_load(config_path.read_text())
use_depth = base_config.get('policy_version') == 3
if args.video or use_depth:
    args.enable_cameras = True
if use_depth:
    if not args.headless:
        parser.error('V3 training runs headless. Add --headless.')
    if args.video:
        parser.error('V3 exports numerical sensor samples, not an observer-camera video.')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA unavailable in the Isaac Lab training venv')
    print('V3: tiled depth + 36 laser sectors, cameras enabled', flush=True)
print(f"Training torch={torch.__version__}, path={torch.__file__}", flush=True)
# Keep the Lab experience (including cloud defaults) on the selected local assets.
assets = Path(__file__).resolve().parents[1]/'.runtime/assets/Assets/Isaac/4.5'
if assets.is_dir():
    args.kit_args = ' '.join([args.kit_args or ''] + [
        f'--/persistent/isaac/asset_root/{key}={assets}' for key in ('cloud', 'default', 'nvidia')
        if f'/persistent/isaac/asset_root/{key}=' not in (args.kit_args or '')])
launcher = AppLauncher(args)
app = launcher.app

import git
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit
from isaaclab.utils.io import dump_yaml
from learning.jetbot_env import JetbotEnv, JetbotEnvCfg, ROBOT, ASSET, EPISODE_RECORD_COLUMNS
from learning.jetbot_policy import contract
from learning.jetbot_actor import register_actor
register_actor()
if use_depth:
    from learning.jetbot_v3_env import JetbotDepthEnv, configure_depth, depth_contract
    from learning.jetbot_v3_actor import register_depth_actor
    from learning.v3_metrics import MeasuredRunner, check_inputs, check_updates, snapshot_branches
    register_depth_actor()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def restore_iteration(runner, checkpoint):
    """RSL-RL 2.1.1 saves the last loop index; resume at the next iteration."""
    infos = runner.load(str(checkpoint)) or {}
    runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]['lr']
    next_iteration = infos.get('next_iteration')
    runner.current_learning_iteration = int(next_iteration if next_iteration is not None
                                            else runner.current_learning_iteration + 1)


def main():
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    if checkpoint and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    config = copy.deepcopy(base_config)
    config['runner']['seed'] = args.seed
    cfg = JetbotEnvCfg()
    for key, value in config['environment'].items():
        if key == 'num_envs':
            cfg.scene.num_envs = value
        elif hasattr(cfg, key):
            setattr(cfg, key, value)
        else:
            raise ValueError(f'Unknown environment config key: {key}')
    cfg.seed = args.seed
    if cfg.control_version not in [1,2]:
        raise ValueError('Unsupported control_version')
    if use_depth:
        configure_depth(cfg, config)
    elif cfg.control_version==2 and config['runner']['policy']['class_name']!='JetbotSquashedActorCritic':
        raise ValueError('Version 2 requires the bounded actor')
    cfg.sim.device = args.device
    if args.num_envs:
        cfg.scene.num_envs = args.num_envs
    elif args.eval and not use_depth:
        cfg.scene.num_envs = 1 if args.video else 16
    if args.difficulty:
        cfg.difficulty = args.difficulty
    elif args.eval:
        cfg.difficulty = 'clutter'
    iterations = args.iterations or config['runner']['max_iterations']
    if args.smoke:
        if use_depth:
            cfg.scene.num_envs = args.num_envs or 4
        else:
            cfg.scene.num_envs = 8
        iterations, cfg.difficulty = 2, 'clutter'
    cfg.rollout_steps = config['runner']['num_steps_per_env']
    cfg.viewer.eye = (4.5, 4.5, 5.5)
    cfg.viewer.lookat = (0.0, 0.0, 0.0)
    cfg.viewer.resolution = (960, 720)
    cfg.viewer.origin_type = 'env'
    cfg.viewer.env_index = 0
    if args.video and cfg.scene.num_envs != 1:
        raise ValueError('Video evaluation uses --num-envs 1 to show a single arena')
    policy_contract = depth_contract(config['depth']) if use_depth else contract(cfg.control_version)
    if checkpoint:
        saved_contract = json.loads((checkpoint.parent/'policy_contract.json').read_text())
        if saved_contract != policy_contract:
            raise ValueError('Checkpoint observation/action contract differs from the current code')
    output = (args.output or ROOT/'outputs/training/jetbot_ppo'/
              (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + ('_eval' if args.eval else '_train'))).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'run_config.yaml').exists():
        raise FileExistsError(f'Use a new output directory to preserve previous results: {output}')
    config['environment'].update(num_envs=cfg.scene.num_envs, difficulty=cfg.difficulty)
    config['runner']['max_iterations'] = iterations
    (output/'run_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    write_json(output/'policy_contract.json', policy_contract)
    (output/'source').mkdir()
    hashes = {}
    sources = [Path(__file__), ROOT/'learning/jetbot_env.py', ROOT/'learning/jetbot_policy.py',
                   ROOT/'learning/jetbot_actor.py',ROOT/'learning/jetbot_paths.py',
                   ROOT/'configs/robots/jetbot.yaml']
    if use_depth:
        sources.extend(ROOT/'learning'/file for file in ('jetbot_v3_env.py', 'jetbot_v3_actor.py', 'v3_metrics.py'))
    for source in sources:
        shutil.copy2(source, output/'source'/source.name)
        hashes[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(output/'runtime.json', dict(python=sys.executable,
        versions={'isaaclab': metadata.version('isaaclab'), 'rsl-rl-lib': metadata.version('rsl-rl-lib'),
                  'torch': torch.__version__, 'numpy': np.__version__, 'cuda': torch.version.cuda},
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
        seed=args.seed, checkpoint=str(checkpoint) if checkpoint else None,
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        robot_asset=str(ASSET), geometry=ROBOT['geometry'], source_sha256=hashes, argv=sys.argv))
    print(f'RUN_DIRECTORY={output}', flush=True)
    env = (JetbotDepthEnv(cfg, depth=config['depth']) if use_depth
           else JetbotEnv(cfg, render_mode='rgb_array' if args.video else None))
    video = None
    try:
        dump_yaml(str(output/'environment.yaml'), cfg)
        smoke_checks = None
        if args.smoke:
            from learning.jetbot_checks import validate_task
            smoke_checks = validate_task(env)
            write_json(output/'physics_checks.json', smoke_checks)
        wrapped = RslRlVecEnvWrapper(env)
        if use_depth and not args.eval:
            sensor_checks = check_inputs(wrapped, output)
            write_json(output/'sensor_checks.json', sensor_checks)
            print('SENSOR_CHECKS', sensor_checks, flush=True)
        runner_type = MeasuredRunner if use_depth else OnPolicyRunner
        runner = runner_type(wrapped, copy.deepcopy(config['runner']),
                               log_dir=None if args.eval else str(output), device=args.device)
        # Source can be in an uncommitted repository; never create a commit just for logging.
        valid = []
        for source in runner.git_status_repos + [str(ROOT)]:
            try:
                repo = git.Repo(source, search_parent_directories=True)
                if repo.head.is_valid():
                    valid.append(source)
                else:
                    print(f'[INFO] Skip Git diff for repository without commits: {repo.working_dir}')
            except git.InvalidGitRepositoryError:
                pass
        runner.git_status_repos = valid
        if checkpoint:
            restore_iteration(runner, checkpoint)
        env.iteration_offset = runner.current_learning_iteration
        if use_depth:
            # Sensor and physics checks must not advance the training curriculum.
            env.common_step_counter = 0
        # Apply restored curriculum before collecting any rollout.
        wrapped.reset()
        env.completed.clear()
        if not args.eval:
            before = [p.detach().clone() for p in runner.alg.actor_critic.parameters()] if args.smoke else None
            if use_depth:
                branch_before = snapshot_branches(runner.alg.actor_critic)
            start_iteration = runner.current_learning_iteration
            try:
                runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
            except KeyboardInterrupt:
                runner.save(str(output/'interrupted_model.pt'), infos={
                    'next_iteration': runner.current_learning_iteration + 1, 'interrupted': True})
                print(f'Interrupted checkpoint saved to {output}/interrupted_model.pt', flush=True)
                return
            if use_depth:
                throughput = runner.benchmark(output)
            next_iteration = start_iteration + iterations
            final = output/'final_model.pt'
            runner.save(str(final), infos={'next_iteration': next_iteration})
            export_policy_as_jit(runner.alg.actor_critic, runner.obs_normalizer, str(output/'exported'))
            result = dict(status='passed' if args.smoke else 'completed', iterations=iterations,
                          control_version=cfg.control_version,
                          next_iteration=next_iteration, training_steps=runner.tot_timesteps,
                          training_seconds=runner.tot_time,
                          checkpoint=str(final), physics_checks=smoke_checks)
            assert all(torch.isfinite(p).all() for p in runner.alg.actor_critic.parameters()), 'Nonfinite policy weights'
            if use_depth:
                result.update(policy_version=3, sensors=sensor_checks, throughput=throughput,
                              branch_max_weight_delta=check_updates(runner.alg.actor_critic, branch_before))
            if args.smoke or use_depth:
                if args.smoke:
                    assert any(not torch.equal(a,b) for a,b in zip(before, runner.alg.actor_critic.parameters()))
                loaded = OnPolicyRunner(wrapped, copy.deepcopy(config['runner']), log_dir=None, device=args.device)
                restore_iteration(loaded, final)
                assert loaded.current_learning_iteration == next_iteration
                for a,b in zip(loaded.alg.actor_critic.parameters(), runner.alg.actor_critic.parameters()):
                    assert torch.equal(a,b)
                obs, _ = wrapped.get_observations()
                policy = loaded.get_inference_policy(device=args.device)
                scripted = torch.jit.load(str(output/'exported/policy.pt'), map_location=args.device)
                with torch.inference_mode():
                    assert torch.allclose(policy(obs), scripted(obs), atol=1e-5)
                    for _ in range(16):
                        obs, rewards, _, _ = wrapped.step(policy(obs))
                        assert torch.isfinite(obs).all() and torch.isfinite(rewards).all()
                result.update(parameters_updated=True, checkpoint_reload=True, torchscript_matches=True)
            if runner.writer:
                runner.writer.flush()
                runner.writer.close()
            write_json(output/'result.json', result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        else:
            policy = runner.get_inference_policy(device=args.device)
            obs, _ = wrapped.get_observations()
            records = []
            # Fixed per-environment quotas avoid censoring slow/timeout episodes
            # when faster environments finish their episodes earlier.
            quotas = [args.episodes // env.num_envs + int(i < args.episodes % env.num_envs)
                      for i in range(env.num_envs)]
            counts = [0] * env.num_envs
            if args.video:
                import cv2
                # The first synthetic-data frame may be black while the render
                # product initializes; warm it up without advancing the task.
                for _ in range(32):
                    frame = env.render()
                    if frame is not None and frame.mean() > 1:
                        break
                else:
                    raise RuntimeError('Renderer did not produce a visible frame')
                video = cv2.VideoWriter(str(output/'evaluation.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                        round(1/env.step_dt), cfg.viewer.resolution)
                if not video.isOpened():
                    raise RuntimeError('Cannot open evaluation video writer')
            max_steps = args.episodes * env.max_episode_length
            with torch.inference_mode():
                for step in range(max_steps):
                    obs, rewards, _, _ = wrapped.step(policy(obs))
                    if not torch.isfinite(obs).all() or not torch.isfinite(rewards).all():
                        raise RuntimeError('Nonfinite evaluation observation/reward')
                    if video is not None and step < args.video_steps:
                        frame = env.render()
                        video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    for record in env.completed:
                        env_id = int(record[0])
                        if counts[env_id] < quotas[env_id]:
                            records.append(record)
                            counts[env_id] += 1
                    env.completed.clear()
                    if len(records) >= args.episodes:
                        break
            if len(records) < args.episodes:
                raise RuntimeError('Evaluation did not finish the requested episode count')
            records = records[:args.episodes]
            report = dict(status='completed', difficulty=cfg.difficulty, seed=args.seed,
                          control_version=cfg.control_version,
                          sampling='fixed per-environment episode quotas',
                          episodes_per_environment=counts,
                          episodes=len(records), success_rate=sum(r[1] for r in records)/len(records),
                          collision_rate=sum(r[2] for r in records)/len(records),
                          failure_rate=sum(r[6] for r in records)/len(records),
                          timeout_rate=sum(r[3] for r in records)/len(records),
                          mean_return=sum(r[4] for r in records)/len(records),
                          mean_episode_seconds=sum(r[5] for r in records)/len(records)*env.step_dt,
                          record_columns=EPISODE_RECORD_COLUMNS,
                          mean_executed_yaw_sign_flips=sum(r[7] for r in records)/len(records),
                          mean_requested_yaw_sign_flips=sum(r[8] for r in records)/len(records),
                          mean_abs_yaw_accel=sum(r[9] for r in records)/len(records),
                          max_abs_yaw_accel=max(r[10] for r in records),
                          mean_path_length_m=sum(r[11] for r in records)/len(records),
                          records=records)
            if use_depth:
                report['policy_version'] = 3
            write_json(output/'evaluation.json', report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as exc:
        import traceback
        write_json(output/'failure.json', dict(status='failed', error_type=type(exc).__name__, error=str(exc)))
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        if video is not None:
            video.release()
        env.close()


try:
    main()
except BaseException:
    # SimulationApp.close may exit Python; print the exception before cleanup.
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    raise
finally:
    sys.stdout.flush()
    sys.stderr.flush()
    app.close()
