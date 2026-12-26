"""Small GPU PPO check; run with scripts/isaaclab_python.sh, not system Python."""
import argparse
from datetime import datetime
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

# Bind the training venv's CUDA build before Kit prepends its bundled cu118 packages.
import torch
import numpy as np
import torchvision  # noqa: F401

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--output', default=datetime.now().strftime('outputs/runs/ppo/environment_check_%Y%m%d_%H%M%S'))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
output = Path(args.output).resolve()
output.mkdir(parents=True, exist_ok=True)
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
import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

env = None
try:
    cfg = parse_env_cfg('Isaac-Cartpole-v0', device='cuda:0', num_envs=64)
    asset = assets/'Isaac/IsaacLab/Robots/Classic/Cartpole/cartpole.usd'
    if not asset.is_file():
        raise FileNotFoundError(asset)
    cfg.scene.robot.spawn.usd_path = str(asset)
    cfg.scene.ground.spawn.usd_path = str(assets/'Isaac/Environments/Grid/default_environment.usd')
    cfg.seed = 42
    agent = load_cfg_from_registry('Isaac-Cartpole-v0', 'rsl_rl_cfg_entry_point')
    agent.seed = 42
    agent.device = 'cuda:0'
    agent.logger = 'tensorboard'
    env = RslRlVecEnvWrapper(gym.make('Isaac-Cartpole-v0', cfg=cfg))
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=str(output / 'ppo'), device='cuda:0')
    # RSL-RL 2.1.1 cannot log a repository whose HEAD has no commit yet.
    valid_repos, skipped_repos = [], []
    for path in runner.git_status_repos:
        try:
            repo = git.Repo(path, search_parent_directories=True)
            if repo.head.is_valid():
                valid_repos.append(path)
            else:
                skipped_repos.append(path)
        except git.InvalidGitRepositoryError:
            skipped_repos.append(path)
    runner.git_status_repos = valid_repos
    before = [p.detach().clone() for p in runner.alg.actor_critic.parameters()]
    runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)
    assert any(not torch.equal(a, b) for a, b in zip(before, runner.alg.actor_critic.parameters()))
    assert all(torch.isfinite(p).all() for p in runner.alg.actor_critic.parameters())
    checkpoint = output / 'ppo' / 'verified_model.pt'
    runner.save(str(checkpoint))
    # Use a new runner to prove the checkpoint can reconstruct a policy.
    restored = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device='cuda:0')
    restored.load(str(checkpoint))
    for actual, expected in zip(restored.alg.actor_critic.parameters(), runner.alg.actor_critic.parameters()):
        assert torch.equal(actual, expected)
    policy = restored.get_inference_policy(device='cuda:0')
    obs, _ = env.get_observations()
    with torch.inference_mode():
        for _ in range(16):
            actions = policy(obs)
            assert torch.isfinite(actions).all()
            obs, rewards, dones, infos = env.step(actions)
            assert torch.isfinite(obs).all() and torch.isfinite(rewards).all()
    runner.writer.flush()
    events = EventAccumulator(str(output / 'ppo')).Reload()
    losses = {tag: [float(e.value) for e in events.Scalars(tag)]
              for tag in events.Tags()['scalars'] if tag.startswith('Loss/')}
    assert losses and all(torch.isfinite(torch.tensor(v)).all() for v in losses.values())
    report = dict(status='passed', python=sys.executable, gpu=torch.cuda.get_device_name(),
                  versions={'isaaclab': metadata.version('isaaclab'), 'rsl-rl-lib': metadata.version('rsl-rl-lib'),
                            'torch': torch.__version__, 'numpy': np.__version__, 'gymnasium': gym.__version__},
                  task='Isaac-Cartpole-v0', num_envs=64, iterations=2,
                  training_steps=runner.tot_timesteps, inference_steps=16,
                  parameters_changed=True, checkpoint_reload=True,
                  checkpoint=str(checkpoint), losses=losses,
                  peak_torch_memory_mib=torch.cuda.max_memory_allocated() / 1024**2,
                  skipped_git_repositories=skipped_repos)
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print('SELF_CHECK_PASSED', json.dumps(report), flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stderr.flush()
    raise
finally:
    if env is not None:
        env.close()
    app.close()
