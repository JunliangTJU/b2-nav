"""Integration checks and synchronized throughput accounting for camera-based PPO."""
import json
import math
from time import perf_counter

import torch
from rsl_rl.runners import OnPolicyRunner
from learning.jetbot_policy import NUM_RAYS, OBS_SIZE


class MeasuredRunner(OnPolicyRunner):
    """Use RSL-RL's actual rollout and PPO loops. Record completed iterations only."""

    def learn(self, *args, **kwargs):
        self.measurements = []
        if torch.device(self.device).type == 'cuda':
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self._previous_end = perf_counter()
        super().learn(*args, **kwargs)

    def log(self, locs, *args, **kwargs):
        if torch.device(self.device).type == 'cuda':
            torch.cuda.synchronize(self.device)
        now = perf_counter()
        row = dict(iteration=int(locs['it']), elapsed_s=now - self._previous_end,
                   rollout_s=float(locs['collection_time']), update_s=float(locs['learn_time']),
                   value_loss=float(locs['mean_value_loss']), policy_loss=float(locs['mean_surrogate_loss']))
        if not all(math.isfinite(v) for v in row.values()):
            raise FloatingPointError(f'Non-finite PPO iteration: {row}')
        self.measurements.append(row)
        self._previous_end = now
        super().log(locs, *args, **kwargs)

    def benchmark(self, output):
        with (output / 'iterations.jsonl').open('w') as f:
            for row in self.measurements:
                f.write(json.dumps(row) + '\n')
        warmup = min(2, len(self.measurements) - 1)
        rows = self.measurements[warmup:]
        elapsed = sum(r['elapsed_s'] for r in rows)
        transitions = self.num_steps_per_env * self.env.num_envs * len(rows)
        result = dict(warmup_iterations=warmup, measured_iterations=len(rows),
                      measured_transitions=transitions, elapsed_s=elapsed,
                      transitions_per_s=transitions / elapsed,
                      vector_steps_per_s=transitions / (elapsed * self.env.num_envs),
                      seconds_per_iteration=elapsed / len(rows))
        if torch.device(self.device).type == 'cuda':
            result.update(torch_peak_allocated_mib=torch.cuda.max_memory_allocated(self.device)/2**20,
                          torch_peak_reserved_mib=torch.cuda.max_memory_reserved(self.device)/2**20)
        return result


@torch.no_grad()
def check_inputs(wrapped, output):
    """Exercise real sensor buffers, holding the forward command while measuring change."""
    obs, _ = wrapped.reset()
    start = obs.clone()
    actions = torch.zeros((wrapped.num_envs, 2), device=obs.device)
    for _ in range(12):
        obs, rewards, _, _ = wrapped.step(actions)
        if not torch.isfinite(obs).all() or not torch.isfinite(rewards).all():
            raise RuntimeError('Non-finite training input or reward')
    depth = obs[:, OBS_SIZE:]
    laser = obs[:, :NUM_RAYS]
    stats = dict(observation_size=obs.shape[1], scan_min=float(laser.min()), scan_max=float(laser.max()),
                 depth_min=float(depth.min()), depth_max=float(depth.max()),
                 valid_depth_fraction=float(((depth > 0) & (depth < 1)).float().mean()),
                 min_spatial_std=float(depth.std(dim=1).min()),
                 mean_depth_change=float((depth-start[:, OBS_SIZE:]).abs().mean()),
                 mean_scan_change=float((laser-start[:, :NUM_RAYS]).abs().mean()))
    if (stats['min_spatial_std'] < 1e-5 or stats['mean_depth_change'] <= 0
            or stats['mean_scan_change'] <= 0 or not 0 <= stats['depth_min'] < stats['depth_max'] <= 1):
        raise RuntimeError(f'Empty or static sensor input: {stats}')
    # Store small numeric samples for independent inspection, not complete training rollouts.
    import numpy as np
    d = wrapped.unwrapped.depth_cfg
    np.savez_compressed(output/'sensor_samples.npz',
                        before=start[:4].cpu().numpy(), after=obs[:4].cpu().numpy(),
                        depth_shape=[d['height'], d['width']])
    return stats


def snapshot_branches(model):
    # The scan occupies the first 36 columns, separate from goal and motion state.
    return {f'{side}.{name}': value.detach().clone()
            for side in ('actor', 'critic')
            for name, value in [('scan', getattr(model, side)[0].state[0].weight[:, :NUM_RAYS]),
                                ('depth', getattr(model, side)[0].depth[0].weight)]}


def check_updates(model, before):
    after = snapshot_branches(model)
    delta = {key: float((after[key] - value).abs().max()) for key, value in before.items()}
    if any(not math.isfinite(v) or v <= 0 for v in delta.values()):
        raise RuntimeError(f'An input branch did not learn: {delta}')
    return delta
