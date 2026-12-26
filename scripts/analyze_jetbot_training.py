#!/usr/bin/env python3
"""Summarize TensorBoard training telemetry and render standalone curves."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
events = EventAccumulator(str(args.run), size_guidance={'scalars': 0}).Reload()
tags = events.Tags()['scalars']
summary = {'metrics': {}, 'nonfinite': []}
for tag in tags:
    values = events.Scalars(tag)
    arr = np.array([e.value for e in values])
    summary['metrics'][tag] = dict(count=len(arr), last_step=values[-1].step,
                                   last=float(arr[-1]), last100_mean=float(arr[-100:].mean()))
    summary['nonfinite'].extend([dict(tag=tag, step=e.step) for e in values if not np.isfinite(e.value)])
summary['training_result'] = json.loads((args.run/'result.json').read_text())
summary['training_minutes'] = summary['training_result']['training_seconds'] / 60
root = Path(__file__).resolve().parents[1]
summary['source_matches_training'] = {}
for relative in ['learning/jetbot_env.py', 'learning/jetbot_policy.py', 'configs/robots/jetbot.yaml']:
    snapshot = args.run/'source'/Path(relative).name
    summary['source_matches_training'][relative] = (
        hashlib.sha256(snapshot.read_bytes()).hexdigest() == hashlib.sha256((root/relative).read_bytes()).hexdigest())
(args.output/'training_summary.json').write_text(json.dumps(summary, indent=2)+'\n')

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
run_config=yaml.safe_load((args.run/'run_config.yaml').read_text())
easy_end=run_config['environment'].get('curriculum_easy_iterations',200)
mixed_end=run_config['environment'].get('curriculum_mixed_iterations',700)
iterations=summary['training_result']['next_iteration']
panels = [(['Episode/success_rate', 'Episode/collision_rate'], 'Training episode metric', ['Success', 'Collision']),
          (['Train/mean_reward'], 'Mean training reward', ['Reward']),
          (['Loss/value_function'], 'Value function loss', ['Value loss'])]
for ax, (keys, ylabel, labels) in zip(axes, panels):
    for index, (key, label) in enumerate(zip(keys, labels)):
        rows = events.Scalars(key)
        x = np.array([e.step for e in rows])
        y = np.array([e.value for e in rows])
        color = f'C{index}'
        ax.plot(x, y, alpha=.13, linewidth=.6, color=color)
        window = min(50, len(y))
        ax.plot(x[window-1:], np.convolve(y, np.ones(window)/window, mode='valid'),
                label=label+' (50-iteration rolling mean)', color=color)
    ax.axvline(easy_end, color='grey', linestyle='--', alpha=.7)
    ax.axvline(mixed_end, color='grey', linestyle='--', alpha=.7)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.2)
    ax.legend(loc='best')
axes[0].set_ylim(-.03, 1.03)
axes[0].set_title(f"JetBot PPO: through iteration {iterations} / "
                 f"{summary['training_result']['training_steps']/1e6:.3f}M transitions in this invocation\n"
                 f'Curriculum boundaries: empty -> two boxes at {easy_end}, four boxes at {mixed_end}')
axes[-1].set_xlabel('PPO iteration')
fig.savefig(args.output/'training_curves.png', dpi=170)
plt.close(fig)
print(json.dumps({'nonfinite': summary['nonfinite'], 'source_matches_training': summary['source_matches_training'],
                  'training_minutes': summary['training_minutes']}, indent=2))
