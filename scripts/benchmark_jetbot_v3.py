#!/usr/bin/env python3
"""Run isolated headless V3 PPO jobs and sample each Isaac process's GPU memory."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def sample_mib(pid):
    # Only use the launched process. Desktop and unrelated workloads are excluded.
    values = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
        text=True, timeout=10)
    for row in csv.reader(values.splitlines(), skipinitialspace=True):
        if len(row) == 2 and row[0] == str(pid) and row[1].isdigit():
            return int(row[1])
    return None


def run(args, folder, count):
    out = folder / f'env_{count:03d}'
    out.mkdir()
    env = os.environ.copy()
    for key in ('DISPLAY', 'WAYLAND_DISPLAY', 'VLM_API_KEY', 'DEEPSEEK_API_KEY', 'VLN_GATEWAY_TOKEN'):
        env.pop(key, None)
    cmd = [str(ROOT/'scripts/isaaclab_python.sh'), '-B', '-u', 'scripts/train_jetbot_ppo.py',
           '--config', 'configs/learning/jetbot_ppo_v3.yaml', '--headless', '--device', 'cuda:0',
           '--num-envs', str(count), '--iterations', str(args.iterations), '--difficulty', args.difficulty,
           '--seed', str(args.seed), '--output', str(out)]
    print(f'Starting {count} environments, see {out}/train.log', flush=True)
    readings = []
    with (out / 'train.log').open('w') as log, (out / 'vram.csv').open('w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['elapsed_s', 'pid', 'used_mib'])
        start = time.monotonic()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
        try:
            while proc.poll() is None:
                used = sample_mib(proc.pid)
                if used is not None:
                    readings.append(used)
                    writer.writerow([round(time.monotonic() - start, 3), proc.pid, used])
                    csvfile.flush()
                try:
                    proc.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    wall = time.monotonic() - start
    path = out / 'result.json'
    # Kit may return zero on shutdown even if the script raised an exception.
    if proc.returncode or not path.exists():
        raise RuntimeError(f'No completed training result. Inspect {out}/train.log')
    result = json.loads(path.read_text())
    if (result['status'] != 'completed' or result['iterations'] != args.iterations
            or result.get('policy_version') != 3 or not result.get('checkpoint_reload')
            or not result.get('torchscript_matches') or not readings):
        raise RuntimeError(f'Incomplete PPO or memory checks in {out}')
    row = dict(num_envs=count, iterations=args.iterations, difficulty=args.difficulty, seed=args.seed,
               peak_process_mib=max(readings), memory_samples=len(readings),
               total_wall_s=wall, **result['throughput'])
    (out/'benchmark.json').write_text(json.dumps(row, indent=2) + '\n')
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--envs', type=int, nargs='+', default=[4, 8, 16, 32])
    p.add_argument('--iterations', type=int, default=12)
    p.add_argument('--difficulty', choices=['easy', 'mixed', 'clutter', 'curriculum'], default='clutter')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.iterations < 3 or any(n <= 0 for n in args.envs) or len(set(args.envs)) != len(args.envs):
        p.error('Use at least 3 iterations and distinct positive environment counts.')
    folder = (args.output or ROOT/'outputs/training/jetbot_ppo'/
              datetime.now().strftime('v3_bench_%Y%m%d_%H%M%S')).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for count in args.envs:
        row = run(args, folder, count)
        rows.append(row)
        (folder/'summary.json').write_text(json.dumps(rows, indent=2) + '\n')
        with (folder/'summary.csv').open('w', newline='') as file:
            table = csv.DictWriter(file, fieldnames=list(row))
            table.writeheader()
            table.writerows(rows)
        print(f"{count} envs: {row['transitions_per_s']:.1f} transitions/s, "
              f"{row['seconds_per_iteration']:.3f} s/iteration, {row['peak_process_mib']} MiB", flush=True)


if __name__ == '__main__':
    main()
