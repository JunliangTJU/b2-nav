#!/usr/bin/env python3
"""Replay a trusted JetBot V3 recording on CPU, without ROS, Kit or API calls.

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 scripts/isaac_python.sh -B \
    scripts/demo/replay_policy.py outputs/runs/navigation/<tag>.json
OMP_NUM_THREADS=2 .venv-isaaclab/bin/python -B scripts/demo/replay_policy.py \
    outputs/runs/slam/<tag>/result.json

The report is the trust anchor for the TorchScript hash. Only use local reports
and policies you trust. This checks recorded model inputs, not sensor rendering.
"""
import argparse
from bisect import bisect_right
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from learning.jetbot_policy import (NUM_RAYS, OBS_SIZE, apply_command,
                                    normalized_command, observation, velocity_command)

PIXELS = 96 * 128
ATOL = 1e-5


def require(valid, message):
    if not valid:
        raise ValueError(message)


def rows(path, key):
    records = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            require(type(row[key]) is int and row[key] == index, f"{key} expected {index}")
            t = row["sim_time"]
            require(math.isfinite(t) and (not records or t > records[-1]["sim_time"]),
                    f"{key}={index}: invalid sim_time")
            records.append(row)
    require(records, f"Empty {path.name}")
    return records


def read_depth(path, meta):
    raw = path.read_bytes()
    require(len(raw) == len(meta) * PIXELS * 4, "depth.f32 size does not match depth.jsonl")
    frames = np.frombuffer(raw, dtype="<f4").reshape(len(meta), PIXELS)
    for i, (frame, info) in enumerate(zip(frames, meta)):
        require(info.get("shape", [96, 128]) == [96, 128]
                and info.get("offset", i * frame.nbytes) == i * frame.nbytes,
                f"depth_id={i}: invalid depth shape or offset")
        require(hashlib.sha256(frame).hexdigest() == info["sha256"],
                f"depth_id={i}: SHA256 mismatch")
        require(np.isfinite(frame).all() and frame.min() >= 0 and frame.max() <= 1,
                f"depth_id={i}: invalid normalized depth")
        require(0 < info["valid_fraction"] <= 1, f"depth_id={i}: invalid valid_fraction")
    return torch.from_numpy(frames.astype(np.float32, copy=True))


def load_policy(path, expected):
    # Load the very bytes that were checked, including when --policy is supplied.
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "Policy SHA256 mismatch")
    policy = torch.jit.load(io.BytesIO(data), map_location="cpu").eval()
    require(hasattr(policy, "decide"), "Expected a temporal policy with decide()")
    return policy


def current_id(row, key, times):
    i = row[key]
    require(type(i) is int and i >= 0 and i == bisect_right(times, row["sim_time"]) - 1,
            f"control_id={row['control_id']}: {key} does not match latest available sample")
    return i


def recorded_state(row, previous):
    """Independently check the 43 inputs against the controller's sensor log."""
    x, y, yaw = row["pose"]
    dx, dy = row["local_goal"][0] - x, row["local_goal"][1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    goal = torch.tensor([c*dx + s*dy, -s*dx + c*dy], dtype=torch.float32)
    return observation(torch.tensor(row["ranges"], dtype=torch.float32), goal,
                       torch.tensor(row["velocity"], dtype=torch.float32), previous[0])


@torch.inference_mode()
def replay(report_path, policy_path=None):
    path = Path(report_path).resolve()
    report = json.loads(path.read_text(encoding="utf-8"))
    meta = report["ppo"]
    require(meta.get("policy_version", 3) == 3 and meta.get("control_version", 2) == 2,
            "Expected policy version 3 and control version 2")
    online = path.name == "result.json" and (path.parent / "controls.jsonl").exists()
    if online:
        from navigation.online_policy import ObservedScanner, SHA256
        from navigation.ppo_controller import local_target
        require(meta["sha256"] == SHA256, "Expected JetBot V3 temporal 2700")
        folder = path.parent
        controls = rows(folder / "controls.jsonl", "control_id")
        # A NavFn endpoint can differ slightly from the original request.
        # OnlinePolicy uses that validated endpoint for its distance log.
        plans = [dict(plan_id=r["path_id"], sim_time=r["sim_time"],
                      requested_at=r["requested_at"], points=r["path"], goal=r["path"][-1])
                 for r in rows(folder / "paths.jsonl", "path_id")]
        with (folder / "maps.jsonl").open(encoding="utf8") as stream:
            maps = [json.loads(line) for line in stream]
        map_times = [m["sim_time"] for m in maps]
        require(map_times and map_times == sorted(map_times), "Missing or unordered maps")
        scanner = ObservedScanner()
    else:
        folder = path.with_name(path.stem + "_sync")
        controls = rows(path.with_name(path.stem + "_ppo.jsonl"), "control_id")
        plans = rows(folder / "plans.jsonl", "plan_id")
    depth_meta = rows(folder / "depth.jsonl", "depth_id")
    for key, count in (("control_steps", len(controls)), ("depth_frames", len(depth_meta)),
                       ("plans", len(plans))):
        require(meta.get(key, count) == count, f"{key} differs from report")
    for plan in plans:
        points = np.asarray(plan["points"], dtype=float)
        goal = np.asarray(plan["goal"], dtype=float)
        require(points.ndim == 2 and points.shape[1] == 2 and len(points) >= 2
                and goal.shape == (2,) and np.isfinite(points).all() and np.isfinite(goal).all(),
                f"plan_id={plan['plan_id']}: invalid points or goal")
        require(plan.get("requested_at", plan["sim_time"]) <= plan["sim_time"],
                f"plan_id={plan['plan_id']}: invalid request time")
    plan_times = [p["sim_time"] for p in plans]
    depth_times = [d["sim_time"] for d in depth_meta]
    depths = read_depth(folder / "depth.f32", depth_meta)
    model_path = Path(policy_path) if policy_path else ROOT / meta["policy"]
    policy = load_policy(model_path, meta["sha256"])

    maxima = {}
    resets = yielding = 0
    history = None
    previous = torch.tensor([[-1., 0.]])
    for row in controls:
        index = row["control_id"]
        where = f"control_id={index}"

        def compare(key, actual):
            ref = np.asarray(row[key], dtype=np.float64)
            require(ref.shape == np.shape(actual), f"{where}: invalid shape for {key}")
            err = float(np.abs(ref - actual).max())
            require(math.isfinite(err) and err <= ATOL, f"{where}: {key} error {err:.7g}")
            maxima[key] = max(maxima.get(key, 0.), err)

        p = current_id(row, "plan_id", plan_times)
        d = current_id(row, "depth_id", depth_times)
        for sample in (plans[p], depth_meta[d]):
            for key in ("step", "phase", "leg_id"):
                require(sample.get(key) == row.get(key), f"{where}: inconsistent {key}")
            if "seq" in sample:
                require(sample["seq"] < row["seq"], f"{where}: sample recorded after control")
        if "scan_time" in row:
            require(-1e-7 <= row["sim_time"] - row["scan_time"] <= (.35 if online else .6),
                    f"{where}: stale or future scan_time")
        age = row["sim_time"] - depth_times[d]
        require(age <= .25 and row["depth_frame"] == depth_meta[d]["depth_frame"],
                f"{where}: stale or mismatched depth_frame")
        compare("depth_age_s", age)
        compare("depth_valid_fraction", depth_meta[d]["valid_fraction"])
        compare("depth_mean", depths[d].mean().item())
        require(0 <= row["path_index"] < len(plans[p]["points"]), f"{where}: path_index out of bounds")
        compare("goal_distance", math.dist(row["pose"][:2], plans[p]["goal"]))
        if online:
            m = bisect_right(map_times, row["sim_time"]) - 1
            require(m >= 0 and maps[m]["map_id"] == row["map_id"], f"{where}: inconsistent map")
            if scanner.map_id != row["map_id"]:
                grid = np.load(folder / maps[m]["file"], allow_pickle=False)
                scanner.update(grid, maps[m])
            compare("map_ranges", scanner.ranges(row["pose"]))
            compare("ranges", np.minimum(row["laser_ranges"], row["map_ranges"]))
            target, nearest = local_target(plans[p]["points"], row["pose"])
            compare("local_goal", target)
            require(nearest == row["path_index"], f"{where}: inconsistent path_index")

        state = torch.tensor(row["policy_state"], dtype=torch.float32)
        require(state.shape == (OBS_SIZE,) and torch.isfinite(state).all(),
                f"{where}: invalid policy_state")
        require(type(row["policy_reset"]) is bool, f"{where}: invalid policy_reset")
        if history is None or row["policy_reset"]:
            resets += 1
            previous = torch.tensor([[-1., 0.]])
            history = state[None, None, :NUM_RAYS].repeat(1, policy.history_length, 1)
            hold = torch.zeros(1, dtype=torch.long)
        require(torch.allclose(previous[0], state[-2:], atol=ATOL, rtol=0),
                f"{where}: previous action does not match policy_state")
        if all(key in row for key in ("ranges", "velocity", "local_goal")):
            compare("policy_state", recorded_state(row, previous).tolist())
        obs = torch.cat((state, depths[d]))[None]
        held = hold.item() > 0
        actions, probability, history, hold = policy.decide(obs, history, hold)
        require(actions.shape == (1, 2) and torch.isfinite(actions).all(),
                f"{where}: invalid policy output")
        actions = actions.clamp(-1, 1)
        prob = probability.item()
        active = held or prob >= policy.confidence
        require(row["yield_active"] is active, f"{where}: yield_active mismatch")
        if online:
            require(row["yield_hold"] == hold.item(), f"{where}: yield_hold mismatch")
        yielding += int(active)
        compare("yield_probability", prob)
        compare("action", actions[0].tolist())
        compare("requested_command", velocity_command(actions)[0].tolist())
        command = apply_command(actions, velocity_command(previous), .05, 2)
        previous = normalized_command(command)
        compare("command", command[0].tolist())
        compare("executed_action", previous[0].tolist())

    require(meta.get("yield_steps", yielding) == yielding, "yield_steps differs from report")
    return dict(ok=True, status="passed", tag=folder.name if online else path.stem,
                device="cpu", policy_sha256=meta["sha256"],
                control_steps=len(controls), depth_frames=len(depth_meta), plans=len(plans),
                resets=resets, yield_steps=yielding, atol=ATOL, max_abs_error=maxima)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Trusted local navigation report")
    parser.add_argument("--policy", type=Path, help="Relocated copy of the same TorchScript file")
    parser.add_argument("--output", type=Path, help="Also write the JSON result here")
    args = parser.parse_args(argv)
    try:
        result = replay(args.report, args.policy)
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError, OSError, AttributeError) as exc:
        result = dict(ok=False, status="failed", error=str(exc))
    if args.output:
        try:
            require(args.output.suffix == ".json" and args.output.resolve() != args.report.resolve(),
                    "Use a separate .json file for --output")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        except (ValueError, OSError) as exc:
            result = dict(ok=False, status="failed", error=str(exc))
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
