#!/usr/bin/env python3
"""Audit recorded U0/U1 frames and ROS grids, independently of the simulator."""
import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image
import yaml


RUNS = Path(__file__).resolve().parents[2] / "outputs/runs/slam"
EPS = 1e-6


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def export_grid(folder, meta, grid):
    # ROS row 0 is at the bottom. In trinary PGM, 205 encodes unknown space.
    pixels = np.full(grid.shape, 205, dtype=np.uint8)
    pixels[(grid >= 0) & (grid < 20)] = 254
    pixels[grid >= 65] = 0
    Image.fromarray(np.flipud(pixels)).save(folder / "final_map.pgm")
    config = dict(image="final_map.pgm", mode="trinary", resolution=meta["resolution"],
                  origin=meta["origin"], negate=0, occupied_thresh=0.65, free_thresh=0.196)
    (folder / "final_map.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def check(folder):
    result = json.loads((folder / "result.json").read_text())
    frames, maps = rows(folder / "frames.jsonl"), rows(folder / "maps.jsonl")
    if not frames or not maps:
        raise ValueError("Missing camera frames or ROS maps")
    times = [f["sim_time"] for f in frames]
    received = [m["sim_time"] for m in maps]
    ids = [m["map_id"] for m in maps]
    checks = dict(run_completed=result["ok"] is True,
                  frames_recorded=len(frames) == result["frames"] and (folder / "raw.mp4").stat().st_size > 0,
                  time_ordered=all(a < b for a, b in zip(times, times[1:])) and received == sorted(received)
                  and ids == list(range(1, len(maps) + 1)))

    # Each video frame must reference exactly the last map delivered by this tick.
    expected = [None, *ids]
    checks["current_map_only"] = all(f["map_id"] == expected[bisect_right(received, t + EPS)]
                                     for f, t in zip(frames, times))
    checks["cold_start"] = (frames[0]["map_id"] is None and frames[0]["map_pose"] is None and
                            all(abs(v) < .01 for v in frames[0]["odom_pose"]))
    moving = [f for f in frames if any(abs(x) > EPS for x in f["command"])]
    scan_age = [f["sim_time"] - f["scan_time"] for f in moving if f["scan_time"] is not None]
    checks["motion_with_scan"] = (len(scan_age) == len(moving) > 0 and
                                  min(scan_age) >= -EPS and max(scan_age) <= .35 + EPS)
    checks["motion_with_pose"] = all(f["map_id"] is not None and f["map_pose"] is not None and
                                     f["tf_status"] == "ok" and all(math.isfinite(x) for x in f["map_pose"])
                                     for f in moving)
    lost = [f for f in frames if f["tf_loss_test"]]
    if result.get("tf_loss_at") is not None or lost:
        checks["tf_loss_braked"] = bool(lost) and all(
            f["map_pose"] is None and f["command"] == [0., 0.] for f in lost)
        checks["tf_recovered"] = bool(lost) and any(f["sim_time"] > lost[-1]["sim_time"] for f in moving)

    odom = [f["odom_pose"][:2] for f in frames]
    positions = [f["map_pose"][:2] for f in frames if f["map_pose"] is not None]
    travel = sum(math.dist(a, b) for a, b in zip(odom, odom[1:]))
    furthest = max(math.dist(odom[0], p) for p in odom)
    residual = math.dist(odom[0], odom[-1])
    map_error = math.dist(positions[0], positions[-1]) if positions else None
    checks["out_and_back"] = ({"outbound", "inbound"} <= {f["phase"] for f in moving} and
                              furthest > 1. and map_error is not None and map_error < .5)
    checks["stopped"] = (frames[-1]["phase"] == "finish" and frames[-1]["map_pose"] is not None
                         and all(abs(v) <= EPS for v in frames[-1]["command"]))

    known, unknown = [], []
    for m in maps:
        grid = np.load(folder / m["file"], allow_pickle=False)
        if grid.ndim != 2 or not grid.size or grid.min() < -1 or grid.max() > 100:
            raise ValueError(f"Invalid ROS grid #{m['map_id']}")
        cells = int(np.count_nonzero(grid >= 0))
        known.append(cells * m["resolution"] ** 2)
        unknown.append((grid.size - cells) * m["resolution"] ** 2)
    checks["map_grew"] = (known[-1] > known[0] > 0 and unknown[0] > 0 and
                          bool(np.any(grid == 0)) and bool(np.any(grid >= 65)))
    metrics = dict(frames=len(frames), fps=result["fps"], maps=len(maps),
                   video_s=len(frames) / result["fps"], first_map_s=received[0] - times[0],
                   moving_frames=len(moving), max_scan_age_moving_s=max(scan_age, default=None),
                   odom_path_m=travel, furthest_odom_m=furthest, odom_return_error_m=residual,
                   slam_return_error_m=map_error, resolution_m=maps[-1]["resolution"],
                   first_known_m2=known[0], final_known_m2=known[-1], growth_m2=known[-1] - known[0],
                   first_unknown_m2=unknown[0], final_unknown_m2=unknown[-1],
                   distinct_known_areas=len(set(known)))
    metrics["tf_loss_test_frames"] = len(lost)
    # Only this offline scorer reads ground truth. Report physical return displacement
    # separately from the distance to the origin in odom and SLAM coordinates.
    evaluation = rows(folder / "evaluation.jsonl")
    checks["aligned_evaluation"] = len(evaluation) == len(frames) and all(
        abs(sample["sim_time"] - t) < EPS for sample, t in zip(evaluation, times))
    if checks["aligned_evaluation"]:
        xy = [sample["position"][:2] for sample in evaluation]
        metrics["physical_return_error_m"] = math.dist(xy[0], xy[-1])
        metrics["physical_path_m"] = sum(math.dist(a, b) for a, b in zip(xy, xy[1:]))
        checks["physical_out_and_back"] = (max(math.dist(xy[0], p) for p in xy) > 1. and
                                          metrics["physical_return_error_m"] < .5)
    if all(checks.values()):
        export_grid(folder, maps[-1], grid)
    return dict(ok=all(checks.values()), scene=result["scene"], checks=checks, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("Invalid run tag")
    root = RUNS / args.tag
    try:
        report = check(root)
        payload = json.dumps(report, indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        report = dict(ok=False, checks={}, metrics={}, error=str(exc))
        payload = json.dumps(report, indent=2)
    (root / "check.json").write_text(payload + "\n")
    print(json.dumps(report))
    raise SystemExit(0 if report["ok"] else 1)
