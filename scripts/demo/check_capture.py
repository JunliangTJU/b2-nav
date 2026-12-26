#!/usr/bin/env python3
"""Check encoded frame timestamps and references across a recorded V3 run."""
import argparse
from collections import Counter
from heapq import merge
import json
from pathlib import Path
import shutil
import subprocess

if __package__:
    from .build_sync import build, FFPROBE, check
else:
    from build_sync import build, FFPROBE, check


def encoded_pts(video):
    probe = FFPROBE if FFPROBE.is_file() else shutil.which("ffprobe")
    check(probe, "找不到 ffprobe")
    data = subprocess.check_output([probe, "-v", "error", "-protocol_whitelist", "file",
                                    "-select_streams", "v:0", "-show_entries",
                                    "frame=best_effort_timestamp_time", "-of", "json", video])
    return [float(row["best_effort_timestamp_time"]) for row in json.loads(data)["frames"]]


def records(file, count, stream):
    if count == 0 and not file.exists():
        return
    i = 0
    with file.open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            yield row["seq"], stream, row
            i += 1
    check(count == i, f"{file.name} 实际行数 {i} 与清单 {count} 不符")


def check_api(row, report):
    if row["status"] == "failed":
        check(not report["ok"] and row["reason"], "失败调用缺少失败原因")
        return
    steps = (report.get("brain") or {}).get("steps", [])
    step = row["step"]
    sem = (steps[step-1].get("semantic_task") if step <= len(steps) else None) or report["semantic_task"]
    ref = sem["vlm_calls"][row["call"]]
    label = f"API {row['call_id']}"
    for k in ("stage", "before", "after", "wall_seconds"):
        check(ref[k] == row[k], f"{label} 的 {k} 与报告不符")
    for k in ("prompt", "max_new_tokens"):
        check(ref["request"].get(k) == row["request"].get(k), f"{label} 请求不匹配")
    check(Path(ref["request"].get("image_path") or "").name ==
          Path(row["request"]["image_path"] or "").name, f"{label} 图像不匹配")
    check(row["response"]["text"] == ref["response"]["text"] and
          all(ref["response"][k] == v for k, v in row["response"].items()),
          f"{label} 返回不匹配")


def audit(path):
    path = Path(path).resolve()
    report = json.loads(path.read_text(encoding="utf-8"))
    meta = report["capture"]
    directory = path.parent / meta["directory"]
    check(meta["finalized"] and meta == json.loads((directory / "manifest.json").read_text()),
          "未完成采集或清单不一致")
    timeline = build(path)  # Checks video count, image hashes, API / source order and clip times.
    pts = encoded_pts(path.parent / meta["video"]) if timeline["source_frames"] else []
    check(len(pts) == meta["counts"]["frames"], "解码帧数不符")
    streams = [records(path.parent / meta["controls"] if name == "controls" else
                       directory / (name + ".jsonl"), count, name)
               for name, count in meta["counts"].items()]
    controls, frames, idle = {}, set(), Counter()
    context = pending = None
    last_time, last_physics, last_control = -1., -1, None
    max_age = max_pts = 0.
    for expected, (seq, name, row) in enumerate(merge(*streams, key=lambda item: item[0])):
        check(seq == expected, f"全局序号不连续 {seq}，应为 {expected}")
        t = row["after"]["sim_time"] if name == "api" else row["sim_time"]
        check(t >= last_time, f"序号 {seq} 的仿真时钟倒退")
        last_time = t
        current = row["step"], row["phase"], row["leg_id"]
        if name == "events" and row["event"] == "phase":
            context, last_control = current, None
        check(context == current, f"序号 {seq} 跨阶段引用")
        if name == "events" and row["event"] == "api_start":
            check(pending is None and row["leg_id"] is None, "运动中或重复发起 API 调用")
            pending = row["call_id"]
        elif name == "api":
            check(pending == row["call_id"], "API 起止不匹配")
            check_api(row, report)
            pending = None
        elif name == "controls":
            last_control = row["control_id"]
            controls[last_control] = row
        elif name == "frames":
            i = row["frame_id"]
            gap = abs(pts[i] - row["pts_s"])
            check(gap < 1e-6, f"源帧 {i} 的编码时间戳不符")
            max_pts = max(max_pts, gap)
            check(row["physics_frame"] >= last_physics and row["camera_frame"] > 0 and
                  row["follow_frame"] > 0, f"源帧 {i} 相机或物理步无效")
            last_physics = row["physics_frame"]
            check(row["call_id"] == pending, f"源帧 {i} 关联到错误的 API 调用")
            cid = row["control_id"]
            if cid is None:
                check(row["idle_reason"] and row["depth_id"] is None and row["plan_id"] is None,
                      f"源帧 {i} 无推理却引用了策略输入")
                idle[row["idle_reason"]] += 1
                continue
            check(cid == last_control and row["kind"] == "live", f"源帧 {i} 控制序号错误")
            ref = controls[cid]
            age = t - ref["sim_time"]
            check(0 <= age <= .051 and all(ref[k] == row[k] for k in
                  ("plan_id", "depth_id", "step", "phase", "leg_id", "command", "scan_time")),
                  f"源帧 {i} 关联了过期或错误的控制")
            max_age = max(max_age, age)
            frames.add(cid)
    check(pending is None, "API 调用未结束")
    return dict(ok=True, task_ok=report["ok"], counts=meta["counts"], idle_frames=dict(idle),
                linked_frames=len(pts)-sum(idle.values()), unique_controls_in_video=len(frames),
                control_samples_without_video=len(controls)-len(frames),
                max_control_age_ms=round(max_age*1000, 6), max_pts_error_s=max_pts,
                edited_frames=len(timeline["frames"]), fps=timeline["fps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.report), indent=2, ensure_ascii=False))
    except (OSError, subprocess.CalledProcessError, KeyError, TypeError, IndexError, ValueError) as exc:
        parser.error(f"记录校验失败，{exc}")
