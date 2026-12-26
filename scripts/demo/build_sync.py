#!/usr/bin/env python3
"""用同步采集记录生成 20 fps 剪辑时间轴，兼容未采集逐帧信息的旧双目标报告。

frames 中的 src、ppo、cross 和 call 都从 0 计数。call 对应本步的
semantic_task.vlm_calls。clips 使用左闭右开的成片帧号，image 相对于报告目录。
"""
import argparse
from bisect import bisect_right
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess


FPS = 20
HOLD = 2 * FPS  # run_nav2_warehouse 在每段起步前、最终复核后各写两秒静帧
FFPROBE = Path(__file__).resolve().parents[2] / ".runtime/media/bin/ffprobe"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def video_count(path):
    check(path.is_file(), f"找不到原片 {path}")
    probe = FFPROBE if FFPROBE.is_file() else shutil.which("ffprobe")
    check(probe, "找不到项目或系统的 ffprobe")
    streams = json.loads(subprocess.check_output([
        probe, "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate,nb_frames", "-of", "json", path,
    ]))["streams"]
    check(streams and Fraction(streams[0]["avg_frame_rate"]) == FPS, "原片必须为 20 fps")
    return int(streams[0]["nb_frames"])


def drive_frames(steps, count):
    """复现 record_step 的浮点累积顺序。换步只重设时间基准，保留帧数小数部分。"""
    src, carry = 0, 0.0
    legs = []
    for step in steps:
        src += HOLD
        start = prev = step["execution"]["started_sim_time"]
        leg = []
        for t, *_ in step["trajectory_samples"]:
            check(t > prev and math.isfinite(t), "导航采样时刻必须严格递增")
            carry += (t - prev) * FPS
            n = int(carry)
            carry -= n
            prev = t
            # 仿真时钟按 1/60 s 累加，边界容差只用于判定慢放，不改变源帧取整。
            slow = step["index"] == 2 and 4 - 1e-8 <= t - start < 9 - 1e-8
            for _ in range(min(n, 30)):
                leg.append((src, t, 0.5 if slow else 1))
                src += 1
        check(leg, f"第 {step['index']} 步没有运动帧")
        legs.append(leg)
    check(src + HOLD == count, f"原片与轨迹不匹配，重建 {src + HOLD} 帧，视频 {count} 帧")
    return legs


def check_times(times, name):
    check(all(math.isfinite(t) for t in times) and all(a < b for a, b in zip(times, times[1:])),
          f"{name} 的时间戳必须有限且严格递增")


def latest(times, t, max_age):
    """只选当前及之前的样本，不向未来取整，不跨越日志断点。"""
    index = bisect_right(times, t) - 1
    return index if index >= 0 and t - times[index] <= max_age else None


def build(path):
    path = Path(path).resolve()
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("capture"):
        if __package__:
            from .recorded_timeline import build_recorded
        else:
            from recorded_timeline import build_recorded
        return build_recorded(path, report, fps=FPS, video_count=video_count)

    brain = report["brain"]
    steps = brain["steps"]
    check(not brain.get("active_search") and [s["index"] for s in steps] == [1, 2],
          "需要无主动搜索的两步导航报告")
    tag = path.stem
    count = video_count(path.parents[2] / "videos" / f"{tag}.mp4")
    legs = drive_frames(steps, count)

    trace = path.with_name(tag + "_ppo.jsonl")
    ppo_times = []
    if report.get("controller") == "ppo":
        with trace.open(encoding="utf-8") as stream:
            ppo_times = [json.loads(line)["sim_time"] for line in stream]
        check(ppo_times, f"PPO 日志为空 {trace}")
        check_times(ppo_times, "PPO")
    crossing = report.get("forklift_crossing") or {}
    origin = crossing.get("start_time") or 0.0
    cross_times = [row[0] for row in crossing.get("samples", [])]
    if crossing:
        check(cross_times and crossing["sample_columns"][0] == "elapsed_s", "叉车样本缺失或列名不符")
        check(abs(origin - steps[1]["execution"]["started_sim_time"]) < 1e-6,
              "叉车时钟未对齐第二段起步")
        check_times(cross_times, "叉车")

    frames, clips = [], []

    def append(kind, step, t, repeats, *, src=None, call=None, speed=0, **extra):
        if not frames or any(frames[-1][k] != v for k, v in
                             (("kind", kind), ("step", step), ("call", call), ("speed", speed))):
            clips.append(dict(start=len(frames), kind=kind, step=step, call=call,
                              speed=speed, is_insert=call is not None, **extra))
        check(math.isfinite(t) and (not frames or t >= frames[-1]["sim"]),
              f"第 {step} 步 {kind} 发生仿真时间倒退")
        frame = dict(kind=kind, step=step, sim=t, src=src,
                     ppo=latest(ppo_times, t, 0.051) if kind == "drive" else None,
                     cross=latest(cross_times, t - origin, 0.017) if step == 2 else None,
                     call=call, speed=speed)
        frames.extend([frame] * repeats)
        clips[-1]["end"] = len(frames)

    for step, leg in zip(steps, legs):
        number, task = step["index"], step["semantic_task"]
        calls = task["vlm_calls"]
        expected = (["instruction"] if number == 1 else []) + ["initial"] * 3 + ["verification"] * 3
        check([c["stage"] for c in calls] == expected,
              f"第 {number} 步需要三次初识和三次复核，第一步还须含指令解析")
        folder = path.parent / f"{tag}_semantic"
        if number == 2:
            folder /= "step_02"
        for index, call in enumerate(calls):
            kind = call["stage"]
            if index == len(calls) - 3:
                for src, t, speed in leg:
                    append("drive", number, t, 2 if speed == 0.5 else 1, src=src, speed=speed)
            image = None
            if kind != "instruction":
                # 报告里的绝对路径可能指向旧工作树，只取冻结目录内对应的原始请求图片。
                name = Path(call["request"]["image_path"]).name
                frame_id = task[kind][index - expected.index(kind)]["rendering_frame"]
                check(name == f"vlm_{kind}_{frame_id}.png", f"请求图片与观察帧不符 {name}")
                file = folder / name
                check(file.is_file() and file.stat().st_size, f"缺少请求原图 {file}")
                image = file.relative_to(path.parent).as_posix()
            after = call["after"]["sim_time"]
            check(call["before"]["sim_time"] <= after, "推理起止时刻无效")
            append(kind, number, after, 68 if kind == "instruction" else 26,
                   call=index, image=image, wall_seconds=call["wall_seconds"],
                   generation_seconds=call["response"]["generation_seconds"])

    append("summary", 2, report["sim_seconds"], 60, src=count - 1)
    return dict(fps=FPS, tag=tag, frames=frames, clips=clips, source_frames=count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="outputs/runs/navigation/<tag>.json")
    parser.add_argument("--output", type=Path, required=True, help="生成的 timeline.json")
    args = parser.parse_args()
    try:
        check(args.output.suffix.lower() == ".json" and args.output.resolve() != args.report.resolve(),
              "输出须为独立的 JSON 文件")
        timeline = build(args.report)
        content = json.dumps(timeline, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n", encoding="utf-8")
    except (KeyError, ValueError, TypeError, IndexError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(f"无法建立时间轴，{exc}")
    n = len(timeline["frames"])
    print(f"{args.output}  原片 {timeline['source_frames']} 帧  剪辑 {n} 帧  {n / FPS:.2f} 秒")


if __name__ == "__main__":
    main()
