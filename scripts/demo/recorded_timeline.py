"""剪辑逐帧采集报告。全局 seq 决定事件次序，API 卡片使用调用完成时刻。"""
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
from heapq import merge
import json
import math
from pathlib import Path


def _check(valid, message):
    if not valid:
        raise ValueError(message)


def _number(value, name):
    _check(type(value) in (int, float) and math.isfinite(value) and value >= 0,
           f"{name} 必须为非负有限数字")
    return value


def _index(value, name, limit=None):
    _check(type(value) is int and value >= 0 and (limit is None or value < limit),
           f"{name} 编号无效 {value}")
    return value


def _local_path(root, name):
    _check(isinstance(name, str) and name and not Path(name).is_absolute(), "需要相对路径")
    item = (root / name).resolve()
    _check(item.is_relative_to(root), f"采集路径超出报告目录 {name}")
    return item


def _records(file, key, expected):
    """每份日志的行编号连续，全局序号可因其他采集流而有间隔。"""
    _index(expected, file.name)
    if expected == 0 and not file.exists():
        return
    _check(file.is_file(), f"缺少采集日志 {file}")
    count = 0
    with file.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            _check(isinstance(row, dict) and _index(row.get(key), key) == count,
                   f"{file.name} 的 {key} 应为 {count}")
            seq = _index(row.get("seq"), "seq")
            count += 1
            yield seq, key, row
    _check(count == expected, f"{file.name} 行数 {count} 与采集数量 {expected} 不符")


def build_recorded(path, report, *, fps, video_count):
    capture = report["capture"]
    _check(capture["fps"] == fps, f"采集必须为 {fps} fps")
    folder = _local_path(path.parent, capture["directory"])
    _check(folder.is_dir(), f"缺少采集目录 {folder}")
    if capture.get("version") == 1:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        _check(manifest == capture and manifest["finalized"] and manifest["ok"] == report["ok"],
               "清单未完成或与报告不一致")
    counts = capture["counts"]
    count = _index(counts["frames"], "frames")
    api_count = _index(counts["api"], "api")
    success = report.get("ok") is True
    if count:
        video = capture.get("video")
        _check(isinstance(video, str) and video and not Path(video).is_absolute(), "需要原片相对路径")
        _check(video_count((path.parent / video).resolve()) == count, "原片帧数与采集数量不符")
    else:
        _check(not success and api_count, "无视频帧时仅能回放有调用记录的失败任务")

    crossing = report.get("forklift_crossing") or {}
    origin = crossing.get("start_time")
    cross_times = []
    if origin is not None:
        _number(origin, "叉车起步时刻")
        for sample in crossing.get("samples", []):
            t = origin + _number(sample[0], "叉车采样时刻")
            _check(not cross_times or cross_times[-1] < t, "叉车采样时刻必须递增")
            cross_times.append(t)

    observations = {}
    if counts.get("events"):
        with (folder / "events.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["event"] == "observation":
                    _check(event["call_id"] not in observations, "重复的观测调用编号")
                    observations[event["call_id"]] = event

    frames, clips = [], []
    last_frame = None
    local_calls = Counter()
    last_seq, last_step, last_time = -1, 0, 0.

    def append(kind, row, t, repeats, *, src=None, call=None, speed=0, phase=None, cross=None, **extra):
        step = row["step"]
        info = dict(kind=kind, step=step, call=call, speed=speed, phase=phase,
                    leg_id=row.get("leg_id"), call_id=row.get("call_id"))
        # 同一路段内若略去了非运动画面，剪辑也在此处分段。
        if (not clips or any(clips[-1][k] != v for k, v in info.items())
                or (kind == "drive" and frames[-1]["src"] + 1 != src)):
            clips.append(dict(start=len(frames), is_insert=call is not None, **info, **extra))
        frame = dict(**info, seq=row["seq"], sim=t, src=src, cross=cross,
                     ppo=row.get("control_id"), plan_id=row.get("plan_id"), depth_id=row.get("depth_id"))
        if call is not None:
            frame["status"] = row["status"]
        frames.extend([frame] * repeats)
        clips[-1]["end"] = len(frames)

    sources = _records(folder / "frames.jsonl", "frame_id", count)
    calls = _records(folder / "api.jsonl", "call_id", api_count)
    for seq, key, row in merge(sources, calls, key=lambda event: event[0]):
        _check(seq > last_seq, f"采集序号重复或倒退 {seq}")
        step = _index(row["step"], "step")
        _check(step >= max(1, last_step), f"站序无效 {step}")
        is_video = key == "frame_id"
        t = _number(row["sim_time"] if is_video else row["after"]["sim_time"], "sim_time")
        _check(t >= last_time, f"采集事件 {seq} 的仿真时钟倒退")
        last_seq, last_step, last_time = seq, step, t
        if row.get("leg_id") is not None:
            _index(row["leg_id"], "leg_id", capture.get("legs"))
        if is_video:
            src = row["frame_id"]
            pts = _number(row["pts_s"], "pts_s")
            _check(abs(pts - src / fps) <= 1e-6, f"源帧 {src} 的视频时间戳不匹配")
            _check(row["kind"] in ("start_hold", "live", "end_hold"), f"未知源帧类型 {src}")
            for field, group in (("control_id", "controls"), ("depth_id", "depth"),
                                 ("plan_id", "plans"), ("call_id", "api")):
                if row.get(field) is not None:
                    _index(row[field], field, counts[group])
            cross = row.get("crossing_id")
            if cross is not None:
                _index(cross, "crossing_id", len(cross_times))
                _check(cross_times[cross] <= t + 1e-8, f"源帧 {src} 引用了未来的叉车样本")
            last_frame = row
            if row["kind"] != "live" or row["phase"] not in ("drive", "search_move"):
                continue
            slow = origin is not None and 4 - 1e-8 <= t - origin < 9 - 1e-8
            append("drive", row, t, 2 if slow else 1, src=src, speed=.5 if slow else 1,
                   phase=row["phase"], cross=cross)
        else:
            stage = row["stage"]
            _check(stage in ("instruction", "initial", "verification"), f"未知 API 阶段 {stage}")
            _check(row["status"] in ("ok", "failed"), "无效的 API 状态")
            _check(_number(row["before"]["sim_time"], "调用开始时间") <= t, "API 起止时刻无效")
            call = _index(row["call"], "call")
            _check(call == local_calls[step], f"第 {step} 站的调用编号不连续")
            local_calls[step] += 1
            image = row["request"].get("image_path")
            observation = observations.pop(row["call_id"], None)
            if observation:
                camera = observation["camera_frame"]
                _check(observation["step"] == step and observation["phase"] == stage
                       and observation["sampled_at"] <= row["before"]["sim_time"]
                       and observation["sim_time"] >= t and observation["seq"] > seq
                       and image and Path(image).name == f"vlm_{stage}_{camera}.png",
                       "请求原图与观测事件不一致")
            elif success and image and capture.get("version") == 1:
                raise ValueError(f"缺少调用 {row['call_id']} 的观测事件")
            if image is not None:
                file = _local_path(path.parent, image)
                _check(file.is_file() and file.stat().st_size, f"缺少请求原图 {file}")
                digest = row["request"].get("image_sha256")
                _check(digest == sha256(file.read_bytes()).hexdigest(), f"请求原图 SHA-256 不符 {file}")
            elif stage != "instruction" and row["status"] == "ok":
                raise ValueError(f"第 {step} 站视觉调用缺少原图路径")
            wall = _number(row["wall_seconds"], "API 耗时")
            generation = (row.get("response") or {}).get("generation_seconds")
            if generation is not None:
                _number(generation, "推理耗时")
            index = bisect_right(cross_times, t) - 1
            append(stage, row, t, 68 if stage == "instruction" else 26, phase=stage,
                   call=call, cross=index if index >= 0 else None, image=image,
                   started_at=row["before"]["sim_time"], completed_at=t,
                   sampled_at=observation["sampled_at"] if observation else None,
                   camera_frame=observation["camera_frame"] if observation else None,
                   status=row["status"], wall_seconds=wall, generation_seconds=generation)

    _check(not observations, "观测事件未关联到调用")
    end = _number(report.get("sim_seconds", last_time), "任务结束时刻")
    _check(end >= last_time, "任务结束时刻早于最后一次采集")
    terminal = "summary" if success else "failure"
    append(terminal, dict(step=last_step, seq=last_seq), end, 60, phase=terminal,
           src=last_frame["frame_id"] if last_frame else None,
           cross=last_frame.get("crossing_id") if last_frame else None)
    return dict(fps=fps, tag=path.stem, frames=frames, clips=clips, source_frames=count)
