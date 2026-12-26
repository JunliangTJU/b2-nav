#!/usr/bin/env python3
"""按第二段起步时钟对齐两次横穿录像，输出 0.5 倍速、左右分屏的无声短片。

.venv-isaaclab/bin/python scripts/compare_forklift_video.py 原版.json 加训.json --output 对比.mp4
同一份报告可传两次以校准时间轴，此时画面明确标记为同源测试。
"""
from bisect import bisect_left, bisect_right
from contextlib import ExitStack
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
import argparse
import json
import math
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".runtime/media/bin"
START, END = 2.5, 11.5
FPS = 30
# 每个输出帧推进一帧 60 Hz 的仿真时钟。
TIMES = [START + i / (2 * FPS) for i in range(round((END - START) * 2 * FPS))]
WIDTH, HEIGHT = 1920, 1080
CAM_W, CAM_H = 896, 518
LEFT, RIGHT = 48, 976
INK, MUTED, GRID = "#F5F7FB", "#A9B7C8", "#303C4D"
GOLD, MINT, RED = "#FFC060", "#61E4C8", "#FF756B"


def probe(path):
    raw = subprocess.check_output([
        BIN / "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames",
        "-of", "json", path,
    ])
    stream = json.loads(raw)["streams"][0]
    return (stream["width"], stream["height"], Fraction(stream["avg_frame_rate"]),
            int(stream["nb_frames"]))


def nearest(times, t):
    i = bisect_left(times, t)
    if i and (i == len(times) or t - times[i-1] <= times[i] - t):
        return i - 1
    return i


def second_leg_timeline(report, fps, count):
    """重现 run_nav2_warehouse.record_step 的取整和跨段小数累积。"""
    brain = report["brain"]
    steps = brain["steps"]
    if brain["active_search"] or len(steps) != 2:
        raise ValueError("需要关闭主动搜索的双目标录像")
    offset, carry = 0, 0.0
    times, frames = [], []
    for step in steps:
        start = previous = step["execution"]["started_sim_time"]
        offset += 2 * fps  # 每段起步前静帧
        for t, *_ in step["trajectory_samples"]:
            carry += (t - previous) * fps
            n = int(carry)
            carry -= n
            if step["index"] == 2 and n > 0:
                times.append(t - start)
                frames.append(offset)  # 同一位姿的重复画面取第一帧
            offset += min(n, 30)
            previous = t
    if offset + 2 * fps != count:  # 最后两秒为复核定帧
        raise ValueError(f"录像与轨迹不匹配，预期 {offset + 2 * fps} 帧，实际 {count} 帧")
    if not times or times[0] > START or times[-1] < TIMES[-1] - 1e-7:
        raise ValueError("第二段录像未覆盖完整对比区间")
    return times, frames


class Run:
    def __init__(self, path):
        self.path = path.resolve()
        report = json.loads(path.read_text(encoding="utf-8"))
        self.video = self.path.parents[2] / "videos" / (path.stem + ".mp4")
        w, h, fps, count = probe(self.video)
        if (w, h) != (1280, 480) or fps.denominator != 1:
            raise ValueError("需要 1280×480 双视角、整数帧率录像")
        self.policy = report["ppo"]
        self.scene = report["scene_config_snapshot"]["forklift_crossing"]
        crossing = report["forklift_crossing"]
        start = report["brain"]["steps"][1]["execution"]["started_sim_time"]
        if crossing["trigger_step"] != 2 or abs(crossing["start_time"] - start) > 1e-5:
            raise ValueError("叉车触发与第二段起步未对齐")
        self.finish = crossing["end_time"] - start
        trace = path.with_name(path.stem + "_ppo.jsonl")
        commands = [json.loads(line) for line in trace.read_text().splitlines()]
        commands = [row for row in commands if row["sim_time"] >= start]
        stamps = [row["sim_time"] - start for row in commands]
        self.inputs = []
        for t in TIMES:
            i = bisect_right(stamps, t + 1e-6) - 1
            if i < 0 or t - stamps[i] > .15:
                self.inputs.append(None)
                continue
            row = commands[i]
            ranges = row["ranges"]
            nearest_front = min(ranges[-4:] + ranges[:5])
            probability = row.get("yield_probability")
            active = row.get("yield_active", probability is not None and
                             probability >= self.policy.get("adaptation", {}).get("yield_confidence", .8))
            self.inputs.append((nearest_front, probability, active))
        self.contact = crossing.get("first_contact_elapsed_s")
        if crossing["contact_reports"] and self.contact is None:
            raise ValueError("缺少首次接触时间")
        names = crossing["sample_columns"]
        cols = [names.index(k) for k in ("elapsed_s", "clearance_m", "command_m_s")]
        samples = [[row[i] for i in cols] for row in crossing["samples"]]
        ts, gaps, speeds = zip(*samples)
        if any(b <= a for a, b in zip(ts, ts[1:])):
            raise ValueError("叉车日志时间戳必须递增")
        indices = [nearest(ts, t) for t in TIMES]
        if max(abs(ts[i] - t) for i, t in zip(indices, TIMES)) > 0.01:
            raise ValueError("缺少同步的叉车间距或指令记录")
        self.gaps = [gaps[i] for i in indices]
        minima = list(accumulate(gaps, min))  # 自第二段起步开始统计，包含片头截去的时间
        self.minima = [minima[i] for i in indices]
        self.speeds = [speeds[i] for i in indices]
        if not all(math.isfinite(v) for v in self.gaps + self.speeds):
            raise ValueError("无效的净距或指令值")
        times, frames = second_leg_timeline(report, int(fps), count)
        match = [nearest(times, t) for t in TIMES]
        self.frames = [frames[i] for i in match]
        error = max(abs(times[i] - t) for i, t in zip(match, TIMES))
        print(f"{path.stem}  第二段第 {frames[0]} 帧起（从 0 计），"
              f"取第 {self.frames[0]}–{self.frames[-1]} 帧，画面最大采样时差 {error:.3f} s", flush=True)

    def status(self, t):
        if self.contact is not None and t + 1e-7 >= self.contact:
            return "已发生接触", RED
        if t >= self.finish:
            return "叉车已驶过，未发生接触", MINT
        if t < self.scene["initial_delay_s"]:
            return "叉车等待中", MUTED
        return "叉车横穿中", INK


def camera_frames(run):
    """仅提取原片的右侧跟随视角，裁掉原录制标题与底部读数。"""
    unique = sorted(set(run.frames))
    select = "+".join(f"eq(n,{n})" for n in unique)
    cmd = [BIN / "ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "2",
           "-i", run.video, "-filter_threads", "1", "-vf",
           f"select='{select}',crop=640:370:640:56,scale={CAM_W}:{CAM_H}:flags=lanczos",
           "-vsync", "0", "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as decoder:
        previous = None
        for n in run.frames:
            if n != previous:
                raw = decoder.stdout.read(CAM_W * CAM_H * 3)
                if len(raw) != CAM_W * CAM_H * 3:
                    raise RuntimeError(f"{run.video.name} 第 {n} 帧解码失败")
                frame = Image.frombytes("RGB", (CAM_W, CAM_H), raw)
                previous = n
            yield frame
        if decoder.wait():
            raise RuntimeError(f"{run.video.name} 解码失败")


@lru_cache(None)
def font(size, style):
    if style == "number":
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", size)
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{style}.ttc", size, index=2)


def text(draw, x, y, value, size, color=INK, style="Regular", anchor="lm"):
    draw.text((x, y), value, fill=color, font=font(size, style), anchor=anchor)


def chart(run, x, scale):
    return [(x + 75 + round(i * (CAM_W - 76) / len(TIMES)),
             970 - round(94 * v / scale)) for i, v in enumerate(run.speeds)]


def background(runs, test):
    base = Image.new("RGB", (WIDTH, HEIGHT), "#101722")
    d = ImageDraw.Draw(base)
    text(d, LEFT, 56, "叉车横穿让行对比" if not test else "双路同源校准测试", 48, style="Bold")
    text(d, 475, 60, "第二段  /  前往蓝色运输小车", 29, MUTED)
    text(d, 1300, 58, "起步后", 27, MUTED)
    text(d, 1872, 58, "0.5× 慢放", 29, INK, "Medium", "rm")
    d.line((LEFT, 113, 1872, 113), fill=GRID, width=2)
    d.line((960, 142, 960, 1000), fill=GRID, width=2)
    scale = max(0.35, max(max(run.speeds) for run in runs))
    lanes = []
    for run, x, color in zip(runs, [LEFT, RIGHT], [GOLD, MINT]):
        d.rectangle((x, 143, x + 7, 180), fill=color)
        title = "原版 V3 2700" if x == LEFT or test else "加训让行策略"
        text(d, x+25, 159, title, 36, color, "Bold")
        for dx, label in [(0, "轮廓净距"), (309, "截至当前最小净距"), (625, "线速度指令")]:
            text(d, x+dx, 752, label, 25, MUTED, "Medium")
        series = chart(run, x, scale)
        for y, label in [(876, f"{scale:.2f}"), (970, "0.00")]:
            text(d, x, y, label, 21, MUTED, "number")
            d.line((x+75, y, x+CAM_W, y), fill=GRID, width=2)
        for sec in range(math.ceil(START), math.ceil(END)):
            tick = x + 75 + int((sec-START)/(END-START)*(CAM_W-76))
            d.line((tick, 876, tick, 970), fill="#202C3B")
            text(d, tick, 993, f"{sec}s", 20, MUTED, "number", "mm")
        d.line(series, fill="#435062", width=3)
        lanes.append((run, x, color, series))
    text(d, LEFT, 1044, "净距按含货叉的车体轮廓计算，负值表示轮廓重叠。接触由物理引擎判定。", 23, MUTED)
    text(d, 1872, 1044, "曲线显示线速度指令（m/s）", 23, MUTED, "Regular", "rm")
    return base, lanes


def render(runs, test, output):
    base, lanes = background(runs, test)
    cmd = [BIN / "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-",
           "-an", "-filter_threads", "1", "-c:v", "libx264", "-threads", "3", "-preset", "veryfast",
           "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", output]
    with ExitStack() as stack:
        cameras = [camera_frames(run) for run in runs]
        for camera in cameras:
            stack.callback(camera.close)
        encoder = stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE))
        for i, t in enumerate(TIMES):
            frame = base.copy()
            d = ImageDraw.Draw(frame)
            text(d, 1632, 57, f"{t:05.2f} s", 40, INK, "number", "rm")
            for camera, (run, x, color, series) in zip(cameras, lanes):
                frame.paste(next(camera), (x, 202))
                if run.inputs[i] is not None:
                    front, probability, active = run.inputs[i]
                    d.rectangle((x, 202, x+CAM_W-1, 246), fill="#182433")
                    text(d, x+14, 223, f"前向 ±40° 最近测距   {front:.2f} m", 23, INK, "Medium")
                    if probability is not None:
                        control = "让行制动" if active else "原策略控制"
                        if active and probability < run.policy["adaptation"]["yield_confidence"]:
                            control = "保持制动"
                        output_label = f"让行分数 {probability:.2f}   /   {control}"
                    else:
                        output_label = "原策略控制"
                    text(d, x+CAM_W-14, 223, output_label, 23, MINT if active else MUTED, "Medium", "rm")
                label, shade = run.status(t)
                text(d, x+CAM_W, 162, label, 28, shade, "Medium", "rm")
                gap, minimum, speed = run.gaps[i], run.minima[i], run.speeds[i]
                for dx, value, unit, tint in [(0, gap, "m", RED if gap < 0 else INK),
                                               (309, minimum, "m", RED if minimum < 0 else INK),
                                               (625, speed, "m/s", color)]:
                    value_text = f"{value:.3f}" if 0 < abs(value) < 0.005 else f"{value:.2f}"
                    text(d, x+dx, 811, f"{value_text} {unit}", 43, tint, "number")
                cx, cy = series[i]
                d.line(series[:i+1], fill=color, width=4)
                d.line((cx, 865, cx, 974), fill=color, width=2)
                d.ellipse((cx-7, cy-7, cx+7, cy+7), fill=color, outline=INK, width=2)
            encoder.stdin.write(frame.tobytes())
        for camera in cameras:
            next(camera, None)  # 检查解码器退出码
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("视频编码失败")
    if probe(output) != (WIDTH, HEIGHT, FPS, len(TIMES)):
        raise RuntimeError("输出视频帧数或分辨率校验失败")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="原版 V3 2700 的导航结果 JSON")
    parser.add_argument("trained", type=Path, help="加训让行策略的导航结果 JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output 须为 .mp4")
    runs = [Run(args.baseline), Run(args.trained)]
    if runs[0].policy.get("checkpoint_iteration") != 2700:
        parser.error("第一个结果必须为原版第 2700 轮")
    if runs[0].scene != runs[1].scene:
        parser.error("两次叉车场景设置不同，无法直接对比")
    if args.output.resolve() in [run.video.resolve() for run in runs]:
        parser.error("不能覆盖原始录像")
    test = runs[0].path == runs[1].path
    if not test and (runs[0].policy.get("adaptation") or
                     runs[1].policy.get("adaptation", {}).get("base_policy_sha256") != runs[0].policy["sha256"]):
        parser.error("对比需要同源的原版策略和加训版策略")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        movie = Path(tmp) / "compare.mp4"
        render(runs, test, movie)
        movie.replace(args.output)
    print(f"{args.output}  {WIDTH}×{HEIGHT}  {FPS} fps  {len(TIMES)/FPS:.2f} s")


if __name__ == "__main__":
    main()
