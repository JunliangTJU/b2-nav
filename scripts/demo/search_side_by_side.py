"""将三条已合成的 Demo 1 视频按仿真时间并排，从起步播放到首站复核。"""
import argparse
from bisect import bisect_right
from contextlib import ExitStack
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import cv2
from PIL import Image, ImageDraw

if __package__:
    from .compare_search import RUNS, rows, summarize
    from .render_online_mission import BG, BLUE, GRID, LILAC, MUTED, PANEL, STAGES, TEAL, TEXT, text
    from .render_online_slam import FF, ROOT
else:
    from compare_search import RUNS, rows, summarize
    from render_online_mission import BG, BLUE, GRID, LILAC, MUTED, PANEL, STAGES, TEAL, TEXT, text
    from render_online_slam import FF, ROOT


VIDEOS = ROOT / "outputs/videos"
SIZE, FPS, EPS = (1920, 1080), 12, 1e-6
PHASE = {**STAGES, "panorama": "环视采集", "pano_wait": "等待环视结果", "pano_plan": "地图选点",
         "incremental": "边转边读图", "inc_wait": "等待判断", "inc_stop": "停转观察"}
TITLES = ("整圈环视    /    单向叉车", "增量读图    /    单向叉车", "增量读图    /    往复叉车")
COLORS = (BLUE, TEAL, LILAC)


class Lane:
    def __init__(self, tag, stack):
        self.run = run = summarize(tag)
        if (run["scene"] != "revisit" or not run["confirmed"]
                or not all(run["checks"][k] for k in ("initial_three_frames", "confirmed_three_frames",
                                                       "sync_ids", "sse_ids", "three_station_plan"))):
            raise ValueError(f"{tag} 缺少首站复核或调用记录不一致")
        self.lock = run["initial_ready"]["sim_s"]
        self.end = run["confirmed"]["sim_s"]
        folder = RUNS / tag
        self.sync = sorted(r["sim_time"] for r in rows(folder, "vision"))
        self.sse = sorted(r["sim_time"] for r in rows(folder, run["mode"])
                          if r["event"] in ("sample", "plan", "request"))
        self.frames = rows(folder, "frames")
        self.times = [f["sim_time"] for f in self.frames]
        # 同一物理 tick 既可能确认首站，也可能已切至第二站。
        self.last = next((i for i in range(bisect_right(self.times, self.end + EPS) - 1, -1, -1)
                          if self.frames[i]["step"] == 1), -1)
        if (not 0 < self.lock < self.end or self.last < 0 or self.end - self.times[self.last] > 1/FPS + EPS
                or any(f["frame"] != i or abs(f["sim_time"] - self.times[0] - i/FPS) > EPS
                       for i, f in enumerate(self.frames))):
            raise ValueError(f"{tag} 首站时间轴不连续")
        self.video = cv2.VideoCapture(str(VIDEOS / f"{tag}.mp4"))
        stack.callback(self.video.release)
        if (not self.video.isOpened() or self.video.get(cv2.CAP_PROP_FRAME_WIDTH) != 1920
                or self.video.get(cv2.CAP_PROP_FRAME_HEIGHT) != 1200
                or abs(self.video.get(cv2.CAP_PROP_FPS) - FPS) > EPS
                or self.video.get(cv2.CAP_PROP_FRAME_COUNT) != len(self.frames)):
            raise ValueError(f"{tag} 需要与原始帧记录匹配的 1920×1200、12 fps 合成视频")
        self.index = -1

    def advance(self, now):
        # 事件会落在两帧之间，复核时保留最后一个首站帧，不引入第二站动作。
        index = min(self.last, max(0, bisect_right(self.times, now + EPS) - 1))
        if index == self.index:
            return
        while self.index < index:
            if not self.video.grab():
                raise ValueError(f"{self.run['tag']} 视频在第 {self.index + 1} 帧中断")
            self.index += 1
        ok, frame = self.video.retrieve()
        if not ok:
            raise ValueError(f"{self.run['tag']} 无法解码第 {index} 帧")
        self.camera = crop(frame[98:578, 20:660], (604, 453))
        self.grid = crop(frame[152:726, 678:1266], (378, 369))

    def draw(self, image, slot, now):
        self.advance(now)
        t = min(now, self.end)
        done, locked = now + EPS >= self.end, now + EPS >= self.lock
        sync, sse = bisect_right(self.sync, t + EPS), bisect_right(self.sse, t + EPS)
        x, color = 28 + slot * 630, COLORS[slot]
        d = ImageDraw.Draw(image)
        d.rounded_rectangle((x, 100, x+6, 133), 3, color)
        text(d, x+18, 116, TITLES[slot], 25, TEXT, weight="Bold")
        phase = self.frames[self.index]["phase"]
        label = "复核通过 · 已定格" if done else PHASE.get(phase, "搜索中")
        d.rounded_rectangle((x+406, 96, x+604, 136), 8, "#dbf4ec" if done else PANEL)
        text(d, x+505, 116, label, 20, TEAL if done else color, "mm", "Bold")
        image.paste(self.camera, (x, 150))
        image.paste(self.grid, (x, 619))
        d.rectangle((x, 619, x+377, 987), outline=GRID)
        d.rounded_rectangle((x+392, 619, x+603, 987), 10, PANEL)
        n = x + 410
        text(d, n, 647, "首站用时", 18, MUTED)
        text(d, n, 683, f"{t:.2f} s", 34, color, weight="Bold")
        d.line((n, 712, x+585, 712), GRID, 2)
        text(d, n, 739, "累计请求", 18, MUTED)
        text(d, x+586, 739, f"{sync+sse} 次", 24, TEXT, "rm", "Bold")
        text(d, n, 771, f"同步 {sync}   /   SSE {sse}", 17, MUTED)
        d.line((n, 797, x+585, 797), GRID, 2)
        for i, (title, value, reached) in enumerate((
                ("三帧锁定", self.lock, locked), ("停车复核", self.end, done))):
            y = 826 + 85 * i
            d.ellipse((n, y-5, n+10, y+5), TEAL if reached else GRID)
            text(d, n+21, y, title, 18, MUTED)
            text(d, n+21, y+34, f"{value:.2f} s" if reached else "等待中", 24 if reached else 20,
                 TEAL if reached else MUTED, weight="Bold" if reached else "Medium")


def crop(bgr, size):
    pixels = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))


def template(instruction):
    image = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(image)
    text(d, 28, 40, "首站搜索对比", 34, TEXT, weight="Bold")
    d.line((267, 23, 267, 58), GRID, 2)
    text(d, 295, 40, instruction.partition("。")[0]+"。", 25, MUTED)
    d.line((28, 79, 1892, 79), GRID, 2)
    for x in (645, 1275):
        d.line((x, 97, x, 988), GRID, 1)
    text(d, 28, 1046, "在线地图", 19, TEXT, weight="Bold")
    for x, color, label in ((140, "#f9a635", "规划路径"), (287, TEAL, "实走轨迹")):
        d.line((x, 1046, x+29, 1046), color, 6)
        text(d, x+40, 1046, label, 19, MUTED)
    text(d, 1892, 1046, "同步请求含一次指令规划和视觉识别    /    SSE 按发起次数累计    /    复核通过后保留首站末帧",
         19, MUTED, "rm")
    return image


def compose(lanes):
    background = template(lanes[0].run["instruction"])
    start = lanes[0].times[0]
    end = max(l.end for l in lanes)
    for index in range(math.ceil((end - start) * FPS) + 1):
        now = min(start + index / FPS, end)
        image = background.copy()
        for i, lane in enumerate(lanes):
            lane.draw(image, i, now)
        d = ImageDraw.Draw(image)
        text(d, 1645, 40, "共同仿真时钟    /    1×", 21, MUTED, "rm")
        text(d, 1892, 40, f"{now:.2f} s", 32, BLUE, "rm", "Bold")
        d.rectangle((28, 1005, 1891, 1010), GRID)
        d.rectangle((28, 1005, 28+round(1863*now/end), 1010), BLUE)
        yield image
    for _ in range(2 * FPS - 1):
        yield image


def render(tags, name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("--name 仅接受不含扩展名的文件名")
    target = VIDEOS / f"{name}.mp4"
    if target.exists():
        raise FileExistsError(f"拒绝覆盖 {target}")
    cv2.setNumThreads(1)
    with ExitStack() as stack, TemporaryDirectory(dir=VIDEOS) as tmp:
        lanes = [Lane(tag, stack) for tag in tags]
        if ([(l.run["mode"], l.run["shuttle"]) for l in lanes] !=
                [("panorama", False), ("incremental", False), ("incremental", True)]
                or len({l.run["instruction"] for l in lanes}) != 1
                or any(abs(l.times[0]-lanes[0].times[0]) > EPS for l in lanes)):
            raise ValueError("请按 BASE INC SHUTTLE 顺序提供相同指令、起始时刻一致的三组数据")
        movie = Path(tmp) / target.name
        command = [FF, "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "1920x1080", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
                   "-preset", "veryfast", "-threads", "4", "-crf", "17", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", movie]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
            for image in compose(lanes):
                writer.stdin.write(image.tobytes())
        if writer.returncode:
            raise RuntimeError("合成对比视频失败")
        os.link(movie, target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", metavar="BASE")
    parser.add_argument("inc", metavar="INC")
    parser.add_argument("shuttle", metavar="SHUTTLE")
    parser.add_argument("--name", metavar="STEM")
    args = parser.parse_args()
    try:
        render((args.base, args.inc, args.shuttle), args.name or args.shuttle+"_comparison")
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
