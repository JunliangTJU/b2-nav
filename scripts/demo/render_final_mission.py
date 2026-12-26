#!/usr/bin/env python3
"""P5 全程同步视频。保留双视角原始画幅、仿真时序及每一帧。"""
import argparse
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

if __package__:
    from . import render_online_mission as online
    from .render_scene import font
else:
    import render_online_mission as online
    from render_scene import font

ROOT, RUNS = online.ROOT, online.RUNS
text, line, rows = online.text, online.line, online.rows
BG, GRID, TEXT, MUTED = online.BG, online.GRID, online.TEXT, online.MUTED
BLUE, TEAL, RED, AMBER = online.BLUE, online.TEAL, online.RED, online.AMBER
W, H = 1920, 1200
BADGES = {'revisit': 'Demo 1', 'detour': 'Demo 2'}
PICKS = {'revisit': ('选中蓝车', '锁定单箱', '同车复认'),
         'detour': ('载货托盘', '锁定叠箱', '空托盘')}
TRAFFIC = {'brake': ('制动让行', RED), 'blocked': ('持续封路', RED),
           'resume': ('复扫放行', TEAL), 'reopened': ('主道复通', TEAL)}


class Timeline:
    """Append only evidence already available at each captured time.

    The length of the recording sets the scale. Both the labels and their
    positions are committed incrementally, never by looking at future events.
    """
    def __init__(self, folder, info, frames):
        self.scene = info['scene']
        self.duration = frames[-1]['sim_time']
        self.track = Image.new('RGB', (W, H-1080), BG)
        d = ImageDraw.Draw(self.track)
        d.line((20, 0, 1900, 0), GRID, 2)
        text(d, 20, 23, '事件时间轴', 21, TEXT, weight='Bold')
        text(d, 1899, 24, f"仿真原速 1×   /   {info['fps']:g} fps   /   等待 VLM大脑 时暂停仿真，墙钟等待已压缩",
             18, MUTED, 'rm')
        self.events = rows(folder/'events.jsonl')
        self.paths = {r['path_id']: r for r in rows(folder/'paths.jsonl')}
        self.index = 0
        self.traffic = self.blocked = None
        self.right = [0, 0]
        self.marked = set()
        self.markers = []
        self.latest = ('空图启动', 0., BLUE)

    def x(self, t):
        return 28 + round(1864 * t/self.duration)

    def mark(self, stamp, label, color):
        if label in self.marked:
            return
        self.latest = (label, stamp, color)
        self.marked.add(label)
        x = self.x(stamp)
        msg = f'{label}  {stamp:.2f} s'
        width = math.ceil(font(17, 'Medium').getlength(msg))
        left = min(max(20, x-width//2), 1900-width)
        self.markers.append((x, color))
        # Dense observations stay visible as ticks and in the live event banner.
        # Place their captions on two independent lines, without covering peers.
        for lane in sorted((0, 1), key=self.right.__getitem__):
            pos = max(left, self.right[lane])
            if pos <= x+6 and pos+width <= 1900:
                self.right[lane] = pos+width+12
                text(ImageDraw.Draw(self.track), pos, 76+27*lane, msg, 17, color)
                break

    def observe(self, event):
        name, t = event['event'], event['sim_time']
        if name in TRAFFIC:
            self.traffic = event
            if name == 'blocked':
                self.blocked = event
            if name in ('resume', 'reopened'):
                self.blocked = None
            self.mark(t, *TRAFFIC[name])
        elif name == 'selected':
            self.mark(t, PICKS[self.scene][event['step']-1], BLUE)
        elif name == 'confirmed':
            self.mark(t, f"第{event['step']}站复核", TEAL)
        elif name == 'vision' and event['decision'] == 'NO_MATCH' and event['step'] == 1:
            self.mark(t, '未匹配', AMBER)
        elif name == 'accept':
            route = self.paths[event['path_id']]
            if route['sim_time'] > t + 1e-7:
                raise ValueError('路径发布晚于接纳事件')
            if route['source'] == 'live_detour_astar':
                self.mark(route['sim_time'], '栅格改道', AMBER)

    def detail(self, frame, route):
        t = frame['sim_time']
        e = self.traffic
        if e and e['event'] == 'brake':
            depth = e['depth_hits']
            return (f"初次命中   激光 {e['hit_count']-depth} 点   /   深度 {depth} 点"
                    f"    ·    已制动 {t-e['sim_time']:.2f} s")
        if e and e['event'] in ('resume','reopened') and t-e['sim_time'] < 5:
            proof = e['proof']
            return (f"复扫 {e['scan_time']:.2f} s    ·    畅通 {proof['clear_points']}/{proof['points']} 点"
                    f"    ·    激光 {proof['scan_clear']}    /    深度 {proof['depth_clear']}")
        old = self.blocked
        if old:
            goal = old['original_goal']
            if route and route['phase'] == 'approach' and route['path_id'] != old['old_path']:
                delta = math.dist(goal, route['goal'])
                source = '本局栅格 A*' if route['source'] == 'live_detour_astar' else route['source']
                return (f"旧路 #{old['old_path']}   →   {source} #{route['path_id']}    ·    "
                        f"{route['sim_time']:.2f} s 发布    ·    接近点偏差 {delta:.2f} m")
            return (f"旧路 #{old['old_path']} 受阻   /   {old['hit_count']} 个回波    ·    "
                    f"保留接近点 {online.xy(goal)} m")
        if route:
            return (f"{route['source']} #{route['path_id']}    ·    {route['sim_time']:.2f} s 发布"
                    f"    ·    本局地图 #{route['map_id']}    ·    终点 {online.xy(route['goal'])} m")
        return f"第 {frame['step']} 站    /    " + online.STAGES.get(frame['phase'], frame['phase'])

    def frame(self, frame):
        t = frame['sim_time']
        while self.index < len(self.events) and self.events[self.index]['sim_time'] <= t + 1.e-7:
            self.observe(self.events[self.index])
            self.index += 1
        route = online.record_at(self.paths, frame.get('path_id'), t)
        strip = self.track.copy()
        d = ImageDraw.Draw(strip)
        label, stamp, color = self.latest
        d.rounded_rectangle((153, 6, 393, 41), 6, online.PANEL)
        text(d, 273, 23, f"{label}   {stamp:.2f} s", 19, color, 'mm', 'Bold')
        line(d, 423, 23, self.detail(frame, route), 830, 19, TEXT)
        x = self.x(t)
        d.line((28, 53, 1892, 53), GRID, 5)
        d.line((28, 53, x, 53), BLUE, 5)
        for a, c in self.markers:
            d.ellipse((a-7, 46, a+7, 60), c, BG, 2)
        d.ellipse((x-8, 45, x+8, 61), BG, BLUE, 4)
        return strip


def compose(stream, folder, info, frames):
    timeline = Timeline(folder, info, frames)
    display = dict(info, presentation_title=BADGES[info['scene']])
    with online.final_presentation():
        for f, original in zip(frames, online.compose(stream, folder, display, frames), strict=True):
            if original.size != (1920, 1080):
                raise ValueError('同步画幅与预期不符')
            canvas = Image.new('RGB', (W, H), BG)
            canvas.paste(original, (0, 0))
            canvas.paste(timeline.frame(f), (0, 1080))
            yield canvas


def render(tag, name=None):
    folder = RUNS/tag
    info = json.loads((folder/'result.json').read_text())
    frames = rows(folder/'frames.jsonl')
    if info['tag'] != tag or not frames or len(frames) != info['frames']:
        raise ValueError('录像标签或帧数与记录不符')
    if any(abs((f['sim_time']-frames[0]['sim_time'])*info['fps']-i) > 1e-5
           for i, f in enumerate(frames)):
        raise ValueError('仿真时刻与原速时间轴不符')
    dest = ROOT/'outputs/videos'
    dest.mkdir(parents=True, exist_ok=True)
    files = [dest / ((name or tag) + ext) for ext in ('.mp4', '.png')]
    if any(f.exists() for f in files):
        raise FileExistsError('保留已有视频和图片，请用 --name 指定新文件名')
    with TemporaryDirectory(dir=dest) as tmp:
        target = Path(tmp)/files[0].name
        online.encode(folder/'raw.mp4', target, info['fps'],
                      lambda stream: compose(stream, folder, info, frames), size=(W, H))
        for file in files:
            file.hardlink_to(Path(tmp)/file.name)
    print(*files, sep='\n')


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('tag')
    parser.add_argument('--name', help='另存文件名，不带扩展名')
    args = parser.parse_args()
    if any(not re.fullmatch('[a-zA-Z0-9_-]+', item) for item in (args.tag, args.name or args.tag)):
        parser.error('无效的录像标签或文件名')
    return args


if __name__ == '__main__':
    args = arguments(__doc__)
    render(args.tag, args.name)
