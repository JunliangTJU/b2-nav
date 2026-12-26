#!/usr/bin/env python3
"""Demo 1 环视实验的原速视频、逐圈故事板和双视角解码核对。"""
from bisect import bisect_right
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageOps

if __package__:
    from . import render_final_mission as p5
    from .check_final_sync import compare_media
else:
    import render_final_mission as p5
    from check_final_sync import compare_media

online = p5.online
rows, text, line, font = p5.rows, p5.text, p5.line, p5.font
BG, PANEL, GRID, SKY = online.BG, online.PANEL, online.GRID, online.SKY
TEXT, MUTED, BLUE, TEAL, RED, AMBER = p5.TEXT, p5.MUTED, p5.BLUE, p5.TEAL, p5.RED, p5.AMBER
PHASES = dict(panorama='旋转采集与识别', pano_wait='等待环视结果', pano_plan='读图选择观察点')
EPS = 1.e-7


def read_stream(folder):
    """Bind every image reference to this run and verify the actual bytes."""
    src = folder/'panorama.jsonl'
    records = rows(src) if src.exists() else []
    previous = 0.
    for r in records:
        if not math.isfinite(r['sim_time']) or r['sim_time'] < previous:
            raise ValueError('环视采样与返回事件时序异常')
        previous = r['sim_time']
        if r['event'] in ('sample','reply','plan','choice'):
            rel = Path(r['image'])
            path = (folder/rel).resolve()
            semantic = folder.parents[1]/'navigation'/f'{folder.name}_semantic'
            if (rel.is_absolute() or path.parent not in (folder,semantic) or
                    (folder/rel).is_symlink() or
                    not path.is_file() or sha256(path.read_bytes()).hexdigest() != r['image_sha256']):
                raise ValueError('环视原图与本局日志不符')
            r['_image'] = path
    return records


@lru_cache(maxsize=60)
def tile(path, width, height):
    with Image.open(path) as source:
        return ImageOps.pad(source.convert('RGB'), (width, height), Image.Resampling.LANCZOS, color=PANEL)


def wrapped(draw, x, y, string, width, size, color, count=2):
    """Wrap Chinese observations in a fixed slot, with explicit ellipsis on overflow."""
    face = font(size, 'Medium')
    rest = ' '.join(str(string).split())
    for i in range(count):
        if not rest:
            break
        n = min(len(rest), width)
        while n and face.getlength(rest[:n]) > width:
            n -= 1
        if i == count-1 and n < len(rest):
            text(draw, x, y, rest[:max(0,n-1)]+'…', size, color)
            break
        text(draw, x, y, rest[:n], size, color)
        rest = rest[n:].strip()
        y += size+8


def transport(r):
    wall = f"{r['wall_s']:.2f} s"
    if r.get('transport') == 'sse':
        first = r.get('first_content_s')
        prefix = f"首段 {first:.2f} s    /    " if first is not None else ''
        return prefix + f"SSE {r['chunks']} 段    /    共 {wall}"
    if r.get('transport') == 'json':
        return f"JSON 返回    /    {wall}"
    return '请求耗时 ' + wall


def selected(choice):
    return next(p['xy'] for p in choice['candidates'] if p['id'] == choice['point_id'])


def selection_label(choice):
    return (f"选点 P{choice['point_id']}    {online.xy(selected(choice))} m"
            f"    /    地图朝向 {choice['yaw_deg']:+.1f}°")


@dataclass
class Sweep:
    number: int
    start: dict
    samples: dict = field(default_factory=dict)
    replies: dict = field(default_factory=dict)
    circle: dict = None
    plan: dict = None
    choice: dict = None
    error: dict = None
    invalidated: dict = None

    def accept(self, r):
        kind = r['event']
        if kind in ('sample', 'reply'):
            idx = r['id']
            target = self.samples if kind == 'sample' else self.replies
            retry = kind == 'sample' and r.get('attempt',1)>1
            if idx not in range(1, 9) or (idx in target and not retry):
                raise ValueError('视角编号重复或无效')
            if kind == 'reply' and (idx not in self.samples or any(
                    r[k] != self.samples[idx][k] for k in ('frame','image','image_sha256'))):
                raise ValueError('环视回复与发出的图像不对应')
            target[idx] = r
            if retry:
                self.error = None
        elif kind in ('plan', 'circle', 'choice', 'error','invalidated'):
            if kind == 'plan':
                self.error = None
            if kind == 'choice':
                if (not self.plan or r['image_sha256'] != self.plan['image_sha256'] or
                        r['candidates'] != self.plan['candidates'] or
                        r['point_id'] not in [p['id'] for p in self.plan['candidates']]):
                    raise ValueError('所选观察点与读图请求不符')
            setattr(self, kind, r)

    def status(self):
        return (f"第 {self.number} 圈    /    已采集 {len(self.samples)} 个视角"
                f"    /    已返回 {len(self.replies)}    /    在途 {len(self.samples)-len(self.replies)}")


def draw_inputs(image, sweep):
    """Only completed captures and replies are present in sweep at this time."""
    d = ImageDraw.Draw(image)
    if sweep.plan:
        image.paste(tile(sweep.plan['_image'], 512, 288), (1336, 150))
        msg = selection_label(sweep.choice) if sweep.choice else (
            f"已发送地图 #{sweep.plan['map_id']} 与 {len(sweep.samples)} 个视角    /    等待选点")
        line(d, 1304, 460, msg, 574, 19, TEAL if sweep.choice else BLUE)
        return
    for i in range(8):
        x, y = 1305 + (i%4)*145, 158 + (i//4)*144
        src = sweep.samples.get(i+1)
        if src:
            image.paste(tile(src['_image'], 136, 102), (x, y))
            ok = (i+1) in sweep.replies
            color = TEAL if ok else AMBER
            d.rectangle((x, y, x+135, y+101), outline=color, width=3)
            caption = f"V{i+1}  {src['yaw_deg']:+.0f}°  " + ('已回' if ok else '在途')
            text(d, x+68, y+120, caption, 16, color, 'mm')
        else:
            d.rounded_rectangle((x, y, x+135, y+101), 5, PANEL)
            text(d, x+68, y+50, f"V{i+1}   待采集", 17, MUTED, 'mm')
    line(d, 1305, 460, sweep.status(), 575, 18, BLUE)


def draw_reply(image, sweep):
    # Use the blank policy input area only when the recorded controller is idle.
    d = ImageDraw.Draw(image)
    d.rectangle((1302, 550, 1880, 835), BG)
    d.rounded_rectangle((1305, 561, 1878, 820), 8, PANEL)
    if sweep.error:
        text(d, 1324, 596, '环视请求未完成', 22, RED)
        wrapped(d, 1324, 657, sweep.error.get('reason') or '未取得有效结果', 530, 20, TEXT, 4)
    elif sweep.plan:
        plan = sweep.plan
        text(d, 1324, 594, f"读图请求 #{plan['seq']}    /    观察点与朝向", 21, BLUE, weight='Bold')
        text(d, 1324, 632, f"地图 #{plan['map_id']}    /    {len(plan['candidates'])} 个候选点"
             f"    /    {plan['sim_time']:.2f} s 发出", 19, MUTED)
        choice = sweep.choice
        if choice:
            text(d, 1324, 670, transport(choice), 18, TEAL)
            wrapped(d, 1324, 720, choice['reason'], 533, 20, TEXT, 3)
        else:
            text(d, 1324, 718, '正在读图，等待返回观察位置与地图朝向', 20, AMBER)
    elif sweep.replies:
        r = next(reversed(sweep.replies.values()))
        text(d, 1324, 594, f"环视请求 #{r['seq']} 返回    /    V{r['id']}    /    相机帧 {r['frame']}", 21, BLUE, weight='Bold')
        text(d, 1324, 633, transport(r), 18, MUTED)
        text(d, 1324, 674, f"蓝车 {r['carts']}    /    叉车 {r['forklifts']}    /    地图朝向 {r['yaw_deg']:+.1f}°", 20, TEAL)
        wrapped(d, 1324, 720, r['summary'], 533, 20, TEXT, 3)
    else:
        text(d, 1592, 653, '环视采集与图像推理并行', 24, BLUE, 'mm', 'Bold')
        text(d, 1592, 710, '等待首个视角的识别结果', 20, MUTED, 'mm')


class PanoramaTimeline(p5.Timeline):
    def __init__(self, folder, info, frames):
        super().__init__(folder, info, frames)
        self.normal = rows(folder/'vision.jsonl')
        self.times = [r.get('sim_time_end', r['sim_time']) for r in self.normal]
        self.stream = read_stream(folder)
        self.events = sorted(self.events + [dict(r, _stream=True) for r in self.stream],
                             key=lambda r:r['sim_time'])
        self.sweeps = {}
        self.current = None
        self.sent = 0
        self.rejected = None
        self.angle = 0.
        self.prev_yaw = None
        d = ImageDraw.Draw(self.track)
        d.rectangle((1240, 4, 1919, 43), BG)
        text(d, 1899, 24, f"仿真原速 1×   /   {info['fps']:g} fps   /   环视并行推理，同步请求的墙钟等待已压缩",
             18, MUTED, 'rm')

    def observe(self, event):
        if not event.get('_stream'):
            return super().observe(event)
        kind, number, t = event['event'], event['sweep'], event['sim_time']
        if kind == 'start':
            self.current = self.sweeps[number] = Sweep(number, event)
            self.prev_yaw = event['pose'][2] if event.get('pose') else None
            self.angle = 0.
            self.mark(t, f'环视 {number}', BLUE)
        s = self.sweeps[number]
        s.accept(event)
        self.sent += kind in ('sample', 'plan')
        if kind == 'reply' and len(s.replies) == 1:
            self.mark(t, '首个返回', TEAL)
        if kind == 'circle':
            self.mark(t, '环视完成', TEAL)
        if kind == 'choice':
            self.mark(t, f"选点 P{event['point_id']}", BLUE)
        if kind == 'invalidated':
            self.rejected = event
            self.mark(t, '选点撤销', RED)
        if kind == 'error':
            self.mark(t, '请求异常', RED)

    def active(self, t):
        s = self.current
        if not s:
            return False
        i = bisect_right(self.times, t+EPS)
        return not (i and self.times[i-1] > s.start['sim_time']+EPS)

    def detail(self, frame, route):
        if self.rejected and frame['sim_time']-self.rejected['sim_time'] < 2.:
            return f"上次选点撤销    /    {self.rejected['reason']}"
        if self.active(frame['sim_time']):
            s = self.current
            if s.error:
                return s.error.get('reason') or '环视中断'
            if s.choice:
                note = f"    /    {route['source']} #{route['path_id']}" if route else ''
                return selection_label(s.choice)+note
            if s.plan:
                return f"读图选点在途    /    地图 #{s.plan['map_id']}    /    {len(s.plan['candidates'])} 个候选点"
            return f"累计转角 {abs(self.angle):.1f}°    /    "+s.status()
        return super().detail(frame, route)

    def overlay(self, canvas, f):
        t = f['sim_time']
        if self.current and not self.current.circle and f.get('map_pose'):
            yaw = f['map_pose'][2]
            if self.prev_yaw is not None:
                self.angle += math.degrees(math.remainder(yaw-self.prev_yaw, math.tau))
            self.prev_yaw = yaw
        strip = self.frame(f)
        image = Image.new('RGB', (p5.W,p5.H), BG)
        image.paste(canvas, (0,0))
        image.paste(strip, (0,1080))
        d = ImageDraw.Draw(image)
        active = self.active(t)
        d.rectangle((1336, 53, 1603, 91), BG)
        label = '环视与推理并行' if f['phase'] in PHASES else '同步请求时仿真暂停'
        text(d, 1567, 72, label, 18, MUTED, 'rm')
        if f['phase'] in PHASES:
            d.rectangle((815, 53, 1072, 91), BG)
            text(d, 836, 72, PHASES[f['phase']], 21, BLUE)
        n = bisect_right(self.times, t+EPS)
        d.rectangle((1450, 106, 1889, 148), BG)
        text(d, 1879, 129, f"共请求 {self.sent+n} 次    /    环视 {self.sent} 次    /    同步 {n} 次", 18, MUTED, 'rm')
        if active:
            d.rectangle((1290, 149, 1894, 479), BG)
            draw_inputs(image, self.current)
            if f.get('control_id') is None:
                draw_reply(image, self.current)
        return image


def compose(stream, folder, info, frames):
    timeline = PanoramaTimeline(folder, info, frames)
    display = dict(info, presentation_title='环视实验')
    with online.final_presentation():
        for frame, canvas in zip(frames, online.compose(stream,folder,display,frames), strict=True):
            yield timeline.overlay(canvas,frame)


def sweep_sheet(canvas, top, s):
    """One row per sweep, with the unmodified board actually sent for planning."""
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((32, top, 1246, top+1153), 12, BG, GRID, 2)
    d.rounded_rectangle((1264, top, 2160, top+1153), 12, BG, GRID, 2)
    text(d, 62, top+42, f"第 {s.number} 圈    /    地图与车载视角", 28, weight='Bold')
    subtitle = f"{s.start['sim_time']:.2f} s 开始"
    if s.circle:
        subtitle += f"    ·    {s.circle['sim_time']:.2f} s 完成    ·    转动 {s.circle['progress_deg']:.1f}°"
    text(d, 1214, top+44, subtitle, 21, MUTED, 'rm')
    if s.plan:
        p = s.plan
        canvas.paste(tile(p['_image'], 1152, 648), (62, top+83))
        label = (f"读图请求 #{p['seq']}    /    地图 #{p['map_id']}    /    "
                 f"{len(p['candidates'])} 个候选点    /    {p['sim_time']:.2f} s 发出")
        text(d, 62, top+762, label, 21, MUTED)
    else:
        d.rounded_rectangle((62, top+83, 1214, top+731), 10, PANEL)
        text(d, 638, top+398, '本圈未形成读图请求', 27, MUTED, 'mm')
    d.rounded_rectangle((62, top+804, 1215, top+1125), 10, PANEL)
    if s.choice:
        c = s.choice
        text(d, 83, top+849, selection_label(c), 28, BLUE, weight='Bold')
        text(d, 83, top+899, f"{c['sim_time']:.2f} s 返回    /    " + transport(c), 21, MUTED)
        wrapped(d, 83, top+951, c['reason'], 1105, 22, TEXT, 4)
        if s.invalidated:
            msg = f"{s.invalidated['sim_time']:.2f} s 撤销选点    /    {s.invalidated['reason']}"
            line(d, 83, top+1092, msg, 1095, 22, RED)
    else:
        text(d, 83, top+849, '未获得可用观察点', 27, AMBER)
        if s.error:
            line(d, 83, top+899, s.error['reason'], 1095, 22, RED)
    text(d, 1287, top+42, 'VLM大脑    /    逐视角返回', 26, weight='Bold')
    text(d, 2136, top+43, f"{len(s.replies)} / {len(s.samples)}", 24, TEAL, 'rm')
    for n in range(1, 9):
        y = top+77+133*(n-1)
        d.line((1287, y, 2137, y), GRID)
        sample, reply = s.samples.get(n), s.replies.get(n)
        if not sample:
            text(d, 1288, y+66, f"V{n}   未采集", 21, MUTED)
            continue
        canvas.paste(tile(sample['_image'],144,108), (1288,y+12))
        note = (f"V{n}    /    请求 #{sample['seq']}    /    帧 {sample['frame']}"
                f"    /    {sample['yaw_deg']:+.1f}°")
        text(d, 1450, y+24, note, 19, BLUE)
        if not reply:
            text(d, 1450, y+69, '未取得有效回复', 19, AMBER)
            continue
        text(d, 2136, y+24, f"蓝车 {reply['carts']}    叉车 {reply['forklifts']}", 19, TEAL, 'rm')
        msg = f"{sample['capture_s']:.2f} → {reply['sim_time']:.2f} s    /    " + transport(reply)
        line(d, 1450, y+54, msg, 684, 17, MUTED)
        wrapped(d, 1450, y+84, reply['summary'], 685, 18, TEXT, 2)


def storyboard(folder, info):
    records = read_stream(folder)
    sweeps = {}
    for r in records:
        if r['event'] == 'start':
            sweeps[r['sweep']] = Sweep(r['sweep'],r)
        sweeps[r['sweep']].accept(r)
    height = 390 + 1180*len(sweeps)
    canvas = Image.new('RGB', (2192,height), BG)
    d = ImageDraw.Draw(canvas)
    n = len(rows(folder/'vision.jsonl'))
    count = sum(r['event'] in ('sample','plan') for r in records)
    text(d, 32, 52, 'JetBot    /    环视与下一观察点选择', 38, weight='Bold')
    text(d, 2158, 53, f"VLM大脑    /    共请求 {n+count} 次    ·    环视与选点 {count} 次    ·    同步请求 {n} 次",
         23, BLUE, 'rm')
    line(d, 33, 116, info['instruction'], 2125, 26, TEXT)
    text(d, 33, 167, '地图和视角拼图为本局实际请求图。采集和返回时刻采用仿真时间，首段和请求耗时采用墙钟时间。朝向均为地图绝对角。', 21, MUTED)
    for i, s in enumerate(sweeps.values()):
        sweep_sheet(canvas, 206+i*1180, s)
    d.rounded_rectangle((32,height-169,2160,height-65), 10, PANEL)
    confirmed = {r['step']: r['sim_time'] for r in rows(folder/'events.jsonl') if r['event']=='confirmed'}
    text(d, 55, height-119, f"停车复核    {len(confirmed)} / 3", 26, TEAL if len(confirmed)==3 else AMBER)
    for j, label in enumerate(online.STATIONS['revisit'],1):
        stamp = f"{confirmed[j]:.2f} s" if j in confirmed else '未完成'
        text(d, 415+(j-1)*465, height-119, f"{j}    {label}    {stamp}", 22, TEXT)
    text(d, 2133, height-119, f"仿真 {info['sim_seconds']:.2f} s", 23, BLUE, 'rm')
    reason = '未触发环视' if not records else info.get('reason','')
    line(d, 33, height-33, reason or '本局结束', 1380, 19, MUTED)
    text(d, 2159, height-33, folder.name, 19, MUTED, 'rm')
    return canvas


def decode_check(folder, video, frames):
    controls = {r['control_id']: r for r in rows(folder/'controls.jsonl')}
    depths = (np.memmap(folder/'depth.f32', dtype='<f4', mode='r').reshape(-1,96,128)
              if controls else [])
    trace = [dict(depth_id=controls[f['control_id']]['depth_id'] if f['control_id'] is not None else None)
             for f in frames]
    raw, output, results = compare_media(folder, video, trace, depths)
    if (output['width'],output['height']) != (p5.W,p5.H):
        raise ValueError('解码画幅不符')
    output['file'] = '../../../videos/'+video.name
    return dict(tag=folder.name, ok=True, raw=raw, video=output, **results)


def render(tag, name=None):
    folder = p5.RUNS/tag
    info = json.loads((folder/'result.json').read_text())
    frames = rows(folder/'frames.jsonl')
    if (info['tag'] != tag or info['scene'] != 'revisit' or not frames or info['frames'] != len(frames)
        or any(abs((f['sim_time']-frames[0]['sim_time'])*info['fps']-i) > 1.e-5 for i,f in enumerate(frames))):
        raise ValueError('录像时钟、标签或帧数不符')
    dest = p5.ROOT/'outputs/videos'
    dest.mkdir(parents=True, exist_ok=True)
    files = [dest/((name or tag)+s) for s in ('.mp4','.png','_storyboard.png','_decode.json')]
    if any(path.exists() for path in files):
        raise FileExistsError('保留已有实验，请用 --name 另存')
    with TemporaryDirectory(dir=dest) as tmp, online.final_presentation():
        movie, _, board, audit = [Path(tmp)/f.name for f in files]
        storyboard(folder, info).save(board)
        online.encode(folder/'raw.mp4',movie,info['fps'],
                      lambda stream: compose(stream,folder,info,frames),size=(p5.W,p5.H))
        checks = decode_check(folder,movie,frames)
        audit.write_text(json.dumps(checks, indent=2, ensure_ascii=False)+'\n')
        for f in files:
            f.hardlink_to(Path(tmp)/f.name)
    print(*files,sep='\n')


if __name__ == '__main__':
    args = p5.arguments(__doc__)
    render(args.tag,args.name)
