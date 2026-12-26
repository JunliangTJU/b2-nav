"""Render a diagnostic P3 replay from audited video, live policy inputs and route events."""
import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from render_scene import ROOT, BG, PANEL, GRID, TEXT, MUTED, TEAL, AMBER, BLUE, floorplan, pixel, label

W, H = 1728, 972
FF = ROOT/'.runtime/media/bin/ffmpeg'
RED = '#ff8275'
IDLE = dict(wait_plan='等待全局路径', detour_brake='制动保持', detour_replan='重新规划',
            post_turn_scan='转向后复扫', path_alignment='对齐新路径', terminal_heading='调整到站朝向',
            finish='已到达', detour_wait_sensor='等待新观测')


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def text(d, x, y, msg, size=22, color=TEXT, right=False):
    label(d, x, y, msg, size, color, 'Medium', 'rm' if right else 'lm')


def timeline(events):
    titles = dict(planned='沿主通道出发', brake='制动，复查前方障碍', blocked='确认持续占道',
                  rerouted='保持目标，改走侧道', cleared='连续观测确认主道恢复', transient='短时受阻解除')
    series = [(0., '等待初始路径')]
    for event in events:
        name = event['event']
        if name == 'planned' and event['leg'] == 2:
            series.append((event['sim_time'], '沿主通道返回'))
        elif name in titles:
            series.append((event['sim_time'], titles[name]))
    return series


def panel(frame, control, depth):
    image = Image.new('RGB', (1280, 350), PANEL)
    d = ImageDraw.Draw(image)
    for x in (310, 772):
        d.line((x, 28, x, 322), GRID, width=2)
    text(d, 22, 35, '策略深度输入', 24)
    text(d, 282, 35, '128 × 96', 18, MUTED, True)
    text(d, 336, 35, '融合测距', 24)
    text(d, 746, 35, '36 扇区   /   0–5 m', 18, MUTED, True)
    text(d, 796, 35, '运动控制', 24)
    text(d, 1254, 35, 'PPO V3    /    2700', 19, TEAL, True)
    if control:
        a = (depth[control['depth_id']]*255).clip(0, 255).astype('uint8')
        image.paste(Image.fromarray(a).resize((256,192),Image.Resampling.NEAREST),(25,78))
        text(d, 25, 307, f"深度帧  {control['depth_frame']}", 18, MUTED)
        text(d, 281, 307, '近暗远亮', 18, MUTED, True)
        for y in (80, 148, 216):
            d.line((337, y, 741, y), GRID, 1)
        for i in range(36):
            distance = control['ranges'][(18-i)%36]
            x = 339 + i*11
            color = TEAL if abs(i-18) <= 4 else BLUE
            d.rectangle((x, 216-round(136*distance/5), x+7, 216), color)
        for x, name in [(362,'后'), (443,'左'), (541,'前'), (640,'右'), (722,'后')]:
            label(d, x, 240, name, 18, MUTED, 'Medium', 'mm')
        text(d, 337, 302, '局部目标   /   m', 19, MUTED)
        x, y = control['local_goal']
        text(d, 743, 302, f'({x:.2f}, {y:.2f})', 23, BLUE, True)
        source = f"策略样本 #{control['control_id']}"
        yield_text = f"让行分数  {control['yield_probability']:.3f}"
        request = control['requested_command']
    else:
        for x in (155, 540):
            label(d, x, 170, '当前帧无策略推理', 20, MUTED, 'Medium', 'mm')
        source = IDLE.get(frame['idle_reason'], '未调用策略')
        yield_text, request = '执行层控制', None
    text(d, 797, 93, '速度', 18, MUTED)
    text(d, 1096, 93, '线速度  m/s', 18, MUTED, True)
    text(d, 1253, 93, '角速度  rad/s', 18, MUTED, True)
    for y, name, data, color in ((141, '策略请求', request, BLUE), (191, '下发指令', frame['command'], TEAL),
                                 (241, '实际测量', frame['velocity'], TEXT)):
        text(d, 797, y, name, 21)
        for i, x in enumerate((1096, 1252)):
            text(d, x, y, f'{data[i]:+.3f}' if data is not None else '—', 23, color, True)
    text(d, 797, 302, source, 20, TEAL if control else AMBER)
    text(d, 1252, 302, yield_text, 20, MUTED, True)
    return image


def render(tag):
    base = ROOT/'outputs/runs/navigation'
    folder = base/(tag+'_sync')
    rec = json.loads((base/(tag+'.json')).read_text())
    for suffix in ('_detour_check', '_capture_check', '_replay'):
        if not json.loads((base/(tag+suffix+'.json')).read_text())['ok']:
            raise ValueError('Run must be audited first')
    controls = rows(base/(tag+'_ppo.jsonl'))
    frames = rows(folder/'frames.jsonl')
    depth = np.memmap(folder/'depth.f32', dtype='<f4', mode='r').reshape(-1,96,128)
    data = rec['detour']
    events = timeline(data['events'])
    stages = [t for t, _ in events]
    plans = data['plans']
    times = [p['sim_time'] for p in plans]
    start, end = (next(e['sim_time'] for e in data['events'] if e['event'] == k)
                  for k in ('blocked', 'cleared'))
    out = ROOT/'outputs/videos'/(tag+'_diagnostic.mp4')
    source = base/rec['capture']['video']
    reader = subprocess.Popen([FF, '-loglevel', 'error', '-nostdin', '-i', source, '-f', 'rawvideo',
                               '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    writer = subprocess.Popen([FF, '-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                               '-s',f'{W}x{H}','-r',str(rec['capture']['fps']),'-i','-','-an',
                               '-c:v','libx264','-preset','veryfast','-threads','4','-crf','18',
                               '-pix_fmt','yuv420p','-movflags','+faststart',out], stdin=subprocess.PIPE)
    scale = 3
    def loc(xy):
        x,y = pixel(xy)
        return x//scale, y//scale
    bg = floorplan(Path(rec['ppo']['map']))
    bg = bg.resize((bg.width//scale,bg.height//scale), Image.Resampling.LANCZOS)
    trail = []
    try:
        for f in frames:
            raw = reader.stdout.read(1280*480*3)
            rgb = Image.frombytes('RGB', (1280,480), raw)
            t = f['sim_time']
            control = None if f['control_id'] is None else controls[f['control_id']]
            canvas = Image.new('RGB',(W,H),BG)
            d = ImageDraw.Draw(canvas)
            d.rounded_rectangle((24,22,194,76),6,TEAL)
            text(d, 39, 47, 'P3   /   绕行', 26, BG)
            text(d, 218, 45, '主通道封闭与恢复', 32)
            text(d, 1304, 49, events[bisect_right(stages,t)-1][1], 27, AMBER, True)
            text(d, 1704, 49, f'仿真时间    {t:6.2f} s', 24, MUTED, True)
            canvas.paste(rgb, (24,96))
            canvas.paste(panel(f,control,depth), (24,598))
            route = bg.copy()
            m = ImageDraw.Draw(route)
            idx = bisect_right(times,t)-1
            if idx >= 0:
                path = plans[idx]
                m.line([loc(p) for p in path['points']], BLUE, width=8)
                x,y = loc(path['goal'])
                m.ellipse((x-10,y-10,x+10,y+10),TEXT,BG,2)
                label(m,x,y,'终',13,BG,'Bold','mm')
            if start <= t < end:
                for q in data['obstacles']:
                    x,y=loc(q)
                    m.ellipse((x-2,y-2,x+2,y+2),RED)
            if not trail or trail[-1][0]!=f['leg_id']:
                trail.append((f['leg_id'],[]))
            x,y=loc(f['pose'])
            trail[-1][1].append((x,y))
            for leg, line in trail:
                if len(line)>1:
                    m.line(line, TEAL if leg==f['leg_id'] else '#437e7c', width=3)
            a=f['pose'][2]
            m.polygon([(x+r*math.cos(a+b),y-r*math.sin(a+b)) for b,r in [(0,14),(2.35,10),(-2.35,10)]],AMBER)
            d.rectangle((1324,96,1704,947),PANEL)
            text(d,1344,130,'路径与观测',23)
            text(d,1683,130,'地图系',18,MUTED,True)
            canvas.paste(route.crop((10,0,382,route.height)),(1328,163))
            src = ('NavFn' if plans[idx]['source']=='NavFn' else '融合栅格 A*') if idx>=0 else '等待规划'
            text(d,1344,801,'当前规划',20,MUTED)
            text(d,1683,801,src,22,BLUE,True)
            for x,y,color,name in [(1344,856,BLUE,'规划路径'),(1535,856,TEAL,'里程计轨迹'),
                                   (1344,907,RED,'动态占据'),(1535,907,AMBER,'车头方向')]:
                d.rectangle((x,y-5,x+15,y+5),color)
                text(d,x+26,y,name,19)
            if f['frame_id'] == round((start+.8-frames[0]['sim_time'])*rec['capture']['fps']):
                canvas.save(out.with_suffix('.png'))
            writer.stdin.write(canvas.tobytes())
    finally:
        reader.stdout.close()
        writer.stdin.close()
        reader.wait()
        writer.wait()
    if reader.returncode or writer.returncode:
        raise RuntimeError('Video encoding or decoding failed')
    print(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag', type=str)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.tag):
        parser.error('Invalid tag')
    render(args.tag)
