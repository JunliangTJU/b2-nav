"""Synchronize U2/U3 footage with the maps, controls and observations from the same run."""
import argparse
from bisect import bisect_right
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from .render_online_slam import (BG, PANEL, GRID, TEXT, MUTED, TEAL, BLUE, AMBER,
                                    FREE, WALL, UNKNOWN, View, rows, text, cameras, encode)
    from .render_scene import font
else:
    from render_online_slam import (BG, PANEL, GRID, TEXT, MUTED, TEAL, BLUE, AMBER,
                                    FREE, WALL, UNKNOWN, View, rows, text, cameras, encode)
    from render_scene import font

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'outputs/runs/slam'
PINK, RED, LILAC = '#ff9fd8', '#ff907e', '#c9b7ff'
PHASES = dict(scan='初始扫描', outbound='驶向短程目标', inbound='返回起点', stop='停车',
              finish='任务完成', search='探索新视点', observe='观察与判断', approach='接近目标',
              verify='停车复核', failed='任务未完成', turn='转向观察', wait='等待观测')
MODES = dict(path_alignment='对齐路径', terminal_heading='调整朝向', stop='停车', ppo='策略跟踪')
BLOCKS = dict(obstacle='障碍制动', laser='等待激光', close_laser='近障制动', depth='等待深度',
              localization='等待定位', path='等待路径', planning='等待规划', footprint='检查足迹',
              test_expired='路径撤销测试', path_changed='路线失效', space='等待可行区域')
REASONS = dict(INSUFFICIENT_DEPTH='深度不足', INVALID_HEIGHT='高度异常',
               INSUFFICIENT_APPEARANCE='外观证据不足', NO_FORKLIFT_EVIDENCE='缺少叉车证据',
               NOT_BESIDE_FORKLIFT='与叉车间距不符', AMBIGUOUS='需换视点消歧',
               POSITION_MISMATCH='位置不符', APPEARANCE_MISMATCH='外观不符')


@lru_cache(512)
def fit(msg, width, size):
    """Keep long explanations within their own column."""
    while size > 16 and font(size, 'Medium').getlength(msg) > width:
        size -= 1
    if font(size, 'Medium').getlength(msg) > width:
        while msg and font(size, 'Medium').getlength(msg + '…') > width:
            msg = msg[:-1]
        msg += '…'
    return msg, size


def line(d, x, y, msg, width, size=22, color=TEXT):
    value, size = fit(str(msg), width, size)
    text(d, x, y, value, size, color)


def xy(point):
    return f'({point[0]:.2f}, {point[1]:.2f})' if point is not None else '—'


def marker(d, center, kind):
    u, v = center
    if kind == 'goal':
        d.ellipse((u-12, v-12, u+12, v+12), BG, AMBER, 3)
        d.ellipse((u-4, v-4, u+4, v+4), AMBER)
    elif kind == 'target':
        d.polygon(((u, v-13), (u+13, v), (u, v+13), (u-13, v)), PINK, BG, 2)
    elif kind == 'candidate':
        d.ellipse((u-7, v-7, u+7, v+7), BG, LILAC, 3)
    elif kind == 'start':
        d.rectangle((u-8, v-8, u+8, v+8), TEAL, BG, 2)


def planned(view, background, route, trail, frame, hits, mini=False):
    tile = background.copy()
    d = ImageDraw.Draw(tile)
    if hits is not None and not mini:
        for hit in hits:
            x, y = view.point(hit)
            d.ellipse((x-2, y-2, x+2, y+2), RED)
    if route:
        path = list(map(view.point, route['path']))
        if len(path) > 1:
            d.line(path, BG, 6 if mini else 13, joint='curve')
            d.line(path, AMBER, 4 if mini else 10, joint='curve')
    if len(trail) > 1:
        points = list(map(view.point, trail))
        d.line(points, BG, 3 if mini else 6)
        d.line(points, TEAL, 2 if mini else 4)
    if not mini:
        for pt in frame.get('candidates') or []:
            marker(d, view.point(pt), 'candidate')
        if trail:
            marker(d, view.point(trail[0]), 'start')
        for key in ('goal', 'target'):
            if frame.get(key) is not None:
                marker(d, view.point(frame[key]), key)
    return view.annotate(tile, [], frame['map_pose'], mini=mini)


class LiveMap:
    """Expand the viewport only as new plans or robot positions become available."""
    def __init__(self):
        self.version = self.view = self.full = None
        self.meta = self.grid = None
        self.center, self.scale = (2., 0.), 72
        self.trail = []
        self.extent = np.array([[0., 0.], [0., 0.]])

    def update(self, folder, frame, meta, route):
        if meta is not None and meta['map_id'] != self.version:
            if abs(meta['origin'][2]) > 1e-6:
                raise ValueError('Expected axis-aligned occupancy grid')
            self.version, self.meta = meta['map_id'], meta
            self.grid = np.load(folder / meta['file'], allow_pickle=False)
            self.view = self.full = None
        pose = frame['map_pose']
        if pose is not None and (not self.trail or math.dist(pose[:2], self.trail[-1]) > .01):
            self.trail.append(pose[:2])
            self.extent[0] = np.minimum(self.extent[0], pose[:2])
            self.extent[1] = np.maximum(self.extent[1], pose[:2])
        # Keep the whole travelled route and the active objective visible.
        focus = list(self.extent) + [p[:2] for p in (frame.get('goal'), frame.get('target')) if p is not None]
        if route:
            focus.extend(p[:2] for p in route['path'])
        focus.extend(p[:2] for p in frame.get('candidates') or [])
        if np.max(np.abs(np.asarray(focus) - self.center)) * self.scale > 261:
            lo, hi = np.min(focus, axis=0), np.max(focus, axis=0)
            self.center = (lo + hi) / 2.
            self.scale = min(self.scale, 490 / max(hi-lo))
            self.view = None

    def tile(self, frame, route, hits, mini=False):
        r = self.meta['resolution'] if self.meta else .05
        origin = self.meta['origin'] if self.meta else (0., 0.)
        if mini:
            if self.full is None:
                if self.grid is not None:
                    h, w = self.grid.shape
                    center = (origin[0]+w*r/2, origin[1]+h*r/2)
                    scale = min(277/(h*r), 259/(w*r))
                else:
                    center, scale = (0., 0.), 10.
                view = View((293, 275), center, scale)
                self.full = view, view.background(self.grid, origin, r)
            return planned(*self.full, route, self.trail, frame, None, True)
        if self.view is None:
            view = View((592, 588), self.center, self.scale)
            self.view = view, view.background(self.grid, origin, r, lattice=True)
        tile = planned(*self.view, route, self.trail, frame, hits)
        if frame['map_pose'] is None:
            draw = ImageDraw.Draw(tile)
            draw.rounded_rectangle((183, 265, 409, 323), 7, PANEL)
            text(draw, 296, 294, '等待地图与定位', 25, MUTED, 'mm')
        return tile


def static_layout(info):
    image = Image.new('RGB', (1920, 1080), BG)
    d = ImageDraw.Draw(image)
    u3 = info['task'] == 'u3'
    d.rounded_rectangle((20, 19, 193, 68), 8, TEAL)
    text(d, 106, 43, 'U3    /    找车' if u3 else 'U2    /    往返', 24, BG, 'mm', 'Bold')
    if u3 and info.get('args',{}).get('omit_target'):
        d.rounded_rectangle((20, 19, 193, 68), 8, AMBER)
        text(d, 106, 43, 'U3  /  缺失对照', 21, BG, 'mm', 'Bold')
    title = info.get('instruction') or '从已知空地中选择短程目标，停车后返回起点。'
    line(d, 219, 42, title, 1080, 31)
    if u3:
        text(d, 1250, 43, '云端等待期间仿真暂停', 19, MUTED, 'rm')
    text(d, 1652, 43, '仿真时间', 21, MUTED)
    for box in [(676, 88, 1267, 1059), (1284, 88, 1899, 451), (1284, 468, 1899, 1059)]:
        d.rectangle(box, PANEL)
    text(d, 698, 119, '在线地图', 25, weight='Bold')
    text(d, 1246, 119, '起始朝向向上    /    网格 1 m', 19, MUTED, 'rm')
    for i, (name, c) in enumerate([('未知', UNKNOWN), ('空闲', FREE), ('占据', WALL), ('激光', RED)]):
        x = 704 + i*141
        d.rounded_rectangle((x, 757, x+17, 774), 3, c, MUTED if c == UNKNOWN else None)
        text(d, x+30, 765, name, 19)
    for i, (name, c) in enumerate([('规划', AMBER), ('实走', TEAL)]):
        x = 701 + i*141
        d.line((x, 805, x+22, 805), c, 5)
        text(d, x+33, 804, name, 19)
    for i, (kind, name) in enumerate([('candidate', '候选点'), ('goal', '目的地')]):
        x = 994 + i*141
        marker(d, (x, 805), kind)
        text(d, x+22, 804, name, 19)
    d.line((698, 835, 1246, 835), GRID, 2)
    text(d, 698, 869, '探索决策' if u3 else '目标选择', 24, weight='Bold')
    if u3:
        marker(d, (710, 954), 'target')
        text(d, 735, 954, '视觉定位  /  m', 19, MUTED)
    else:
        text(d, 698, 954, '目的地  /  m', 19, MUTED)
    text(d, 698, 994, '机器人位置  /  m', 19, MUTED)
    text(d, 698, 1032, '轮式里程', 19, MUTED)
    text(d, 1047, 1032, '已知面积', 19, MUTED)
    if not u3:
        text(d, 1305, 119, '本局全图', 25, weight='Bold')
        text(d, 1877, 119, '短程测试未调用VLM API', 19, MUTED, 'rm')
        for i, label in enumerate(['地图分辨率', '当前候选点', '目的地直线距离', '路径长度']):
            text(d, 1620, 171+i*62, label, 18, MUTED)
    text(d, 1305, 501, 'PPO V3', 26, weight='Bold')
    text(d, 1424, 502, '第 2700 轮    /    时序让行', 19, MUTED)
    text(d, 1306, 551, '深度输入    128 × 96', 19, MUTED)
    text(d, 1580, 551, '融合测距    36 扇区', 19, MUTED)
    text(d, 1878, 551, '0–5 m', 18, MUTED, 'rm')
    d.line((1306, 834, 1877, 834), GRID, 2)
    text(d, 1306, 864, '运动控制', 22)
    text(d, 1682, 865, '线速度   m/s', 18, MUTED, 'rm')
    text(d, 1877, 865, '角速度   rad/s', 18, MUTED, 'rm')
    for y, title in ((903, '策略请求'), (941, '实际下发'), (979, '速度测量')):
        text(d, 1306, y, title, 20, MUTED)
    d.line((1306, 1005, 1877, 1005), GRID)
    return image


def policy_panel(image, frame, c, depths):
    d = ImageDraw.Draw(image)
    if c is not None:
        text(d, 1878, 501, f"推理 #{c['control_id']}", 20, TEAL, 'rm')
        pixels = (depths[c['depth_id']] * 255).clip(0, 255).astype('uint8')
        image.paste(Image.fromarray(pixels).resize((256, 192), Image.Resampling.NEAREST), (1306, 577))
        for y in (578, 650, 722):
            d.line((1580, y, 1877, y), GRID, 1)
        for i in range(36):
            x = 1585 + i*8
            color = TEAL if abs(i-18) <= 4 else BLUE
            h = round(144*c['ranges'][(18-i) % 36]/5.)
            d.rectangle((x, 722-h, x+5, 722), color)
        for x, name in [(1592, '后'), (1659, '左'), (1731, '前'), (1803, '右'), (1866, '后')]:
            text(d, x, 751, name, 17, MUTED, 'mm')
        text(d, 1306, 800, f"深度 #{c['depth_id']}   近暗远亮", 18, MUTED)
        # The 43-D observation stores normalized distance and cosine/sine of bearing.
        state = c['policy_state']
        angle = math.degrees(math.atan2(state[38], state[37]))
        text(d, 1877, 800, f'局部目标   {state[36]*6:.2f} m   {angle:+.1f}°', 19, BLUE, 'rm')
        text(d, 1306, 1031, f"让行分数   {c['yield_probability']:.3f}", 20)
        status = '制动保持' if c['yield_active'] else '未触发让行'
        text(d, 1878, 1031, status, 20, AMBER if c['yield_active'] else TEAL, 'rm')
    else:
        mode = BLOCKS.get(frame.get('interlock'), MODES.get(frame.get('mode'), '等待控制'))
        text(d, 1878, 501, '本帧无推理', 20, MUTED, 'rm')
        d.rectangle((1306, 577, 1877, 804), UNKNOWN)
        text(d, 1592, 667, mode, 27, AMBER, 'mm')
        text(d, 1592, 713, '当前未调用策略', 20, MUTED, 'mm')
        text(d, 1306, 1031, '让行分数   —', 20, MUTED)
        text(d, 1878, 1031, MODES.get(frame.get('mode'), '—'), 20, MUTED, 'rm')
    for y, values, color in [(903, c['requested_command'] if c else None, BLUE),
                             (941, frame['command'], TEAL), (979, frame.get('measured'), TEXT)]:
        for i, x in enumerate((1682, 1877)):
            value = f'{values[i]:+.3f}' if values is not None else '—'
            text(d, x, y, value, 23, color, 'rm')


def evidence(row, size):
    path = Path(row['request']['image_path'])
    if row.get('image_sha256') and sha256(path.read_bytes()).hexdigest() != row['image_sha256']:
        raise ValueError('Camera request image hash mismatch')
    with Image.open(path) as im:
        view = im.convert('RGB')
    draw = ImageDraw.Draw(view)
    for key, col in [('forklifts', AMBER), ('candidates', TEAL)]:
        for item in row.get(key, []):
            box = item.get('vlm_grounding', {}).get('bbox_xyxy_pixels')
            if box:
                color = RED if key == 'candidates' and item.get('reason') != 'ACCEPT' else col
                draw.rectangle(tuple(box), outline=color, width=max(4, round(2.3*view.width/size[0])))
    return view.resize(size, Image.Resampling.LANCZOS)


def vision_panel(history):
    image = Image.new('RGB', (616, 364), PANEL)
    d = ImageDraw.Draw(image)
    text(d, 21, 31, 'VLM API', 25, weight='Bold')
    if not history:
        text(d, 308, 185, '等待指令解析', 22, MUTED, 'mm')
        return image
    last = history[-1]
    plan = next((s for s in history if s['stage'] == 'instruction' and s.get('steps')), None)
    if plan:
        step = plan['steps'][0]
        line(d, 21, 331, f"解析 #{plan['call_id']}    {step.get('target_color')} {step.get('target_category')}    "
             f"{step.get('relation')}    /    {plan['wall_s']:.2f} s", 572, 18, BLUE)
    if last.get('wall_s') is not None:
        text(d, 151, 32, f"累计等待 {sum(r['wall_s'] for r in history):.1f} s", 18, MUTED)
    stage = {'instruction': '指令解析', 'initial': '搜索观察', 'verification': '停车复核'}.get(last['stage'], '观察')
    text(d, 593, 32, f"最近请求  #{last['call_id']}    /    {stage}", 19, MUTED, 'rm')
    if last['stage'] == 'instruction':
        line(d, 20, 117, last.get('instruction', ''), 576, 22)
        if plan:
            line(d, 20, 181, plan['steps'][0].get('target_description', ''), 565, 23, TEAL)
            line(d, 20, 221, plan['steps'][0].get('action', ''), 565, 21, TEAL)
        else:
            text(d, 21, 220, '未取得有效计划', 21, RED)
    elif last.get('verification_ready') and len(history) >= 3:
        for i, item in enumerate(history[-3:]):
            x = 18 + i*196
            image.paste(evidence(item, (188, 141)), (x, 68))
            color = TEAL if item.get('decision') == 'ACCEPT' else RED
            text(d, x+94, 231, f"车载帧 {item['rendering_frame']}", 18, color, 'mm')
            text(d, x+94, 264, f"#{item['call_id']}   /   {item['wall_s']:.2f} s", 18, TEXT, 'mm')
        text(d, 308, 296, '本地实例匹配通过    /    3 帧', 19, TEAL, 'mm')
    elif (last.get('request') or {}).get('image_path'):
        image.paste(evidence(last, (324, 243)), (20, 62))
        text(d, 362, 78, f"车载帧 {last.get('rendering_frame', '—')}", 20)
        text(d, 362, 113, f"仿真 {last['sim_time']:.2f} s", 18, MUTED)
        text(d, 362, 146, f"请求耗时 {last['wall_s']:.2f} s", 18, MUTED)
        d.line((362, 171, 593, 171), GRID)
        carts, trucks = last.get('candidates', []), last.get('forklifts', [])
        decision = last.get('decision')
        if decision in (None, 'API_ERROR'):
            text(d, 362, 231, '无有效识别结果', 21, RED)
            return image
        color = TEAL if decision == 'ACCEPT' else RED
        text(d, 362, 202, f'蓝车  {len(carts)}', 21, color)
        if last['stage'] != 'verification':
            text(d, 593, 202, f'叉车  {len(trucks)}', 21, AMBER, 'rm')
        title = dict(ACCEPT='匹配通过', NO_MATCH='未匹配', AMBIGUOUS='存在歧义').get(decision, decision)
        text(d, 362, 242, '本地判断    ' + title, 19)
        detail = '未检测到蓝车'
        if carts:
            item = next((c for c in carts if c.get('reason') == 'ACCEPT'), carts[0])
            detail = REASONS.get(item.get('reason'), '实例复核')
            if 'forklift_distance_m' in item:
                detail = f"与叉车相距 {item['forklift_distance_m']:.2f} m"
            elif 'selected_match' in item:
                detail = f"位置差 {item['selected_match']['distance_m']:.2f} m"
        line(d, 362, 280, detail, 231, 19, color)
    else:
        text(d, 308, 182, '未取得车载图像', 21, MUTED, 'mm')
    return image


def navigation_panel(image, frame, route, live, hits, distance, u3):
    d = ImageDraw.Draw(image)
    image.paste(live.tile(frame, route, hits), (676, 148))
    if live.version is not None:
        text(d, 827, 120, f'#{live.version}', 20, BLUE)
    route_name = f"NavFn  #{route['path_id']}    /    地图 #{route['map_id']}" if route else '当前无活动路径'
    text(d, 1246, 869, route_name, 19, BLUE if route else MUTED, 'rm')
    reason = frame.get('replan_note') or frame.get('reason') or PHASES.get(frame['phase'], frame['phase'])
    line(d, 698, 912, reason, 550, 22, AMBER)
    text(d, 1246, 954, xy(frame.get('target' if u3 else 'goal')), 21, PINK if u3 else AMBER, 'rm')
    text(d, 1246, 994, xy(frame['map_pose']), 21, TEXT, 'rm')
    text(d, 983, 1032, f'{distance:.2f} m', 20, TEAL, 'rm')
    area = live.meta['known_m2'] if live.meta else 0.
    text(d, 1246, 1032, f'{area:.1f} m²', 20, TEAL, 'rm')
    if not u3:
        image.paste(live.tile(frame, route, hits, True), (1303, 154))
        length = '—'
        if route:
            path = route['path']
            length = f"{sum(math.dist(p[:2], q[:2]) for p, q in zip(path, path[1:])):.2f} m"
        gap = '—'
        if frame.get('goal') and frame['map_pose']:
            gap = f"{math.dist(frame['map_pose'][:2], frame['goal'][:2]):.2f} m"
        values = [f"{live.meta['resolution']*100:.1f} cm" if live.meta else '—',
                  str(len(frame.get('candidates') or [])), gap, length]
        for i, value in enumerate(values):
            text(d, 1877, 201+i*62, value, 22, TEAL, 'rm')


def record_at(table, number, t):
    if number is None:
        return None
    record = table[number]
    if record['sim_time'] > t + 1e-7:
        raise ValueError(f'Future record #{number} at {t}s')
    return record


def compose(stream, folder, info, frames):
    base = static_layout(info)
    maps = {r['map_id']: r for r in rows(folder/'maps.jsonl')}
    paths = {r['path_id']: r for r in rows(folder/'paths.jsonl')}
    controls = {r['control_id']: r for r in rows(folder/'controls.jsonl')}
    depth = np.memmap(folder/'depth.f32', dtype='<f4', mode='r').reshape(-1, 96, 128) if controls else None
    u3 = info['task'] == 'u3'
    calls = rows(folder/'vision.jsonl') if u3 else []
    call_times = [s.get('sim_time_end', s['sim_time']) for s in calls]
    if call_times != sorted(call_times):
        raise ValueError('Expected chronological API calls')
    poses = rows(folder/'tf.jsonl')
    stamps = [p['sim_time'] for p in poses]
    scores = rows(folder/'clearance.jsonl') if (folder/'clearance.jsonl').is_file() else []
    score_times = [s['sim_time'] for s in scores]
    contacts = rows(folder/'evaluation.jsonl') if (folder/'evaluation.jsonl').is_file() else []
    contact_times = [s['sim_time'] for s in contacts]
    events = rows(folder/'events.jsonl')
    event_index = 0
    replan = None
    live = LiveMap()
    previous = panel_index = None
    distance = 0.
    for i, f in enumerate(frames):
        t = f['sim_time']
        if i != f['frame']:
            raise ValueError('Camera timeline has gaps')
        raw = stream.read(1280 * 480 * 3)
        if len(raw) != 1280 * 480 * 3:
            raise ValueError(f'Truncated raw footage at {t}s')
        meta = record_at(maps, f['map_id'], t)
        route = record_at(paths, f.get('path_id'), t)
        control = record_at(controls, f.get('control_id'), t)
        if (control is not None) != (f.get('mode') == 'ppo'):
            raise ValueError('Control ID does not match execution mode')
        live.update(folder, f, meta, route)
        odom = f['odom_pose']
        if previous is not None:
            distance += math.dist(odom[:2], previous[:2])
        previous = odom
        # A lidar revolution takes 100 ms. Use the last available pose at its midpoint.
        hits = None
        scan_time = f.get('scan_time')
        if f.get('scan_xy') and scan_time is not None and 0 <= t-scan_time <= .35:
            k = bisect_right(stamps, scan_time - .05) - 1
            if k >= 0 and poses[k]['map_pose'] is not None:
                x, y, a = poses[k]['map_pose']
                c, s = math.cos(a), math.sin(a)
                hits = [(x+dx*c-dy*s, y+dx*s+dy*c) for dx, dy in f['scan_xy']]
        canvas = base.copy()
        cameras(canvas, raw)
        d = ImageDraw.Draw(canvas)
        text(d, 1897, 42, f'{t:.2f} s', 28, TEXT, 'rm')
        text(d, 1478, 42, PHASES.get(f['phase'], f['phase']), 25, AMBER, 'mm')
        if 'camera_frame' in f:
            overlay = ImageDraw.Draw(canvas, 'RGBA')
            overlay.rounded_rectangle((473, 102, 646, 144), 7, (8, 20, 30, 215))
            text(overlay, 560, 122, f"车载帧 {f['camera_frame']}", 19, TEXT, 'mm')
        score_id = bisect_right(score_times, t + 1e-7) - 1
        if score_id >= 0:
            clearance = scores[score_id]['clearance_m']
            score = f'独立评分    道具净距   {clearance:.2f} m'
            overlay = ImageDraw.Draw(canvas, 'RGBA')
            overlay.rounded_rectangle((352, 594, 646, 636), 7, (8, 20, 30, 215))
            text(overlay, 499, 614, score, 19, TEAL if clearance > 0 else RED, 'mm')
        contact_id = bisect_right(contact_times, t + 1e-7) - 1
        if contact_id >= 0 and 'contact_reports' in contacts[contact_id]:
            overlay = ImageDraw.Draw(canvas, 'RGBA')
            overlay.rounded_rectangle((352, 646, 646, 688), 7, (8, 20, 30, 215))
            text(overlay, 499, 666, f"累计非地面接触报告   {contacts[contact_id]['contact_reports']}", 19, TEXT, 'mm')
        while event_index < len(events) and events[event_index]['sim_time'] <= t + 1e-7:
            event = events[event_index]
            if event['event'] == 'invalidate':
                replan = '测试撤销当前路径，停车重算' if event.get('reason') == 'test_expired' else '路径失效，停车重算'
            elif event['event'] in ('accept', 'failed', 'choose', 'finish'):
                replan = None
            event_index += 1
        navigation_panel(canvas, dict(f, replan_note=replan), route, live, hits, distance, u3)
        if u3:
            count = bisect_right(call_times, t + 1e-7)
            if count != panel_index:
                panel = vision_panel(calls[:count])
                panel_index = count
            canvas.paste(panel, (1284, 88))
        policy_panel(canvas, f, control, depth)
        yield canvas


def render(tag, name=None):
    folder = RUNS / tag
    info = json.loads((folder/'result.json').read_text())
    frames = rows(folder/'frames.jsonl')
    if not frames or info.get('frames', len(frames)) != len(frames):
        raise ValueError('Missing camera frames')
    output = ROOT/'outputs/videos'/(name or tag)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = [output.with_suffix(s) for s in ('.mp4', '.png')]
    if any(f.exists() for f in files):
        raise FileExistsError('保留已有视频，请用 --name 指定新文件名')
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / files[0].name
        encode(folder/'raw.mp4', target, info['fps'], lambda stream: compose(stream, folder, info, frames))
        for f in files:
            f.hardlink_to(Path(tmp) / f.name)
    print(files[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--name', help='另存文件名，不带扩展名')
    args = parser.parse_args()
    if any(not re.fullmatch('[a-zA-Z0-9_-]+', member) for member in (args.tag, args.name or args.tag)):
        parser.error('Invalid tag or output name')
    render(args.tag, args.name)
