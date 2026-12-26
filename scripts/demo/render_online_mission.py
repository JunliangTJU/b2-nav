"""U4/U5 synchronized white-theme mission replay. Input is one unmodified run folder."""
import argparse
from bisect import bisect_right
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from .render_online_nav import (LiveMap, RUNS, ROOT, PHASES, BLOCKS, MODES, REASONS,
                                    View, rows, record_at, encode, fit, xy)
    from .render_scene import label
else:
    from render_online_nav import (LiveMap, RUNS, ROOT, PHASES, BLOCKS, MODES, REASONS,
                                   View, rows, record_at, encode, fit, xy)
    from render_scene import label

BG, PANEL, GRID = '#ffffff', '#f5f8fc', '#cdd9e5'
TEXT, MUTED = '#132c46', '#4c6277'
BLUE, TEAL, RED = '#165ab7', '#007761', '#be342c'
PINK, AMBER, LILAC = '#b32972', '#a64b08', '#7752b6'
UNKNOWN, FREE, WALL, ECHO = '#dce4ef', '#ffffff', '#43586d', '#eb554a'
OCHRE, SKY = '#f9a635', '#e8f1fe'
KINDS = dict(beside='相邻蓝车', single='单个料箱', revisit='同车复认',
             loaded='载货托盘', stack='叠放料箱', empty='空托盘')
SHORT = dict(single='单箱', stack='叠箱', loaded='载货托盘', empty='空托盘')
STATIONS = dict(revisit=('叉车旁的蓝车', '单独落地的料箱', '返回同一辆蓝车'),
                detour=('右侧载货托盘', '两个叠放料箱', '左侧空托盘'))
STAGES = {**PHASES, 'yield': '停车让行', 'blocked': '通道受阻', 'detour': '探索绕行',
          'replan': '重新规划', 'resume': '恢复通行', 'revisit': '回访首站',
          'scout': '探索侧道', 'survey': '检查侧道连通性', 'recheck': '复扫原通道'}
BRAIN = ContextVar('display_brain', default='DeepSeek 大脑')


@contextmanager
def final_presentation():
    """Use the final neutral display name without changing old U4/U5 entry points."""
    token = BRAIN.set('VLM大脑')
    try:
        yield
    finally:
        BRAIN.reset(token)


def read_calls(folder):
    """Keep recorded absolute paths untouched. Verify actual local exposures before rendering."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.demo.replay_mission_vision import verified_request_image
    images = ROOT / 'outputs/runs/navigation' / f'{folder.name}_semantic'
    calls = rows(folder/'vision.jsonl')
    for row in calls:
        if (row.get('request') or {}).get('image_path'):
            row['_verified_input'] = verified_request_image(row, images)
    return calls


def text(d, x, y, msg, size=20, color=TEXT, align='lm', weight='Medium'):
    # Some recorder failures include a provider identifier. Only the requested
    # presentation name is used here, without modifying the underlying run.
    msg = re.sub(r'(?:VLM|API|DeepSeek)(?:\s*(?:API|大脑))?', BRAIN.get(), str(msg), flags=re.I)
    label(d, x, y, msg, size, color, weight, align)


def line(d, x, y, value, width, size=20, color=TEXT):
    value, size = fit(str(value), width, size)
    text(d, x, y, value, size, color)


def marker(d, p, kind):
    u, v = p
    if kind == 'goal':
        d.ellipse((u-11, v-11, u+11, v+11), BG, AMBER, 3)
        d.ellipse((u-4, v-4, u+4, v+4), AMBER)
    elif kind == 'target':
        d.polygon(((u, v-10), (u+10, v), (u, v+10), (u-10, v)), PINK, BG, 2)
    elif kind == 'candidate':
        d.ellipse((u-6, v-6, u+6, v+6), BG, LILAC, 3)


def map_line(d, view, path, color, width, edge):
    points = list(map(view.point, path))
    if len(points) > 1:
        d.line(points, edge, width+2)
        d.line(points, color, width)


class MissionMap(LiveMap):
    """The +X axis points up. Crop around only the poses and plans available so far."""
    def tile(self, frame, route, hits, confirmed, old=None):
        if self.view is None:
            view = View((592, 574), self.center, self.scale)
            bg = Image.new('RGB', view.size, UNKNOWN)
            if self.grid is not None:
                r, origin = self.meta['resolution'], self.meta['origin']
                h, w = self.grid.shape
                l, t = view.point((origin[0]+r*w, origin[1]+r*h))
                right, bottom = view.point(origin)
                pixels = np.where(self.grid < 0, 0, np.where(self.grid >= 50, 2, 1)).astype('uint8')
                tile = Image.fromarray(pixels)
                tile.putpalette(bytes.fromhex(''.join(c[1:] for c in (UNKNOWN, FREE, WALL))))
                tile = tile.transpose(Image.Transpose.TRANSVERSE).resize((right-l, bottom-t), Image.Resampling.NEAREST)
                bg.paste(tile, (l, t))
            draw = ImageDraw.Draw(bg, 'RGBA')
            u, v = view.point((0., 0.))
            for q in np.arange(u % view.ppm, view.size[0], view.ppm):
                draw.line((q, 0, q, view.size[1]), (100, 122, 145, 38))
            for q in np.arange(v % view.ppm, view.size[1], view.ppm):
                draw.line((0, q, view.size[0], q), (100, 122, 145, 38))
            self.view = view, bg
        view, background = self.view
        tile = background.copy()
        d = ImageDraw.Draw(tile)
        for hit in hits or []:
            x, y = view.point(hit)
            d.ellipse((x-2, y-2, x+2, y+2), ECHO)
        if old:
            path = list(map(view.point, old['path']))
            for a, b in zip(path, path[1:]):
                d.line((a, b), RED, 4)
        if route:
            map_line(d, view, route['path'], OCHRE, 9, AMBER)
        map_line(d, view, self.trail, TEAL, 4, BG)
        for pt in frame.get('candidates') or []:
            marker(d, view.point(pt), 'candidate')
        for key in ('goal', 'target'):
            if frame.get(key) is not None:
                marker(d, view.point(frame[key]), key)
        for step, position in confirmed.items():
            x, y = view.point(position)
            d.ellipse((x-13, y-13, x+13, y+13), TEAL, BG, 2)
            text(d, x, y, step, 15, BG, 'mm', 'Bold')
        if frame['map_pose'] is not None:
            u, v = view.point(frame['map_pose'])
            a = frame['map_pose'][2]
            for r, color in ((20, BG), (17, BLUE)):
                d.polygon([(u-r*scale*math.sin(a+delta), v-r*scale*math.cos(a+delta))
                           for delta, scale in [(0., 1.), (2.38, .85), (math.pi, .43), (-2.38, .85)]], color)
        else:
            d.rounded_rectangle((188, 255, 404, 320), 7, BG)
            text(d, 296, 288, '等待地图与定位', 24, MUTED, 'mm')
        return tile


def template(info):
    canvas = Image.new('RGB', (1920, 1080), BG)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((20, 8, 138, 48), 8, SKY)
    badge = info.get('presentation_title') or f"{info['task'].upper()}  /  三站"
    text(d, 79, 27, badge, 19, BLUE, 'mm', 'Bold')
    instruction = info['instruction']
    title, size = fit(instruction, 1743, 25)
    if title != instruction:
        raise ValueError('Mission instruction too long for unabridged replay')
    text(d, 157, 27, title, size, TEXT)
    for box in [(676, 98, 1267, 1066), (1284, 98, 1899, 484), (1284, 498, 1899, 1066)]:
        d.rounded_rectangle(box, 11, BG, GRID, 2)
    text(d, 698, 125, '在线地图', 24, weight='Bold')
    text(d, 1245, 126, '入口前方朝上    /    网格 1 m', 18, MUTED, 'rm')
    for i, (name, c) in enumerate([('未知', UNKNOWN), ('空闲', FREE), ('占据', WALL), ('激光', ECHO)]):
        x = 704 + i*140
        d.rounded_rectangle((x, 742, x+17, 759), 3, c, GRID if c == FREE else None)
        text(d, x+30, 750, name, 18)
    for i, (name, c) in enumerate([('规划路径', OCHRE), ('实走轨迹', TEAL)]):
        x = 701 + i*140
        d.line((x, 786, x+22, 786), c, 5)
        text(d, x+33, 785, name, 18)
    for i, (kind, name) in enumerate([('candidate', '候选点'), ('goal', '目的地')]):
        x = 993 + i*140
        marker(d, (x, 785), kind)
        text(d, x+22, 785, name, 18)
    d.line((698, 811, 1246, 811), GRID, 2)
    text(d, 698, 841, '探索决策', 24, weight='Bold')
    marker(d, (710, 959), 'target')
    text(d, 735, 959, '视觉定位  /  m', 19, MUTED)
    text(d, 698, 997, '机器人位置  /  m', 19, MUTED)
    text(d, 698, 1035, '轮式里程', 19, MUTED)
    text(d, 1031, 1035, '已知面积', 19, MUTED)
    text(d, 1305, 530, 'PPO V3', 25, weight='Bold')
    text(d, 1423, 531, '第 2700 轮    /    时序让行', 18, MUTED)
    text(d, 1306, 570, '深度输入    128 × 96', 18, MUTED)
    text(d, 1580, 570, '融合测距    36 扇区', 18, MUTED)
    text(d, 1878, 570, '0–5 m', 18, MUTED, 'rm')
    d.line((1306, 838, 1877, 838), GRID, 2)
    text(d, 1306, 866, '运动控制', 21)
    text(d, 1682, 866, '线速度   m/s', 18, MUTED, 'rm')
    text(d, 1877, 866, '角速度   rad/s', 18, MUTED, 'rm')
    for y, title in ((904, '策略请求'), (941, '实际下发'), (978, '速度测量')):
        text(d, 1306, y, title, 20, MUTED)
    d.line((1306, 1004, 1877, 1004), GRID)
    return canvas


def variant(info):
    args = info.get('args') or {}
    control = args.get('control') or info.get('control')
    if control == 'absent':
        return '无叉车对照'
    if args.get('stationary'):
        return '叉车静止对照'
    if args.get('swap'):
        return '蓝车互换对照'
    return {'temporary':'短时占道对照', 'sealed':'通道全堵对照'}.get(control, '')


def header(d, info, frame, confirmed):
    step = frame['step']
    for i, title in enumerate(STATIONS[info['scene']], 1):
        x, y = 20 + (i-1)*261, 72
        active = i == step
        color, bg = ((TEAL, '#e3f5ed') if i in confirmed else
                     (BLUE, SKY) if active else (MUTED, PANEL))
        d.rounded_rectangle((x, 55, x+249, 90), 7, bg)
        d.ellipse((x+10, y-12, x+34, y+12), color)
        text(d, x+22, y, i, 15, BG, 'mm', 'Bold')
        text(d, x+45, y, title, 18, color)
        if i in confirmed:
            text(d, x+238, y, '已核', 16, color, 'rm')
        elif active:
            text(d, x+238, y, '当前', 16, color, 'rm')
    stage = STAGES.get(frame['phase'], frame['phase'])
    line(d, 836, 72, stage, 211, 21, BLUE)
    if frame['phase']=='failed':
        text(d, 1085, 72, '已停车', 18, RED)
    elif frame.get('hazard'):
        note = '路径附近出现障碍' if frame.get('interlock') == 'brake' else '保留受阻点，等待新扫描'
        text(d, 1085, 72, note, 18, RED, 'lm', 'Bold')
    elif variant(info):
        text(d, 1085, 72, variant(info), 18, AMBER)
    text(d, 1567, 72, '推理等待期间仿真暂停', 18, MUTED, 'rm')
    text(d, 1646, 72, '仿真时间', 18, MUTED)
    text(d, 1898, 71, f"{frame['sim_time']:.2f} s", 23, TEXT, 'rm', 'Bold')


def cameras(canvas, raw, frame, score, contact):
    src = Image.frombytes('RGB', (1280, 480), raw)
    for i, name in enumerate(('车载视角', '跟随视角')):
        y = 98 + 488*i
        canvas.paste(src.crop((i*640, 0, i*640+640, 480)), (20, y))
        d = ImageDraw.Draw(canvas, 'RGBA')
        d.rounded_rectangle((32, y+12, 144, y+49), 6, (255, 255, 255, 232))
        text(d, 88, y+30, name, 19, TEXT, 'mm')
    d.rounded_rectangle((492, 110, 648, 147), 6, (255, 255, 255, 232))
    text(d, 570, 128, f"帧 {frame.get('camera_frame', '—')}", 18, TEXT, 'mm')
    if score:
        d.rounded_rectangle((31, 1015, 648, 1055), 7, (255, 255, 255, 235))
        text(d, 44, 1034, '独立评分', 17, MUTED)
        gap = score['clearance_m']
        text(d, 141, 1034, f'最近净距 {gap:.2f} m', 17, TEAL if gap > 0 else RED)
        truck = score.get('truck_clearance_m')
        if contact and 'truck' in contact and contact['truck'] is None:
            truck = None
        if truck is not None:
            text(d, 324, 1034, f'叉车净距 {truck:.2f} m', 17, TEAL if truck > 0 else RED)
        if contact and 'contact_reports' in contact:
            n = contact['contact_reports']
            text(d, 635, 1034, f'接触报告 {n}', 17, RED if n else MUTED, 'rm')


def accepted(row):
    return next((c for c in row.get('candidates', []) if c.get('reason') == 'ACCEPT'), None)


def evidence(row, width, crop=False):
    path = row['_verified_input']
    if row.get('image_sha256') and sha256(path.read_bytes()).hexdigest() != row['image_sha256']:
        raise ValueError('Camera request image hash mismatch')
    with Image.open(path) as im:
        view = im.convert('RGB')
    selected = accepted(row)
    if crop and selected is None:
        selected = next((c for c in row.get('candidates', []) if c.get('memory_match')), None)
    if crop and selected:
        box = selected['vlm_grounding']['bbox_xyxy_pixels']
        view = view.crop(tuple(map(round, box)))
        view.thumbnail((width, round(.75*width)), Image.Resampling.LANCZOS)
        return view
    d = ImageDraw.Draw(view)
    for key, c in [('forklifts', '#ffbf25'), ('candidates', '#1deebc')]:
        for item in row.get(key, []):
            box = item.get('vlm_grounding', {}).get('bbox_xyxy_pixels')
            if box:
                color = '#ff654c' if key == 'candidates' and item.get('reason') != 'ACCEPT' else c
                d.rectangle(tuple(box), outline=color, width=max(4, round(2.5*view.width/width)))
    tile = view.resize((width, round(.75*width)), Image.Resampling.LANCZOS)
    if selected and not row.get('zoom') and width >= 320 and selected.get('api_kind') in ('single','stack'):
        x, y, r, b = selected['vlm_grounding']['bbox_xyxy_pixels']
        size = max(r-x, b-y)
        if size < 45:
            # The magnifier uses pixels from the submitted image, with no generated detail.
            anchor = (width-122 if (x+r)/2 < view.width/2 else 10, tile.height-117)
            span = max(28, round(size*1.75))
            left = max(0, min(view.width-span, round((x+r-span)/2)))
            top = max(0, min(view.height-span, round((y+b-span)/2)))
            with Image.open(path) as source:
                patch = source.crop((left, top, left+span, top+span))
                tile.paste(patch.resize((108,108), Image.Resampling.NEAREST), anchor)
            l, t = anchor
            d = ImageDraw.Draw(tile)
            d.rectangle((l-1,t-1,l+108,t+108),outline=BG,width=2)
            d.rectangle((l-1,t-25,l+108,t),fill=BG)
            text(d, l+54,t-13,'原图局部',15,BLUE,'mm')
    return tile


def decision(last):
    title = dict(ACCEPT='匹配通过', NO_MATCH='未匹配', AMBIGUOUS='仍有歧义',
                 API_ERROR='请求失败').get(last.get('decision'), '无有效结果')
    items = last.get('candidates', [])
    item = accepted(last) or (items[0] if items else {})
    color = TEAL if accepted(last) else RED
    detail = REASONS.get(item.get('reason'), '未检测到目标' if not item else '等待复测')
    if 'memory_match' in item:
        match = item['memory_match']
        detail = f"位置差 {match['distance_m']:.2f} m    外观" + ('相符' if match['appearance_ok'] else '不符')
    elif 'forklift_distance_m' in item:
        detail = f"车与叉车相距 {item['forklift_distance_m']:.2f} m"
    elif 'observed_kind' in item:
        detail = KINDS.get(item['observed_kind'], '待判定')
        if item.get('height_m') is not None:
            detail += f"    高 {item['height_m']:.2f} m"
    elif 'selected_match' in item:
        detail = f"位置差 {item['selected_match']['distance_m']:.2f} m"
    if last.get('decision') == 'API_ERROR':
        detail = '无有效检测结果'
    return title, detail, color


def comparison(image, first, now):
    d = ImageDraw.Draw(image)
    for i, (row, title) in enumerate(((first, '首站记忆'), (now, '本次观测'))):
        x = 1309 + i*292
        patch = evidence(row, 210, crop=True)
        image.paste(patch, (x+139-patch.width//2, 683-patch.height//2))
        text(d, x+139, 782, f"{title}   /   帧 {row['rendering_frame']}", 18, TEXT, 'mm')
    _, detail, color = decision(now)
    text(d, 1592, 814, '本地匹配    ' + detail, 18, color, 'mm')


def vision_panel(history, step):
    image = Image.new('RGB', (610, 380), BG)
    d = ImageDraw.Draw(image)
    text(d, 18, 28, BRAIN.get(), 23, TEXT, weight='Bold')
    if not history:
        text(d, 305, 185, '等待指令解析', 22, MUTED, 'mm')
        return image
    seen = [r for r in history if r.get('step') == step and r.get('stage') != 'instruction']
    last = seen[-1] if seen else history[-1]
    plan = next((r for r in history if r['stage'] == 'instruction' and r.get('steps')), None)
    if plan and len(plan['steps']) >= step:
        spec = plan['steps'][step-1]
        goal = spec.get('target_description', '')
        if spec.get('same_instance_as_step'):
            goal += f"    /    复认第 {spec['same_instance_as_step']} 站"
        if spec.get('relation') == 'beside_forklift' and '叉车' not in goal:
            goal += '    /    叉车旁'
        line(d, 18, 352, f"计划 #{plan['call_id']}    第 {step} 站    {goal}", 572, 18, BLUE)
    seconds = sum(s.get('wall_s', 0.) for s in history)
    text(d, 592, 29, f"累计 {len(history)} 次    /    等待 {seconds:.1f} s", 18, MUTED, 'rm')
    if not seen:
        if plan:
            text(d, 18, 82, f"指令解析 #{plan['call_id']}    /    {plan['wall_s']:.2f} s", 20, BLUE)
            for j, spec in enumerate(plan['steps'][:3], 1):
                line(d, 18, 121 + j*48, f"{j}    {spec['target_description']}    /    {spec['action']}",
                     565, 19, TEAL if step == j else MUTED)
        else:
            text(d, 305, 192, '等待有效任务计划', 21, MUTED, 'mm')
    elif last.get('verification_ready') and len(seen) >= 3:
        for j, row in enumerate(seen[-3:]):
            x = 15+j*195
            image.paste(evidence(row, 188), (x, 72))
            text(d, x+94, 236, f"车载帧 {row['rendering_frame']}", 18, TEAL, 'mm')
            text(d, x+94, 269, f"#{row['call_id']}   /   {row['wall_s']:.2f} s", 18, TEXT, 'mm')
        text(d, 305, 307, f'第 {step} 站停车复核    /    三个新帧均通过', 19, TEAL, 'mm')
    elif (last.get('request') or {}).get('image_path'):
        image.paste(evidence(last, 336), (16, 66))
        stage = '停车复核' if last['stage'] == 'verification' else '局部图观察' if last.get('zoom') else '搜索观察'
        text(d, 369, 77, f"#{last['call_id']}    {stage}", 19, BLUE)
        text(d, 369, 112, f"车载帧 {last['rendering_frame']}", 19)
        text(d, 369, 146, f"仿真 {last['sim_time']:.2f} s", 18, MUTED)
        text(d, 369, 178, f"请求耗时 {last['wall_s']:.2f} s", 18, MUTED)
        d.line((369, 203, 593, 203), GRID)
        title, detail, color = decision(last)
        boxes = f"候选框 {len(last.get('candidates', []))}"
        if last.get('kind') == 'beside' and last['stage'] != 'verification':
            boxes += f"    叉车 {len(last.get('forklifts', []))}"
        if any('api_kind' in c for c in last.get('candidates', [])):
            counts = {}
            for c in last['candidates']:
                label = {'loaded':'载货', 'empty':'空载', 'single':'单箱',
                         'stack':'叠箱'}.get(c.get('api_kind'), '其他')
                counts[label] = counts.get(label, 0) + 1
            boxes = '原始框   ' + '  '.join(f'{label}×{n}' for label, n in counts.items())
            pick = accepted(last) or last['candidates'][0]
            if pick.get('height_m') is not None:
                result = SHORT.get(pick.get('observed_kind'), '待判定')
                detail = f"RGB-D    {result}   {pick['height_m']:.2f} m"
        line(d, 369, 227, boxes, 223, 18, TEXT)
        line(d, 369, 264, detail, 224, 19, BLUE)
        line(d, 369, 301, '本地判断    ' + title, 224, 19, color)
    else:
        text(d, 305, 182, '未取得车载图像', 21, MUTED, 'mm')
    return image


def policy_panel(image, frame, control, depths, memory):
    d = ImageDraw.Draw(image)
    if control is not None:
        text(d, 1878, 530, f"推理 #{control['control_id']}", 20, TEAL, 'rm')
        pixels = (depths[control['depth_id']] * 255).clip(0, 255).astype('uint8')
        image.paste(Image.fromarray(pixels).resize((256, 192), Image.Resampling.NEAREST), (1306, 591))
        for y in (592, 664, 736):
            d.line((1580, y, 1877, y), GRID, 1)
        for i in range(36):
            x = 1585 + i*8
            color = TEAL if abs(i-18) <= 4 else BLUE
            h = round(144*control['ranges'][(18-i) % 36]/5.)
            d.rectangle((x, 736-h, x+5, 736), color)
        for x, name in [(1592, '后'), (1659, '左'), (1731, '前'), (1803, '右'), (1866, '后')]:
            text(d, x, 765, name, 17, MUTED, 'mm')
        text(d, 1306, 810, f"深度 #{control['depth_id']}   近暗远亮", 18, MUTED)
        state = control['policy_state']
        angle = math.degrees(math.atan2(state[38], state[37]))
        text(d, 1877, 810, f'局部目标   {state[36]*6:.2f} m   {angle:+.1f}°', 19, BLUE, 'rm')
        text(d, 1306, 1034, f"让行分数   {control['yield_probability']:.3f}", 20)
        status = '制动保持' if control['yield_active'] else '未触发让行'
        text(d, 1878, 1034, status, 20, AMBER if control['yield_active'] else TEAL, 'rm')
    else:
        mode = BLOCKS.get(frame.get('interlock'), MODES.get(frame.get('mode'), '等待控制'))
        if frame.get('interlock') == 'brake':
            mode = '停车让行'
        elif frame.get('phase') == 'survey':
            mode = '停稳后复扫侧道'
        elif frame.get('interlock') == 'check_clear' or frame.get('phase') == 'recheck':
            mode = '复扫原通道'
        text(d, 1878, 530, '本帧无推理', 20, MUTED, 'rm')
        if memory is not None:
            d.rectangle((1304, 555, 1878, 832), BG)
            text(d, 1306, 570, '本局同车复认', 19, BLUE)
            text(d, 1878, 570, mode, 19, AMBER, 'rm')
            comparison(image, *memory)
        else:
            d.rounded_rectangle((1306, 591, 1877, 817), 7, PANEL)
            text(d, 1592, 685, mode, 27, AMBER, 'mm')
            text(d, 1592, 731, '当前未调用策略', 20, MUTED, 'mm')
        text(d, 1306, 1034, '让行分数   —', 20, MUTED)
        text(d, 1878, 1034, MODES.get(frame.get('mode'), '—'), 20, MUTED, 'rm')
    for y, values, color in [(904, control['requested_command'] if control else None, BLUE),
                             (941, frame['command'], TEAL), (978, frame.get('measured'), TEXT)]:
        for i, x in enumerate((1682, 1877)):
            value = f'{values[i]:+.3f}' if values is not None else '—'
            text(d, x, y, value, 23, color, 'rm')


def navigation_panel(image, frame, route, live, hits, distance, confirmed, old, event_note):
    d = ImageDraw.Draw(image)
    tile = live.tile(frame, route, hits, confirmed, old)
    hazard = frame.get('hazard')
    if hazard is not None:
        x, y = live.view[0].point(hazard)
        draw = ImageDraw.Draw(tile)
        draw.ellipse((x-14, y-14, x+14, y+14), BG, RED, 3)
        text(draw, x, y, '!', 20, RED, 'mm', 'Bold')
    if old:
        draw = ImageDraw.Draw(tile)
        draw.rounded_rectangle((10, 10, 181, 45), 5, BG)
        draw.line((21, 28, 40, 28), RED, 4)
        text(draw, 49, 27, f"旧路径 #{old['path_id']}", 17, RED)
    image.paste(tile.crop((2, 0, 590, 574)), (678, 152))
    if live.version is not None:
        text(d, 827, 125, f'#{live.version}', 20, BLUE)
    route_name = '当前无活动路径'
    if route:
        source = {'live_detour_astar':'在线栅格 A*'}.get(route.get('source'), route.get('source') or 'NavFn')
        route_name = f"{source}  #{route['path_id']}    /    地图 #{route['map_id']}"
    text(d, 1246, 841, route_name, 19, BLUE if route else MUTED, 'rm')
    reason = frame.get('reason') or STAGES.get(frame['phase'], frame['phase'])
    if route and frame.get('mode')=='ppo' and reason=='持续静止，换向复扫并请求新路径':
        reason = '换向复扫后沿新路径行驶'
    if frame['phase']=='approach' and reason=='新扫描确认通道恢复，继续行驶' and not event_note:
        reason = '沿原路径继续接近目标'
    line(d, 698, 881, reason, 550, 21, BLUE)
    # The recorder retains the last traffic event. After it expires, do not
    # mistake a past clearance for the current motion or stop instruction.
    status = event_note or (frame.get('dynamic') if hazard else None)
    if frame['phase']=='finish':
        text(d, 698, 920, '当前已停车    /    线速度与角速度指令均为零', 20, TEAL)
    elif frame['phase']=='failed':
        text(d, 698, 920, '本局结束    /    已停车，未完成三站', 20, RED)
    elif status and status != reason and status != '监测激光与深度':
        line(d, 698, 920, status, 550, 20, AMBER)
    else:
        n = len(frame.get('candidates') or [])
        text(d, 698, 920, f'候选点   {n}', 19, MUTED)
        text(d, 1246, 920, f"目的地   {xy(frame.get('goal'))} m" if frame.get('goal') else '目的地   —',
             19, AMBER, 'rm')
    text(d, 1246, 959, xy(frame.get('target')), 21, PINK, 'rm')
    text(d, 1246, 997, xy(frame['map_pose']), 21, TEXT, 'rm')
    text(d, 974, 1035, f'{distance:.2f} m', 20, TEAL, 'rm')
    area = live.meta['known_m2'] if live.meta else 0.
    text(d, 1246, 1035, f'{area:.1f} m²', 20, TEAL, 'rm')


def last_before(records, stamps, t):
    i = bisect_right(stamps, t + 1e-7) - 1
    return records[i] if i >= 0 else None


def compose(stream, folder, info, frames):
    base = template(info)
    maps = {r['map_id']: r for r in rows(folder/'maps.jsonl')}
    paths = {r['path_id']: r for r in rows(folder/'paths.jsonl')}
    controls = {r['control_id']: r for r in rows(folder/'controls.jsonl')}
    depth = np.memmap(folder/'depth.f32', dtype='<f4', mode='r').reshape(-1, 96, 128) if controls else None
    calls = read_calls(folder)
    call_times = [s.get('sim_time_end', s['sim_time']) for s in calls]
    if call_times != sorted(call_times):
        raise ValueError('Non-chronological language or vision calls')
    poses = rows(folder/'tf.jsonl')
    stamps = [p['sim_time'] for p in poses]
    scores = rows(folder/'clearance.jsonl') if (folder/'clearance.jsonl').is_file() else []
    score_times = [s['sim_time'] for s in scores]
    contacts = rows(folder/'evaluation.jsonl')
    contact_times = [s['sim_time'] for s in contacts]
    events = rows(folder/'events.jsonl')
    event_index = count = 0
    event_stamp, note = -math.inf, ''
    detour_count = 0
    live = MissionMap()
    previous = panel_index = first = old = recent = None
    confirmed = {}
    distance = 0.
    for i, f in enumerate(frames):
        t = f['sim_time']
        if i != f['frame'] or f['step'] not in (1, 2, 3):
            raise ValueError('Camera timeline has gaps or station index absent')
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
        # A 10 Hz lidar observation is drawn at the pose available at the scan midpoint.
        hits = None
        stamp = f.get('scan_time')
        if f.get('scan_xy') and stamp is not None and 0 <= t-stamp <= .35:
            source = last_before(poses, stamps, stamp - .05)
            if source and source['map_pose'] is not None:
                x, y, a = source['map_pose']
                c, s = math.cos(a), math.sin(a)
                hits = [(x+dx*c-dy*s, y+dx*s+dy*c) for dx, dy in f['scan_xy']]
        while event_index < len(events) and events[event_index]['sim_time'] <= t + 1e-7:
            event = events[event_index]
            event_index += 1
            kind = event['event']
            if kind == 'accept':
                recent = record_at(paths, event.get('path_id'), t)
            if kind in ('brake', 'resume', 'blocked', 'detour', 'reopened', 'invalidate'):
                if kind != 'invalidate':
                    note, event_stamp = event.get('reason'), event['sim_time']
                if kind == 'blocked':
                    old = record_at(paths, event.get('old_path', event.get('path_id')), t) or recent
                    detour_count = 0
                elif kind == 'detour':
                    detour_count += 1
                    note = f"改道检查 {detour_count}    /    {event.get('reason', '')}"
                elif kind in ('resume', 'reopened'):
                    old = None
        while count < len(calls) and call_times[count] <= t + 1e-7:
            row = calls[count]
            count += 1
            if row.get('verification_ready'):
                if row.get('xy'):
                    confirmed[row['step']] = row['xy']
                if row['step'] == 1:
                    first = row
        last = calls[count-1] if count else None
        memory = None
        if (first and last and f['step'] == 3 and last.get('step') == 3 and
                info['scene'] == 'revisit' and any('memory_match' in c for c in last.get('candidates', []))):
            memory = first, last
        # If the next station starts immediately, retain the previous three-frame
        # proof briefly with its own station label until the next observation.
        panel_step = f['step']
        if last and last.get('verification_ready') and t-call_times[count-1] < 1.5:
            panel_step = last['step']
        if (count, panel_step) != panel_index:
            panel = vision_panel(calls[:count], panel_step)
            panel_index = (count, panel_step)
        canvas = base.copy()
        header(ImageDraw.Draw(canvas), info, f, confirmed)
        cameras(canvas, raw, f, last_before(scores, score_times, t),
                last_before(contacts, contact_times, t))
        navigation_panel(canvas, f, route, live, hits, distance, confirmed, old,
                         note if (t-event_stamp < 1.8 or old and detour_count and f['phase'] in ('scout','survey')) else None)
        canvas.paste(panel.crop((4, 5, 606, 375)), (1291, 106))
        policy_panel(canvas, f, control, depth, memory)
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
