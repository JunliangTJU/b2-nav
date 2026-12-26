#!/usr/bin/env python3
"""Create a single, data-linked verification sheet for an audited U4/U5 recording."""
import argparse
import json
import re
from tempfile import TemporaryDirectory
from pathlib import Path

from PIL import Image, ImageDraw

if __package__:
    from .render_online_mission import (RUNS, ROOT, BG, GRID, TEXT, MUTED, TEAL, RED, BLUE, SKY, PANEL,
                                        STATIONS, SHORT, variant, text, line, evidence, accepted, decision, BRAIN, read_calls)
else:
    from render_online_mission import (RUNS, ROOT, BG, GRID, TEXT, MUTED, TEAL, RED, BLUE, SKY, PANEL,
                                       STATIONS, SHORT, variant, text, line, evidence, accepted, decision, BRAIN, read_calls)

W, H = 2184, 1500


def value(v, unit='', prec=2):
    return '—' if v is None else f'{v:.{prec}f}{unit}'


def confirmed_frames(folder, step, calls):
    """Do not substitute a nearby video exposure for the frame the model saw."""
    file = folder/f'instance_{step}.json'
    if not file.is_file():
        return None
    saved = json.loads(file.read_text())
    by_id = {r['rendering_frame']: r for r in calls if r.get('step') == step}
    ids = saved['rendering_frames']
    chosen = [by_id[f] for f in ids]
    if (len(ids) != 6 or sorted(set(ids)) != ids or
            [c['stage'] for c in chosen] != ['initial']*3 + ['verification']*3 or
            not chosen[-1].get('verification_ready') or
            not all(accepted(c) for c in chosen) or
            saved['sim_times'] != [c['sim_time'] for c in chosen] or
            saved.get('call_ids', [c['call_id'] for c in chosen]) != [c['call_id'] for c in chosen]):
        raise ValueError(f'Station {step} evidence differs from recording')
    return chosen


def station(canvas, step, scene, proof, station_data, checks, calls):
    x = 32 + (step-1)*714
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((x, 172, x+692, 1146), 15, BG, GRID, 2)
    d.ellipse((x+23, 194, x+67, 238), SKY)
    text(d, x+45, 215, step, 24, BLUE, 'mm', 'Bold')
    text(d, x+84, 214, STATIONS[scene][step-1], 29, TEXT, weight='Bold')
    if proof is None:
        initial = [r for r in calls if r.get('step') == step and r.get('stage') == 'initial' and
                   r.get('initial_ready') and accepted(r)]
        if not initial:
            text(d, x+346, 583, '未取得本站完整初识证据', 25, MUTED, 'mm')
            return
        chosen = initial[-1]
        verify = []
    else:
        chosen = proof[2]
        verify = proof[3:]
    passed = checks.get(f'step_{step}_six_frames') and checks.get(f'step_{step}_stationary')
    text(d, x+667, 215, '停车复核通过' if passed else '停车复核待核查', 22,
         TEAL if passed else RED, 'rm')
    canvas.paste(evidence(chosen, 640), (x+26, 255))
    _, detail, _ = decision(chosen)
    item = accepted(chosen)
    if item.get('api_kind') and item.get('observed_kind'):
        detail = f"原框 {SHORT.get(item['api_kind'], '其他')}    RGB-D {SHORT.get(item['observed_kind'], '待判定')} {item['height_m']:.2f} m"
    source = '局部图' if chosen.get('zoom') else '初识'
    text(d, x+26, 765, f"{source} #{chosen['call_id']}    /    {chosen['sim_time']:.2f} s", 21, MUTED)
    text(d, x+667, 765, detail, 22, BLUE, 'rm')
    d.line((x+26, 798, x+666, 798), GRID, 2)
    if not verify:
        text(d, x+346, 915, '已初识，未取得三帧停车复核证据', 24, MUTED, 'mm')
        return
    text(d, x+26, 833, '停车后连续复核', 22, weight='Bold')
    text(d, x+667, 833, f"{verify[0]['sim_time']:.2f}–{verify[-1]['sim_time']:.2f} s", 21, MUTED, 'rm')
    for i, row in enumerate(verify):
        x0 = x + 26 + 218*i
        canvas.paste(evidence(row, 204), (x0, 866))
        text(d, x0+102, 1047, f"帧 {row['rendering_frame']}    /    #{row['call_id']}", 19, TEAL, 'mm')
    elapsed = station_data.get('verification_stop_s')
    gap = station_data.get('target_clearance_m')
    text(d, x+26, 1102, '实测停车   ' + value(elapsed, ' s'), 22)
    text(d, x+667, 1102, '车体至目标净距   ' + value(gap, ' m'), 22, TEXT, 'rm')


def sheet(folder, *, badge=None):
    info = json.loads((folder/'result.json').read_text())
    report = json.loads((folder/'check.json').read_text())
    if info['tag'] != report['tag'] or info['tag'] != folder.name or info['task'] not in ('u4','u5'):
        raise ValueError('Expected one U4/U5 recording and matching audit')
    checks, metrics = report['checks'], report['metrics']
    calls = read_calls(folder)
    if not calls or info['instruction'] != calls[0].get('instruction'):
        raise ValueError('Missing original instruction')
    by_step = {s['step']: s for s in metrics.get('stations', [])}
    canvas = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(canvas)
    scene = info['scene']
    mission = '蓝车复认' if scene=='revisit' else '托盘与料箱'
    d.rounded_rectangle((32, 24, 204, 88), 11, SKY)
    if variant(info):
        text(d, 784, 56, variant(info), 25, BLUE)
    text(d, 118, 55, badge or f"{info['task'].upper()}   /   实测", 26, BLUE, 'mm', 'Bold')
    title = '全堵停车对照' if info.get('args', {}).get('control') == 'sealed' else '三站导航验收'
    text(d, 231, 54, f'{mission}    {title}', 40, weight='Bold')
    n = sum(bool(s) for s in checks.values())
    verdict = '通过' if report['ok'] else '未通过'
    text(d, 2150, 56, f"独立验收  {verdict}    {n} / {len(checks)}", 27,
         TEAL if report['ok'] else RED, 'rm', 'Bold')
    text(d, 32, 126, info['instruction'], 28)
    for step in (1, 2, 3):
        station(canvas, step, scene, confirmed_frames(folder, step, calls), by_step.get(step, {}), checks, calls)
    d.rounded_rectangle((32, 1171, 2152, 1310), 10, PANEL)
    values = [('实际路程', value(metrics.get('physical_path_m'), ' m')),
              ('仿真时长', value(info.get('sim_seconds'), ' s', 1)),
              ('最小净距', value(metrics.get('min_clearance_m'), ' m', 3)),
              ('接触报告', value(metrics.get('contact_reports'), ' 次', 0)),
              (BRAIN.get(), f"{len(calls)} 次"),
              ('PPO 推理', value(metrics.get('ppo_steps'), ' 次', 0)),
              ('规划路径', value(metrics.get('plans'), ' 条', 0))]
    for j, (key, field) in enumerate(values):
        x = 183 + j*303
        if j:
            d.line((x-151, 1196, x-151, 1284), GRID, 2)
        text(d, x, 1209, key, 22, MUTED, 'mm')
        text(d, x, 1262, field, 31, TEXT, 'mm', 'Bold')
    notes = []
    for key, label in [('entry_distractor_rejected', '排除入口干扰车'), ('same_cart_reidentified', '复认同一辆车'),
                       ('forklift_changed_cart', '叉车换位'), ('actual_encounter', '实际交会'),
                       ('stationary_hold', '制动保持'), ('resumed_motion', '恢复行驶'),
                       ('side_traversal', '侧道通行'), ('main_return', '原主道返回'),
                       ('same_goal_reroute', '同目标改道'), ('sensor_confirmed_clear', '清障复扫')]:
        if key in checks:
            notes.append(label + ('通过' if checks[key] else '未通过'))
    if metrics.get('brake_hold_s') is not None:
        notes.append('停车等待 ' + value(metrics['brake_hold_s'], ' s'))
    if not info.get('ok') and info.get('reason'):
        notes.append('结束原因   ' + info['reason'])
    if not notes:
        notes = [f"已知面积  {value(metrics.get('initial_known_m2'),' m²',1)}  →  "
                 f"{value(metrics.get('final_known_m2'),' m²',1)}",
                 '逐段路径核查' + ('通过' if checks.get('known_paths') else '未通过')]
    line(d, 34, 1351, '    /    '.join(notes), 2110, 23, TEXT)
    line(d, 34, 1401, '图像来自本局车载相机。上排为接近前的第 3 帧，下排为停车复核的 3 个新帧。'
         '帧号对应仿真相机，# 对应请求编号，时间为仿真秒。', 2110, 21, MUTED)
    d.line((32, 1440, 2152, 1440), GRID)
    text(d, 33, 1469, f"Isaac Sim    /    ROS 2    /    SLAM Toolbox    /    NavFn    /    PPO V3 第 2700 轮", 19, MUTED)
    text(d, 2151, 1469, info['tag'], 19, MUTED, 'rm')
    return canvas


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--name', help='另存文件名，不带扩展名')
    args = parser.parse_args()
    stem = args.name or args.tag+'_summary'
    if any(not re.fullmatch('[a-zA-Z0-9_-]+', item) for item in (args.tag, stem)):
        parser.error('Invalid tag or output name')
    dest = ROOT/'outputs/videos'/(stem+'.png')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        file = Path(tmp)/dest.name
        sheet(RUNS/args.tag).save(file)
        dest.hardlink_to(file)
    print(dest)
