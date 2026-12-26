"""独立离线 U3 核验。仅此处使用场景布置和物理轨迹为本局视觉打分。"""
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import yaml

from brain.agent import NavigationAgent
from navigation.online_vision import INSTRUCTION
from perception.grounding import localize_bbox
from perception.rgbd import optical_to_map

ROOT = Path(__file__).resolve().parents[2]


def _score_point(world, pose, point, obj, tolerance=.10):
    """将当前帧反投影的地图点经车体系转回物理空间，避免整局 SLAM 漂移影响身份评分。"""
    yaw = world[2] - pose[2]
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = point[0] - pose[0], point[1] - pose[1]
    x, y = world[0] + c*u - s*v, world[1] + s*u + c*v
    ox, oy, z = obj['position']
    l, w, h = obj['size_m']
    return (abs(x-ox) <= l/2+tolerance and abs(y-oy) <= w/2+tolerance
            and z-tolerance <= point[2] <= z+h+tolerance)


def _duration(ticks, evaluation, start, finish):
    """Before verification starts, measure uninterrupted standstill that lasts through verification."""
    anchor = evaluation[start]['position']

    def stopped(i):
        p = evaluation[i]['position']
        return (ticks[i]['command'] == [0., 0.] and math.dist(p[:2], anchor[:2]) <= .02
                and abs(math.remainder(p[2]-anchor[2], math.tau)) <= .03)

    if not all(stopped(i) for i in range(start, finish+1)):
        return 0.
    i = start
    while i > 0 and stopped(i-1):
        i -= 1
    return ticks[start]['sim_time'] - ticks[i]['sim_time']


def _valid_input(row, images, mount):
    """核对本局原图、深度、标定、请求和VLM output，按当帧深度重算所有有效框的位置。"""
    path = images / f"rgb_{row['rendering_frame']}.png"
    rgbd = path.with_suffix('.npz')
    if (Path(row['request']['image_path']) != path or
            any(not f.is_file() or sha256(f.read_bytes()).hexdigest() != digest
                for f, digest in [(path, row['image_sha256']), (rgbd, row['rgbd_sha256'])])):
        return False
    if row['decision'] == 'API_ERROR':
        return row['xy'] is None
    with np.load(rgbd, allow_pickle=False) as a:
        k, depth, tf = a['intrinsics'], a['depth'], a['map_from_optical']
    if not np.allclose(tf, optical_to_map(row['pose'], mount)):
        return False
    agent = NavigationAgent(lambda payload, stage: row['response'] if payload == row['request'] else {})
    boxes = agent.ground_instances(path, depth.shape[1], depth.shape[0], phase=row['stage'],
                                   include_forklifts=row['stage'] == 'initial')
    for label, key in [('carts', 'candidates'), ('forklifts', 'forklifts')]:
        if boxes[label] != [item['vlm_grounding'] for item in row[key]]:
            return False
        for item in row[key]:
            if 'position' in item:
                estimate = localize_bbox(item['vlm_grounding']['bbox_xyxy_pixels'], depth, k, tf,
                                         max_depth=12., foreground_mode=True)
                if not np.allclose(item['position'], estimate['position']):
                    return False
    targets = [c['position'][:2] for c in row['candidates'] if c.get('reason') == 'ACCEPT']
    return targets == ([row['xy']] if row['xy'] else [])


def audit_vision(folder, result, ticks, evaluation):
    """返回可合并到主评分的检查项、米制与秒制指标。只读取被审计的单个回合。"""
    cfg = yaml.safe_load((ROOT / 'configs/scenes/demos/warehouse_revisit.yaml').read_text())
    target_id = cfg['validation']['revisit_target_id']
    carts = {c['id']: c for c in cfg['warehouse_props'] if c['category'] == 'dolly'}
    target = carts.pop(target_id)
    distractor, = carts.values()
    truck = cfg['forklift_crossing']
    forklift = dict(position=[*truck['waypoints'][0], cfg['scene']['floor_z']], size_m=truck['size'])
    images = ROOT / 'outputs/runs/navigation' / f"{result['tag']}_semantic"
    rows = [json.loads(s) for s in (folder/'vision.jsonl').read_text().splitlines()]
    views = rows[1:]
    good = [r for r in rows if r.get('response', {}).get('backend') == 'api']
    stats = dict(api_calls=len(rows), api_responses=len(good), api_errors=sum(
                 r.get('decision') == 'API_ERROR' for r in rows), api_wall_s=sum(r['wall_s'] for r in rows),
                 api_models=sorted({r['response']['model'] for r in good}),
                 first_seen_s=None, first_seen_range_m=None, verification_stop_s=0.)
    checks = dict(vision_samples_present=bool(views))
    if not views:
        return checks, stats
    plan = rows[0]
    steps = NavigationAgent(lambda payload, stage: plan['response'] if payload == plan['request']
                            else {}).plan(INSTRUCTION, multi_step=True, active_search=True)
    checks['api_instruction'] = (plan['stage'] == 'instruction' and plan['instruction'] == INSTRUCTION
                                 and steps == plan['steps'] and len(steps) == 1
                                 and steps[0].get('relation') == 'beside_forklift')
    checks['api_requests'] = (len(good) >= 2 and all(
        r['call_id'] == i+1 and r['wall_s'] > 0 and r['sim_time_end'] == r['sim_time']
        and (r in good or r.get('decision') == 'API_ERROR') for i, r in enumerate(rows)))
    checks['vision_rgbd_replay'] = all(_valid_input(r, images, cfg['scene']['camera_mount']) for r in views)
    ids = [r['rendering_frame'] for r in views]
    index = {t['sim_time']: i for i, t in enumerate(ticks)}
    poses = {r['sim_time']: r['map_pose'] for r in map(json.loads, (folder/'tf.jsonl').read_text().splitlines())}
    checks['vision_sync'] = (
        all(a < b for a, b in zip(ids, ids[1:]))
        and all(a['sim_time'] < b['sim_time'] for a,b in zip(rows, views))
        and all(r['pose'] == poses.get(r['sim_time']) and r['sim_time'] in index
                and ticks[index[r['sim_time']]]['camera_frame'] == r['rendering_frame']
                and evaluation[index[r['sim_time']]]['sim_time'] == r['sim_time'] for r in views))
    if not checks['vision_sync']:
        return checks, stats

    def physics(row):
        return evaluation[index[row['sim_time']]]['position']

    def inside(row, item, obj):
        return 'position' in item and _score_point(physics(row), row['pose'], item['position'], obj)

    def beside(row):
        return any(c.get('reason') == 'ACCEPT' and inside(row, c, target) and inside(row, f, forklift)
                   and .25 <= math.dist(c['position'][:2], f['position'][:2]) <= 2.2
                   for c in row['candidates'] for f in row['forklifts'])

    entry = physics(views[0])[:2]
    checks['entry_distractor_rejected'] = any(
        math.dist(entry, physics(r)[:2]) < .10 and not r['xy']
        and any(c.get('reason') in ('NO_FORKLIFT_EVIDENCE','NOT_BESIDE_FORKLIFT')
                and inside(r, c, distractor) for c in r['candidates']) for r in views)
    search = [r for r in views if r['stage'] == 'initial' and r['decision'] != 'API_ERROR']
    accepted = [r for r in search if r['xy']]
    first = accepted[0] if accepted else None
    if first:
        stats.update(first_seen_s=first['sim_time'], first_seen_range_m=math.dist(first['pose'][:2], first['xy']))
    end = index[first['sim_time']] if first else len(evaluation)-1
    stats['exploration_m'] = sum(math.dist(a['position'][:2], b['position'][:2])
                                 for a,b in zip(evaluation[:end], evaluation[1:end+1]))
    stats['viewpoint_change_m'] = (math.dist(entry, physics(first)[:2]) if first else
                                   max((math.dist(entry, physics(r)[:2]) for r in search), default=0.))
    checks['viewpoint_changed'] = stats['viewpoint_change_m'] > .25
    evidence_file = folder / 'instance.json'
    if result['args'].get('omit_target'):
        if result['args'].get('max_views'):
            # Count successfully observed stops only. A network failure is
            # never evidence that a cart was absent at the final viewpoint.
            seen = []
            for sample in search:
                if not seen or math.dist(seen[-1],sample['pose'][:2]) > .25:
                    seen.append(sample['pose'][:2])
            stats['observed_stops'] = len(seen)
            checks['absent_search_complete'] = (len(seen) >= result['args']['max_views']
                and views[-1]['decision'] in ('NO_MATCH','AMBIGUOUS'))
        checks['absent_no_false_match'] = (not accepted and not evidence_file.exists()
                                           and not any(r['verification_ready'] for r in views))
        checks['absent_reported'] = (not result['ok'] and result.get('phase') == 'failed'
                                     and any(s in result['reason'] for s in ('预算','未找到')))
        return checks, stats

    checks['relation_identity'] = bool(accepted) and all(beside(r) for r in accepted)
    checks['instance_saved'] = evidence_file.is_file()
    if not checks['instance_saved']:
        return checks, stats
    evidence = json.loads(evidence_file.read_text())
    by_id = dict(zip(ids, views))
    frames = [by_id[f] for f in evidence['rendering_frames']]
    acq, verify = frames[:3], frames[3:]
    checks['six_frames'] = (len(verify) == 3 and evidence['sim_times'] == [r['sim_time'] for r in frames]
                            and all(a['sim_time'] < b['sim_time'] for a,b in zip(frames, frames[1:]))
                            and all(r in accepted for r in acq) and acq[-1]['initial_ready']
                            and verify == views[-3:] and verify[-1]['verification_ready']
                            and all(r['stage'] == 'verification' for r in verify))
    checks['instance_crops'] = (len(evidence['views']) == 2 and all(
        v['rendering_frame'] == r['rendering_frame'] and v['crop'] == f"instance_{r['rendering_frame']}.png"
        and v['crop_sha256'] == sha256((images/v['crop']).read_bytes()).hexdigest()
        for v,r in zip(evidence['views'], (acq[-1], verify[-1]))))
    checks['verified_target'] = all(
        r['xy'] and .4 <= math.dist(r['pose'][:2],r['xy']) <= 1.25
        and math.dist(acq[-1]['xy'], r['xy']) <= .4 and any(
            c.get('reason') == 'ACCEPT' and inside(r, c, target)
            and c['selected_match']['appearance_ok'] for c in r['candidates']) for r in verify)
    stats.update(verified_ranges_m=[math.dist(r['pose'][:2],r['xy']) for r in verify if r['xy']],
                 forklift_ranges_m=[c['forklift_distance_m'] for r in acq for c in r['candidates']
                                    if c.get('reason') == 'ACCEPT'],
                 verification_stop_s=_duration(ticks, evaluation, index[verify[0]['sim_time']],
                                                index[verify[-1]['sim_time']]))
    checks['parked_before_verification'] = stats['verification_stop_s'] >= 1. - 1e-6
    return checks, stats
