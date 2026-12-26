#!/usr/bin/env python3
"""P2 受控视觉验收，真实 API 或逐帧离线重放。不会合成导航或停车结果。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from brain import NavigationAgent
from vlm.openai_compatible import OpenAICompatibleClient, get_api_key


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(folder, output, groups, replay):
    client = None if replay else OpenAICompatibleClient(
        get_api_key(), image_root=folder,
        base_url=os.environ.get('VLM_API_BASE_URL', 'https://api.openai.com/v1'))
    calls = output / 'calls'
    calls.mkdir(parents=True, exist_ok=True)

    def infer(payload, stage):
        request = dict(payload)
        stem = 'instruction'
        if 'image_path' in request:
            path = Path(request['image_path'])
            stem = path.stem
            request.update(image_path=path.name, image_sha256=sha(path),
                           rgbd_sha256=sha(path.with_suffix('.npz')))
        record = calls / f'{stem}.json'
        if record.exists():
            cached = json.loads(record.read_text())
            if cached['stage'] != stage or cached['request'] != request:
                raise ValueError(f'调用参数或原始观测已变化，请选择新的输出目录 {record}')
            return cached['response']
        if replay:
            raise FileNotFoundError(record)
        answer = client.infer(payload, 60)
        record.write_text(json.dumps(dict(stage=stage, request=request, response=answer),
                                     ensure_ascii=False, indent=2))
        print(stem, answer['text'], flush=True)
        return answer

    agent = NavigationAgent(infer)
    missions = yaml.safe_load((ROOT/'configs/demos/final_missions.yaml').read_text())['missions']
    steps = agent.plan(missions['warehouse_revisit']['instruction'], active_search=True, multi_step=True)
    if (len(steps) != 3 or steps[0].get('relation') != 'beside_forklift'
            or steps[1]['target_category'] != 'bin' or steps[2].get('same_instance_as_step') != 1):
        raise ValueError('正式指令未保留首站关系、第二站料箱或第三站复指')

    def query(pair):
        name, item = pair
        path = folder/item['image']
        height, width = cv2.imread(str(path)).shape[:2]
        if name == 'bin':
            result = agent.ground(steps[1]['target_description'], path, width, height, phase='initial')
        else:
            result = agent.ground_instances(path, width, height,
                phase='verification' if name in ('confirm', 'verify') else 'initial',
                include_forklifts=name in ('entry', 'initial'))
        return item['image'], result

    pairs = [(name, item) for name, group in groups.items() for item in group]
    with ThreadPoolExecutor(max_workers=3) as pool:
        return steps, dict(pool.map(query, pairs))


def evaluate(folder, output, groups, steps, boxes):
    """按采集顺序喂给正式语义任务。末组双车同框是独立附加测试。"""
    from brain.mission import configure_target
    from navigation.revisit_search import revisit_viewpoints
    from perception.grounding import localize_bbox
    from perception.instances import confirmed_instance
    from perception.navigation_task import SemanticNavigationTask

    map_path = ROOT/'outputs/maps/warehouse_revisit.yaml'
    observations = {}
    report = dict(scope='scripted RGB-D probes, no autonomous navigation or stop test',
                  steps=steps, observations=observations, checks={})
    checks = report['checks']

    def task_for(index, dirname, reference=None):
        config = yaml.safe_load((ROOT/'configs/perception/color_baseline.yaml').read_text())
        task = SemanticNavigationTask('pending', config, map_path, output/dirname)
        configure_target(task, steps[index-1], remember=index == 1, reference=reference)
        task.data['step_index'] = index
        return task

    def replay_group(task, name, phase='initial'):
        logs = observations[name] = []
        for item in groups[name]:
            image = item['image']
            rgb = cv2.cvtColor(cv2.imread(str(folder/image)), cv2.COLOR_BGR2RGB)
            with np.load(folder/item['rgbd']) as a:
                frame = task.observe(rgb, a['depth'], a['intrinsics'], a['map_from_optical'],
                                     a['robot_pose'].tolist(), item['rendering_frame'], item['sim_time'],
                                     phase, instance_boxes=boxes[image])
            logs.append(dict(task.data['instance_observations'][-1], image=image,
                             sim_time=frame['sim_time'], robot_pose=frame['robot_pose']))

    def probe(task, start, end):
        replay_group(task, start)
        checks[start] = task.initial_ready() and task.select() is not None
        if not checks[start]:
            return None
        report[start+'_approach_candidate'] = task.data['selected']['approach']
        replay_group(task, end, 'verification')
        report[end+'_checks'] = task.verification_checks()
        checks[end] = task.verification_ready()
        return confirmed_instance(task) if checks[end] else None

    first = task_for(1, 'first')
    replay_group(first, 'entry')
    checks['entry_rejected'] = all(log['decision'] == 'NO_MATCH' and any(
        c['reason'] == 'NO_FORKLIFT_EVIDENCE' for c in log['candidates']) for log in observations['entry'])
    ref = report['first_evidence'] = probe(first, 'initial', 'confirm')
    if not ref:
        return report

    bins = observations['bin'] = []
    for item in groups['bin']:
        box = boxes[item['image']]
        with np.load(folder/item['rgbd']) as a:
            pose = a['robot_pose'].tolist()
            row = dict(item, box=box, robot_pose=pose)
            if box['found']:
                row.update(localize_bbox(box['bbox_xyxy_pixels'], a['depth'], a['intrinsics'],
                                         a['map_from_optical'], max_depth=12.))
            bins.append(row)
    report['map_proposals'] = revisit_viewpoints(
        map_path, pose, ref['position'][:2], ref['observed_poses'], [pose[:2]])
    checks['map_proposal'] = bool(report['map_proposals'])
    revisit = task_for(3, 'return', ref)
    replay_group(revisit, 'wrong')
    checks['wrong_rejected'] = all(log['decision'] == 'NO_MATCH' and any(
        c['reason'] == 'POSITION_MISMATCH' and not c['memory_match']['appearance_ok']
        for c in log['candidates']) for log in observations['wrong'])
    report['return_evidence'] = probe(revisit, 'revisit', 'verify')
    replay_group(task_for(3, 'both', ref), 'both')
    checks['both_disambiguated'] = all(log['decision'] == 'ACCEPT' and len(log['candidates']) == 2
        and sum(c['reason'] == 'POSITION_MISMATCH' for c in log['candidates']) == 1
        for log in observations['both'])
    return report


def score(result, capture):
    """只在所有观测处理结束后使用独立的物体包围盒为实例判定打分。"""
    physical = {p['id']: p for p in capture['props']}
    def inside(point, name):
        obj = physical[name]
        return all(lo - .1 <= x <= hi + .1 for x, lo, hi in zip(
            point, obj['aabb_min'], obj['aabb_max']))

    checks, groups = result['checks'], result['observations']
    result['swapped'] = capture['swapped']
    def closest_cart(center):
        def distance(name):
            body = physical[name]
            xy = [(a + b) / 2 for a, b in zip(body['aabb_min'][:2], body['aabb_max'][:2])]
            return math.dist(xy, center[:2])
        return min(('east_cart', 'west_cart'), key=distance)

    before = capture['scoring']['initial']['truck_center']
    after = capture['scoring']['wrong']['truck_center']
    checks['controlled_crossing'] = (capture['ok'] and math.dist(before[:2], after[:2]) > 2
                                     and closest_cart(before) == 'east_cart'
                                     and closest_cart(after) == 'west_cart')
    checks['single_bin'] = len(groups.get('bin', [])) == 3 and all(
        'position' in item and inside(item['position'], 'west_bin') for item in groups['bin'])
    for name in ('initial', 'confirm', 'revisit', 'verify', 'both'):
        rows = groups.get(name, [])
        checks[name+'_identity'] = len(rows) == 3 and all(
            sum(c['reason'] == 'ACCEPT' and inside(c['position'], 'east_cart')
                for c in row['candidates']) == 1 for row in rows)
    for name in ('entry', 'wrong', 'both'):
        rows = groups.get(name, [])
        checks[name+'_distractor'] = len(rows) == 3 and all(
            any(c['reason'] != 'ACCEPT' and 'position' in c and inside(c['position'], 'west_cart')
                for c in row['candidates']) for row in rows)
    result['ok'] = bool(result.get('return_evidence')) and all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag', help='原始采集目录名，位于 outputs/runs/scenes')
    parser.add_argument('--replay', action='store_true', help='只读已保存的 VLM 响应，禁止联网')
    parser.add_argument('--out', type=Path, help='独立结果目录，默认 outputs/runs/revisit/p2/<tag>')
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in ('', '.', '..'):
        parser.error('采集目录名无效')
    folder = ROOT/'outputs/runs/scenes'/args.tag
    out = args.out or ROOT/'outputs/runs/revisit/p2'/args.tag
    capture = json.loads((folder/'result.json').read_text())
    groups = capture['groups']
    rows = [item for name in ('entry', 'initial', 'confirm', 'bin', 'wrong', 'revisit', 'verify', 'both')
            for item in groups[name]]
    if (not capture['ok'] or len(groups) != 8 or any(len(g) != 3 for g in groups.values())
            or any(a['rendering_frame'] >= b['rendering_frame'] or a['sim_time'] >= b['sim_time']
                   for a, b in zip(rows, rows[1:]))
            or any(item['image'] != f'{i}.png' or item['rgbd'] != f'{i}.npz' for i, item in enumerate(rows))):
        parser.error('原始采集不完整、画面重复或时序错误')
    steps, boxes = collect(folder, out, groups, args.replay)
    result = evaluate(folder, out, groups, steps, boxes)
    score(result, capture)
    result['source'] = args.tag
    result['distinct_images'] = len({sha(folder/row['image']) for row in rows})
    records = [json.loads(p.read_text())['response'] for p in (out/'calls').glob('*.json')]
    result['api'] = dict(records=len(records), models=sorted({r['model'] for r in records}),
                         median_seconds=float(np.median([r['generation_seconds'] for r in records])))
    (out/'report.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    print(args.tag, 'PASS' if result['ok'] else 'FAIL', result['checks'])
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
