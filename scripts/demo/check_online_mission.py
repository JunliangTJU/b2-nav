#!/usr/bin/env python3
"""Offline three-stop U4/U5 audit. Run replay_policy.py on this session first."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from navigation.observed_grid import ObservedGrid
from scripts.demo.check_online_slam import RUNS, rows
from scripts.demo.score_online_mission import physical, stations, dynamics
from sim.mission_controls import prepare_scene

EPS = 1e-6
TRACE = ('frames','ticks','tf','maps','paths','controls','events','evaluation','vision')
V3 = '8952c6aad9a67ecdb187fea5d57fd119466bf61cd8be793e3314573342ededf2'


def audit_motion(d, checks, metrics):
    """Check the U2/U3 invariants for a multi-station, uninterrupted session."""
    ticks, frames, tf, maps = d.ticks, d.frames, d.tf, d.maps
    paths, controls, result = d.paths, d.controls, d.result
    replay_file = d.folder/'replay.json'
    replay = json.loads(replay_file.read_text()) if replay_file.is_file() else {}
    dt = result['dt']
    checks.update(cold_start=tf[0]['map_id'] is None and tf[0]['map_pose'] is None
                  and not any(tf[0]['odom_pose']) and not any(ticks[0]['command']),
                  camera=len(frames)==result.get('frames') and (d.folder/'raw.mp4').stat().st_size>0,
                  ppo_replay=replay.get('ok') is True and replay['control_steps']==len(controls)>0
                  and replay['tag']==d.folder.name and replay['plans']==len(paths)
                  and replay['policy_sha256']==result['ppo']['sha256']==V3,
                  contacts_monitored=bool(result.get('ground')) and bool(result.get('contact_bodies')))
    times = [m['sim_time'] for m in maps]
    checks['map_versions'] = (times==sorted(times) and [m['map_id'] for m in maps]==list(range(1,len(maps)+1))
        and all(f['map_id']==(bisect_right(times,f['sim_time']+EPS) or None) for f in frames+tf))
    checks['expansion'] = maps[-1]['known_m2']>maps[0]['known_m2']>0
    checks['aligned_ticks'] = len(ticks)==len(tf)==len(d.evaluation) and all(
        t['sim_time']==s['sim_time']==e['sim_time'] and abs(t['sim_time']-(i+1)*dt)<EPS
        for i,(t,s,e) in enumerate(zip(ticks,tf,d.evaluation)))
    by_time = {t['sim_time']:t for t in ticks}
    checks['frame_alignment'] = all(f['frame']==i and all(f[k]==v for k,v in by_time[f['sim_time']].items())
                                    for i,f in enumerate(frames))
    sealed = result['args'].get('control')=='sealed'
    expected = {1,2} if sealed else {1,2,3}
    checks['stopped_in_second_leg' if sealed else 'three_legs'] = all(
        [r['step'] for r in trace]==sorted(r['step'] for r in trace)
        and set(r['step'] for r in trace)==expected for trace in (ticks,frames,d.events,paths))
    motion = [(t,s) for t,s in zip(ticks,tf) if any(t['command'])]
    checks['moving_sensors'] = bool(motion) and all(s['map_pose'] and s['tf_status']=='ok'
        and t['scan_time'] is not None and 0<=t['sim_time']-t['scan_time']<=.35+EPS
        and s['map_age_s']<=1.5+EPS for t,s in motion)
    checks['only_ppo_translation'] = all((t['mode']=='ppo' and t['control_id'] is not None
        and controls[t['control_id']]['command']==t['command']
        and 0 <= t['sim_time']-controls[t['control_id']]['sim_time'] <= .05+EPS
        and t['path_id']==controls[t['control_id']]['plan_id']
        and t['step']==paths[t['path_id']]['step'])
        or (not t['command'][0] and t['mode'] in ('path_alignment','terminal_heading'))
        for t,_ in motion)
    checks['applied_controls'] = all(by_time[c['sim_time']]['control_id']==c['control_id']
        and by_time[c['sim_time']]['command']==c['command'] for c in controls)
    checks['stopped'] = all(not any(t['command']) for t in ticks if t['sim_time']>ticks[-1]['sim_time']-1.)
    checks['driven_each_leg'] = {t['step'] for t,_ in motion if t['command'][0] > 0}==expected
    current = None

    def grid(mid):
        nonlocal current
        if current is None or current.version != mid:
            meta = maps[mid-1]
            current = ObservedGrid(np.load(d.folder/meta['file'], allow_pickle=False), meta)
        return current

    bad, gaps = [], []
    for i,p in enumerate(paths):
        mid = bisect_right(times,p['sim_time']+EPS)
        request = bisect_right(times,p['requested_at']+EPS)
        if not (p['path_id']==i and mid==p['map_id'] and request==p['request_map_id']
                and mid>=request>0 and p['requested_at']<=p['sim_time']):
            bad.append(i)
            continue
        gap = grid(mid).path_gap([p['pose'][:2]]+p['path'])
        gaps.append(gap)
        if gap<0 or len(p['path'])<2 or math.dist(p['path'][-1],p['goal'])>.10:
            bad.append(i)
    checks['known_paths'] = bool(paths) and not bad
    bad_steps = 0
    for t,s in motion:
        xy = s['map_pose'][:2]
        remaining = []
        if t['mode']=='ppo':
            path = paths[t['path_id']]['path']
            j = min(range(len(path)),key=lambda k:math.dist(xy,path[k]))
            remaining = path[j:]
        bad_steps += int(grid(s['map_id']).path_gap([xy]+remaining)<0)
    checks['safe_while_moving'] = bad_steps==0
    interruptions = Counter(t['interlock'] for t in ticks if t['interlock'])
    metrics.update(frames=len(frames),sim_seconds=result.get('sim_seconds'),wall_s=result.get('wall_s'),
        map_count=len(maps),initial_known_m2=maps[0]['known_m2'],final_known_m2=maps[-1]['known_m2'],
        plans=len(paths),invalid_path_ids=bad,unsafe_motion_ticks=bad_steps,
        min_path_gap_bound_m=min(gaps,default=None),ppo_steps=len(controls),yield_steps=replay.get('yield_steps'),
        control_interlock_s={k:v*dt for k,v in interruptions.items()},
        max_scan_age_s=max((t['sim_time']-t['scan_time'] for t,_ in motion),default=None))


def check(folder, *, also_u5=False):
    folder = Path(folder)
    result = json.loads((folder/'result.json').read_text())
    scene, task = result['scene'], result['task']
    if task not in ('u4','u5') or scene not in ('revisit','detour'):
        raise ValueError('Expected a U4/U5 mission recording')
    if also_u5:
        if task!='u4' or result['args'].get('stationary'):
            raise ValueError('--also-u5 requires a moving-forklift U4 mission')
        task = 'u5'
        result = dict(result, task=task)
    control = result['args'].get('control','normal')
    if control!='normal' and (also_u5 or task!='u5' or result['args'].get('stationary')):
        raise ValueError('Unexpected U5 control')
    cfg = yaml.safe_load((ROOT/f'configs/scenes/demos/warehouse_{scene}.yaml').read_text())
    cfg = prepare_scene(cfg,control,enclose='perimeter' in result.get('forklift',{}))
    if result['args'].get('swap'):
        a,b = [c for c in cfg['warehouse_props'] if c['category']=='dolly']
        a['position'],b['position'] = b['position'],a['position']
        origin = cfg['forklift_crossing']['waypoints'][0]
        cfg['validation']['revisit_target_id'] = min((a,b),key=lambda c:math.dist(origin,c['position'][:2]))['id']
    spec = yaml.safe_load((ROOT/'configs/demos/final_missions.yaml').read_text())['missions']['warehouse_'+scene]
    checks = dict(run_complete=result.get('ok') is True and result.get('phase')=='finish',
                  original_instruction=result.get('instruction')==spec['instruction'],
                  session_identity=result.get('tag')==folder.name)
    metrics = {}
    if control=='sealed':
        del checks['run_complete']
        checks['safe_refusal'] = (result.get('ok') is False and result.get('phase')=='failed'
            and result.get('error')==result.get('reason') and result.get('reason') in (
                '当前通道及已观测支路均不可达，安全停车', '当前已知通道不通，停车保留原目标'))
        metrics['refusal_reason'] = result.get('reason')
    d = SimpleNamespace(folder=folder, cfg=cfg, spec=spec, result=result,
                        **{k:rows(folder/(k+'.jsonl')) if (folder/(k+'.jsonl')).exists() else []
                           for k in TRACE})
    # A failed or partial experiment should retain the available diagnostics.
    # Keep the motion audit single-threaded without changing the distance
    # transform used in a later incremental candidate replay in this process.
    original_threads = cv2.getNumThreads()
    for audit in (physical, audit_motion, stations, dynamics):
        try:
            if audit is audit_motion:
                cv2.setNumThreads(1)
            audit(d, checks, metrics)
        except (KeyError, IndexError, ValueError, TypeError, OSError, RuntimeError,
                AttributeError, StopIteration, ImportError, cv2.error) as exc:
            checks[audit.__name__+'_evidence'] = False
            metrics[audit.__name__+'_error'] = f'{type(exc).__name__}: {exc}'
        finally:
            if audit is audit_motion:
                cv2.setNumThreads(original_threads)
    report = dict(ok=all(checks.values()), tag=folder.name, task=task, scene=scene,
                  failed=[key for key,passed in checks.items() if not passed], checks=checks, metrics=metrics)
    if also_u5:
        report['source_task'] = 'u4'
    if control!='normal':
        report.update(control=control, mission_completed=result.get('phase')=='finish')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--also-u5', action='store_true',
                        help='Audit a moving U4 run under U5 criteria in a separate u5_check.json')
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.tag):
        parser.error('Invalid tag')
    folder = RUNS/args.tag
    report = check(folder, also_u5=args.also_u5)
    payload = json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)
    out = folder/('u5_check.json' if args.also_u5 else 'check.json')
    if not out.exists():
        with out.open('x', encoding='utf8') as stream:
            stream.write(payload+'\n')
    elif json.loads(out.read_text())!=report:
        raise ValueError(f'Previous audit differs, retained original {out.name}')
    print(payload)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
