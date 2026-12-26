#!/usr/bin/env python3
"""Offline U2/U3 audit against recorded SLAM, actuation and independent physics."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
import cv2
import numpy as np
from score_online_physics import score
from check_online_slam import RUNS, rows

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from navigation.observed_grid import ObservedGrid

EPS = 1e-6


def check(folder):
    result = json.loads((folder/'result.json').read_text())
    replay = json.loads((folder/'replay.json').read_text())
    frames, ticks, tf, maps, paths, controls, events, evaluation = (
        rows(folder/(key+'.jsonl')) for key in ('frames','ticks','tf','maps','paths',
                                                 'controls','events','evaluation'))
    negative = result['args']['omit_target']
    checks, metrics = score(folder,result)
    checks.update(run_complete=(not result['ok'] and result['phase']=='failed' if negative
                                else result['ok'] and result['phase']=='finish'),
                  cold_start=tf[0]['map_id'] is None and tf[0]['map_pose'] is None
                  and not any(tf[0]['odom_pose']) and not any(ticks[0]['command']),
                  camera=len(frames)==result['frames'] and (folder/'raw.mp4').stat().st_size>0,
                  ppo_replay=replay['ok'] and replay['control_steps']==len(controls)>0
                  and replay['tag']==folder.name,
                  contacts_monitored=bool(result['ground']) and bool(result['contact_bodies']))
    times = [m['sim_time'] for m in maps]
    checks['map_versions'] = (times==sorted(times) and [m['map_id'] for m in maps]==list(range(1,len(maps)+1))
        and all(f['map_id']==(bisect_right(times,f['sim_time']+EPS) or None) for f in frames+tf))
    checks['expansion'] = maps[-1]['known_m2']>maps[0]['known_m2']>0
    checks['aligned_ticks'] = len(ticks)==len(tf)==len(evaluation) and all(
        t['sim_time']==s['sim_time']==e['sim_time'] for t,s,e in zip(ticks,tf,evaluation))
    index = {t['sim_time']:t for t in ticks}
    checks['frame_alignment'] = all(all(f[k]==v for k,v in index[f['sim_time']].items()) for f in frames)
    motion = [(t,s) for t,s in zip(ticks,tf) if any(t['command'])]
    checks['moving_sensors'] = bool(motion) and all(s['map_pose'] and s['tf_status']=='ok'
        and t['scan_time'] is not None and 0<=t['sim_time']-t['scan_time']<=.35+EPS
        and s['map_age_s']<=1.5+EPS for t,s in motion)
    checks['only_ppo_translation'] = all((t['mode']=='ppo' and t['control_id'] is not None
        and controls[t['control_id']]['command']==t['command']
        and t['path_id']==controls[t['control_id']]['plan_id'])
        or (not t['command'][0] and t['mode'] in ('path_alignment','terminal_heading'))
        for t,_ in motion)
    checks['applied_controls'] = all(index[c['sim_time']]['control_id']==c['control_id']
        and index[c['sim_time']]['command']==c['command'] for c in controls)
    checks['stopped'] = all(not any(t['command']) for t in ticks if t['sim_time']>ticks[-1]['sim_time']-1.)
    cv2.setNumThreads(1)
    bad, gaps = [], []
    for i,p in enumerate(paths):
        mid = bisect_right(times,p['sim_time']+EPS)
        request = bisect_right(times,p['requested_at']+EPS)
        assert p['path_id']==i and mid==p['map_id'] and request==p['request_map_id'] and request>0
        meta = maps[mid-1]
        raw = np.load(folder/meta['file'],allow_pickle=False)
        g = ObservedGrid(raw,meta)
        gap = g.path_gap([p['pose'][:2]]+p['path'])
        gaps.append(gap)
        if gap<0 or len(p['path'])<2 or math.dist(p['path'][-1],p['goal'])>.10:
            bad.append(i)
    checks['known_paths'] = bool(paths) and not bad
    # Audit the entire remaining polyline on each moving tick. Includes the
    # short connection from actual SLAM pose to nearest path sample.
    current = None
    bad_steps = 0
    for t,s in motion:
        if s['map_id']!=current:
            current = s['map_id']
            meta = maps[current-1]
            g = ObservedGrid(np.load(folder/meta['file'],allow_pickle=False),meta)
        xy = s['map_pose'][:2]
        remaining = []
        if t['mode']=='ppo':
            path = paths[t['path_id']]['path']
            j = min(range(len(path)),key=lambda k:math.dist(xy,path[k]))
            remaining = path[j:]
        bad_steps += int(g.path_gap([xy]+remaining)<0)
    checks['safe_while_moving'] = bad_steps==0
    expired = [e for e in events if e['event']=='invalidate']
    if result['args']['expire_once'] or expired:
        holds = []
        for e in expired:
            later = next((p for p in paths if p['sim_time']>e['sim_time']),None)
            if not later:
                break
            hold = [t for t in ticks if e['sim_time']<=t['sim_time']<=later['sim_time']]
            holds.append(dict(stop_s=hold[-1]['sim_time']-hold[0]['sim_time'],
                        stopped=all(not any(t['command']) for t in hold),
                        same_goal=later['goal']==e['goal'],newer_map=later['map_id']>e['map_id']))
        metrics['replans'] = holds
        checks['stop_replan'] = len(holds)==len(expired)>0 and all(
            h['stopped'] and h['stop_s']>=.45 and h['same_goal'] and h['newer_map'] for h in holds)
    if result['task']=='u2':
        checks['round_trip'] = all(any(t['phase']==leg and t['command'][0]>0 for t,_ in motion)
                              for leg in ('outbound','inbound')) and metrics['max_displacement_m']>1.
        checks['auto_selected'] = all(e['goal'] in e['candidates'] for e in events if e['event']=='choose')
    else:
        from audit_online_vision import audit_vision
        vchecks, vmetrics = audit_vision(folder,result,ticks,evaluation)
        checks.update(vchecks)
        metrics.update(vmetrics)
    interruptions = Counter(t['interlock'] for t in ticks if t['interlock'] and
        t['phase'] in ('outbound','inbound','search','approach') and t['interlock']!='planning')
    metrics.update(frames=len(frames),sim_seconds=result['sim_seconds'],wall_s=result['wall_s'],
        map_count=len(maps),initial_known_m2=maps[0]['known_m2'],final_known_m2=maps[-1]['known_m2'],
        plans=len(paths),invalid_path_ids=bad,unsafe_motion_ticks=bad_steps,
        min_path_gap_bound_m=min(gaps,default=None),ppo_steps=len(controls),yield_steps=replay['yield_steps'],
        control_interlock_s={k:v*result['dt'] for k,v in interruptions.items()},
        max_scan_age_s=max((t['sim_time']-t['scan_time'] for t,_ in motion),default=None))
    return dict(ok=all(checks.values()),tag=folder.name,task=result['task'],checks=checks,metrics=metrics)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('tag')
    args = p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.tag):
        p.error('Invalid tag')
    folder = RUNS/args.tag
    report = check(folder)
    payload = json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)
    out = folder/'check.json'
    if not out.exists():
        with out.open('x') as stream:
            stream.write(payload+'\n')
    elif json.loads(out.read_text())!=report:
        raise ValueError('Previous audit differs, retained original check.json')
    print(payload)
    raise SystemExit(0 if report['ok'] else 1)
