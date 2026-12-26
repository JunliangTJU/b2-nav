"""P4 acceptance for a new, unmodified, continuous U5 three-stop run."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.demo.check_online_mission import RUNS, V3, rows
from perception.instances import TRIM_CONTRAST_DELTA, _compare, REVISIT_M


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def save_once(path, data):
    text = json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2)
    if path.exists():
        if read(path) != data:
            raise ValueError(f'核验与已保存的 {path} 不一致，保留原有文件')
    else:
        with path.open('x', encoding='utf8') as stream:
            stream.write(text+'\n')


def travel(ticks, positions):
    """Physics distance by phase. Revisits count re-entries after leaving a cell."""
    if len(ticks) != len(positions) or not ticks:
        raise ValueError('不完整的轨迹')
    known = set()
    cell = None
    repeated, spans = 0, {}
    last = positions[0]['position'][:2]
    # A 0.5 m grid, relative to the start. Require >0.10 m of travel into
    # the new cell to avoid counting boundary jitter during a stop.
    start = last
    for tick, pose in zip(ticks, positions):
        xy = pose['position'][:2]
        phase = tick['phase']
        spans[phase] = spans.get(phase, 0.) + math.dist(xy,last)
        last = xy
        loc = [(p-o)/.5 for p,o in zip(xy,start)]
        new = tuple(math.floor(q+.5) for q in loc)
        if new != cell and max(abs(i-j) for i,j in zip(loc,new))<=.30:
            repeated += int(new in known)
            known.add(new)
            cell = new
    return dict(phase_distance_m=spans, search_and_scout_m=sum(spans.get(k,0.) for k in ('search','scout')),
                visited_cells=len(known), revisited_cells=repeated, cell_size_m=.50, interior_margin_m=.10)


def audit(folder):
    report, sim, replay = [read(folder/name) for name in ('check.json','result.json','replay.json')]
    m, basic = report['metrics'], report['checks']
    scene = sim['scene']
    spec = yaml.safe_load((ROOT/'configs/demos/final_missions.yaml').read_text())['missions']['warehouse_'+scene]
    args, ppo = sim['args'], sim['ppo']
    calls, ticks, poses, events, paths = [rows(folder/(name+'.jsonl')) for name in
                                         ('vision','ticks','evaluation','events','paths')]
    checks = dict(
        session=sim['tag']==folder.name==report['tag']==replay['tag']==args['tag']
            and sim['task']==args['task']==report['task']=='u5' and report['scene']==scene==args['scene']
            and bool(re.fullmatch(f'p4_{scene}_[0-9]{{8}}_[0-9]{{6}}_[0-9]{{6}}',folder.name)),
        dynamic_headless=sim['headless'] and args['control']=='normal' and not any(
            args[k] for k in ('swap','stationary','expire_once','omit_target')),
        original_single_instruction=sum(c['stage']=='instruction' for c in calls)==1
            and sim['instruction']==spec['instruction']==calls[0]['instruction'] and len(calls[0]['steps'])==3,
        accepted_audit=report['ok'] and not report['failed'] and all(basic.values())
            and all(basic[k] for k in ('three_confirmations','cold_start','moving_sensors','known_paths',
                                      'safe_while_moving','vision_rgbd_replay','no_physical_contact',
                                      'triggered_once','sensor_confirmed_clear','stationary_hold')),
        online_inputs=sim['map_source']=='slam_toolbox /map' and sim['odom_initial']==[0,0,0]
            and sim['inputs']==['/scan','/tf','/odom','/clock','RGB-D'] and ppo['map'] is None
            and ppo['observation_source']=='live_laser_and_slam_occupancy_and_robot_depth',
        policy=replay['ok'] and not ppo['rpp_fallback'] and ppo['checkpoint_iteration']==2700
            and ppo['sha256']==V3==replay['policy_sha256'] and replay['control_steps']==m['ppo_steps']>0
            and max(replay['max_abs_error'].values())<=replay['atol'],
        same_session_progress=[e['step'] for e in events if e['event']=='advance']==[2,3]
            and [e['step'] for e in events if e['event']=='confirmed']==[1,2,3],
        three_stops=[s['step'] for s in m['stations']]==[1,2,3] and all(
            s['verification_stop_s']>=1.-1e-6 and len(s['rendering_frames'])==6 and
            basic[f"step_{s['step']}_six_frames"] and basic[f"step_{s['step']}_physical_identity"]
            for s in m['stations']),
        no_contact=m['min_clearance_m']>0 and m['contact_reports']==0)
    metrics=travel(ticks, poses)
    metrics.update(api_wall_s=m['api_wall_s'], api_calls=m['api_calls'], api_errors=m['api_errors'],
                   extra_backoff_s=sum(r.get('backoff_s',0.) for r in calls),
                   ppo_max_error=max(replay['max_abs_error'].values()),
                   sources=[p['source'] for p in paths], base_checks=len(basic),
                   first_seen=[{k:s[k] for k in ('step','kind','first_seen_s','first_seen_range_m')}
                               for s in m['stations']])
    if scene=='revisit':
        ref=read(folder/'instance_1.json')
        rejected=[_compare(c,ref,REVISIT_M) for r in calls if r.get('kind')=='beside'
                  and math.hypot(*r['pose'][:2])<.10 for c in r['candidates'] if c.get('appearance')
                  and c.get('reason') in ('NO_FORKLIFT_EVIDENCE','NOT_BESIDE_FORKLIFT')]
        metrics.update(entry_comparisons=rejected, trim_threshold=TRIM_CONTRAST_DELTA)
        checks['crossing_and_revisit']=all(basic[k] for k in (
            'entry_distractor_rejected','viewpoint_changed','forklift_changed_cart',
            'same_cart_reidentified','actual_encounter','resumed_motion'))
        checks['six_fresh_matches']=len(m['stations'][2]['memory_deltas_m'])==6 and (
            m['stations'][2]['times_s'][0]>m['stations'][1]['times_s'][-1])
    else:
        checks['full_detour_and_return']=all(basic[k] for k in (
            'main_planned_before_trigger','same_goal_reroute','side_traversal','truck_held_until_release',
            'main_planned_after_release','main_return'))
        # A previously known side path is valid under the mission contract.
        # Keep evidence of NEW discovery separate from physical traversal.
        metrics['side_discovery_observed']=m.get('side_discovery_observed',False)
        metrics['side_known_at_blockage']=m['side_known_at_blockage']
        metrics['goal_before_and_after']=[p['goal'] for p in paths if p['step']==2 and p['phase']=='approach']
    return dict(tag=folder.name,scene=scene,ok=all(checks.values()),checks=checks,
                failed=[k for k,v in checks.items() if not v],metrics=metrics)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    arg=parser.parse_args()
    if not re.fullmatch(r'p4_(revisit|detour)_\d{8}_\d{6}_\d{6}',arg.tag):
        parser.error('需要本轮独立冷启动的标签')
    folder=RUNS/arg.tag
    verdict=audit(folder)
    save_once(folder/'p4.json',verdict)
    print(json.dumps(verdict,ensure_ascii=False))
    sys.exit(0 if verdict['ok'] else 1)
