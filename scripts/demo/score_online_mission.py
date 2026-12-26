"""Offline U4/U5 scoring. World geometry and evaluator poses stay in this module."""
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np

from brain.agent import NavigationAgent
from perception.instances import _compare, REVISIT_M
from scripts.demo.audit_online_vision import _duration, _score_point
from scripts.demo.check_detour import _passage, _inside, _clear
from scripts.demo.score_online_physics import _envelopes, _stop, RADIUS, EPS
from sim.forklift_crossing import footprint_gap
from sim.mission_controls import SIDE_BARRIER, SHORT_HOLD

ROOT = Path(__file__).resolve().parents[2]
KINDS = {'revisit': ('beside', 'single', 'revisit'), 'detour': ('loaded','stack','empty')}


def physical(d, checks, metrics):
    """Conservative signed distance to the extra props and moving truck at every tick."""
    boxes = _envelopes(d.cfg, None)
    _, length, width = boxes.pop('forklift')
    samples = d.evaluation
    dt = d.result['dt']
    absent = d.result['args'].get('control')=='absent'
    closest, gaps, trace = [], [], []
    for i,s in enumerate(samples):
        p, truck, t = s['position'], s['truck'], s['sim_time']
        if not (len(p)==3 and all(map(math.isfinite, (*p,t)))
                and (truck is None if absent else len(truck)==3 and all(map(math.isfinite,truck)))
                and abs((i+1)*dt-t)<EPS):
            raise ValueError('Invalid physics sample '+str(i))
        gap, name = min((footprint_gap(p,*box,radius=RADIUS), key) for key,box in boxes.items())
        g = None
        if not absent:
            g = footprint_gap(p, truck, length, width, radius=RADIUS)
            gaps.append(g)
            gap, name = min((gap,name), (g, 'forklift'))
        closest.append((gap, t, name))
        trace.append(json.dumps(dict(sim_time=t, clearance_m=gap, truck_clearance_m=g),allow_nan=False)+'\n')
    gap, at, key = min(closest)
    stats = d.result
    poses = [s['position'] for s in samples]
    truck = stats.get('forklift', {})
    metrics.update(min_clearance_m=gap, min_clearance_at_s=at, nearest_obstacle=key,
        min_truck_clearance_m=min(gaps,default=None), contact_reports=stats.get('contact_reports'),
        physical_samples=len(samples), robot_radius_m=RADIUS,
        clearance_model='oriented prop boxes' if absent else 'oriented prop boxes + moving forklift incl. forks',
        physical_path_m=sum(math.dist(a[:2],b[:2]) for a,b in zip(poses,poses[1:])))
    checks.update(physical_timeline=dt>0 and abs(samples[-1]['sim_time']-stats.get('sim_seconds',-1.))<EPS,
        no_physical_contact=stats.get('contact_reports')==0 and not stats.get('contact_pairs')
        and truck.get('contact_reports')==0 and all(s.get('contact_reports',0)==0 for s in samples),
        positive_physical_clearance=gap>0)
    drift, yaw = _stop(poses[-1-round(1./dt):])
    metrics.update(final_stop_drift_m=drift, final_stop_yaw_rad=yaw)
    checks['physical_final_stop'] = len(poses)>round(1./dt) and drift<=.01 and yaw<=.05
    file = d.folder/'clearance.jsonl'
    payload = ''.join(trace)
    if file.exists():
        if file.read_text()!=payload:
            raise ValueError('Prior clearance recording differs, retained original')
    else:
        with file.open('x',encoding='utf8') as stream:
            stream.write(payload)


def _plan(row, instruction, scene):
    def infer(request, stage):
        return row['response'] if request==row['request'] and stage==row['stage'] else {}
    if row.get('instruction') != instruction or row['stage']!='instruction' or row.get('step')!=0:
        return False
    steps = NavigationAgent(infer).plan(instruction, multi_step=True, active_search=True,
                                       instance_locations=row.get('instance_locations') is True)
    if len(steps)!=3 or steps!=row['steps'] or steps[1].get('target_color')!='purple':
        return False
    cats = [s['target_category'] for s in steps]
    first, middle, last = [s['target_description'] for s in steps]
    if scene=='revisit':
        return (cats==['dolly','bin','dolly'] and '单' in middle and steps[0].get('relation')=='beside_forklift'
                and steps[2].get('same_instance_as_step')==1)
    return (cats==['pallet','bin','pallet'] and '右' in first and '纸箱' in first
            and ('上下' in middle or '叠' in middle) and '左' in last and '空' in last)


def _identity(kind, config):
    # Tall loads and stacked bins can localize on either of their visible surfaces.
    if kind in ('beside','revisit'):
        target = config['validation']['revisit_target_id']
        return (target,), next(c['id'] for c in config['warehouse_props']
                               if c['category']=='dolly' and c['id']!=target)
    return {'single': (('west_bin',),'stack_bottom'),
            'stack': (('stack_bottom','stack_top'),'single_bin'),
            'loaded': (('dispatch_right','carton_1','carton_2','carton_3','carton_4'),'dispatch_left'),
            'empty': (('dispatch_left',),'dispatch_right')}[kind]


def _crop(record, row, images):
    candidate = next(c for c in row['candidates'] if c.get('reason')=='ACCEPT')
    name = record['crop']
    return (name == candidate.get('crop') and Path(name).name == name and
            record['rendering_frame']==row['rendering_frame'] and
            record['crop_sha256']==candidate['crop_sha256']==sha256((images/name).read_bytes()).hexdigest())


def _close_stop(result):
    return result['scene']=='revisit' and result.get('args',{}).get('close_stop') is True


def _stop_ranges(d, index, verify, box, station):
    """Check each camera exposure against the horizontal robot-center distance.

    Surface observations and the independent physical envelope can differ.
    Do not use a three-frame mean or a radius-subtracted gap as the stop range.
    """
    ranges = station['verified_ranges_m']
    if not _close_stop(d.result):
        return (all(.40-EPS<=r<=1.25+EPS for r in ranges),
                station['target_clearance_m']+RADIUS<=1.25)
    physical = [footprint_gap(d.evaluation[index[r['sim_time']]]['position'],*box,
                              radius=RADIUS)+RADIUS for r in verify]
    station.update(verification_max_distance_m=.50, physical_ranges_m=physical)
    return (len(ranges)==3 and all(.40<=r<=.50 for r in ranges),
            len(physical)==3 and all(RADIUS<r<=.50 for r in physical))


def _station(d, index, images, step, kind, evidence, checks, station):
    """Tie six distinct camera exposures to actual objects and a continuous physical stop."""
    views = [v for v in d.vision[1:] if v['step']==step]
    by_frame = {v['rendering_frame']:v for v in views}
    ids = evidence['rendering_frames']
    records = [by_frame[f] for f in ids]
    prefix = f'step_{step}_'
    acq, verify = records[:3], records[3:]
    station.update(rendering_frames=ids, times_s=[r['sim_time'] for r in records])
    if len(verify)!=3 or len(set(ids))!=6 or sorted(ids)!=ids:
        checks[prefix+'six_frames'] = False
        return
    checks[prefix+'six_frames'] = (
        evidence['source_step']==step and evidence['kind']==kind and
        evidence['call_ids']==[r['call_id'] for r in records] and
        evidence['sim_times']==station['times_s'] and all(v['kind']==kind and v['decision']=='ACCEPT'
            and v['xy'] and v['response']['backend']=='api' for v in records)
        and all(v['stage']=='initial' for v in acq) and acq[-1]['initial_ready']
        and acq==[v for v in views if v['stage']=='initial'][-3:]
        and all(v['stage']=='verification' for v in verify) and verify==views[-3:]
        and verify[-1]['verification_ready'] and len([v for v in views if v['verification_ready']])==1)
    checks[prefix+'crops'] = (len(evidence['views'])==2 and
        all(_crop(v,r,images) for v,r in zip(evidence['views'],(acq[-1],verify[-1]))))
    start, end = (index[r['sim_time']] for r in (verify[0],verify[-1]))
    elapsed = _duration(d.ticks, d.evaluation, start, end)
    station.update(verification_stop_s=elapsed,
                   verified_ranges_m=[math.dist(r['pose'][:2],r['xy']) for r in verify])
    checks[prefix+'stationary'] = elapsed>=1.-EPS
    targets, distractor = _identity(kind,d.cfg)
    props = {r['id']:r for r in d.cfg['warehouse_props']}
    boxes = _envelopes(d.cfg,None)
    station.update(targets=list(targets), distractor=distractor)
    pose = d.evaluation[end]['position']
    station['target_clearance_m'] = footprint_gap(pose,*boxes[targets[0]],radius=RADIUS)
    station['distractor_clearance_m'] = footprint_gap(pose,*boxes[distractor],radius=RADIUS)
    views_close, physical_close = _stop_ranges(d,index,verify,boxes[targets[0]],station)
    checks[prefix+'close_views'] = views_close
    checks[prefix+'physical_identity'] = (0<station['target_clearance_m']<station['distractor_clearance_m']
                                         and physical_close)
    def sample(r):
        return d.evaluation[index[r['sim_time']]]
    def inside(r,c,obj):
        return 'position' in c and _score_point(sample(r)['position'],r['pose'],c['position'],obj)
    candidates = []
    for r in records:
        accepted = [c for c in r['candidates'] if c.get('reason')=='ACCEPT']
        if len(accepted)!=1 or accepted[0]['position'][:2]!=r['xy']:
            checks[prefix+'unique'] = False
            return
        candidates.append(accepted[0])
    checks[prefix+'rgbd_identity'] = all(any(inside(r,c,props[k]) for k in targets)
                                         for r,c in zip(records,candidates))
    if kind not in ('beside','revisit'):
        pallet = kind in ('loaded','empty')
        threshold = .85 if pallet else .50
        checks[prefix+'association'] = all(
            math.dist(r['xy'],acq[-1]['xy'])<=threshold+EPS and c['selected_match']['position_ok']
            for r,c in zip(verify,candidates[3:]))
        if pallet:
            checks[prefix+'entrance_side'] = all(
                c['api_kind']==kind and (c['position'][1]>0)==(kind=='empty') for c in candidates)
        checks[prefix+'arrangement'] = all(c.get('observed_kind')==kind for c in candidates)
        return
    checks[prefix+'instance_memory'] = (evidence['source_step']==step and
        evidence['observed_poses']==[r['pose'] for r in (acq[-1],verify[-1])] and
        np.allclose(evidence['position'],np.median([c['position'] for c in candidates],axis=0)) and
        all(abs(evidence['appearance'][key]-np.median([c['appearance'][key] for c in candidates]))<EPS
            for key in ('blue_hue','trim_contrast')))
    checks[prefix+'association'] = all(
        c.get('selected_match')==_compare(c,candidates[2],.40) and c['selected_match']['position_ok']
        and c['selected_match']['appearance_ok'] for c in candidates[3:])
    if kind=='revisit':
        source = json.loads((d.folder/'instance_1.json').read_text())
        matches = [_compare(c,source,REVISIT_M) for c in candidates]
        checks['same_cart_reidentified'] = (
            source['rendering_frames'][-1]<ids[0] and
            all(c.get('memory_match')==m and m['position_ok'] and m['appearance_ok']
                for c,m in zip(candidates,matches)))
        station['memory_deltas_m'] = [m['distance_m'] for m in matches]
        return
    entry = d.evaluation[0]['position'][:2]
    checks['entry_distractor_rejected'] = any(
        math.dist(entry,sample(v)['position'][:2])<.10 and not v['xy'] and any(
            c.get('reason') in ('NO_FORKLIFT_EVIDENCE','NOT_BESIDE_FORKLIFT') and
            inside(v,c,props[distractor]) for c in v['candidates']) for v in views)
    checks['viewpoint_changed'] = math.dist(entry,sample(acq[0])['position'][:2])>.25
    def beside(r):
        truck = dict(position=[*sample(r)['truck'][:2],d.cfg['scene']['floor_z']],
                     size_m=d.cfg['forklift_crossing']['size'])
        return any(inside(r,f,truck) and .25<=math.dist(r['xy'],f['position'][:2])<=2.2
                   for f in r['forklifts'])
    checks['forklift_relation'] = all(beside(r) for r in acq)


def _blocked_station(d, index, samples, checks, station):
    """A blocked trial must still acquire the actual stack before attempting it."""
    records = samples[-3:]
    stack = [p for p in d.cfg['warehouse_props'] if p['id'] in _identity('stack',d.cfg)[0]]
    checks['no_false_confirmation'] = (all(v['stage']=='initial' for v in samples)
        and not any((d.folder/f'instance_{i}.json').exists() for i in (2,3)))
    checks['step_2_acquired'] = bool(len(records)==3 and records[-1]['initial_ready'] and all(
        r['kind']=='stack' and r['decision']=='ACCEPT' and r['xy'] and any(
            c.get('reason')=='ACCEPT' and c.get('observed_kind')=='stack'
            and c['position'][:2]==r['xy'] and any(
                _score_point(d.evaluation[index[r['sim_time']]]['position'],r['pose'],c['position'],p)
                for p in stack) for c in r['candidates']) for r in records))
    station.update(confirmed=False, acquisition_frames=[r['rendering_frame'] for r in records])


def stations(d, checks, metrics):
    from scripts.demo.replay_mission_vision import replay_row
    scene = d.result['scene']
    calls = d.vision
    plan, views = calls[0], calls[1:]
    metrics.update(api_calls=len(calls),api_errors=sum(r.get('decision')=='API_ERROR' for r in calls),
        api_wall_s=sum(r['wall_s'] for r in calls),stations=[])
    checks['api_instruction'] = _plan(plan,d.spec['instruction'],scene)
    checks['api_requests'] = bool(views and all(
        r['call_id']==i+1 and r['wall_s']>0 and r['sim_time']==r['sim_time_end']
        and (r.get('response',{}).get('backend')=='api' or r.get('decision')=='API_ERROR')
        for i,r in enumerate(calls)) and sum(r['stage']=='instruction' for r in calls)==1)
    images = ROOT/'outputs/runs/navigation'/f'{d.folder.name}_semantic'
    mount = d.cfg['scene']['camera_mount']
    index = {t['sim_time']:i for i,t in enumerate(d.ticks)}
    ids = [r['rendering_frame'] for r in views]
    sealed = d.result.get('args',{}).get('control')=='sealed'
    expected = [1,2] if sealed else [1,2,3]
    checks['vision_sync'] = (
        all(a<b for a,b in zip(ids,ids[1:])) and all(a['sim_time']<b['sim_time'] for a,b in zip(calls,views))
        and [key for key,_ in groupby(r['step'] for r in views)]==expected
        and all(d.ticks[index[r['sim_time']]]['camera_frame']==r['rendering_frame']
                and d.tf[index[r['sim_time']]]['map_pose']==r['pose']
                and (d.ticks[index[r['sim_time']]]['step']==r['step'] or
                     (r['verification_ready'] and d.ticks[index[r['sim_time']]]['step']==r['step']+1))
                for r in views))
    confirmed = [r for r in d.events if r['event']=='confirmed']
    checks['first_confirmed_only' if sealed else 'three_confirmations'] = (
        [(r['step'],r['kind'],r['sim_time']) for r in confirmed]
        == [(r['step'],r['kind'],r['sim_time']) for r in views if r['verification_ready']]
        and [r['step'] for r in confirmed]==([1] if sealed else expected))
    for step,kind in zip(expected,KINDS[scene]):
        samples = [r for r in views if r['step']==step]
        station = dict(step=step,kind=kind,api_calls=len(samples),
                       api_wall_s=sum(r['wall_s'] for r in samples))
        first = next((r for r in samples if r['stage']=='initial' and r['xy']),None)
        if first:
            station.update(first_seen_s=first['sim_time'], first_seen_range_m=math.dist(first['pose'][:2],first['xy']))
        positions = [r['position'][:2] for t,r in zip(d.ticks,d.evaluation) if t['step']==step]
        station['physical_path_m'] = sum(math.dist(a,b) for a,b in zip(positions,positions[1:]))
        metrics['stations'].append(station)
        if sealed and step==2:
            _blocked_station(d,index,samples,checks,station)
            continue
        file = d.folder/f'instance_{step}.json'
        checks[f'step_{step}_saved'] = file.is_file()
        if file.is_file():
            _station(d,index,images,step,kind,json.loads(file.read_text()),checks,station)
    checks['vision_rgbd_replay'] = bool(views and all(
        replay_row(r,images,mount,close_stop=_close_stop(d.result)) for r in views))


def _world(xy, pose, actual):
    """Relate a logged map-frame observation to the physical pose of that tick."""
    angle = actual[2]-pose[2]
    c,s = math.cos(angle),math.sin(angle)
    dx,dy = xy[0]-pose[0],xy[1]-pose[1]
    return [actual[0]+c*dx-s*dy,actual[1]+s*dx+c*dy]


def _braking(d, start, end, checks, metrics, sustained):
    """Look for a physical standstill with a fresh sensor trigger, then renewed translation."""
    checks.update(brake_evidence=False, stationary_hold=False, resumed_motion=False)
    if not start or not end:
        return
    a,b = start['sim_time'],end['sim_time']
    rows = [(t,r) for t,r in zip(d.ticks,d.evaluation) if a<=t['sim_time']<b]
    if not rows:
        return
    first, world = rows[0]
    stamp = start.get('scan_time',first['scan_time'])
    moving = [t for t in d.ticks if t['step']==2 and a-2<=t['sim_time']<a and t['command'][0]>.005]
    hazard = start.get('hazard')
    gap = None
    if hazard is not None:
        point = _world(hazard,start['pose'],world['position'])
        gap = footprint_gap(point,world['truck'],*d.cfg['forklift_crossing']['size'][:2],radius=0.)
    checks['brake_evidence'] = bool(moving and stamp is not None and 0<=a-stamp<=.35+EPS
        and start.get('hit_count',0)>0 and first['sim_time']==a and gap is not None and gap<=.25)
    stationary = [r['position'] for t,r in rows if t['sim_time']>=a+.15-EPS]
    if not stationary:
        return
    drift, angle = _stop(stationary)
    metrics.update(brake_s=a,brake_hold_s=b-a,hold_drift_m=drift,hold_yaw_rad=angle,
                   hazard_truck_gap_m=gap)
    checks['stationary_hold'] = (all(not any(t['command']) for t,r in rows) and
        b-a>=(1. if sustained else .35)-EPS and drift<=.01 and angle<=.05)
    after = [r for t,r in zip(d.ticks,d.evaluation) if t['step']==2 and t['sim_time']>=b
             and t['command'][0]>.005]
    checks['resumed_motion'] = bool(after and max(
        math.dist(stationary[-1][:2],r['position'][:2]) for r in after)>.25)


def _new_clearance(d, event):
    """A resume marker without matching sensor samples cannot prove the way is clear."""
    if not event or not event.get('probes') or not event.get('proof'):
        return False
    proof = event['proof']
    sample = next((t for t in d.ticks if t['sim_time']==event['sim_time']),None)
    return bool(sample and sample['camera_frame']==event.get('camera_frame') and
        sample['scan_time']==event.get('scan_time') and
        0<=event['sim_time']-sample['scan_time']<=.35+EPS and
        len(event['probes'])==proof['points'] and _clear(dict(clearance=proof)))


def dynamics(d, checks, metrics):
    """Dynamic claims require independent physical evidence beyond the controller events."""
    truck = d.result['forklift']
    scene = d.result['scene']
    u5 = d.result['task']=='u5'
    cfg = d.cfg['forklift_crossing']
    origin, destination = cfg['waypoints']
    phases = [name for name,_ in groupby(r['truck_phase'] for r in d.evaluation)]
    metrics.update(truck_phases=phases, swapped=d.result['args'].get('swap',False),
                   stationary_control=d.result['args'].get('stationary', False))
    if scene=='detour' and not u5:
        return
    events = truck['events']
    control = d.result['args'].get('control','normal')
    if control!='normal':
        checks['scene_control'] = (u5 and scene=='detour' and not d.result['args'].get('stationary')
                                   and truck.get('control')==control)
    if control=='absent':
        checks['no_truck'] = (phases==['absent'] and not events and not truck.get('collision_shapes')
            and not truck.get('samples') and all(s['truck'] is None for s in d.evaluation))
        _detour(d,None,None,checks,metrics)
        return
    crossing = [e for e in events if e['event']=='crossing']
    checks['triggered_once'] = len(crossing)==1 and crossing[0]['step']==2
    sequence = ['ready','crossing','parked' if scene=='revisit' else 'blocked']
    if truck.get('shuttle') or d.result['args'].get('shuttle'):
        from scripts.demo.score_shuttle import PHASES, score_shuttle
        sequence = list(PHASES)
        score_shuttle(d,phases,checks,metrics)
    if d.result.get('tag','').startswith('inc_oneway_'):
        from scripts.demo.encounter_report import Trace
        proof = Trace.from_records(d).oneway()
        checks['oneway'] = proof['passed']
        metrics['oneway'] = proof
        checks.update({'oneway_'+key:ok for key,ok in proof['checks'].items()})
    if scene=='detour' and control!='sealed':
        sequence.extend(['reversing','returned'])
    end = destination if scene=='revisit' or control=='sealed' else origin
    checks['complete_truck_motion'] = bool(phases==sequence
        and truck['finished_crossing']==(control!='sealed')
        and math.dist(d.evaluation[0]['truck'][:2],origin)<.02
        and math.dist(d.evaluation[-1]['truck'][:2],end)<.02)
    if not checks['triggered_once']:
        return
    trigger = crossing[0]['sim_time']
    metrics['truck_start_s'] = trigger
    crossing_rows = [(t,r) for t,r in zip(d.ticks,d.evaluation) if r['truck_phase']=='crossing']
    checks['crossing_during_step2'] = bool(crossing_rows and
        all(t['step']==2 for t,r in crossing_rows) and
        abs(crossing_rows[0][0]['sim_time']-trigger)<EPS and
        any(t['step']==2 and t['sim_time']<trigger and t['command'][0]>0 for t in d.ticks))
    actions = [e for e in d.events if (e['step']==2 or e['event']=='reopened') and e['sim_time']>=trigger]
    def action(name, after=0.):
        return next((e for e in actions if e['event']==name and e['sim_time']>=after),None)
    if scene=='revisit':
        carts = {c['id']:c['position'][:2] for c in d.cfg['warehouse_props'] if c['category']=='dolly'}
        target = d.cfg['validation']['revisit_target_id']
        def nearest(truck):
            return min(carts,key=lambda key:math.dist(carts[key],truck[:2]))
        checks['forklift_changed_cart'] = (nearest(d.evaluation[0]['truck'])==target and
            nearest(d.evaluation[-1]['truck'])!=target and math.dist(origin,destination)>2.)
        if not u5:
            return
        brake, resume = action('brake'), action('resume')
        _braking(d,brake,resume,checks,metrics,False)
        checks['sensor_confirmed_clear'] = _new_clearance(d,resume)
        checks['actual_encounter'] = False
        if brake and resume:
            a,b = brake['sim_time'],resume['sim_time']
            during = [r for t,r in crossing_rows if a<=t['sim_time']<b]
            # Verify overlap with the actual travel corridor. The truck must
            # sweep across a point subsequently traversed by the JetBot.
            future = [r['position'] for t,r in zip(d.ticks,d.evaluation)
                      if t['step']==2 and t['sim_time']>=b]
            checks['actual_encounter'] = bool(during and future and
                math.dist(during[0]['truck'][:2],during[-1]['truck'][:2])>.10 and
                any(footprint_gap(p,r['truck'],*cfg['size'][:2])<=0
                    for r in during[::3] for p in future[::3]))
        return
    _detour(d,trigger,action,checks,metrics)


def _side_connected(d, event, goal, actual, *, start=None):
    """Classify the route at blockage time, independently of subsequent plans.

    For the width of the test strip, permit only the side passage. Do not clear
    any cell or project a prop onto the map. A later successful traversal alone
    cannot show whether the branch had already been discovered at this time.
    """
    from navigation.observed_grid import ObservedGrid
    mid = event['map_id']
    meta = d.maps[mid-1]
    g = ObservedGrid(np.load(d.folder/meta['file'],allow_pickle=False),meta)
    low, south, high, north = d.cfg['forklift_crossing']['side_zone']
    pose = event['pose']
    r,c = np.nonzero(g.safe)
    x,y = _world(((c+.5)*g.resolution+g.origin[0],(r+.5)*g.resolution+g.origin[1]), pose, actual)
    forbidden = (y>=south)&(y<=north)&((x<low)|(x>high))
    g.safe[r[forbidden],c[forbidden]] = False
    connected = g.component(pose if start is None else start)
    r,c = g.cell(goal)
    return bool(g._inside(r,c) and connected[r,c])


def _side_history(d, blocked, goal, truth, outbound, metrics):
    """Hold both endpoints fixed as the robot changes viewpoint.

    Starting each query at the moving robot would make an unexplored side
    aisle seem connected as soon as the robot reached the northern junction.
    """
    at = blocked['sim_time']
    stop = outbound[1] if outbound else d.ticks[-1]['sim_time']
    mid = blocked['map_id']
    known = _side_connected(d,blocked,goal,truth[at]['position'])
    metrics.update(side_known_at_blockage=known,blockage_map_id=mid)
    first, when, inspected = (mid,at,1) if known else (None,None,1)
    if not known and getattr(d,'tf',None):
        tf = {s['sim_time']:s for s in d.tf}
        for meta in d.maps[mid:]:
            t = meta['sim_time']
            if t>stop:
                break
            pose = tf[t]['map_pose']
            if not pose:
                continue
            inspected += 1
            event = dict(map_id=meta['map_id'],pose=pose)
            if _side_connected(d,event,goal,truth[t]['position'],start=blocked['pose']):
                first, when = meta['map_id'], t
                break
    scouts = [p['path_id'] for p in d.paths if p['step']==2 and p['phase']=='scout' and
              at<=p['sim_time']<=(when if when is not None else stop)]
    metrics.update(side_maps_inspected=inspected,side_connected_map_id=first,
        side_connected_s=when,side_scout_path_ids=scouts,
        side_discovery_observed=bool(not known and first and scouts))


def _sealed(d, first, closure, blocked, truth, checks, metrics):
    """Require collidable USD, a blocked observed branch and an explicit safe stop."""
    barrier = d.result['forklift'].get('barrier',{})
    prop = next(p for p in d.cfg['warehouse_props'] if p['id']==SIDE_BARRIER)
    x,y,z = prop['position']
    w,h,t = prop['size_m']
    checks['physical_side_barrier'] = (barrier.get('id')==SIDE_BARRIER and
        barrier.get('collision_shapes',0)>0 and
        math.dist(barrier['aabb_min'],[x-w/2,y-h/2,z])<.005 and
        math.dist(barrier['aabb_max'],[x+w/2,y+h/2,z+t])<.005)
    if 'perimeter' in d.result['forklift']:
        panels = {p['id']:p for p in d.result['forklift']['perimeter']}
        bounds = [p for p in d.cfg['warehouse_props'] if p['id'].startswith('perimeter_')]
        def installed(p):
            item=panels.get(p['id'],{})
            cx,cy,cz=p['position']
            sx,sy,sz=p['size_m']
            return (item.get('collision_shapes',0)>0 and
                    math.dist(item['aabb_min'],[cx-sx/2,cy-sy/2,cz])<.005 and
                    math.dist(item['aabb_max'],[cx+sx/2,cy+sy/2,cz+sz])<.005)
        checks['physical_perimeter'] = len(bounds)==2 and all(installed(p) for p in bounds)
    wait = [s for s in d.evaluation if s['sim_time']>=closure['sim_time']]
    destination = d.cfg['forklift_crossing']['waypoints'][-1]
    checks['remained_blocked'] = bool(wait and
        all(r['truck_phase']=='blocked' and math.dist(r['truck'][:2],destination)<.02 for r in wait)
        and max(r['position'][1] for r in wait)<y)
    probes = [e for e in d.events if e['event']=='detour']
    failed = d.events[-1]
    checks['no_available_detour'] = bool(probes and failed['event']=='failed'
        and failed['reason']==d.result['reason'] and failed['step']==2
        and failed['sim_time']>=probes[-1]['sim_time']>=probes[0]['sim_time']>=blocked['sim_time']
        and blocked['original_goal']==first['goal']
        and all(e.get('complete') is False and e['original_goal']==first['goal'] for e in probes)
        and all(e['event'] not in ('reopened','resume') for e in d.events if e['sim_time']>=blocked['sim_time'])
        and all(p['phase']=='scout' for p in d.paths if p['sim_time']>blocked['sim_time']))
    checks['observed_side_blockage'] = False
    if not checks['no_available_detour']:
        return
    meta = d.maps[failed['map_id']-1]
    actual = truth[failed['sim_time']]['position']
    raw = np.load(d.folder/meta['file'],allow_pickle=False)
    r,c = np.nonzero(raw>0)
    u,v = _world(((c+.5)*meta['resolution']+meta['origin'][0],
                  (r+.5)*meta['resolution']+meta['origin'][1]),failed['pose'],actual)
    face = u[(u>.2)&(u<x+w/2-.25)&(abs(v-(y-h/2))<.4)]
    metrics.update(side_barrier_cells=len(face),side_observation_attempts=len(probes),
                   final_side_connected=_side_connected(d,failed,first['goal'],actual))
    checks['observed_side_blockage'] = bool(len(face)>=4 and np.ptp(face)>.30
                                           and not metrics['final_side_connected'])


def _detour(d, trigger, action, checks, metrics):
    """Associate the route with the detected stack, then require physical traversals."""
    cfg = d.cfg['forklift_crossing']
    control = d.result['args'].get('control','normal')
    main, side, release = d.cfg['validation']['main_zone'], cfg['side_zone'], cfg['release_zone']
    truth = {r['sim_time']:r for r in d.evaluation}

    def trajectory(step):
        return [[s['sim_time'], *s['position'][:2]] for t,s in zip(d.ticks,d.evaluation) if t['step']==step]
    def planned(plan,zone,reverse=False):
        pose = truth[plan['sim_time']]['position']
        path = [[i,*_world(pt,plan['pose'],pose)] for i,pt in enumerate(plan['path'])]
        return bool(_passage(path,zone,reverse))
    out, back = trajectory(2), trajectory(3)
    outbound, direct, inbound = _passage(out,side), _passage(out,main), _passage(back,main,reverse=True)
    metrics.update(side_passage_s=outbound,return_main_passage_s=inbound)
    if control!='sealed':
        checks['main_return'] = bool(inbound and not _passage(back,side,reverse=True))
    else:
        checks['no_traversal'] = not outbound and not direct and not back
    truck = {r['event']:r for r in d.result['forklift']['events']}
    approach = [p for p in d.paths if p['step']==2 and p['phase']=='approach']
    checks['main_planned' if control=='absent' else 'main_planned_before_trigger'] = False
    if not approach:
        return
    first = approach[0]
    goal = first['goal']
    locked = [r for r in d.vision if r.get('step')==2 and r.get('initial_ready') and
              r['sim_time']<=first['sim_time'] and r.get('kind')=='stack']
    # Alignment can cause a stationary rescan and a fresh NavFn result.
    # Audit the original AND the first actually driven route. An unexecuted
    # proposal cannot substitute for a complete path accepted before motion.
    driven = [t for t in d.ticks if t['step']==2 and (trigger is None or t['sim_time']<trigger)
              and t['sim_time']>=first['sim_time'] and t['command'][0]>.005]
    active = next((p for p in approach if driven and p['path_id']==driven[0]['path_id']),None)
    valid = bool(locked and active and active['sim_time']<=driven[0]['sim_time']
                 and all(p['goal']==goal and planned(p,main) for p in approach
                         if p['sim_time']<=active['sim_time'])
                 and math.dist(locked[-1]['xy'],goal)<=1.25)
    if valid and active['path_id']!=first['path_id']:
        metrics['unexecuted_initial_path']=first['path_id']
        first=active
    trigger_path = first
    if trigger is not None:
        # A stationary inspection can be preceded by very short PPO motion.
        # Every accepted approach up to the trigger must fully traverse the
        # main aisle, with the same endpoint. Identify the physically driven
        # trigger path separately from the first motion and from the brake.
        before = [p for p in approach if p['sim_time']<trigger]
        if before and before[-1]['path_id']!=first['path_id']:
            trigger_path = before[-1]
            key=trigger_path['path_id']
            leg=[t for t in driven if t['sim_time']>=trigger_path['sim_time']]
            distance=math.dist(truth[trigger_path['sim_time']]['position'][:2],
                               truth[trigger]['position'][:2])
            metrics.update(main_route_proposals=[p['path_id'] for p in before],
                           active_at_trigger=key,active_travel_m=distance)
            valid = (valid and all(p['goal']==goal and planned(p,main) for p in before)
                     and bool(leg) and all(t['path_id']==key for t in leg)
                     and next(t for t in d.ticks if t['sim_time']==trigger)['path_id']==key
                     and distance>=cfg['min_travel_m']-EPS)
        checks['main_planned_before_trigger'] = (valid and first['sim_time']<trigger
            and _inside(truck['crossing']['robot'],cfg['trigger_zone']))
    else:
        checks['main_planned'] = valid
    if control in ('absent','temporary'):
        metrics['outbound_main_passage_s'] = direct
        checks['direct_traversal'] = bool(direct and not outbound and all(p['goal']==goal for p in approach))
        checks['no_reroute'] = (not any(e['event'] in ('blocked','detour','reopened') for e in d.events)
            and not any(p['phase']=='scout' for p in d.paths))
        if control=='absent':
            checks['no_false_brake'] = not any(e['event'] in ('brake','resume') for e in d.events)
            return
    brake = action('brake')
    closure, reverse, clear = (truck.get(key) for key in ('blocked','reversing','returned'))
    if control=='temporary':
        resume = action('resume')
        _braking(d,brake,resume,checks,metrics,False)
        checks['sensor_confirmed_clear'] = _new_clearance(d,resume)
        checks['short_incursion'] = False
        if brake and resume and closure and reverse and clear and direct:
            a,b,c = (e['sim_time'] for e in (closure,reverse,clear))
            metrics.update(truck_block_s=a,truck_reverse_s=b,truck_return_s=c)
            checks['short_incursion'] = bool(trigger<=brake['sim_time']<=b<=resume['sim_time']<direct[0]
                and c<direct[0] and abs(b-a-SHORT_HOLD)<=d.result['dt']+EPS
                and brake['goal']==resume['goal']==goal and
                math.dist(truth[a]['truck'][:2],cfg['waypoints'][-1])<.02 and
                truth[b]['truck_phase']=='reversing' and truth[c]['truck_phase']=='returned')
        return

    blocked, detour = action('blocked'), action('detour')
    _braking(d,brake,blocked,checks,metrics,True)
    if control=='sealed':
        # A connected scout pose is optional. Approaching the stack is forbidden.
        checks.pop('resumed_motion')
    checks['sustained_obstruction'] = False
    if not (brake and blocked and detour and closure):
        return
    metrics.update(brake_at_s=brake['sim_time'], blocked_at_s=blocked['sim_time'],
                   detour_at_s=detour['sim_time'], first_main_path=first['path_id'])
    checks['sustained_obstruction'] = bool(
        closure['sim_time']<=blocked['sim_time'] and blocked.get('hit_count',0)>0
        and blocked.get('old_path')==brake.get('path_id')==trigger_path['path_id']
        and blocked['scan_time']>brake['scan_time'] and 0<=blocked['sim_time']-blocked['scan_time']<=.35+EPS
        and truth[blocked['sim_time']]['truck_phase']=='blocked'
        and blocked.get('probes') and any(footprint_gap(
            _world(p,blocked['pose'],truth[blocked['sim_time']]['position']),
            truth[blocked['sim_time']]['truck'],*cfg['size'][:2],radius=0.)<=.25
            for p in blocked['probes']))
    if getattr(d,'maps',None):
        _side_history(d,blocked,goal,truth,outbound,metrics)
    if control=='sealed':
        _sealed(d,first,closure,blocked,truth,checks,metrics)
        return

    reopened = action('reopened')
    checks['side_traversal'] = bool(outbound and not direct)
    checks['truck_held_until_release'] = False
    checks['sensor_confirmed_clear'] = False
    if reverse and clear and outbound:
        a,b,c = (e['sim_time'] for e in (closure,reverse,clear))
        hold = [r for r in d.evaluation if a<=r['sim_time']<=b]
        checks['truck_held_until_release'] = bool(hold and a<=outbound[0]<outbound[1]<=b<c and
            _inside(reverse['robot'],release) and all(_inside(s['truck'],main) and
            math.dist(s['truck'][:2],closure['truck'][:2])<.02 for s in hold))
        if reopened:
            fresh = reopened.get('scan_time')
            checks['sensor_confirmed_clear'] = bool(inbound and fresh is not None and
                _new_clearance(d,reopened) and blocked.get('probes')==reopened['probes'] and
                c<=fresh<=reopened['sim_time']<inbound[0] and reopened['sim_time']-fresh<=.35+EPS
                and not _inside(truth[reopened['sim_time']]['truck'],main))
        metrics.update(truck_block_s=a,truck_reverse_s=b,truck_return_s=c)
    checks['main_planned_after_release'] = bool(reopened and inbound and any(
        p['step']==3 and reopened['sim_time']<=p['sim_time']<inbound[0] and planned(p,main,True)
        for p in d.paths))
    replans = [p for p in approach if p['sim_time']>blocked['sim_time']]
    checks['same_goal_reroute'] = bool(outbound and
        trigger<=brake['sim_time']<blocked['sim_time']<=detour['sim_time']<outbound[0]
        and replans and all(math.dist(p['goal'],goal)<EPS for p in approach)
        and all(math.dist(e['goal'],goal)<EPS for e in (brake,blocked))
        and all(e['original_goal']==goal for e in (blocked,detour))
        and any(p['step']==2 and p['sim_time']>blocked['sim_time'] and p['sim_time']<outbound[0]
                for p in d.paths))
    metrics['complete_side_route_planned'] = any(planned(p,side) for p in replans)
