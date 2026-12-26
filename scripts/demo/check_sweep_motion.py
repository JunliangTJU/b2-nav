"""Independent, offline panorama timing and motion audit. No navigation imports."""
from bisect import bisect_right
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np

EPS = 1.e-6
VIEWS = 8
CHECKS = ('sweep_timing','sweep_capture','sweep_rotation','sweep_in_place','sweep_async')


def _origin_motion(poses):
    """Estimate one rigid pivot over the whole turn, not one per sample.

    The reported base origin is offset from the axle. During an ideal in-place
    spin, p(t) + R(yaw(t)) @ offset is constant. Retain raw base excursion and
    endpoint error too, and reject a large apparent radius or a moving pivot.
    """
    p = np.asarray(poses,dtype=float)
    c,s = np.cos(p[:,2]),np.sin(p[:,2])
    rotations = np.stack((c,-s,s,c),axis=1).reshape(-1,2,2)
    delta = p[:,:2]-p[0,:2]
    matrix = (rotations-rotations[0]).reshape(-1,2)
    offset = np.linalg.lstsq(matrix,-delta.flatten(),rcond=None)[0]
    drift = delta+(rotations-rotations[0])@offset
    return dict(base_end_drift_m=float(np.linalg.norm(delta[-1])),
                base_max_displacement_m=float(np.linalg.norm(delta,axis=1).max()),
                rotation_center_offset_m=float(np.linalg.norm(offset)),
                pivot_max_drift_m=float(np.linalg.norm(drift,axis=1).max()))


def _motion(rows, traces, index, dt, checks, metric):
    ticks,tf,world = (traces[k] for k in ('ticks','tf','evaluation'))
    start, = [r for r in rows if r['event']=='start']
    circle, = [r for r in rows if r['event']=='circle']
    choice, = [r for r in rows if r['event']=='choice']
    a,b,end = (index[e['sim_time']] for e in (start,circle,choice))
    if not a<b<=end:
        raise ValueError('环视事件的先后顺序错误')
    physical = [e['position'] for e in world[a:b+1]]
    # A missing transform while stopped must not be interpolated. Sample
    # alignment below requires a real pose for every panorama event.
    valid = [i for i in range(a,b+1) if tf[i]['map_pose'] is not None]
    measured = [tf[i]['map_pose'] for i in valid]
    progress = np.degrees(np.unwrap([p[2] for p in physical])-physical[0][2])
    mapped = np.degrees(np.unwrap([p[2] for p in measured])-measured[0][2])
    slam = dict(zip(valid,mapped))
    movement = _origin_motion(physical)
    stop_error = max(math.dist(e['position'][:2],physical[0][:2]) for e in world[b:end+1])
    commands = [t['command'] for t in ticks[a:end+1]]
    linear = max(abs(v) for v,w in commands)
    metric.update(start_s=start['sim_time'],circle_s=circle['sim_time'],choice_s=choice['sim_time'],
        physical_deg=float(progress[-1]),slam_deg=float(mapped[-1]),
        physical_reverse_deg=float(np.maximum(-np.diff(progress),0).sum()),
        slam_end_drift_m=math.dist(measured[0][:2],measured[-1][:2]),
        max_linear_command_mps=linear,wait_end_drift_max_m=stop_error,**movement)
    checks['sweep_rotation'] &= bool(abs(progress[-1]-360)<=5.+EPS and
        abs(mapped[-1]-360)<=5.+EPS and abs(mapped[-1]-circle['progress_deg'])<EPS and
        metric['physical_reverse_deg']<2. and np.max(np.abs(np.diff(progress)))<3.)
    checks['sweep_in_place'] &= bool(linear==0 and movement['base_end_drift_m']<=.015 and
        movement['base_max_displacement_m']<=.10 and movement['rotation_center_offset_m']<=.05 and
        movement['pivot_max_drift_m']<=.015 and stop_error<=.02 and
        all(t['control_id'] is None for t in ticks[a:end+1]) and
        all(not any(t['command']) for t in ticks[b:end+1]))

    samples = [r for r in rows if r['event']=='sample' and r['attempt']==1]
    angles,world_angles,frames = [],[],[]
    for s in samples:
        j = index[s['capture_s']]
        if not a<=j<b:
            raise ValueError('首轮采集超出转动区间')
        angles.append(float(slam[j]))
        world_angles.append(float(progress[j-a]))
        frames.append(s['frame'])
        checks['sweep_capture'] &= bool(s['sim_time']==s['capture_s'] and
            s['frame']==ticks[j]['camera_frame'] and s['capture_map_id']==tf[j]['map_id'] and
            s['capture_pose']==tf[j]['map_pose'] and abs(s['progress_deg']-slam[j])<EPS and
            abs(s['yaw_deg']-math.degrees(s['capture_pose'][2]))<EPS)
    metric.update(sample_frames=frames,sample_slam_deg=angles,sample_physical_deg=world_angles)
    checks['sweep_capture'] &= (circle['samples']==len(samples)==VIEWS and
        [s['id'] for s in samples]==list(range(1,VIEWS+1)) and
        all(y>x for x,y in zip(frames,frames[1:])) and
        all(abs(angle-n*360/VIEWS)<=5.+EPS for n,angle in enumerate(angles)))

    # Real overlap is measured on simulation ticks, not API wall seconds.
    # Report successful replies while rotating separately from requests in
    # flight: a slow reply may arrive only after completing the turn.
    inflight = np.zeros(b-a,dtype=bool)
    turning = (np.diff(progress)>.01) & np.array([t['command'][1]>0 for t in ticks[a:b]])
    requests,answers = {},set()
    received,overlap = [],[]
    for e in rows:
        kind = e['event']
        if kind in ('sample','plan'):
            if e['seq'] in requests:
                raise ValueError('请求编号重复')
            requests[e['seq']] = e
            if kind=='plan':
                j = index[e['plan_s']]
                checks['sweep_timing'] &= bool(b<=j<=index[e['sim_time']] and
                    e['plan_pose']==tf[j]['map_pose'] and e['plan_map_id']==tf[j]['map_id'])
            continue
        if kind not in ('error','reply','choice'):
            continue
        seq = e['seq']
        request = requests[seq]
        if seq in answers:
            raise ValueError('请求重复结束')
        answers.add(seq)
        st,et = index[request['sim_time']],index[e['sim_time']]
        latency = e['elapsed_s']-request['elapsed_s']
        checks['sweep_timing'] &= (st<=et and 0<e.get('wall_s',latency)<=latency+EPS and
            (kind=='error' or (kind=='reply')==(request['event']=='sample')))
        if request['event']!='sample':
            continue
        original = samples[request['id']-1]
        fields = ('id','frame','capture_s','capture_map_id','capture_pose','image_sha256')
        checks['sweep_capture'] &= all(e[key]==request[key]==original[key] for key in fields)
        if kind=='reply':
            received.append(e['id'])
            if a<et<b and turning[et-a-1] and et>st:
                overlap.append(e['id'])
        if a<=st<b:
            inflight[st-a:min(b,et)-a] = True
    seconds = int((turning & inflight).sum())*dt
    metric.update(replies_while_turning=len(overlap),turning_reply_ids=overlap,
                  pending_while_turning_s=seconds,turning_s=int(turning.sum())*dt)
    checks['sweep_timing'] &= answers==set(requests)
    checks['sweep_capture'] &= sorted(received)==list(range(1,VIEWS+1))
    checks['sweep_async'] &= seconds>0


def audit(folder):
    """Read-only. Partial and malformed sweeps cannot count as finished."""
    checks = dict.fromkeys(CHECKS,True)
    metrics = dict(sweep_count=0,sweeps=[],replies_while_turning=0,pending_while_turning_s=0.)
    folder = Path(folder)
    try:
        logs = {}
        for key in ('panorama','ticks','tf','evaluation','maps'):
            with (folder/(key+'.jsonl')).open(encoding='utf8') as stream:
                logs[key] = [json.loads(line) for line in stream]
        ticks,tf,world,events,maps = (logs[k] for k in ('ticks','tf','evaluation','panorama','maps'))
        mt = [m['sim_time'] for m in maps]
        dt = 1/60
        index = {r['sim_time']:i for i,r in enumerate(ticks)}
        checks['sweep_timing'] = (len(ticks)==len(tf)==len(world)==len(index)>0 and
            mt==sorted(mt) and all(m['map_id']==i+1 and m['sim_time'] in index and
            m['stamp_s']<=m['sim_time']+EPS for i,m in enumerate(maps)) and
            all(t['sim_time']==s['sim_time']==e['sim_time'] and
                abs(t['sim_time']-(i+1)*dt)<EPS and
                s['map_id']==(bisect_right(mt,t['sim_time']+EPS) or None)
                for i,(t,s,e) in enumerate(zip(ticks,tf,world))) and
            all(a['sim_time']<=b['sim_time'] and a['elapsed_s']<=b['elapsed_s']
                for a,b in zip(events,events[1:])) and
            all(e['map_id']==tf[index[e['sim_time']]]['map_id'] and
                e['pose']==tf[index[e['sim_time']]]['map_pose'] and e['pose'] is not None
                for e in events))
        for number,group in groupby(events,key=lambda r:r['sweep']):
            metric = dict(sweep=number)
            metrics['sweeps'].append(metric)
            metrics['sweep_count']+=1
            checks['sweep_timing'] &= number==metrics['sweep_count']
            _motion(list(group),logs,index,dt,checks,metric)
            for key in ('replies_while_turning','pending_while_turning_s'):
                metrics[key]+=metric[key]
        if not metrics['sweeps']:
            raise ValueError('缺少原地环视记录')
    except (OSError,ValueError,KeyError,IndexError,TypeError,np.linalg.LinAlgError) as exc:
        checks = dict.fromkeys(CHECKS,False)
        metrics['sweep_error'] = type(exc).__name__
    return dict(checks=checks,metrics=metrics)
