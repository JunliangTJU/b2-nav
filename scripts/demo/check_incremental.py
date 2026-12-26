"""Verify incremental Demo 1 evidence without accessing the VLM or running a simulator."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math
import re
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from navigation.incremental_brain import board,prompt,parse
from navigation.observed_grid import ObservedGrid
from navigation.panorama_points import points
from scripts.demo.check_final_run import save_once
from scripts.demo.check_online_mission import rows
from scripts.demo.check_panorama import image
from scripts.demo.check_sweep_motion import _origin_motion


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(folder,name):
    return json.loads((folder/(name+'.json')).read_text())


def entry_miss(vision, starts, ticks):
    """A failed inference must leave the robot still until a valid first look."""
    if not starts:
        return False
    t=starts[0]['sim_time']
    attempts=[v for v in vision[1:] if v['sim_time']<=t]
    if not 1<=len(attempts)<=3 or attempts[-1]['sim_time']!=t:
        return False
    return (all(v['step']==1 and v['stage']=='initial' and v['xy'] is None
                and not v['initial_ready'] and not v['verification_ready'] for v in attempts)
            and all(v['decision']=='API_ERROR' for v in attempts[:-1])
            and attempts[-1]['decision']=='NO_MATCH'
            and all(not any(r['command']) for ts,r in ticks.items() if ts<=t))


def recompute(folder,sim,stream,maps,ticks,tf):
    history,visited,views=[],[],[]
    pending=None
    n=0
    last_frame=-1
    for r in stream:
        k,t=r['event'],r['sim_time']
        if k=='start':
            visited.append(r['pose'])
            views=[]
        if k=='request':
            require(not pending and r['seq']==n+1,'请求积压或乱序')
            n+=1
            pending=r
            mid=r['map_id']
            meta=maps[mid-1]
            require(meta['map_id']==tf[t]['map_id']==mid and meta['sim_time']<=t
                    and r['pose']==tf[t]['map_pose'] and r['capture_s']==t
                    and ticks[t]['camera_frame']==r['frame']>last_frame,'地图、相机和位姿未对齐')
            last_frame=r['frame']
            grid=ObservedGrid(np.load(folder/meta['file'],allow_pickle=False),meta)
            anchor=[*r['pose'][:2],visited[-1][2]]
            require(r['visited']==visited and r['anchor']==anchor and r['prior']==history[-5:],
                    '使用了本局以外的摘要或站位')
            cand=points(grid,anchor,visited,r['rejected'],horizon=4.3)
            require(cand==r['candidates'],'地图候选复算不一致')
            raw=(folder/r['raw_image']).resolve()
            require(raw.parent==folder.parents[1]/'navigation'/(folder.name+'_semantic')
                    and sha256(raw.read_bytes()).hexdigest()==r['raw_sha256'],'原始帧不符')
            rgb=cv2.cvtColor(cv2.imread(str(raw)),cv2.COLOR_BGR2RGB)
            views.append(dict(id=len(views)+1,frame=r['frame'],pose=r['pose'],rgb=rgb))
            require(views[-1]['id']==r['id'] and np.array_equal(
                board(grid,r['pose'],views[-4:],cand),image(folder,r)),'模型输入拼图或帧号不符')
            if r.get('ingress') is not None:
                require(r['ingress']==visited[0][2],'首个入库朝向与本局观测不符')
            expected=prompt(sim['instruction'],r['pose'],views[-4:],cand,r['excluded'],history,
                r['progress_deg'],r['final'],crosscheck=r.get('crosscheck',False),ingress=r.get('ingress'),lateral=r.get('lateral',False))
            require(expected==r['request']['prompt'] and r['request']['panorama_stream'],'提示回放不符')
        if k in ('reply','error'):
            require(pending and all(r[key]==pending[key] for key in ('sweep','seq','frame','capture_s','id'))
                    and t>=pending['capture_s'],'请求与响应不配对')
            if k=='reply':
                answer=parse(r['response']['text'],pending['candidates'])
                require(all(r[key]==v for key,v in answer.items()),'模型回复与日志不符')
                history.append(dict(seq=n,view=r['id'],sweep=r['sweep'],
                    heading=round(pending['yaw_deg'],1),summary=r['summary'],action=r['action']))
            pending=None
    require(n and not pending,'缺少增量请求或返回')
    return n


def sweep(log,events,ticks,world):
    start,=[r for r in log if r['event']=='start']
    commit,=[r for r in log if r['event']=='commit']
    settled,=[r for r in log if r['event']=='settled']
    requests=[r for r in log if r['event']=='request']
    replies=[r for r in log if r['event']=='reply']
    a,b,c=[r['sim_time'] for r in (start,commit,settled)]
    last=replies[-1]
    require(a<b<c and b==last['sim_time'] and last['seq']==settled['seq']==requests[-1]['seq']
            and all(commit[k]==last[k] for k in ('seq','point_id','yaw_deg','action','reason'))
            and not any(any(x['command']) for t,x in ticks.items() if b<=t<=c),
            '有效决策与停转不同步')
    require(abs(ticks[c]['measured'][0])<=.008 and abs(ticks[c]['measured'][1])<=.035,
            '恢复任务前未停稳')
    motion=[x['position'] for x in world if a<=x['sim_time']<=c]
    arc=np.degrees(np.unwrap([v[2] for v in motion])-motion[0][2])*start['turn_sign']
    pivot=_origin_motion(motion)
    require(pivot['pivot_max_drift_m']<=.015 and pivot['base_max_displacement_m']<=.10
            and all(x['command'][0]==0 for t,x in ticks.items() if a<=t<=c)
            and abs(arc[-1]-settled['progress_deg'])<6.,'旋转里程或原地旋转证据不一致')
    choice,=[e for e in events if e['sim_time']==c and e['event'] in ('look','viewpoint')]
    if last['action']=='move':
        xy=next(p['xy'] for p in requests[-1]['candidates'] if p['id']==last['point_id'])
        require(choice['event']=='viewpoint' and xy==commit['xy']==choice['goal']==choice['ranked'][0]['xy'],
                '执行站位不符')
        heading=choice['ranked'][0]['yaw']
    else:
        require(last['action']=='target' and choice['event']=='look','没有原地复看')
        xy=choice['pose'][:2]
        heading=choice['yaw']
    require(abs(heading-math.radians(last['yaw_deg']))<1e-7,'执行朝向不符')
    return dict(sweep=start['sweep'],start_s=a,commit_s=b,settled_s=c,
        in_motion_replies=sum(abs(ticks[r['sim_time']]['measured'][1])>.035 for r in replies),
        action=last['action'],point_id=last['point_id'],xy=xy,yaw_deg=last['yaw_deg'],
        slam_deg=settled['progress_deg'],physical_deg=float(arc[-1]),stop_delay_s=c-b,
        request_maps=[r['map_id'] for r in requests],frames=[r['frame'] for r in requests],
        actions=[r['action'] for r in replies],**pivot)


def replay_staging(folder,sim,log,maps,ticks,tf,events,vision,paths):
    """Independently reconstruct the VLM request from this run's sensor logs."""
    from navigation import staging
    from navigation.panorama_brain import parse as parse_point
    memory=read(folder,'instance_1')
    directory=folder.parents[1]/'navigation'/(folder.name+'_semantic')
    source=memory['rendering_frames'][:3]
    evidence={v['rendering_frame']:v for v in vision[1:]}
    clouds=[staging.truck_points(directory,evidence[k],memory['position']) for k in source]
    transition,=[e for e in events if e['event']=='advance' and e['step']==2]
    def load_grid(mid):
        meta=maps[mid-1]
        return ObservedGrid(np.load(folder/meta['file'],allow_pickle=False),meta)
    band=staging.estimate_band(load_grid(transition['map_id']),clouds,transition['pose'])
    selected=[]
    pending=None
    count=0
    for r in log:
        t,mid=r['sim_time'],r['map_id']
        if r['event']=='request':
            count+=1
            require(pending is None and r['seq']==count and r['pose']==tf[t]['map_pose']
                    and t>=transition['sim_time'] and mid==tf[t]['map_id'] and ticks[t]['step']==2
                    and r['frame']==ticks[t]['camera_frame'] and not any(ticks[t]['command'])
                    and evidence[r['frame']]['sim_time']==t and evidence[r['frame']]['pose']==r['pose'],
                    '选点图像、SLAM 和停车时刻未对齐')
            pending=r
            grid=load_grid(mid)
            tried=[q['xy'] for q in selected]
            opts=staging.options(grid,r['pose'],memory,band,tried)
            require(opts and r['source_frames']==source and r['band']==band and r['tried']==tried
                    and r['candidates']==opts and all(staging.margin(band,c['xy'])>=staging.STOP_RESERVE_M
                    for c in opts),'叉车朝向、带外余量或候选点复算不一致')
            views=staging.views(directory,memory,r['frame'],r['pose'])
            require(np.array_equal(staging.board(grid,r['pose'],views,opts,band),image(folder,r))
                    and r['request']['prompt']==staging.prompt(sim['instruction'],r['pose'],views,opts,band)
                    and r['request']['panorama_stream'],'带外选点请求拼图或提示不符')
            continue
        require(pending and r['event'] in ('reply','error') and all(
            pending[k]==r[k] for k in ('seq','map_id','frame','sim_time','pose')),'选点请求和回复不对应')
        if r['event']=='reply':
            response=r['response']
            answer=parse_point(response['text'],pending['candidates'])
            require(response['backend']=='api' and r['transport']=='sse' and
                    1<r['chunks']==len(response['chunk_times_s']) and
                    sum(response['chunk_chars'])==len(response['text']) and
                    0<=r['first_content_s']<=response['chunk_times_s'][-1]<=r['wall_s'] and
                    all(r[key]==value for key,value in answer.items()),'未能核实选点原始回复')
            choice=next(c for c in pending['candidates'] if c['id']==r['point_id'])
            selected.append(dict(seq=r['seq'],sim_time=t,xy=choice['xy'],margin_m=choice['margin_m'],
                candidates=len(pending['candidates']),**answer))
        pending=None
    require(not pending and selected and selected[0]['sim_time']==transition['sim_time'],'首站确认后缺少有效选点')
    def actions(name):
        return [e for e in events if e['event']==name and e['step']==2 and e['phase']=='search']
    requests=actions('choose')
    actual=actions('viewpoint')
    require(len(actual)==len(requests)==len(selected),'存在未授权的第二站观察点')
    for a,e,q in zip(actual,requests,selected):
        require(e['sim_time']==a['sim_time']==q['sim_time'] and e['candidates']==[q['xy']]
                and a['goal']==a['ranked'][0]['xy']==q['xy'] and
                abs(a['ranked'][0]['yaw']-math.radians(q['yaw_deg']))<1.e-7,'未执行大脑指定的位置与朝向')
    legs=[p for p in paths if p['phase']=='search' and p['step']==2]
    require(legs and all(p['source']=='NavFn' and p['goal']==[s['xy'] for s in selected
            if s['sim_time']<=p['sim_time']][-1] for p in legs),'Nav2 目标与选点不符')
    observations=[v for v in vision[1:] if v['step']==2 and v['stage']=='initial']
    require(observations and len(actions('arrival'))==len(selected),'第二站到点或观测证据不足')
    for i,q in enumerate(selected):
        end=selected[i+1]['sim_time'] if i+1<len(selected) else math.inf
        v=next(v for v in observations if q['sim_time']<v['sim_time']<=end)
        q['view_error_m']=math.dist(q['xy'],v['pose'][:2])
        q['view_error_deg']=abs(math.remainder(q['yaw_deg']-math.degrees(v['pose'][2]),360))
        q['observed_margin_m']=float(staging.margin(band,v['pose'][:2]))
        require(q['view_error_m']<.35 and q['view_error_deg']<6. and q['observed_margin_m']>0,
                '实际观察位姿不符或未出禁停带')
    return selected


def audit(folder):
    sim,base=read(folder,'result'),read(folder,'check')
    stream,events,vision,maps,ticklog,tf,world,paths=[rows(folder/(k+'.jsonl'))
        for k in ('incremental','events','vision','maps','ticks','tf','evaluation','paths')]
    ticks={r['sim_time']:r for r in ticklog}
    poses={r['sim_time']:r for r in tf}
    starts=[r for r in stream if r['event']=='start']
    calls=[r for r in stream if r['event']=='request']
    replies=[r for r in stream if r['event']=='reply']
    errors=[r for r in stream if r['event']=='error']
    m=dict(sync_calls=len(vision),stream_calls=len(calls),all_calls=len(vision)+len(calls),
        stream_errors=len(errors),all_errors=len(errors)+base['metrics'].get('api_errors',0),
        chunks=sum(r['chunks'] for r in replies),sweeps=[],
        first_content_s=[r['first_content_s'] for r in replies],
        stream_request_wall_s=sum(r['wall_s'] for r in replies))
    staging=rows(folder/'staging.jsonl') if (folder/'staging.jsonl').exists() else []
    has_staging=(folder/'staging.jsonl').exists() or any(e['event']=='stage_choice' for e in events)
    if has_staging:
        m['staging_calls']=sum(r['event']=='request' for r in staging)
        m['staging_errors']=sum(r['event']=='error' for r in staging)
        m['staging_wall_s']=sum(r.get('wall_s',0.) for r in staging)
        m['staging_chunks']=sum(r['chunks'] for r in staging if r['event']=='reply')
        m['all_calls']+=m['staging_calls']
        m['all_errors']+=m['staging_errors']
    has_bins=(folder/'bin_sweep.jsonl').is_file() or any(
        t['phase'] in ('bin_sweep','bin_wait','bin_stop') for t in ticklog)
    if has_bins:
        bins=rows(folder/'bin_sweep.jsonl') if (folder/'bin_sweep.jsonl').is_file() else []
        m['bin_calls']=sum(r['event']=='request' for r in bins)
        m['bin_errors']=sum(r['event']=='error' for r in bins)
        m['bin_wall_s']=sum(r.get('wall_s',0.) for r in bins)
        m['bin_chunks']=sum(r['chunks'] for r in bins if r['event']=='reply')
        m['all_calls']+=m['bin_calls']
        m['all_errors']+=m['bin_errors']
    checks=dict(full_navigation=base['ok'] and sim['ok'] and sim['args']['incremental'],
        within_budget=m['all_calls']<=sim['args']['budget'],
        triggered_on_miss=entry_miss(vision,starts,ticks),
        stream_protocol=bool(replies) and all(
            r['transport']=='sse' and r['response'].get('backend')=='api'
            and r['chunks']==len(r['response']['chunk_times_s'])>1
            and r['response']['chunk_times_s']==sorted(r['response']['chunk_times_s'])
            and 0<=r['first_content_s']<=r['response']['chunk_times_s'][-1]<=r['wall_s']
            and sum(r['response']['chunk_chars'])==len(r['response']['text']) for r in replies),
        no_first_station_frontier=not any(e['event']=='frontiers' and e['step']==1 for e in events),
        replay_map_frames_and_prior=False,early_exit=False,reply_during_rotation=False,
        executed_choice=False,matched_viewpoint=False)
    try:
        if has_staging:
            from scripts.demo.check_staging import check_staging
            checks['staging_decision']=checks['staging_footprint']=False
            m['staging_choices']=replay_staging(folder,sim,staging,maps,ticks,poses,events,vision,paths)
            checks['staging_decision']=bool(m['staging_choices'])
            audit=check_staging(folder)
            checks['staging_footprint']=audit['ok'] and audit==read(folder,'staging_check')
        if sim['args'].get('moving_pass') or sim['forklift'].get('moving_pass'):
            from scripts.demo.encounter_report import Trace
            checks['moving_pass']=False
            passage=Trace(folder).moving_pass()
            m['moving_pass']=passage
            checks['moving_pass']=passage['passed']
            checks['moving_replay_matches']=(base['checks'].get('moving_pass') is True and
                                            base['metrics'].get('moving_pass')==passage)
            checks.update({'moving_'+k:v for k,v in passage['checks'].items()})
        m['recomputed_boards']=recompute(folder,sim,stream,maps,ticks,poses)
        checks['replay_map_frames_and_prior']=m['recomputed_boards']==len(calls)
        for start in starts:
            group=[r for r in stream if r['sweep']==start['sweep']]
            m['sweeps'].append(sweep(group,events,ticks,world))
        turns=m['sweeps']
        checks['early_exit']=any(s['physical_deg']<355 for s in turns)
        checks['reply_during_rotation']=any(s['in_motion_replies'] for s in turns)
        searches=[p for p in paths if p['step']==1 and p['phase']=='search']
        checks['executed_choice']=bool(turns) and all(p['goal']==[
            s['xy'] for s in turns if s['settled_s']<=p['sim_time']][-1] for p in searches)
        final=turns[-1]
        acq=next(v for v in vision if v.get('step')==1 and v.get('initial_ready') and v['sim_time']>final['settled_s'])
        observed=acq
        centered=[e for e in events if e['event']=='center_edge' and e['sweep']==final['sweep']]
        if centered:
            center,=centered
            observed=next(v for v in vision if v['call_id']==center['call_id'])
            angle=math.atan2(center['xy'][1]-observed['pose'][1],center['xy'][0]-observed['pose'][0])
            delta=abs(math.remainder(acq['pose'][2]-angle,math.tau))
            checks['center_observed_cart']=(observed['sim_time']==center['sim_time']<acq['sim_time']
                and any(c.get('reason')=='NO_FORKLIFT_EVIDENCE' and c['position'][:2]==center['xy']
                        for c in observed['candidates']) and abs(angle-center['yaw'])<1e-6
                and delta<math.radians(6) and math.dist(acq['pose'][:2],observed['pose'][:2])<.15)
        m['view_error_m']=math.dist(final['xy'],observed['pose'][:2])
        m['view_error_deg']=abs(math.remainder(math.degrees(observed['pose'][2])-final['yaw_deg'],360))
        checks['matched_viewpoint']=m['view_error_m']<.35 and m['view_error_deg']<6.
        if has_bins:
            from scripts.demo.check_bin_sweep import check_bin_sweep
            from scripts.demo.replay_bin_sweep import replay
            checks['bin_protocol']=False
            motion=check_bin_sweep(folder)
            checks.update(motion['checks'])
            m['bin_motion']=motion['metrics']
            m['bin_replay']=replay(folder,sim,bins,staging,maps,ticks,poses)
            checks['bin_protocol']=(m['bin_replay']['boards']==m['bin_calls'] and
                                    m['bin_replay']['replies']+m['bin_errors']==m['bin_calls'])
        # Preserve the completed search audit even if the later return failed.
        if sim['args']['shuttle'] or sim['args'].get('close_stop'):
            direct(folder,paths,vision,events,ticks,checks,m)
    except (IndexError,TypeError,KeyError,ValueError,StopIteration,OSError,cv2.error) as exc:
        checks['evidence_complete']=False
        m['audit_error']=f'{type(exc).__name__} {exc}'[:160]
    failed=[k for k,v in checks.items() if not v]
    return dict(tag=folder.name,ok=not failed,failed=failed,checks=checks,metrics=m)


def direct(folder,paths,vision,events,ticks,checks,m):
    evidence=read(folder,'instance_1')
    pose=evidence['observed_poses'][-1]
    previous=evidence['observed_poses'][0]
    first,=[e for e in events if e['step']==1 and e['event']=='confirmed']
    act,=[e for e in events if e['event']=='direct_revisit']
    arrival,=[e for e in events if e['event']=='revisit_arrived']
    end,=[e for e in events if e['event']=='revisit_in_place']
    done,=[e for e in events if e['step']==3 and e['event']=='confirmed']
    transition,=[e for e in events if e['step']==3 and e['event']=='advance']
    trip=[p for p in paths if p['step']==3]
    v3=[r for r in vision if r.get('step')==3]
    checks['same_run_memory']=(act['sim_time']==transition['sim_time'] and act['source_step']==1 and
        first['sim_time']==evidence['sim_times'][-1]<act['sim_time'] and first['pose']==pose
        and act['source_frame']==evidence['rendering_frames'][-1]
        and act['parking_pose']==pose and act['target']==evidence['position'][:2])
    goals=[e['goal'] for e in events if e['step']==3 and e['event']=='choose']
    checks['direct_navfn']=bool(trip) and goals==[pose[:2]] and all(
        p['phase']=='search' and p['goal']==pose[:2] and p['source']=='NavFn' for p in trip)
    checks['six_fresh_return_frames']=len(v3)>=6 and all(r['rendering_frame']>act['source_frame'] for r in v3)
    truth={r['sim_time']:r['position'] for r in rows(folder/'evaluation.jsonl')}
    # Independent measurement only. Nothing in the controller reads this trace.
    m['physical_park_delta_m']=math.dist(truth[first['sim_time']][:2],truth[done['sim_time']][:2])
    m.update(confirmed_pose_1=first['pose'],confirmed_pose_3=done['pose'],return_goal=trip[0]['goal'],
        target_request_delta_m=math.dist(pose[:2],trip[0]['goal']),return_start_s=act['sim_time'],
        return_arrival_s=arrival['sim_time'],return_end_s=done['sim_time'])
    checks['no_detour_or_second_approach']=(act['sim_time']<arrival['sim_time']<v3[0]['sim_time']
        <=end['sim_time']<done['sim_time'] and all(t['command'][0]==0 for x,t in ticks.items()
        if arrival['sim_time']<=x<=done['sim_time']))
    m.update(park_delta_m=math.dist(done['pose'][:2],pose[:2]),
        arrival_error_m=math.dist(arrival['pose'][:2],pose[:2]),revisit_nav_plans=len(trip),
        distant_view_to_park_m=math.dist(previous[:2],pose[:2]),
        revisit_sim_s=done['sim_time']-act['sim_time'],revisit_calls=len(v3))
    checks['arrival_tolerance']=m['arrival_error_m']<=.12 and m['park_delta_m']<.25


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag')
    args=parser.parse_args()
    if not re.fullmatch('inc_(revisit|shuttle|oneway)_[0-9]{8}_[0-9]{6}_[0-9]{6}',args.tag):
        parser.error('需要本次运行标签')
    folder=ROOT/'outputs/runs/slam'/args.tag
    report=audit(folder)
    save_once(folder/'incremental_check.json',report)
    print(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
    raise SystemExit(0 if report['ok'] else 1)
