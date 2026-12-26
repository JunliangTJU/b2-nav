"""Offline replay of panoramic images, candidate IDs, map prompts and decisions."""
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
from navigation.observed_grid import ObservedGrid
from navigation.panorama_drive import SUMMARY,describe
from navigation.panorama_brain import board,prompt,parse
from navigation.panorama_points import points
from scripts.demo.check_sweep_motion import audit as motion
from scripts.demo.check_final_run import save_once
from scripts.demo.check_online_mission import rows
from scripts.demo.replay_mission_vision import _recorded_folder


def image(folder,r):
    # In a restored release only compare the recorded path. Read from the
    # restored session, even if the live project's original path still exists.
    local=folder.parents[1]/'navigation'/(folder.name+'_semantic')
    src=folder/r['image']
    p=src.resolve()
    if (p.parent != local or src.is_symlink()
            or _recorded_folder(local,None)/p.name!=Path(r['request']['image_path'])
            or sha256(p.read_bytes()).hexdigest()!=r['image_sha256']):
        raise ValueError('图片路径或摘要不符')
    return cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)


def audit(folder):
    report=motion(folder)
    checks,m=report['checks'],report['metrics']
    base=json.loads((folder/'check.json').read_text())
    sim=json.loads((folder/'result.json').read_text())
    log=rows(folder/'panorama.jsonl')
    events=rows(folder/'events.jsonl')
    vision=rows(folder/'vision.jsonl')
    maps=rows(folder/'maps.jsonl')
    calls=[r for r in log if r['event'] in ('sample','plan')]
    replies=[r for r in log if r['event'] in ('reply','choice')]
    plans=[r for r in log if r['event']=='choice']
    failures=[r for r in log if r['event']=='error']
    m.update(sync_calls=len(vision),stream_calls=len(calls),map_decisions=len(plans),
             all_calls=len(calls)+len(vision),stream_errors=len(failures),
             all_errors=len(failures)+base['metrics'].get('api_errors',0),
             first_content_s=[r.get('first_content_s') for r in replies],
             chunks=sum(r['chunks'] for r in replies),stream_request_wall_s=sum(r['wall_s'] for r in replies),
             choices=[dict(sweep=r['sweep'],plan_map_id=r['plan_map_id'],point_id=r['point_id'],
                           yaw_deg=r['yaw_deg'],reason=r['reason']) for r in plans])
    m['image_replies']=sum(r['event']=='reply' for r in replies)
    m['decision_request_wall_s']=sum(r['wall_s'] for r in plans)
    m['all_request_wall_s']=m['stream_request_wall_s']+sum(r['wall_s'] for r in vision+failures if 'wall_s' in r)
    checks['reply_during_rotation']=bool(m['sweeps']) and all(s.get('replies_while_turning',0)>0 for s in m['sweeps'])
    checks['full_navigation']=base['ok'] and sim['ok'] and sim['args']['panorama']
    checks['within_budget']=m['all_calls']<=sim['args']['budget']
    checks['triggered_on_miss']=len(vision)>1 and not vision[1]['xy'] and vision[1]['decision']=='NO_MATCH'
    checks['stream_protocol']=bool(replies and plans) and all(
        r.get('transport')=='sse' and r['response'].get('backend')=='api'
        and r['chunks']==len(r['response']['chunk_times_s'])>1
        and r['response']['chunk_times_s']==sorted(r['response']['chunk_times_s'])
        and 0<=r['first_content_s']<=r['response']['chunk_times_s'][-1]<=r['wall_s']
        and sum(r['response']['chunk_chars'])==len(r['response']['text']) for r in replies)
    checks['paired_requests']=([r['seq'] for r in calls]==list(range(1,len(calls)+1))
        and sorted(r['seq'] for r in replies+failures)==list(range(1,len(calls)+1)))
    checks['decision_per_sweep']=len(plans)==m['sweep_count']>0
    checks['no_first_station_frontier']=not any(e['event']=='frontiers' and e['step']==1 for e in events)
    checks['navigation_selected']=False
    checks['observed_from_selection']=False
    checks['replay_map_and_images']=False
    checks['replay_choices']=False
    verified=0
    executed=0
    try:
        decisions=[]
        for choice in plans:
            k=choice['sweep']
            group=[r for r in replies if r['sweep']==k and r['event']=='reply']
            if len(group)!=8 or {r['id'] for r in group}!=set(range(1,9)):
                raise ValueError('环视帧缺失')
            views=[]
            for r in sorted(group,key=lambda x:x['id']):
                req=calls[r['seq']-1]
                answer=describe(r['response']['text'])
                if (req['request']['prompt']!=SUMMARY or not req['request']['panorama_stream']
                    or req['image_sha256']!=r['image_sha256'] or req['id']!=r['id']
                    or any(r[key]!=v for key,v in answer.items())):
                    raise ValueError('图像请求回放不符')
                views.append(dict(id=r['id'],frame=r['frame'],pose=r['capture_pose'],rgb=image(folder,req),**answer))
            req=calls[choice['seq']-1]
            mid=req['plan_map_id']
            meta=maps[mid-1]
            if (mid!=req['map_id'] or req['plan_pose']!=req['pose'] or
                    not all(r['sim_time']<=req['sim_time'] for r in group) or
                    choice['sim_time']<req['sim_time'] or req['candidates']!=choice['candidates']
                    or req['image_sha256']!=choice['image_sha256']):
                raise ValueError('使用了不对应的地图或未来的视觉信息')
            grid=ObservedGrid(np.load(folder/meta['file'],allow_pickle=False),meta)
            pos=req['plan_pose']
            local='excluded' in req
            cand=points(grid,pos,req['visited'],req['rejected'],horizon=4.3 if local else None)
            if any(v['forklifts'] for v in views):
                cand.append(dict(id=0,xy=pos[:2],distance_m=0.,
                        clearance_m=float(grid.values(grid.clearance,np.asarray(pos[:2])))))
            if cand!=req['candidates']:
                raise ValueError('候选点复算不一致')
            pixels=board(grid,pos,views,cand)
            if not np.array_equal(pixels,image(folder,req)):
                raise ValueError('读图输入与在线地图或车载帧不符')
            if local and prompt(sim['instruction'],pos,views,cand,excluded=req['excluded'])!=req['request']['prompt']:
                raise ValueError('地图提示与决策输入不符')
            if not local and sim['instruction'] not in req['request']['prompt']:
                raise ValueError('早期版本请求遗漏指令')
            verified+=1
            answer=parse(choice['response']['text'],cand)
            if any(v!=choice[key] for key,v in answer.items()):
                raise ValueError('VLM决策解析不符')
            saved=next(c for c in cand if c['id']==answer['point_id'])
            at=[e for e in events if e['sim_time']==choice['sim_time'] and e['event'] in ('look','viewpoint')]
            if at:
                action=at[0]
                if action['event']=='viewpoint':
                    if action['goal']!=saved['xy'] or action['ranked'][0]['xy']!=saved['xy']:
                        raise ValueError('执行选点与模型输出不符')
                    yaw=action['ranked'][0]['yaw']
                else:
                    if answer['point_id']!=0:
                        raise ValueError('未授权原地观察')
                    yaw=action['yaw']
                if abs(yaw-math.radians(answer['yaw_deg']))>1e-7:
                    raise ValueError('执行朝向与模型输出不符')
                decisions.append((choice['sim_time'],saved['xy']))
                executed+=1
            elif not any(r['sim_time']==choice['sim_time'] and r['event']=='invalidated' for r in log):
                raise ValueError('决策无执行记录')
        checks['replay_map_and_images']=verified==len(plans)>0
        checks['replay_choices']=bool(executed)
        searches=[p for p in rows(folder/'paths.jsonl') if p['step']==1 and p['phase']=='search']
        # Confirm where the robot actually stood and faced when station 1 was
        # acquired, without interpreting any simulator truth as a command.
        last=next((v for v in vision if v.get('step')==1 and v.get('initial_ready')),None)
        if last and decisions:
            time_selected,xy=decisions[-1]
            source=next(c for c in plans if c['sim_time']==time_selected)
            m['acquired_view_distance_m']=math.dist(xy,last['pose'][:2])
            m['acquired_view_error_deg']=abs(math.remainder(
                math.degrees(last['pose'][2])-source['yaw_deg'],360.))
            checks['observed_from_selection']=(last['sim_time']>time_selected
                and m['acquired_view_distance_m']<.35 and m['acquired_view_error_deg']<6.)
        checks['navigation_selected']=bool(searches) and all(
            p['goal']==[xy for t,xy in decisions if t<=p['sim_time']][-1] for p in searches)
    except (IndexError,TypeError,KeyError,ValueError,StopIteration,OSError,cv2.error) as exc:
        m['audit_error']=str(exc)[:140]
    m.update(recomputed_boards=verified,submitted_decisions=executed)
    failed=[k for k,v in checks.items() if not v]
    return dict(tag=folder.name,ok=not failed,failed=failed,checks=checks,metrics=m)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag')
    a=parser.parse_args()
    if not re.fullmatch('pano_revisit_[0-9]{8}_[0-9]{6}_[0-9]{6}',a.tag):
        parser.error('需要本次环视标签')
    folder=ROOT/'outputs/runs/slam'/a.tag
    report=audit(folder)
    save_once(folder/'panorama_check.json',report)
    print(json.dumps(dict(ok=report['ok'],failed=report['failed'],tag=a.tag),ensure_ascii=False))
    sys.exit(0 if report['ok'] else 1)
