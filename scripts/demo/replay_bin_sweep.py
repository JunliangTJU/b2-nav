"""Rebuild the original bin sweep boards and check model outputs against RGB-D."""
from hashlib import sha256
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from navigation.bin_sweep import question, resolve, turn_sign
from navigation.incremental_brain import board
from navigation.observed_grid import ObservedGrid
from perception.rgbd import optical_to_map
from scripts.demo.check_panorama import image


def require(test,why):
    if not test:
        raise ValueError(why)


def replay(folder,sim,records,stages,maps,ticks,poses):
    local=folder.parents[1]/'navigation'/(folder.name+'_semantic')
    groups={e['seq']:e for e in stages if e['event']=='request'}
    root=Path(__file__).resolve().parents[2]
    mount=yaml.safe_load((root/'configs/scenes/demos/warehouse_revisit.yaml').read_text())['scene']['camera_mount']
    pending=None
    submitted=processed=0
    stage=None
    history=[]
    captures=[]
    for r in records:
        kind,t=r['event'],r['sim_time']
        require(r['pose']==poses[t]['map_pose'] and r['map_id']==poses[t]['map_id'],
                '环视记录缺少当时的 SLAM 位姿')
        if kind=='start':
            stage=groups[r['stage_seq']]
            require(pending is None and t>stage['sim_time'] and
                    turn_sign(r['pose'][2],stage['band'])==r['turn_sign'],'环视起点或转动方向错误')
            history,captures=[],[]
        require(stage is not None and stage['seq']==r['stage_seq'],'环视时选点改变')
        if kind=='request':
            submitted+=1
            frame=r['frame']
            require(not pending and t==r['capture_s'] and r['seq']==submitted
                    and r['id']==len(captures)+1 and ticks[t]['camera_frame']==frame
                    and r['band']==stage['band'] and r['prior']==history[-4:] and not r['candidates']
                    and math.degrees(r['pose'][2])==r['yaw_deg'],'环视请求积压、帧号或记忆不符')
            png=folder/r['raw_image']
            npz=folder/r['rgbd']
            for path,digest,ext in ((png,r['raw_sha256'],'png'),(npz,r['rgbd_sha256'],'npz')):
                require(path.resolve()==local/f'bin_raw_{frame}.{ext}' and not path.is_symlink()
                        and sha256(path.read_bytes()).hexdigest()==digest,'环视原始 RGB-D 文件或来源不符')
            rgb=cv2.cvtColor(cv2.imread(str(png)),cv2.COLOR_BGR2RGB)
            with np.load(npz,allow_pickle=False) as data:
                depth,k,transform=data['depth'],data['intrinsics'],data['map_from_optical']
            with np.load(local/f"rgb_{stage['frame']}.npz",allow_pickle=False) as ref:
                require(np.array_equal(k,ref['intrinsics']) and depth.shape==rgb.shape[:2] and
                        np.allclose(transform,optical_to_map(r['pose'],mount),atol=1.e-8,rtol=0.),
                        '环视标定或位姿投影不符')
            captures.append(dict(id=r['id'],frame=frame,pose=r['pose'],rgb=rgb))
            meta=maps[r['map_id']-1]
            grid=ObservedGrid(np.load(folder/meta['file'],allow_pickle=False),meta)
            request=r['request']
            require(meta['sim_time']<=t and meta['map_id']==r['map_id'] and
                    np.array_equal(image(folder,r),board(grid,r['pose'],captures[-4:],[],band=r['band']))
                    and request['prompt']==question(sim['instruction'],r['pose'],r['progress_deg'],
                                                     captures[-4:],history)
                    and request['panorama_stream'] is True,'环视拼图、在线地图或提示词不符')
            pending=r
        elif kind in ('reply','error'):
            require(pending and all(r[k]==pending[k] for k in ('seq','id','capture_s','frame','sweep'))
                    and t>=pending['capture_s'],'环视回复未对应原请求')
            if kind=='reply':
                a=r['response']
                times=a['chunk_times_s']
                require(a['backend']=='api' and a['transport']==r['transport']=='sse'
                        and len(times)==a['chunks']==r['chunks']>1 and times==sorted(times)
                        and 0<=times[0]==r['first_content_s']<=times[-1]<=r['wall_s']
                        and sum(a['chunk_chars'])==len(a['text']),'环视流式传输记录不符')
                expected=resolve(a['text'],rgb,depth,k,transform,pending['pose'],
                                 reject_stack=pending.get('reject_stack',False))
                require(all(np.allclose(r[key],v,rtol=0.,atol=1.e-6)
                        if key in ('yaw_deg','position','height_m') and v is not None else r[key]==v
                        for key,v in expected.items()),'环视决策或目标方位无法复算')
                history.append(dict(view=r['id'],action=r['action'],summary=r['summary']))
                processed+=1
            pending=None
    require(not pending,'未完成的环视请求')
    return dict(boards=submitted,replies=processed)
