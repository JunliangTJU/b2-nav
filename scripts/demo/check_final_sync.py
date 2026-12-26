#!/usr/bin/env python3
"""Offline P5 media audit. All times are relative to this run.

Video frame IDs and controller/path/depth IDs start at zero. Tick, map, call,
event and truck event IDs start at one. The latter two are the source row
numbers in events.jsonl and result.json's forklift.events array, respectively.
All files in the output are relative to the run directory, including the video.
"""
import argparse
from bisect import bisect_right
from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MEDIA = ROOT/'.runtime/media/bin'
RUNS = ROOT/'outputs/runs/slam'
FPS, PHYSICS, EPS = 12, 60, 1e-7
STRIDE = PHYSICS // FPS
# The center of each 640x480 camera is clear of labels in U5 and P5. Compare
# 128x80 luma summaries of these regions after scaling down by four.
CAMERA_H = 80
WIDTH = 128
DEPTH_H = 96
CAMERA_LIMIT, DEPTH_LIMIT = 5., 6.
DYNAMIC = {'brake','blocked','detour','resume','reopened'}
LOGS = ('frames','ticks','tf','evaluation','clearance','maps','paths','controls','depth','events','vision')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def read_rows(folder, name):
    with (folder/f'{name}.jsonl').open(encoding='utf8') as src:
        rows = [json.loads(line) for line in src]
    previous = -1.
    for i,r in enumerate(rows):
        t = r['sim_time']
        require(math.isfinite(t) and t>=0 and (t>previous or
                (t==previous and name in ('maps','events','vision'))), f'{name} 记录 {i+1} 时间顺序异常')
        previous = t
    return rows


def probe(path, folder, n, *, raw):
    """Inspect presentation times (MP4 packets can be in B-frame decode order)."""
    info = json.loads(subprocess.check_output([
        MEDIA/'ffprobe','-v','error','-protocol_whitelist','file','-show_entries',
        'stream=codec_type,width,height,avg_frame_rate,time_base,start_pts,duration_ts,nb_frames:packet=pts,duration',
        '-of','json',path]))
    streams = info['streams']
    require(len(streams)==1 and streams[0]['codec_type']=='video', f'{path.name} 应只有一个无声视频流')
    s = streams[0]
    w,h = s['width'],s['height']
    size_ok = (w,h)==(1280,480) if raw else w>=1920 and h>=1080
    require(size_ok and Fraction(s['avg_frame_rate'])==FPS and int(s['nb_frames'])==n,
            f'{path.name} 画幅、帧率或帧数不符合录制记录')
    unit = Fraction(s['time_base'])
    packets = sorted((int(p['pts']),int(p['duration'])) for p in info['packets'])
    require(s['start_pts']==0 and s['duration_ts']*unit*FPS==n and len(packets)==n and
            all(pts*unit*FPS==i and duration*unit*FPS==1 for i,(pts,duration) in enumerate(packets)),
            f'{path.name} 显示时间戳或逐帧时长错误')
    return dict(file=os.path.relpath(path,folder),width=w,height=h,fps=FPS,frames=n,
                duration_s=n/FPS,audio_streams=0,sha256=digest(path))


@contextmanager
def decode(path, *, raw):
    """Decode each source independently. No frame duplication or FPS conversion."""
    fields = [(64,64,512,320,CAMERA_H),(704,64,512,320,CAMERA_H)] if raw else [
        (84,162,512,320,CAMERA_H),(84,650,512,320,CAMERA_H),(1306,591,256,192,DEPTH_H)]
    labels = ''.join(f'[a{i}]' for i in range(len(fields)))
    stack = ''.join(f'[b{i}]' for i in range(len(fields)))
    graph = [f'[0:v]split={len(fields)}{labels}']
    for i,(x,y,w,h,rows) in enumerate(fields):
        graph.append(f'[a{i}]crop={w}:{h}:{x}:{y}:exact=1,scale={WIDTH}:{rows}:flags=area,format=gray[b{i}]')
    graph.append(f'{stack}vstack=inputs={len(fields)}[out]')
    cmd = [MEDIA/'ffmpeg','-v','error','-nostdin','-xerror','-threads','2','-protocol_whitelist','file',
           '-noautorotate','-i',path,'-filter_complex_threads','1','-filter_complex',';'.join(graph),
           '-map','[out]','-vsync','0','-threads','1','-pix_fmt','gray','-f','rawvideo','pipe:1']
    nbytes = sum(entry[-1] for entry in fields)*WIDTH
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        def frame(i):
            buf = proc.stdout.read(nbytes)
            require(len(buf)==nbytes,f'{path.name} 解码在帧 {i} 中断')
            return np.frombuffer(buf,np.uint8).reshape(-1,WIDTH).astype(np.int16)
        try:
            yield frame
            require(not proc.stdout.read(1), f'{path.name} 解码帧数多于记录')
            require(proc.wait()==0, f'{path.name} 解码失败')
        finally:
            if proc.poll() is None:
                proc.kill()


def compare_media(folder, video, timeline, depths):
    source = folder/'raw.mp4'
    raw = probe(source,folder,len(timeline),raw=True)
    final = probe(video,folder,len(timeline),raw=False)
    maxima = dict(onboard=0.,follow=0.,depth=0.)
    compared = 0
    with decode(source,raw=True) as src, decode(video,raw=False) as dst:
        for i,row in enumerate(timeline):
            a,b = src(i),dst(i)
            for j,key in enumerate(('onboard','follow')):
                roi = slice(j*CAMERA_H,(j+1)*CAMERA_H)
                err = float(np.abs(a[roi]-b[roi]).mean())
                require(err<=CAMERA_LIMIT, f'成片帧 {i} 的 {key} 视角与原片不符，平均亮度误差 {err:.2f}')
                maxima[key] = max(maxima[key],err)
            if row['depth_id'] is not None:
                expected = (depths[row['depth_id']]*255).astype(np.int16)
                err = float(np.abs(expected-b[2*CAMERA_H:]).mean())
                require(err<=DEPTH_LIMIT, f'成片帧 {i} 的深度图不符，平均亮度误差 {err:.2f}')
                maxima['depth'] = max(maxima['depth'],err)
                compared += 1
    return raw,final,dict(max_mean_luma_error={k:round(v,5) for k,v in maxima.items()},
        camera_error_limit=CAMERA_LIMIT,depth_error_limit=DEPTH_LIMIT,depth_video_frames=compared,
        camera_video_frames=len(timeline))


def at(times, t):
    return bisect_right(times,t+EPS)-1


def validate_samples(folder, logs, result):
    ticks = logs['ticks']
    n = len(ticks)
    require(n and abs(result['dt']-1/PHYSICS)<EPS and result['fps']==FPS and
            abs(result['sim_seconds']-n/PHYSICS)<EPS and
            len(logs['frames'])==result['frames']==(n+STRIDE-1)//STRIDE,'录制与仿真时钟不一致')
    for key in ('tf','evaluation','clearance'):
        require(len(logs[key])==n,f'{key} 缺少物理采样')
    mt = [m['sim_time'] for m in logs['maps']]
    by_time = {r['sim_time']:i for i,r in enumerate(ticks)}
    maps_hash = sha256()
    for i,m in enumerate(logs['maps'],1):
        require(m['map_id']==i and m['sim_time'] in by_time and m['stamp_s']<=m['sim_time']+EPS
                and m['file']==f'maps/{i:05d}.npy', f'地图 {i} 的文件或发布时间不符')
        grid = np.load(folder/m['file'],allow_pickle=False)
        maps_hash.update(grid.tobytes())
        require(grid.shape==(m['height'],m['width']) and grid.dtype==np.int8 and
                np.count_nonzero(grid>=0)==m['known_cells'] and
                np.count_nonzero(grid>=50)==m['occupied_cells'],f'地图 {i} 的内容与元数据不符')

    pt = [p['sim_time'] for p in logs['paths']]
    for i,p in enumerate(logs['paths']):
        t = p['sim_time']
        req = p['requested_at']
        require(p['path_id']==i and p['step']==ticks[by_time[t]]['step'] and
                ticks[by_time[t]]['path_id']==i and req<=t and
                p['request_map_id']==at(mt,req)+1>0 and p['map_id']==at(mt,t)+1 and
                len(p['path'])>=2 and np.isfinite(p['path']).all() and
                math.dist(p['goal'],p['path'][-1])<=.1+EPS,f'路径 {i} 版本、数据或发布时间不符')
    require(result['plans']==len(pt),'路径总数不一致')

    controls = logs['controls']
    ct = [c['sim_time'] for c in controls]
    previous_camera = -1
    for i,tick in enumerate(ticks):
        t = tick['sim_time']
        tf = logs['tf'][i]
        require(abs(t-(i+1)/PHYSICS)<EPS and
                all(logs[k][i]['sim_time']==t for k in ('tf','evaluation','clearance')) and
                tf['map_id']==(at(mt,t)+1 or None) and tick['step'] in (1,2,3) and
                tick['camera_frame']>=previous_camera and
                (tick['scan_time'] is None or tick['scan_time']<=t+EPS),
                f'第 {i+1} 个物理步的定位、传感器或地图时间不一致')
        previous_camera = tick['camera_frame']
        pid,cid = tick['path_id'],tick['control_id']
        if pid is not None:
            require(pid==at(pt,t)>=0 and logs['paths'][pid]['step']==tick['step'],
                    f'物理步 {i+1} 引用了错误的路径')
        require((cid is not None)==(tick['mode']=='ppo'),f'物理步 {i+1} 的控制模式不一致')
        if cid is not None:
            require(cid==at(ct,t)>=0 and 0<=t-ct[cid]<=.05+EPS and
                    controls[cid]['plan_id']==pid and tick['command']==controls[cid]['command'],
                    f'物理步 {i+1} 的控制号、版本或指令不一致')
        if i%STRIDE==0:
            f = logs['frames'][i//STRIDE]
            require(f['frame']==i//STRIDE and all(f[k]==v for k,v in {**tick,**tf}.items()),
                    f'视频帧 {i//STRIDE} 与物理步或相机记录不匹配')
    return by_time,maps_hash.hexdigest()


def validate_policy(folder, logs, result, by_time):
    meta = logs['depth']
    require(len(meta)==result['ppo']['depth_frames'] and
            len(logs['controls'])==result['ppo']['control_steps'],'PPO 样本总数不符')
    size = DEPTH_H*WIDTH*4
    require((folder/'depth.f32').stat().st_size==len(meta)*size,'深度文件大小不符')
    depths = (np.memmap(folder/'depth.f32',dtype='<f4',mode='r').reshape(-1,DEPTH_H,WIDTH)
              if meta else np.empty((0,DEPTH_H,WIDTH),dtype='<f4'))
    times = [m['sim_time'] for m in meta]
    for i,m in enumerate(meta):
        a = depths[i]
        require(m['depth_id']==i and m['shape']==[DEPTH_H,WIDTH] and m['offset']==i*size and
                m['depth_frame']==logs['ticks'][by_time[times[i]]]['camera_frame'] and
                m['sha256']==sha256(a.tobytes()).hexdigest() and
                np.isfinite(a).all() and 0<=a.min()<=a.max()<=1,
                f'深度 {i} 的时间、帧号或内容不符')
    used = set()
    for i,c in enumerate(logs['controls']):
        t = c['sim_time']
        j = by_time[t]
        tick,pose = logs['ticks'][j],logs['tf'][j]
        k = c['depth_id']
        require(c['control_id']==tick['control_id']==i and c['map_id']==pose['map_id'] and
                c['pose']==pose['map_pose'] and c['velocity']==tick['measured'] and
                c['scan_time']==tick['scan_time'] and 0<=t-c['scan_time']<=.35+EPS and
                len(c['ranges'])==36 and len(c['policy_state'])==43 and
                np.array_equal(c['ranges'],np.minimum(c['laser_ranges'],c['map_ranges'])),
                f'控制 {i} 的位姿、测距或控制时间错位')
        require(k==at(times,t)>=0 and 0<=t-times[k]<=.25+EPS and
                abs(t-times[k]-c['depth_age_s'])<EPS and c['depth_frame']==meta[k]['depth_frame'] and
                c['depth_valid_fraction']==meta[k]['valid_fraction'] and
                abs(c['depth_mean']-float(depths[k].mean()))<1.e-5,
                f'控制 {i} 未引用正确的深度帧')
        used.add(k)
    require(len(used)==len(meta),'有未被实际控制使用的深度输入')
    return depths


def validate_calls(folder, logs, result, by_time):
    from scripts.demo.replay_mission_vision import verified_request_image
    images = folder.parent.parent/'navigation'/f'{folder.name}_semantic'
    records = []
    previous = -1.
    for i,r in enumerate(logs['vision'],1):
        start,end = r['sim_time'],r['sim_time_end']
        require(r['call_id']==i and previous<=start==end and r['wall_s']>0 and
                math.isfinite(r['wall_s']),f'调用 {i} 的时序不符')
        previous = end
        image = source = None
        if r['stage']=='instruction':
            require(i==1 and r['step']==0 and r['instruction']==result['instruction']
                    and 'image_path' not in r['request'],'指令解析和本局记录不符')
        else:
            k = by_time[start]
            tick = logs['ticks'][k]
            require(r['rendering_frame']==tick['camera_frame'] and r['pose']==logs['tf'][k]['map_pose'] and
                    (r['step']==tick['step'] or (r['verification_ready'] and r['step']+1==tick['step'])),
                    f'调用 {i} 的原始帧号、站序或位姿不符')
            path = verified_request_image(r,images)
            image = os.path.relpath(path,folder)
            source = os.path.relpath(images/f"rgb_{r['rendering_frame']}.png",folder)
        records.append(dict(call_id=i,stage=r['stage'],step=r['step'],sim_time=start,sim_time_end=end,
            wall_s=r['wall_s'],backoff_s=r.get('backoff_s',0.),decision=r.get('decision'),image=image,source=source,
            camera_frame=r.get('rendering_frame'),image_sha256=r.get('image_sha256')))
    expected = [(r['call_id'],r['sim_time_end'],r.get('decision')) for r in records if r['stage']!='instruction']
    observed = [(r['call_id'],r['sim_time'],r['decision']) for r in logs['events'] if r['event']=='vision']
    require(expected==observed,'视觉调用与决策日志不匹配')
    return records


def validate_events(logs, result, by_time):
    events = logs['events']
    for i,event in enumerate(events,1):
        t = event['sim_time']
        j = by_time[t]
        tick = logs['ticks'][j]
        require(event['map_id']==logs['tf'][j]['map_id'] and
                all(tick[k]==event[k] for k in ('scan_time','camera_frame') if k in event),
                f'决策事件 {i} 与观测时间不符')
        if event['event'] in ('brake','resume','blocked','reopened'):
            require(0<=t-event['scan_time']<=.35+EPS,f'动态事件 {i} 的观测已过期')
        for key in ('path_id','old_path'):
            pid = event.get(key)
            if pid is not None:
                require(0<=pid<len(logs['paths']) and logs['paths'][pid]['sim_time']<=t,
                        f'事件 {i} 引用未发布的路径')
    require([(e['path_id'],e['sim_time']) for e in events if e['event']=='accept']==
            [(p['path_id'],p['sim_time']) for p in logs['paths']], '路径接收事件不一致')
    truck = result['forklift']
    previous = -1.
    for i,event in enumerate(truck['events'],1):
        t = event['sim_time']
        j = by_time[t]
        sample = logs['evaluation'][j]
        require(previous<=t and event['phase']==sample['truck_phase'] and
                math.dist(sample['truck'],event['truck'])<1.e-5,f'叉车事件 {i} 与物理记录不符')
        previous = t
    start = truck.get('start_time')
    samples = truck['samples']
    require(len(samples)==(len(by_time)-by_time[start] if start is not None else 0),'叉车采样数不符')
    for i,row in enumerate(samples):
        j = by_time[start]+i
        evaluation = logs['evaluation'][j]
        require(abs(start+row[0]-evaluation['sim_time'])<EPS and row[1:4]==evaluation['position']
                and row[4:6]==evaluation['truck'][:2] and row[-2:]==logs['ticks'][j]['command']
                and abs(row[6]-logs['clearance'][j]['truck_clearance_m'])<EPS,
                f'叉车采样 {i+1} 与控制或物理评估不一致')


def panel_ids(history, step, t):
    """Mirror the 1.5 s confirmation hold across station changes in P5."""
    if not history:
        return step,[]
    last = history[-1]
    if last.get('verification_ready') and t-last['sim_time_end']<1.5:
        step = last['step']
    seen = [r for r in history if r['step']==step and r['stage']!='instruction']
    if not seen:
        seen = [r for r in history if r['stage']=='instruction' and r.get('steps')]
    count = 3 if seen and seen[-1].get('verification_ready') else 1
    return step,[r['call_id'] for r in seen[-count:]]


def index_frames(logs, result, calls):
    """Index by availability in simulation time, never by nearest timestamp."""
    events = logs['events']
    truck_events = result['forklift']['events']
    times = [c['sim_time_end'] for c in calls]
    control_times = [c['sim_time'] for c in logs['controls']]
    event_times = [e['sim_time'] for e in events]
    truck_times = [e['sim_time'] for e in truck_events]
    old = dynamic = recent = None
    previous_event = previous_truck = previous_call = 0
    timeline = []
    for i,f in enumerate(logs['frames']):
        t = f['sim_time']
        k = i*STRIDE
        evaluation = logs['evaluation'][k]
        call_count = at(times,t)+1
        call = calls[call_count-1] if call_count else {}
        panel,shown = panel_ids(logs['vision'][:call_count],f['step'],t)
        event_count,truck_count = at(event_times,t)+1,at(truck_times,t)+1
        for e in events[previous_event:event_count]:
            if e['event']=='accept':
                recent = e['path_id']
            if e['event']=='blocked':
                old = e.get('old_path',e.get('path_id'))
                if old is None:
                    old = recent
            elif e['event'] in ('reopened','resume'):
                old = None
            if e['event'] in DYNAMIC:
                dynamic = e
        latest = at(control_times,t)
        ctrl = logs['controls'][f['control_id']] if f['control_id'] is not None else {}
        dep = logs['depth'][ctrl['depth_id']] if ctrl else {}
        m = logs['maps'][f['map_id']-1] if f['map_id'] is not None else {}
        path = logs['paths'][f['path_id']] if f['path_id'] is not None else {}
        timeline.append(dict(frame=i,pts_s=i/FPS,tick=k+1,sim_time=t,step=f['step'],phase=f['phase'],
            camera_frame=f['camera_frame'],map_id=f['map_id'],map_file=m.get('file'),
            map_time=m.get('sim_time'),scan_time=f['scan_time'],path_id=f['path_id'],
            path_time=path.get('sim_time'),path_source=path.get('source'),old_path_id=old,
            mode=f['mode'],command=f['command'],measured=f['measured'],
            latest_control_id=latest if latest>=0 else None,control_id=f['control_id'],
            control_time=ctrl.get('sim_time'),control_map_id=ctrl.get('map_id'),
            depth_id=dep.get('depth_id'),depth_frame=dep.get('depth_frame'),
            depth_time=dep.get('sim_time'),depth_offset=dep.get('offset'),
            call_id=call.get('call_id'),call_time=call.get('sim_time_end'),image=call.get('image'),
            call_frame=call.get('camera_frame'),panel_step=panel,panel_call_ids=shown,
            new_call_ids=list(range(previous_call+1,call_count+1)),
            event_ids=list(range(previous_event+1,event_count+1)),
            last_dynamic_event=dynamic['event'] if dynamic else None,
            last_dynamic_time=dynamic['sim_time'] if dynamic else None,
            truck_event_ids=list(range(previous_truck+1,truck_count+1)),
            truck_phase=evaluation['truck_phase'],contact_reports=evaluation['contact_reports'],
            clearance_m=logs['clearance'][k]['clearance_m']))
        previous_event,previous_truck,previous_call = event_count,truck_count,call_count
    require(previous_call==len(calls) and previous_event==len(events) and previous_truck==len(truck_events),
            '录像结束前未覆盖所有推理和动态事件')
    return timeline


def encode_rows(rows):
    return ''.join(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
                   for row in rows).encode('utf8')


def publish(folder, report, timeline):
    """Preflight both outputs, then hard-link fully written files without replacement."""
    artifacts = {'timeline.jsonl':timeline,
                 'sync.json':(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode('utf8')}
    missing = []
    for name,data in artifacts.items():
        path = folder/name
        if path.exists():
            require(not path.is_symlink() and path.read_bytes()==data,f'复查与已有 {name} 不一致，保留原文件')
        else:
            missing.append(name)
    if missing:
        with TemporaryDirectory(dir=folder) as tmp:
            for name in missing:
                staged = Path(tmp)/name
                staged.write_bytes(artifacts[name])
                os.link(staged,folder/name)


def audit(folder, video):
    folder,video = Path(folder).absolute(),Path(video).absolute()
    result = json.loads((folder/'result.json').read_text(encoding='utf8'))
    require(result['tag']==folder.name and result['task']=='u5' and result['scene'] in ('revisit','detour'),
            '标签、任务或场景不符')
    logs = {k:read_rows(folder,k) for k in LOGS}
    by_time,maps_hash = validate_samples(folder,logs,result)
    depths = validate_policy(folder,logs,result,by_time)
    calls = validate_calls(folder,logs,result,by_time)
    validate_events(logs,result,by_time)
    timeline = index_frames(logs,result,calls)
    raw,final,metrics = compare_media(folder,video,timeline,depths)
    payload = encode_rows(timeline)
    exposed = {k for row in timeline for k in row['panel_call_ids']}
    metrics.update(api_wall_s=sum(r['wall_s'] for r in calls),
        extra_backoff_s=sum(r.get('backoff_s',0.) for r in logs['vision']),
        simulation_tail_s=round(result['sim_seconds']-timeline[-1]['sim_time'],9),
        first_tick_offset_s=result['dt'],frames_without_control=sum(r['control_id'] is None for r in timeline),
        frames_without_api=sum(r['call_id'] is None for r in timeline),
        panel_call_ids=sorted(exposed),indexed_only_call_ids=[r['call_id'] for r in calls if r['call_id'] not in exposed],
        max_control_age_s=max((r['sim_time']-r['control_time'] for r in timeline if r['control_id'] is not None),
                              default=None),
        max_depth_age_s=max((r['sim_time']-r['depth_time'] for r in timeline if r['depth_id'] is not None),
                            default=None))
    report = dict(ok=True,tag=folder.name,scene=result['scene'],fps=FPS,frames=len(timeline),
        ticks=len(by_time),api_calls=len(calls),api_errors=sum(r['decision']=='API_ERROR' for r in calls),
        ppo_steps=len(logs['controls']),depth_frames=len(depths),plans=len(logs['paths']),map_count=len(logs['maps']),
        checks=dict(video_pts=True,silent=True,full_decode=True,camera_regions=True,displayed_depth=True,
                    physics=True,maps=True,paths=True,policy_inputs=True,requests=True,dynamic_events=True),
        raw=raw,video=final,timeline_sha256=sha256(payload).hexdigest(),metrics=metrics,
        ordered_grid_bytes_sha256=maps_hash,
        files_sha256={name:digest(folder/name) for name in
                      ['result.json','depth.f32']+[k+'.jsonl' for k in LOGS]},
        calls=calls,dynamic_events=[dict(event_id=i,event=e['event'],sim_time=e['sim_time'],
            scan_time=e.get('scan_time'),camera_frame=e.get('camera_frame')) for i,e in enumerate(logs['events'],1)
            if e['event'] in DYNAMIC])
    return report,payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--video',type=Path,required=True)
    args = parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.tag):
        parser.error('非法标签')
    folder = RUNS/args.tag
    try:
        report,timeline = audit(folder,args.video)
        publish(folder,report,timeline)
    except (KeyError,IndexError,TypeError,ValueError,RuntimeError,OSError,subprocess.CalledProcessError,cv2.error) as exc:
        parser.error(f'同步核验失败，{exc}')
    print(json.dumps({k:report[k] for k in ('ok','tag','frames','api_calls','api_errors','ppo_steps',
                                         'timeline_sha256','metrics')},ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    main()
