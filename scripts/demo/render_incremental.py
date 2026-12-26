#!/usr/bin/env python3
"""Demo 1 增量读图、按需停转与本局记忆重访。仅离线读取录制记录。"""
from bisect import bisect_right
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

if __package__:
    from .encounter_clip import PassageTrace, STAGES, oneway_report
    from .render_panorama import (online,p5,rows,tile,text,line,transport,wrapped,decode_check,
                                  BG,PANEL,BLUE,MUTED,TEAL,AMBER,RED,TEXT,EPS)
else:
    from encounter_clip import PassageTrace, STAGES, oneway_report
    from render_panorama import (online,p5,rows,tile,text,line,transport,wrapped,decode_check,
                                 BG,PANEL,BLUE,MUTED,TEAL,AMBER,RED,TEXT,EPS)

BIN_PHASES = {'bin_sweep':'原地环视找单箱','bin_wait':'停转等待当前回复','bin_stop':'环视停转与稳定'}
BIN_MARKS = {'start':'原地环视','settled':'环视停稳','resume':'继续环视',
             'exhausted':'满圈未确认','locked':'三帧锁定单箱','rejected':'排除重复线索','final_look':'满圈最后复查'}
PHASES = {'incremental':'边转边读图','inc_wait':'满圈等待结果','inc_stop':'停转与稳定',**BIN_PHASES}
TRUCK = dict(ready='停放',crossing='横穿',dwell_b='对侧停留',returning='返程',
             dwell_a='原侧停留',final_crossing='再次横穿',parked='停妥')
SENSOR_EVENTS = dict(brake='停车让行', clear_candidate='暂空复查',
                     recross='再次占道', hazard_update='占道点更新', resume='复扫放行')
LOW, HIGH = .40, .50
ONEWAY_EVENTS = dict(crossing='叉车从 A 出发', parked='叉车停在 B')


def oneway_labels(state, speed, travel, elapsed, configured):
    """Telemetry is restricted to the latest physics sample at the current frame."""
    phase = {'ready':'A 点待命','crossing':'A→B 横穿','parked':'B 点停放'}[state]
    clock = {'ready':'尚未出发','crossing':f'横穿已用 {elapsed:.2f} s',
             'parked':f'已停放 {elapsed:.2f} s'}[state]
    setting = f'    /    设定 {configured:.2f} m/s' if configured is not None else ''
    return (f'叉车实测    /    {phase}', f'{speed:.2f} m/s    ·    累计 {travel:.2f} m',
            '单程 A→B，不折返'+setting, clock)


def surface_distance(row):
    """Horizontal distance from the robot center to the estimated visible surface."""
    checks = row.get('checks') or []
    if checks and checks[-1].get('rendering_frame',row['rendering_frame']) == row['rendering_frame']:
        d = checks[-1].get('surface_distance_m')
        if d is not None and math.isfinite(d):
            return d
    if row.get('xy') and row.get('pose'):
        return math.dist(row['xy'][:2], row['pose'][:2])
    return None


def measured_updates(folder):
    path=folder/'encounter.json'
    if not path.exists():
        return []
    report=json.loads(path.read_text())
    if report['tag']!=folder.name:
        raise ValueError('交会报告标签不符')
    return report.get('hazard_updates',[])


def sensor_note(event):
    """Decisions come exclusively from the recorded scan and camera observations."""
    kind = event['event']
    if kind=='hazard_update':
        return f"实测占道点 {online.xy(event['hazard'])} m    /    速度指令为零"
    if kind in ('brake','recross'):
        if 'depth_hits' in event and 'hit_count' in event:
            count = event['depth_hits']
            return f"检测到障碍    激光 {event['hit_count']-count} 点    /    深度 {count} 点"
    else:
        proof = event.get('proof') or {}
        if all(k in proof for k in ('clear_points','points','scan_clear','depth_clear')):
            return (f"畅通 {proof['clear_points']}/{proof['points']} 点"
                    f"    /    激光 {proof['scan_clear']}    /    深度 {proof['depth_clear']}")
    return event.get('reason',SENSOR_EVENTS[kind])


def range_strip(image, observations):
    """Only the current verification window is visible, including failed observations."""
    step = observations[-1]['step']
    checks = observations[-1].get('checks') or []
    seen = {r['rendering_frame']:r for r in observations
            if r.get('step')==step and r.get('stage')=='verification'}
    ids = [c['rendering_frame'] for c in checks[-3:] if c.get('rendering_frame') in seen]
    if not ids:
        ids = list(seen)[-3:]
    values = [surface_distance(seen[k]) for k in ids]
    d = ImageDraw.Draw(image,'RGBA')
    d.rounded_rectangle((31,525,648,566),7,(255,255,255,240))
    text(d,43,545,f"第 {step} 站    中心至可见表面水平距离",17,TEXT)
    for i in range(3):
        value = values[i] if i<len(values) else None
        color = MUTED if value is None else TEAL if LOW<=value<=HIGH else RED
        label = f"{value:.3f} m" if value is not None else '—'
        text(d,381+i*102,545,label,18,color,'mm','Bold')


def requests(folder, *, bins=False):
    """Validate local originals. Logged absolute request paths are never opened."""
    path = folder/('bin_sweep.jsonl' if bins else 'incremental.jsonl')
    stream = rows(path) if path.exists() else []
    semantic = folder.parents[1]/'navigation'/f'{folder.name}_semantic'
    last = 0.
    sent = {}
    for r in stream:
        t = r['sim_time']
        if not math.isfinite(t) or t < last:
            raise ValueError('增量记录时间倒序')
        last = t
        if r['event']=='request':
            for key,digest,size in (('image','image_sha256',(1920,1080)),('raw_image','raw_sha256',(640,480))):
                rel = Path(r[key])
                src = (folder/rel).resolve()
                if (rel.is_absolute() or src.parent not in (folder,semantic) or (folder/rel).is_symlink()
                        or sha256(src.read_bytes()).hexdigest()!=r[digest]):
                    raise ValueError('本局增量读图文件与录制摘要不符')
                with Image.open(src) as image:
                    if image.size != size:
                        raise ValueError('增量读图尺寸不符')
                r['_'+key] = src
            if r['seq'] in sent or r['capture_s']>t+EPS:
                raise ValueError('请求编号重复或引用未来帧')
            sent[r['seq']] = r
        elif r['event']=='reply' or (bins and r['event']=='error'):
            q = sent.get(r['seq'])
            if (not q or any(q[k]!=r[k] for k in ('sweep','id','frame','capture_s'))
                    or (bins and q['stage_seq']!=r['stage_seq'])):
                raise ValueError('增量读图返回与请求帧不一致')
            if bins and r['event']=='reply':
                if r['action'] not in ('scan','target') or (r['action']=='target' and
                        (r['yaw_deg'] is None or not math.isfinite(r['yaw_deg']))):
                    raise ValueError('原地环视返回的动作或方向无效')
    return stream


def rejected_stack(r):
    """The grounded target is a model suggestion. The local depth check overruled it."""
    return (r.get('action')=='scan' and (r.get('proposal') or {}).get('action')=='target'
            and r.get('height_m') is not None)


def bin_mark(r):
    if r['event']=='reply' and rejected_stack(r):
        return '测高排除叠箱'
    if r['event']=='commit':
        return '提前转向复看' if r['progress_deg']<360 else '满圈转向复看'
    return BIN_MARKS.get(r['event'])


def bin_box(reply):
    """Convert model coordinates using the same NOW image bounds as bin_sweep.resolve."""
    source = reply['proposal'] if rejected_stack(reply) else reply
    if not source.get('bbox'):
        return None
    box = [v/1000. for v in source['bbox']]
    if reply.get('box_space')=='board':
        x1,y1,x2,y2 = box
        box = [(1920*x1-992)/896,(1080*y1-63)/672,(1920*x2-992)/896,(1080*y2-63)/672]
    x1,y1,x2,y2 = [min(1.,max(0.,v)) for v in box]
    if x1<x2 and y1<y2:
        return x1,y1,x2,y2


class BinSweep:
    """Only ingest observed events. A streamed hint never substitutes for fresh validation."""
    def __init__(self):
        self.count = 0
        self.start = self.last = self.question = self.result = self.commit = None
        self.sent,self.received,self.rejected = {},{},set()

    def observe(self, r):
        kind = r['event']
        if kind=='start':
            self.start = r
            self.question = self.result = self.commit = None
            self.sent.clear()
            self.received.clear()
            self.rejected.clear()
        if not self.start or r['sweep']!=self.start['sweep']:
            return
        self.last = r
        if kind=='request':
            self.count += 1
            self.sent[r['seq']] = self.question = r
        elif kind in ('reply','error'):
            self.received[r['seq']] = r
            if not self.commit:
                self.result = r
        elif kind=='rejected':
            self.rejected.add(r['seq'])
        elif kind=='commit':
            self.commit = r
            self.question = self.sent[r['seq']]
            self.result = self.received[r['seq']]
        elif kind=='resume':
            self.question = self.result = self.commit = None
        elif kind in ('exhausted','locked'):
            self.start = None

    def active(self, f):
        return (self.start is not None and f['step']==2 and
                (f['phase'] in BIN_PHASES or (f['phase']=='turn' and self.commit is not None)))

    def progress(self, f):
        value = f.get('bin_progress_deg')
        return self.last['progress_deg'] if value is None else value

    def detail(self, f):
        direction = '逆时针' if self.start['turn_sign']>0 else '顺时针'
        label = f"选点 #{self.start['stage_seq']}   /   环视 {self.start['sweep']}   /   {direction} {self.progress(f):.1f}°"
        if self.commit:
            return label+f"   /   转向 {self.commit['yaw_deg']:+.1f}°，等待新帧复看"
        if self.last['event']=='resume':
            return label+'   /   复看未确认，继续原地环视'
        if self.question:
            q=self.question
            return label+f"   /   请求 #{q['seq']}   /   帧 {q['frame']}   /   采图朝向 {q['yaw_deg']:+.1f}°"
        return label+'   /   等待新视角'


def bin_panel(image, sweep, f):
    """Use only the VLM body. Leave the camera, PPO, and verification panels untouched."""
    q,r = sweep.question,sweep.result
    if not q:
        return
    d = ImageDraw.Draw(image)
    d.rectangle((1290,149,1893,479),BG)
    image.paste(tile(q['_image'],336,189),(1302,152))
    progress = sweep.progress(f)
    text(d,1656,168,f"原地环视 {q['sweep']}    {progress:.1f}°",19,BLUE,weight='Bold')
    # A delayed detection is drawn only on the specific raw frame that produced it.
    stack = r and r['event']=='reply' and rejected_stack(r)
    target = r and r['event']=='reply' and (r['action']=='target' or stack)
    raw = sweep.sent[r['seq']] if target else q
    preview = tile(raw['_raw_image'],184,138).copy()
    box = bin_box(r) if target else None
    if box:
        x1,y1,x2,y2=box
        ImageDraw.Draw(preview).rectangle((x1*184,y1*138,x2*184,y2*138),
                                         outline='#ff9a32' if stack else '#e9ff62',width=2)
    image.paste(preview,(1670,190))
    d.rounded_rectangle((1304,348,1879,354),3,online.GRID)
    length = round(575*min(1.,max(0.,progress/360.)))
    if length:
        d.rectangle((1304,348,1304+length,354),TEAL)
    status = '等待返回' if q['seq'] not in sweep.received else '已返回'
    if r and r['event']=='error' and r['seq']==q['seq']:
        status = '未获有效回复'
    line(d,1305,374,f"拼图请求 #{q['seq']}   {status}    /    右图帧 {raw['frame']}    /    地图 #{q['map_id']}",572,17,MUTED)
    if not r or r['event']=='error':
        label = '正在等待流式回复' if not r else f"请求 #{r['seq']} 未取得有效结果"
        text(d,1305,416,label,20,BLUE)
        text(d,1305,451,'有单箱线索可提前复看，未确认则继续环视。',18,MUTED)
        return
    if stack:
        line(d,1305,403,f"VLM大脑 #{r['seq']}   target  建议复看橙框    /    {transport(r)}",572,17,BLUE)
        line(d,1305,432,'模型依据    '+r['proposal']['reason'],572,17,TEXT)
        line(d,1305,460,f"RGB-D 测高 {r['height_m']:.2f} m，排除叠箱    /    执行 scan 继续环视",572,18,AMBER)
        return
    decision = f"转向 {r['yaw_deg']:+.1f}° 复看" if target else '继续环视'
    if r['seq'] in sweep.rejected:
        decision = '线索重复，继续环视'
    line(d,1305,403,f"回复 #{r['seq']}   {decision}    /    {transport(r)}",572,18,TEAL)
    line(d,1305,432,'观察    '+r['summary'],572,17,TEXT)
    line(d,1305,460,'依据    '+r['reason'],572,17,BLUE)


def staging_events(folder):
    """Bind second-station decisions to this run's original input and candidate list."""
    log = folder/'staging.jsonl'
    stream = rows(log) if log.is_file() else []
    if not any(r['event']=='reply' for r in stream):
        return []
    semantic = folder.parents[1]/'navigation'/f'{folder.name}_semantic'
    sent, done, last = {}, set(), 0.
    for r in stream:
        seq, t, kind = r['seq'], r['sim_time'], r['event']
        if not math.isfinite(t) or t<last or kind not in ('request','reply','error'):
            raise ValueError('第二站选点记录时序或类型异常')
        last = t
        if kind=='request':
            rel = Path(r['image'])
            src = (folder/rel).resolve()
            if (rel.is_absolute() or src.parent not in (folder,semantic) or (folder/rel).is_symlink()
                    or not src.is_file() or sha256(src.read_bytes()).hexdigest()!=r['image_sha256']):
                raise ValueError('第二站选点输入与本局图像摘要不符')
            with Image.open(src) as image:
                if image.size != (1920,1080):
                    raise ValueError('第二站选点拼图尺寸不符')
                image.verify()
            band = r['band']
            if (seq in sent or not all(map(math.isfinite, [*band['origin'],*band['normal'],band['half_width_m']]))
                    or len(band['normal'])!=2 or len(band['origin'])!=2
                    or math.hypot(*band['normal'])<EPS or band['half_width_m']<=0):
                raise ValueError('第二站选点请求编号或禁停带参数异常')
            r['_image'] = src
            sent[seq] = r
        else:
            q = sent.get(seq)
            if not q or seq in done:
                raise ValueError('第二站选点结果与请求不匹配')
            done.add(seq)
            if kind=='reply':
                points = [p for p in q['candidates'] if p['id']==r['point_id']]
                if len(points)!=1 or not math.isfinite(r['yaw_deg']):
                    raise ValueError('第二站返回的点位或方向无效')
                r['_point'] = points[0]
    return stream


def band_polygon(view, band):
    """Project |(xy-origin)·normal| <= half_width on the current SLAM viewport."""
    nx,ny = band['normal']
    norm = math.hypot(nx,ny)
    nx,ny = nx/norm,ny/norm
    cx,cy = view.center
    dx,dy = band['origin']
    offset = (dx-cx)*nx+(dy-cy)*ny
    half = band['half_width_m']/norm
    radius = math.hypot(*view.size)/view.ppm
    return [view.point((cx+nx*(offset+s*half)-ny*t*radius,
                        cy+ny*(offset+s*half)+nx*t*radius))
            for s,t in ((-1,1),(-1,-1),(1,-1),(1,1))]


def staging_map(image, live, q, reply):
    # MissionMap pastes columns [2,590) of this view. Clip overlays to the same tile.
    view = online.View((592,574),live.center,live.scale)
    area = image.crop((678,152,1266,726))
    d = ImageDraw.Draw(area,'RGBA')
    pts = [(x-2,y) for x,y in band_polygon(view,q['band'])]
    d.polygon(pts,fill=(255,159,46,42))
    for a,b in ((0,1),(2,3)):
        d.line([pts[a],pts[b]],(201,104,28,138),2)
    if reply:
        x,y = view.point(reply['_point']['xy'])
        x -= 2
        a = math.radians(reply['yaw_deg'])
        def arrow(radius,delta=0.):
            return x-radius*math.sin(a+delta), y-radius*math.cos(a+delta)
        purple = '#743aa5'
        d.ellipse((x-18,y-18,x+18,y+18),outline=purple,width=2)
        d.line((arrow(18),arrow(44)),BG,6)
        d.line((arrow(18),arrow(44)),purple,3)
        d.polygon([arrow(46),arrow(33,.20),arrow(33,-.20)],purple)
        if 0<=x<area.width and 0<=y<area.height:
            u = min(560,max(28,x+(34 if math.sin(a)>0 else -34)))
            v = min(560,max(13,y))
            d.rounded_rectangle((u-23,v-12,u+23,v+12),4,(255,255,255,235))
            text(d,u,v,f"P{reply['point_id']}",16,purple,'mm','Bold')
    image.paste(area,(678,152))
    d = ImageDraw.Draw(image)
    d.rectangle((929,105,1254,146),BG)
    text(d,1246,125,'浅橙色为估计禁停带，可穿越',17,AMBER,'rm')


def staging_panel(image, q, r):
    """Keep the PPO panel untouched, even during inference and simultaneous motion."""
    d = ImageDraw.Draw(image)
    d.rectangle((1290,149,1893,479),BG)
    image.paste(tile(q['_image'],352,198),(1300,152))
    text(d,1667,170,f"第二站选点 #{q['seq']}",20,BLUE,weight='Bold')
    text(d,1667,209,f"地图 #{q['map_id']}",18,MUTED)
    text(d,1667,247,f"相机帧 {q['frame']}",18,MUTED)
    text(d,1667,285,f"{len(q['candidates'])} 个候选点",18,MUTED)
    if not r or r['event']!='reply':
        status = '选点请求未成功' if r else '正在等待流式回复'
        text(d,1667,324,status,18,AMBER)
        text(d,1305,386,'浅橙色为叉车通道的估计禁停带',20,AMBER)
        text(d,1305,429,'机器人可以穿越，停车观察点选在带外。',19,TEXT)
        return
    p = r['_point']
    text(d,1667,324,f"墙钟耗时 {r['wall_s']:.2f} s",18,MUTED)
    line(d,1305,371,f"选择 P{p['id']}   {online.xy(p['xy'])} m    /    地图朝向 {r['yaw_deg']:+.1f}°",570,20,BLUE)
    line(d,1305,401,f"离禁停带 {p['margin_m']:.2f} m    /    障碍净空 {p['clearance_m']:.2f} m",570,18,TEAL)
    wrapped(d,1305,430,r['reason'],570,17,TEXT,2)


def action(r):
    if r['action']=='scan':
        return 'scan   继续观察'
    label = f"move   去 P{r['point_id']}" if r['action']=='move' else 'target   原地复看'
    return label+f"    /    绝对朝向 {r['yaw_deg']:+.1f}°"


def decision_panel(image, timeline, f):
    q, r = timeline.question, timeline.reply
    d = ImageDraw.Draw(image)
    d.rectangle((1290,149,1893,479),BG)
    waiting = not r or r['seq']!=q['seq']
    status = '等待返回' if waiting else '已返回'
    if timeline.error:
        status='无有效结果'
    # When driving, preserve all actual policy inputs and use the smaller VLM card.
    if f.get('control_id') is not None and r and not waiting:
        image.paste(tile(q['_image'],336,189),(1300,154))
        text(d, 1650, 171, f"读图 #{q['seq']}    /    V{q['id']}",20,BLUE,weight='Bold')
        text(d, 1650, 207, f"帧 {q['frame']}    地图 #{q['map_id']}",18,MUTED)
        text(d, 1650, 244, f"采集角度 {q['yaw_deg']:+.1f}°",18,MUTED)
        text(d, 1650, 282, f"耗时 {r['wall_s']:.2f} s",18,MUTED)
        if timeline.settled:
            text(d, 1650, 320, f"停稳时已转 {timeline.settled['progress_deg']:.1f}°",18,TEAL)
        line(d,1305,365,action(r),570,21,BLUE)
        line(d,1305,397,r['summary'],570,18,TEXT)
        wrapped(d,1305,429,r['reason'],570,17,MUTED,2)
        return
    image.paste(tile(q['_image'],512,288),(1336,150))
    line(d,1305,459,f"读图 #{q['seq']}    V{q['id']}    /    帧 {q['frame']}    /    "
         f"地图 #{q['map_id']}    /    {q['yaw_deg']:+.1f}°    /    {status}",574,18,BLUE)
    if f.get('control_id') is not None:
        return
    d.rectangle((1297,505,1882,835),BG)
    text(d,1305,530,'VLM大脑 · 增量判断',22,TEXT,weight='Bold')
    text(d,1876,530,'PPO 本帧未调用',18,MUTED,'rm')
    d.rounded_rectangle((1305,558,1878,826),8,PANEL)
    if timeline.error:
        line(d,1325,625,timeline.error['reason'],530,21,RED)
        return
    if not r:
        text(d,1592,646,f"请求 #{q['seq']} 正在推理",24,BLUE,'mm','Bold')
        text(d,1592,701,f"已发送实时地图和车载图    /    {len(q['candidates'])} 个候选点",19,MUTED,'mm')
        return
    title = '上次返回' if waiting else '本次返回'
    line(d,1321,588,f"{title} #{r['seq']}    /    {action(r)}",538,20,TEAL)
    line(d,1321,625,transport(r),538,18,MUTED)
    wrapped(d,1321,664,'观测    '+r['summary'],535,18,TEXT,2)
    wrapped(d,1321,730,'依据    '+r['reason'],535,18,BLUE,3)


def memory_panel(image, memory, source, current, arrived):
    d = ImageDraw.Draw(image)
    d.rectangle((1290,149,1893,479),BG)
    image.paste(source,(1302,165))
    text(d,1650,182,'首站停车记忆',21,BLUE,weight='Bold')
    text(d,1650,224,f"复核帧 {memory['source_frame']}",19)
    text(d,1650,267,'停车位    /    m',18,MUTED)
    text(d,1650,299,online.xy(memory['parking_pose']),20,TEAL)
    text(d,1650,345,'蓝车估计位置    /    m',18,MUTED)
    text(d,1650,378,online.xy(memory['target']),20,TEAL)
    text(d,1305,448,'直达首站停车位，等待新帧复认' if not arrived else '已到达停车位，原地复认蓝车',19,BLUE)
    if current:
        distance = math.dist(current[:2], memory['parking_pose'][:2])
        text(d,1876,448,f"距停车位 {distance:.2f} m",18,MUTED,'rm')


class TruckTrace:
    """Physics truth stays in the evaluation strip, separate from online decisions."""
    def __init__(self, folder, info=None):
        self.samples = rows(folder/'evaluation.jsonl')
        self.index=0
        self.state=self.prev=None
        self.since=self.travel=0.
        self.close = bool(info and info.get('args',{}).get('close_stop'))
        self.oneway = oneway_report(folder, info) if info else None
        self.crossing = (PassageTrace(folder,world=self.samples)
                         if info and info.get('args',{}).get('moving_pass') else None)
        self.dwells = {}
        self.speed = 0.
        self.last = None
        self.safety = [e for e in (info or {}).get('forklift',{}).get('events',[])
                       if e['event'] in ('safety_stop','safety_resume')]
        self.wait = 0.
        self.hold = None

    def passage_panel(self,d,t):
        """Use the existing independent scoring bars, outside both camera audit regions."""
        proof = self.crossing
        robot,truck = proof.at(t)
        text(d,168,616,'实测',17,MUTED)
        text(d,222,616,f'机器人  {robot:.3f} m/s',18,TEAL,weight='Bold')
        text(d,634,616,f'叉车{TRUCK[self.state]}  {truck:.3f} m/s',17,BLUE,'rm','Bold')
        phase = proof.phase(t)
        if not phase:
            return False
        d.rounded_rectangle((31,974,648,1009),6,(255,255,255,242))
        for i,(key,label) in enumerate(STAGES):
            stamp = proof.data.get(key)
            observed = stamp is not None and stamp<=t+EPS
            value = f"{stamp:.2f} s" if observed else '—'
            color = TEAL if observed else MUTED
            x = 134+i*205
            if phase==key:
                d.rounded_rectangle((x-97,977,x+97,1006),5,online.SKY)
                color = BLUE
            text(d,x,991,f'{label}  {value}',16,color,'mm','Bold')
        return True

    def close_panel(self, image, t):
        if self.oneway is not None:
            phase,speed,route,clock = oneway_labels(self.state,self.speed,self.travel,
                max(0.,self.last-self.since),self.oneway['truck_speed_mps'])
            d = ImageDraw.Draw(image,'RGBA')
            d.rounded_rectangle((154,598,648,635),6,(255,255,255,236))
            text(d,165,616,phase,17,BLUE)
            text(d,634,616,speed,16,TEXT,'rm')
            d.rounded_rectangle((31,974,648,1009),6,(255,255,255,236))
            text(d,45,991,route,16,BLUE)
            text(d,634,991,clock,16,TEXT,'rm')
            return
        # Account for completed intervals only when their end has been observed.
        while self.safety and self.safety[0]['sim_time']<=t+EPS:
            e = self.safety.pop(0)
            if e['event']=='safety_stop':
                self.hold = e['sim_time']
            elif self.hold is not None:
                self.wait += e.get('wait_s',e['sim_time']-self.hold)
                self.hold = None
        wait = self.wait + (t-self.hold if self.hold is not None else 0.)
        d = ImageDraw.Draw(image,'RGBA')
        d.rounded_rectangle((154,598,648,635),6,(255,255,255,236))
        if self.crossing is not None:
            if self.passage_panel(d,t):
                return
        else:
            text(d,165,616,'独立评分    /    叉车'+TRUCK[self.state],17,BLUE)
            text(d,634,616,f"{self.speed:.2f} m/s    ·    累计 {self.travel:.2f} m",16,TEXT,'rm')
        if self.state == 'ready':
            return
        d.rounded_rectangle((31,974,648,1009),6,(255,255,255,236))
        for i,(k,name) in enumerate((('dwell_b','对侧驻留'),('dwell_a','原侧驻留'))):
            elapsed = t-self.since if self.state==k else self.dwells.get(k)
            label = f"{elapsed:.2f} s" if elapsed is not None else '—'
            text(d,45+180*i,991,name+'  '+label,16,BLUE)
        text(d,634,991,f'叉车额外等待  {wait:.2f} s',16,TEXT,'rm')

    def panel(self, image, t):
        while self.index<len(self.samples) and self.samples[self.index]['sim_time']<=t+EPS:
            r=self.samples[self.index]
            self.index+=1
            if r.get('truck_phase')!=self.state:
                if self.state in ('dwell_a','dwell_b'):
                    self.dwells[self.state] = r['sim_time']-self.since
                self.state,self.since=r.get('truck_phase'),r['sim_time']
            truck=r.get('truck')
            if truck and self.prev:
                distance=math.dist(truck[:2], self.prev[:2])
                self.travel+=distance
                if self.last is not None and r['sim_time']>self.last:
                    self.speed=distance/(r['sim_time']-self.last)
            self.last=r['sim_time']
            self.prev=truck
        if self.state not in TRUCK or not self.prev:
            return
        if self.close:
            return self.close_panel(image,t)
        d=ImageDraw.Draw(image,'RGBA')
        d.rounded_rectangle((204,598,648,635),6,(255,255,255,236))
        text(d,217,616,'独立评分    /    叉车'+TRUCK[self.state],17,BLUE)
        text(d,634,616,f"本段 {t-self.since:.1f} s    累计 {self.travel:.1f} m",16,TEXT,'rm')


class IncrementalTimeline(p5.Timeline):
    def __init__(self, folder, info, frames):
        super().__init__(folder,info,frames)
        self.calls=online.read_calls(folder)
        self.times=[r.get('sim_time_end',r['sim_time']) for r in self.calls]
        self.stream=requests(folder)
        staging = staging_events(folder)
        self.stage_map = online.MissionMap() if staging else None
        self.stage_count = 0
        self.stage_request = self.stage_answer = None
        self.events += [dict(r,_staging=True) for r in staging]
        self.bins = BinSweep()
        self.events += [dict(r,_bin=True) for r in requests(folder,bins=True)]
        self.close=bool(info.get('args',{}).get('close_stop'))
        self.truck=TruckTrace(folder,info)
        self.sensor=self.brake_at=self.near=self.correction=None
        if self.close:
            self.events=self.events+measured_updates(folder)
        if self.truck.oneway is not None:
            self.events += [dict(event='truck_oneway',sim_time=e['sim_time'],label=ONEWAY_EVENTS[e['event']])
                            for e in info['forklift']['events'] if e['event'] in ONEWAY_EVENTS]
        if self.truck.crossing is not None:
            trace = self.truck.crossing
            self.events += [dict(event='passage',sim_time=trace.data[key],label=label)
                            for key,label in STAGES if key in trace.indices]
        self.events=sorted(self.events+[dict(r,_update=True) for r in self.stream],key=lambda e:e['sim_time'])
        self.count=0
        self.start=self.question=self.reply=self.commit=self.settled=self.error=None
        self.memory=self.source=self.arrived=None
        d=ImageDraw.Draw(self.track)
        d.rectangle((1254,4,1919,43),BG)
        text(d,1899,24,f"仿真原速 1×   /   {info['fps']:g} fps   /   读图与旋转并行，同步请求的墙钟等待已压缩",
             18,MUTED,'rm')

    def observe(self, e):
        t,kind=e['sim_time'],e['event']
        if e.get('_bin'):
            self.bins.observe(e)
            label = bin_mark(e)
            if label:
                self.marked.discard(label)
                self.mark(t,label,TEAL if kind=='locked' else AMBER if kind in ('resume','exhausted') else BLUE)
            elif kind in ('request','reply','error'):
                # Dense sampling uses ticks. Keep both caption lanes free for decisions.
                self.markers.append((self.x(t),{'request':BLUE,'reply':TEAL,'error':RED}[kind]))
            return
        if e.get('_staging'):
            if kind=='request':
                self.stage_count += 1
                self.stage_request,self.stage_answer = e,None
                self.mark(t,f"二站选点 #{e['seq']}",BLUE)
            elif self.stage_request['seq']==e['seq']:
                self.stage_answer = e
                if kind=='reply':
                    self.mark(t,f"选定 P{e['point_id']}",TEAL)
                else:
                    self.mark(t,'选点未成功',AMBER)
            return
        if (kind=='choose' and self.stage_request and t>self.stage_request['sim_time']+EPS
                and e.get('step')==2 and e.get('goal')):
            point = (self.stage_answer or {}).get('_point')
            if not point or math.dist(e['goal'][:2],point['xy'][:2])>.05:
                self.stage_request = self.stage_answer = None
        if kind=='truck_oneway':
            self.mark(t,e['label'],BLUE)
            return
        if kind=='passage' and self.truck.crossing is not None:
            self.mark(t,e['label'],TEAL)
            return
        if not e.get('_update'):
            if self.close:
                if kind=='range_correction':
                    self.correction=e
                    self.mark(t,'超距再靠近',AMBER)
                elif kind=='change_approach':
                    self.mark(t,'侧向接近',BLUE)
                if kind in SENSOR_EVENTS:
                    self.sensor=e
                    # A second crossing can repeat the same observation. Keep
                    # the banner and tick at its new time, including short gaps.
                    self.marked.discard(p5.TRAFFIC[kind][0] if kind in p5.TRAFFIC else SENSOR_EVENTS[kind])
                    if kind=='brake':
                        self.brake_at=t
                    if kind in ('clear_candidate','recross','hazard_update'):
                        self.mark(t,SENSOR_EVENTS[kind],AMBER if kind=='clear_candidate' else RED)
                elif kind in ('close_range','close_stop'):
                    self.near=e
            if kind=='direct_revisit':
                self.memory=e
                ref=next((r for r,stamp in zip(self.calls,self.times) if stamp<=t+EPS and r.get('step')==1
                          and r.get('rendering_frame')==e['source_frame'] and r.get('verification_ready')),None)
                if not ref:
                    raise ValueError('未找到首站记忆引用的复核帧')
                self.source=online.evidence(ref,332)
                self.mark(t,'记忆直达',BLUE)
            elif kind=='revisit_arrived':
                self.arrived=e
                self.mark(t,'回到停车位',TEAL)
            return super().observe(e)
        if kind=='start':
            self.start=e
            self.question=self.reply=self.commit=self.settled=self.error=None
        elif kind=='request':
            self.question=e
            self.count+=1
            self.error=None
        elif kind=='reply':
            self.reply=e
        elif kind=='commit':
            self.commit=e
            label='提前停转' if e['progress_deg']<360 else '满圈停转'
            self.mark(t,label+f" {e['sweep']}",BLUE)
        elif kind=='settled':
            self.settled=e
        elif kind in ('error','invalidated'):
            self.error=e

    def active(self, t):
        n=bisect_right(self.times,t+EPS)
        return self.question and (not n or self.times[n-1]<=self.start['sim_time']+EPS)

    def staging_active(self, f):
        if not self.stage_request or f['step']!=2:
            return False
        last = self.stage_answer or self.stage_request
        n = bisect_right(self.times,f['sim_time']+EPS)
        return not n or self.times[n-1] <= last['sim_time']+EPS

    def detail(self,f,route):
        t=f['sim_time']
        trace = self.truck.crossing
        stage = trace.phase(t) if trace is not None else None
        if stage and f['step']==2 and f.get('interlock')!='brake' and f['phase']!='failed':
            if stage=='exit_s' and trace.confirmed:
                data = trace.data
                return (f"运动穿越完成    /    用时 {data['duration_s']:.2f} s    /    机器人行驶 {data['robot_path_m']:.2f} m"
                        f"    /    叉车行驶 {data['truck_path_m']:.2f} m    /    最小净距 {data['min_gap_m']:.2f} m")
            name = {'entry_s':'进入叉车经过的区域','axis_crossing_s':'越过叉车运动中线','exit_s':'从对侧驶出'}[stage]
            vr,vt = trace.at(t)
            return f"独立实测    /    {name}    /    机器人 {vr:.3f} m/s    /    叉车 {vt:.3f} m/s"
        if self.close:
            e=self.sensor
            if e and f['phase']!='failed' and (e['event']!='resume' or t-e['sim_time']<3.):
                kind=e['event']
                title=dict(brake='制动',clear_candidate='暂空，停车复查',recross='再占道，继续停车',
                           hazard_update='占道点更新',resume='复扫放行')[kind]
                elapsed=(e['sim_time'] if kind=='resume' else t)-(self.brake_at or t)
                return (f"{title}    /    扫描 {e['scan_time']:.2f} s    /    {sensor_note(e)}"
                        f"    /    让行 {elapsed:.2f} s")
            if f['phase']=='failed':
                return f"第 {f['step']} 站    /    已停车，未完成任务"
            if self.correction and t-self.correction['sim_time']<2.5:
                return (f"转正复核    /    {self.correction['distance_m']*100:.2f} cm 超过 50 cm"
                        "    /    保留同一料箱，重新接近并取三个新帧")
            e=self.near
            if e and e.get('surface_m') is not None and t-e['sim_time']<.9:
                label='触发停车' if e['event']=='close_stop' else '接近测距'
                return (f"{label}    /    相机帧 {e['camera_frame']}    /    近景估计 {e['surface_m']:.3f} m"
                        "    /    等待停车后三帧复核")
        if self.bins.active(f):
            return self.bins.detail(f)
        if self.staging_active(f):
            q,r = self.stage_request,self.stage_answer
            if r and r['event']=='reply':
                return (f"二站选点 P{r['point_id']}    /    地图朝向 {r['yaw_deg']:+.1f}°    /    选点时仿真暂停    /    "
                        f"{transport(r)}")
            return f"第二站选点 #{q['seq']}    /    地图 #{q['map_id']}    /    禁停带可穿越，观察点选在带外"
        if self.active(t):
            if self.error:
                return self.error['reason']
            s=self.start
            prefix=f"第 {s['sweep']} 轮   /   "+('逆时针' if s.get('turn_sign',1)>0 else '顺时针')
            if self.commit:
                c=self.commit
                note=f"决策时 {c['progress_deg']:.1f}°"
                if self.settled:
                    note+=f"    /    停稳 {self.settled['progress_deg']:.1f}°"
                dest=f"去 P{c['point_id']} {online.xy(c['xy'])} m" if c['xy'] else '原地复看'
                return f"{prefix}    /    {note}    /    {dest}"
            q=self.question
            return (f"{prefix}    /    采集时已转 {q['progress_deg']:.1f}°    /    "
                    f"请求 #{q['seq']}    /    {q['capture_s']:.2f} s 发出")
        if (self.memory and f['step']==3 and not self.arrived and f['phase']=='search'
                and not (self.traffic and (self.traffic['event']=='brake' or t-self.traffic['sim_time']<4))):
            note=f"首站复核帧 {self.memory['source_frame']}    /    记忆停车位 {online.xy(self.memory['parking_pose'])} m"
            if route:
                delta=math.dist(route['goal'][:2],self.memory['parking_pose'][:2])
                note+=f"    /    路径 #{route['path_id']} 终点偏差 {delta:.2f} m"
            return note
        return super().detail(f,route)

    def overlay(self,canvas,f):
        t=f['sim_time']
        strip=self.frame(f)
        image=Image.new('RGB',(p5.W,p5.H),BG)
        image.paste(canvas,(0,0))
        image.paste(strip,(0,1080))
        self.truck.panel(image,t)
        if self.stage_map is not None and f['step']<=2:
            # Mirror LiveMap.update from the first frame. Only poses and the active plan
            # drive its extent, so no additional occupancy files need to be loaded.
            route = online.record_at(self.paths,f.get('path_id'),t)
            self.stage_map.update(None,f,None,route)
            if (self.stage_request and f['step']==2 and f['phase'] in ('search','turn','observe',*BIN_PHASES)
                    and f.get('map_pose') is not None):
                choice = self.stage_answer if (self.stage_answer or {}).get('event')=='reply' else None
                if self.bins.start is not None:
                    choice = None
                staging_map(image,self.stage_map,self.stage_request,choice)
        d=ImageDraw.Draw(image)
        d.rectangle((1336,53,1603,91),BG)
        status='读图不暂停仿真' if f['phase'] in PHASES else '同步请求时仿真暂停'
        if self.close:
            text(d,1590,72,f'停车复核  {LOW:.2f}–{HIGH:.2f} m',18,BLUE,'rm','Bold')
            if self.sensor and f.get('interlock')=='brake' and f['phase']!='failed':
                note={'clear_candidate':'暂时清空，保持停车','recross':'再次占道，继续让行','hazard_update':'占道点更新，保持停车'}.get(self.sensor['event'])
                if self.sensor['event']=='hazard_update':
                    d.rectangle((695,863,1252,901),BG)
                    text(d,698,881,self.sensor['reason'],21,BLUE)
                if note:
                    d.rectangle((1075,53,1336,91),BG)
                    text(d,1085,72,note,18,AMBER,weight='Bold')
        else:
            text(d,1567,72,status,18,MUTED,'rm')
        direct=self.memory and f['step']==3 and not self.arrived and f['phase']=='search'
        revisit_bin = f['phase']=='turn' and self.bins.active(f)
        if f['phase'] in PHASES or direct or revisit_bin:
            d.rectangle((815,53,1072,91),BG)
            text(d,836,72,'直返首站停车位' if direct else '原地转向复看' if revisit_bin else PHASES[f['phase']],21,BLUE)
        n=bisect_right(self.times,t+EPS)
        if (self.close and n and self.calls[n-1].get('stage')=='verification'
                and (self.calls[n-1]['step']==f['step'] or t-self.times[n-1]<1.5)):
            range_strip(image,self.calls[:n])
        d.rectangle((1450,106,1889,148),BG)
        counts = f"共请求 {self.count+n} 次    /    增量读图 {self.count} 次    /    同步 {n} 次"
        if self.bins.count:
            d.rectangle((1254,1084,1919,1123),BG)
            line(d,1266,1104,'仿真原速 1×    /    环视时边转边读图，选点和同步请求时暂停仿真',630,17,MUTED)
            total = self.count+n+self.stage_count+self.bins.count
            counts = (f"共 {total} 次  /  首站 {self.count}  /  选点 {self.stage_count}"
                      f"  /  二站环视 {self.bins.count}  /  同步 {n}")
        elif self.stage_count:
            d.rectangle((1254,1084,1919,1123),BG)
            line(d,1266,1104,"仿真原速 1×    /    首站增量读图与旋转并行，第二站选点和同步请求时暂停仿真",
                 636,17,MUTED)
            counts = (f"共 {self.count+n+self.stage_count} 次   /   首站增量 {self.count}"
                      f"   /   二站选点 {self.stage_count}   /   同步 {n}")
        text(d,1879,129,counts,16 if self.bins.count else 18,MUTED,'rm')
        if self.bins.active(f):
            bin_panel(image,self.bins,f)
        elif self.staging_active(f):
            staging_panel(image,self.stage_request,self.stage_answer)
        elif self.active(t):
            decision_panel(image,self,f)
        elif (self.memory and t>=self.memory['sim_time']+1.5 and f['step']==3 and
              (not n or self.calls[n-1].get('step')!=3)):
            memory_panel(image,self.memory,self.source,f.get('map_pose'),self.arrived)
        return image


def compose(stream,folder,info,frames):
    timeline=IncrementalTimeline(folder,info,frames)
    title='往复测试' if info.get('args',{}).get('shuttle') else '增量读图'
    if timeline.truck.oneway is not None:
        title='单程交会'
    display=dict(info,presentation_title=title)
    with online.final_presentation():
        for f,image in zip(frames,online.compose(stream,folder,display,frames),strict=True):
            yield timeline.overlay(image,f)


def render(tag,name=None):
    folder=p5.RUNS/tag
    info=json.loads((folder/'result.json').read_text())
    frames=rows(folder/'frames.jsonl')
    if (info['tag']!=tag or info['scene']!='revisit' or not frames or info['frames']!=len(frames)
            or any(abs((f['sim_time']-frames[0]['sim_time'])*info['fps']-i)>1.e-5 for i,f in enumerate(frames))):
        raise ValueError('录像时钟、标签或帧数不符')
    dest=p5.ROOT/'outputs/videos'
    dest.mkdir(parents=True,exist_ok=True)
    files=[dest/((name or tag)+suffix) for suffix in ('.mp4','.png','_decode.json')]
    if any(f.exists() for f in files):
        raise FileExistsError('保留已有实验，请用 --name 另存')
    with TemporaryDirectory(dir=dest) as tmp:
        movie,_,audit=[Path(tmp)/f.name for f in files]
        online.encode(folder/'raw.mp4',movie,info['fps'],
                      lambda stream: compose(stream,folder,info,frames),size=(p5.W,p5.H))
        checks=decode_check(folder,movie,frames)
        audit.write_text(json.dumps(checks,indent=2,ensure_ascii=False)+'\n')
        for f in files:
            f.hardlink_to(Path(tmp)/f.name)
    print(*files,sep='\n')


if __name__=='__main__':
    args=p5.arguments(__doc__)
    render(args.tag,args.name)
