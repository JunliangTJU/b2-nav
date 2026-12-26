"""Render an offline film from two archived API navigation legs, without contacting the API."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont
from build_sync import build

ROOT = Path(__file__).resolve().parents[2]
FFMPEG = ROOT/'.runtime/media/bin/ffmpeg'
W, H = 1920, 1080
BG, PANEL, LINE = '#0b1520', '#142332', '#334959'
TEXT, MUTED, AMBER, TEAL, BLUE = '#f4f8fb', '#afc3d2', '#ffc364', '#62e3c4', '#86c2ff'
RED = '#ff8873'


@lru_cache(None)
def font(size, style):
    if style == 'mono':
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', size)
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+style+'.ttc', size, index=2)


def put(d,x,y,msg,size=29,color=TEXT,style='Regular',right=False,limit=None):
    msg=str(msg)
    while limit and d.textlength(msg,font=font(size,style))>limit:
        size-=1
        if size<18:
            raise ValueError('Text needs another line')
    d.text((x,y),msg,fill=color,font=font(size,style),anchor='rm' if right else 'lm')


def rule(d,y,x1=1230,x2=1830):
    d.line((x1,y,x2,y),fill=LINE,width=2)


def pair(d,y,label,value,color=TEXT):
    put(d,1230,y,label,28,MUTED)
    put(d,1830,y,value,30,color,'Medium',True,382)


def progress(d,i,total,sections):
    put(d,48,964,'回放时间',24,MUTED)
    put(d,1872,964,f'{i/20:05.2f} / {total/20:05.2f} s',25,TEXT,'mono',True)
    for j,(start,label) in enumerate(sections):
        stop=sections[j+1][0] if j+1<len(sections) else total
        x=48+round(1832*j/len(sections))
        w=round(1832/len(sections))-10
        live=start<=i<stop
        d.rectangle((x,997,x+w,1004),fill=LINE)
        if i>=start:
            filled=min(1.,(i-start+1)/(stop-start))
            d.rectangle((x,997,x+round(w*filled),1004),fill=TEAL if live else '#407c79')
        put(d,x,1037,label,25,TEAL if live else MUTED,'Medium')


def scan(d,ranges):
    # 36 beams in vehicle coordinates, left rays at positive angles.
    left=1230
    for j in range(36):
        v=ranges[(18-j)%36]
        x=left+int(16.8*j)
        color=TEAL if abs(j-18)<=4 else '#527894'
        d.rectangle((x,406,x+11,485),fill='#233748')
        d.rectangle((x,485-int(79*v/5),x+11,485),fill=color)
    put(d,1230,508,'左后',21,MUTED)
    put(d,1538,508,'正前',21,TEAL)
    put(d,1830,508,'右后',21,MUTED,right=True)


def detect(frame,draw,clip,sem,step,call):
    record=sem['vlm_calls'][call]
    stage=record['stage']
    verify=stage=='verification'
    idx=sum(r['stage']==stage for r in sem['vlm_calls'][:call])
    obs=sem[stage][idx]
    res=json.loads(record['response']['text'])
    image=Image.open(clip).convert('RGB')
    assert image.size==(640,480) and str(obs['rendering_frame']) in clip.stem
    x,y,w,h=134,198,944,708
    frame.paste(image.resize((w,h), Image.Resampling.LANCZOS),(x,y))
    box=res['bbox']
    if box:
        a,b,c,e=[round(origin+v*length/1000) for origin,length,v in zip([x,y,x,y],[w,h,w,h],box)]
        draw.rectangle((a,b,c,e),outline=TEAL,width=5)
        caption='API  '+('托盘' if step['index']==1 else '运输小车')
        width=round(draw.textlength(caption,font=font(23,'Medium')))+25
        begin=max(x,min(a,x+w-width))
        top=max(y,b-42)
        draw.rectangle((begin,top,begin+width,top+42),fill=TEAL)
        put(draw,begin+11,top+20,caption,23,BG,'Medium')
    put(draw,1230,242,'VLM API   /   '+('到站复核' if verify else '目标定位'),38,TEAL,'Bold')
    total=sum(r['stage']==stage for r in sem['vlm_calls'])
    put(draw,1830,242,f'{idx+1} / {total}',31,TEXT,'mono',True)
    rule(draw,284)
    put(draw,1230,326,'输入    车载 RGB  +  目标描述',27,MUTED)
    put(draw,1230,381,step['spec']['target_description'],36,TEXT,'Medium',limit=603)
    pair(draw,442,'渲染帧',f"#{obs['rendering_frame']}    ·    640 × 480")
    rule(draw,486)
    put(draw,1230,531,'输出    目标框坐标，范围 0 至 1000',27,MUTED)
    put(draw,1230,586,str(box),35,TEAL,'mono')
    pair(draw,644,'发现目标 / 存在歧义',f"{'是' if res['found'] else '否'}   /   {'是' if res['ambiguous'] else '否'}")
    rule(draw,690)
    if verify:
        check=sem['verification_checks'][idx]
        pair(draw,741,'本地复核','通过' if check['ok'] else '未通过',TEAL if check['ok'] else RED)
        pair(draw,801,'物体表面距离',f"{check['surface_distance_m']:.2f} m")
    else:
        match=obs['matches'][0]
        pair(draw,741,'本地 RGB-D 定位','物体可见表面')
        pair(draw,801,'地图坐标  x, y',f"({match['position'][0]:.2f}, {match['position'][1]:.2f}) m")
    pair(draw,859,'本次实际耗时',f"{record['wall_seconds']:.2f} s",AMBER)


def intro(frame,draw,report,preview,summary):
    steps=report['brain']['steps']
    frame.paste(preview,(48,198))
    put(draw,48,876,'终点跟随视角' if summary else '起点跟随视角   ·   场景预览',27,MUTED)
    if not summary:
        c=steps[0]['semantic_task']['vlm_calls'][0]
        spec=json.loads(c['response']['text'])['steps']
        put(draw,1230,242,'VLM API   /   拆解指令',38,TEAL,'Bold')
        rule(draw,284)
        put(draw,1230,335,'输入    一条中文指令',28,MUTED)
        put(draw,1230,395,'输出    两个顺序任务',32,TEXT,'Medium')
        for i,s in enumerate(spec):
            y=483+i*149
            put(draw,1230,y,'0'+str(i+1),31,TEAL,'mono')
            put(draw,1300,y,s['target_description'],31,TEXT,'Medium',limit=535)
            put(draw,1300,y+54,s['action']+'   ·   靠近并停车',25,MUTED)
        rule(draw,752)
        pair(draw,800,'输入 / 输出词元',f"{c['response']['input_tokens']}  /  {c['response']['output_tokens']}")
        pair(draw,858,'本次实际耗时',f"{c['wall_seconds']:.2f} s",AMBER)
    else:
        cross=report['forklift_crossing']
        put(draw,1230,242,'任务验收',38,TEAL,'Bold')
        put(draw,1830,242,'2 / 2',32,TEAL,'mono',True)
        rule(draw,284)
        for i,s in enumerate(steps):
            y=342+156*i
            put(draw,1230,y,('01   空木托盘','02   蓝色运输小车')[i],32,TEXT,'Medium')
            checks=s['semantic_task']['verification_checks']
            put(draw,1830,y,f"{sum(v['ok'] for v in checks)} 帧通过",28,TEAL,'Medium',True)
            put(draw,1230,y+62,f"停车观察 {s['stop_check']['observation_s']:.2f} s    ·    接近点误差 {s['execution']['goal_distance_m']:.2f} m",26,MUTED)
        rule(draw,632)
        pair(draw,694,'最小轮廓净距',f"{cross['min_clearance_m']*100:.2f} cm",AMBER)
        pair(draw,766,'物理接触报告',str(cross['contact_reports']),TEAL)
        pair(draw,838,'策略推理',str(report['ppo']['control_steps'])+' 次')


class SensorPanel:
    """Additional views from an actual V3 capture, in the same map frame as NavFn."""
    def __init__(self, path, report):
        import numpy as np
        import yaml

        meta = report["capture"]
        directory = path.parent / meta["directory"]

        def read(name):
            with (directory / (name + ".jsonl")).open(encoding="utf-8") as file:
                return [json.loads(line) for line in file]

        self.source = read("frames")
        self.plans = read("plans")
        self.depth = np.memmap(directory / "depth.f32", mode="r", dtype=meta["depth_dtype"],
                               shape=(meta["counts"]["depth"], *meta["depth_shape"]))
        # Fixed range, near = amber, far / invalid = navy. No per-frame rescaling.
        anchors = np.array([[255, 190, 74], [235, 110, 85], [106, 92, 154], [58, 97, 147], [18, 38, 65]])
        self.colors = np.stack([np.interp(np.linspace(0, 4, 256), np.arange(5), col)
                                for col in anchors.T], axis=1).astype("uint8")
        self.limit = report["ppo"]["depth"]["max_range_m"]
        map_path = ROOT / report["ppo"]["map"]
        cfg = yaml.safe_load(map_path.read_text(encoding="utf-8"))
        if cfg["origin"][2] != 0:
            raise ValueError("Only axis-aligned occupancy grids are supported")
        grid = Image.open(map_path.parent / cfg["image"]).convert("L")
        # Use one stable viewport spanning the recorded route. Draw only the past track.
        route = np.array([r["pose"][:2] for r in self.source] +
                         [xy for plan in self.plans for xy in plan["points"]])
        mid = (route.min(axis=0) + route.max(axis=0)) / 2
        size = max(6., float(np.ptp(route, axis=0).max()) + 2.)
        self.x0, self.y1 = mid[0] - size/2, mid[1] + size/2
        self.scale = 256 / size
        res = cfg["resolution"]
        left = (self.x0 - cfg["origin"][0]) / res
        top = grid.height - (self.y1 - cfg["origin"][1]) / res
        patch = grid.transform((256, 256), Image.Transform.EXTENT, (left, top, left+size/res, top+size/res))
        base = np.array(patch)
        self.map = Image.fromarray(np.where((base == 0)[...,None], [91, 114, 138],
                                          np.where((base == 205)[...,None], [13, 23, 38], [31, 52, 70])).astype("uint8"))
        self.track = [self.xy(r["pose"]) for r in self.source]

    def xy(self, pt):
        return round((pt[0]-self.x0)*self.scale), round((self.y1-pt[1])*self.scale)

    def draw(self, pic, d, f, photo, report, elapsed):
        row = self.source[f["src"]]
        pic.paste(photo, (48, 198))
        d.rounded_rectangle((48, 699, 868, 906), radius=18, fill=PANEL)
        put(d, 76, 741, f"第 {f['step']} 段   ·   起步后 {elapsed:.2f} s", 27, MUTED)
        put(d, 838, 741, "里程计实测", 25, MUTED, right=True)
        v, w = row["velocity"]
        put(d, 76, 800, f"线速度   {v:.3f} m/s", 30, TEXT, "Medium")
        put(d, 838, 800, f"角速度   {w:+.3f} rad/s", 30, TEXT, "Medium", True)
        rule(d, 834, 76, 838)
        if f["cross"] is not None:
            cross = report["forklift_crossing"]
            gap = cross["samples"][f["cross"]][6]
            put(d, 76, 869, "仿真评估    /    叉车轮廓净距", 26, MUTED)
            put(d, 838, 869, f"{gap*100:.1f} cm", 32, AMBER if gap < .4 else TEAL, "Medium", True)
        else:
            put(d, 76, 869, "跟随相机", 26, MUTED)
            put(d, 838, 869, f"渲染帧  #{row['follow_frame']}", 26, TEXT, right=True)
        put(d, 896, 219, "策略深度输入", 25, TEXT, "Medium")
        d.rectangle((896, 250, 1151, 441), fill=PANEL)
        if f["depth_id"] is not None:
            depth = self.depth[f["depth_id"]]
            img = Image.fromarray(self.colors[(depth*255).astype("uint8")])
            pic.paste(img.resize((256, 192), Image.Resampling.NEAREST), (896, 250))
            put(d, 896, 472, "近  0 m", 22, AMBER)
            put(d, 1152, 472, f"远  {self.limit:g} m", 22, BLUE, right=True)
        else:
            put(d, 936, 343, "无策略输入", 27, MUTED)
        put(d, 896, 536, "NavFn", 26, TEXT, "Medium")
        put(d, 1152, 536, f"路径 #{f['plan_id']}" if f["plan_id"] is not None else "未引用",
            24, TEAL if f["plan_id"] is not None else MUTED, right=True)
        tile = self.map.copy()
        mark = ImageDraw.Draw(tile)
        mark.line(self.track[:f["src"]+1], fill=AMBER, width=5)
        if f["plan_id"] is not None:
            plan = self.plans[f["plan_id"]]
            mark.line([self.xy(p) for p in plan["points"]], fill=TEAL, width=3)
            x, y = self.xy(plan["goal"])
            mark.ellipse((x-6, y-6, x+6, y+6), fill=BG, outline=TEAL, width=3)
        x, y = self.track[f["src"]]
        mark.ellipse((x-7, y-7, x+7, y+7), fill=TEXT, outline=BG, width=2)
        pic.paste(tile, (896, 573))
        put(d, 896, 869, "已行驶", 23, AMBER)
        put(d, 1152, 869, "规划路径", 23, TEAL, right=True)


def drive(frame,d,f,report,rows,photo,panel):
    step=report['brain']['steps'][f['step']-1]
    elapsed=f['sim']-step['execution']['started_sim_time']
    if panel:
        panel.draw(frame,d,f,photo,report,elapsed)
    else:
        frame.paste(photo,(48,198))
        put(d,48,877,f"第 {f['step']} 段起步后   {elapsed:.2f} s",28,MUTED)
        data=None
        if f['cross'] is not None:
            data=report['forklift_crossing']
            gap=data['samples'][f['cross']][6]
            put(d,1152,877,f'仿真评估    叉车轮廓净距  {gap:.2f} m',28,AMBER if elapsed<=data["end_time"]-data["start_time"] else MUTED,'Medium',True)
        else:
            put(d,1152,877,'车载深度图与激光驱动局部导航',26,MUTED,right=True)
    if f['ppo'] is None:
        reason=panel.source[f['src']]['idle_reason'] if panel else None
        title={'wait_plan':'等待全局路径','wait_scan':'等待激光更新','terminal_heading':'调整停车朝向',
               'finish':'到站停车'}.get(reason,'到站控制')
        put(d,1230,242,title,38,TEAL,'Bold')
        rule(d,284)
        put(d,1230,354,'当前画面无对应 PPO 样本',33,TEXT,'Medium')
        if reason not in ('wait_plan','wait_scan'):
            put(d,1230,417,'等待停车检查与视觉复核',27,MUTED)
        if panel or f['cross'] is not None:
            v,w=panel.source[f['src']]['command'] if panel else data['samples'][f['cross']][7:9]
            pair(d,571,'底盘线速度指令',f'{v:.2f} m/s')
            pair(d,638,'底盘角速度指令',f'{w:+.2f} rad/s')
        return
    row=rows[f['ppo']]
    active=row['yield_active']
    score=row['yield_probability']
    cut=report['ppo']['adaptation']['yield_confidence']
    status=('保持制动' if score<cut else '让行制动') if active else '策略行驶'
    put(d,1230,242,'PPO V3   /   局部控制',37,BLUE,'Bold')
    put(d,1830,242,status,32,AMBER if active else TEAL,'Bold',True)
    rule(d,284)
    ranges=row['ranges']
    pair(d,323,'激光与地图融合','36 扇区   ·   0 至 5 m')
    pair(d,373,'前向 ±40° 最近测距',f'{min(ranges[:5]+ranges[-4:]):.2f} m',TEAL)
    scan(d,ranges)
    pair(d,555,'深度帧  128 × 96',f"#{row['depth_frame']}   ·   帧龄 {row['depth_age_s']*1000:.0f} ms")
    x,y=row['local_goal']
    pair(d,607,'局部目标  x, y',f'({x:.2f}, {y:.2f}) m')
    rule(d,646)
    pair(d,693,'让行分数',f'{score:.2f}    /    阈值 {cut:.2f}',AMBER if active else TEAL)
    for col,label in ((1230,'动作'),(1590,'线速度 m/s'),(1830,'角速度 rad/s')):
        put(d,col,755,label,26,MUTED,'Medium',col!=1230)
    for y,name,key in ((806,'策略请求','requested_command'),(860,'限幅后指令','command')):
        v,w=row[key]
        put(d,1230,y,name,27,TEXT)
        put(d,1590,y,f'{v:.3f}',32,TEAL if key=='command' else TEXT,'mono',True)
        put(d,1830,y,f'{w:+.3f}',32,TEAL if key=='command' else TEXT,'mono',True)


def draw_scene(report,rows,f,photo,images,panel):
    pic=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(pic)
    kind=f['kind']
    step=report['brain']['steps'][f['step']-1]
    sem=step['semantic_task']
    d.rounded_rectangle((48,44,63,87),7,fill=TEAL)
    put(d,86,63,'仓库导航',40,TEXT,'Bold')
    put(d,300,65,'双目标实跑    /    第 2700 轮 + 时序让行',28,MUTED,'Medium')
    subtitle={'instruction':'指令解析','initial':'视觉定位','drive':'局部导航','verification':'停车复核','summary':'任务完成'}[kind]
    if kind not in ('instruction','summary'):
        subtitle=('01    空木托盘' if f['step']==1 else '02    蓝色运输小车')+'    /    '+subtitle
    put(d,1872,63,subtitle,32,TEAL,'Medium',True)
    put(d,48,140,sem['instruction'],39,TEXT,'Medium',limit=1420)
    label='仿真录像   '+str(f['speed'])+'×' if f['speed'] else '调用回放   ·   等待已压缩'
    if kind=='summary':
        label='两站均已停车复核'
    put(d,1872,140,label,26,AMBER if f['speed']!=1 else MUTED,'Medium',True)
    d.rounded_rectangle((1188,198,1872,906),22,fill=PANEL)
    if kind in ('instruction','summary'):
        intro(pic,d,report,photo,kind=='summary')
    elif kind=='drive':
        drive(pic,d,f,report,rows,photo,panel)
    else:
        detect(pic,d,images[f['step'],f['call']],sem,step,f['call'])
    rule(d,931,48,1872)
    if kind=='drive':
        msg=f"仿真 {f['sim']:.2f} s     /     原片帧 {f['src']}"
        msg+=f"     /     控制样本 {f['ppo']}" if f['ppo'] is not None else ''
    elif kind=='summary':
        msg='净距按含货叉的车体轮廓计算    /    接触由 PhysX 记录'
    else:
        msg='API 输入输出摘录    /    显示本次调用的真实耗时'
        if f.get('call_id') is not None:
            msg+=f"     /     调用 #{f['call_id']}     /     返回时仿真 {f['sim']:.2f} s"
    put(d,305,964,msg,24,MUTED)
    return pic


def render(path,out):
    timeline=build(path)
    frames=timeline['frames']
    report=json.loads(path.read_text())
    if not (report['ok'] and report['brain']['backend']=='api' and report['ppo'].get('adaptation',{}).get('temporal')
            and not report['brain'].get('active_search') and report.get('forklift_crossing')
            and [s['spec']['target_category'] for s in report['brain']['steps']]==['pallet','dolly']):
        raise ValueError('Expected a passed temporal pallet and dolly run')
    rows=[json.loads(s) for s in path.with_name(path.stem+'_ppo.jsonl').read_text().splitlines()]
    images={(c['step'],c['call']):path.parent/c['image'] for c in timeline['clips'] if c.get('image')}
    labels=['拆解指令','定位托盘','驶向托盘','复核托盘','定位蓝车','行驶与让行','复核蓝车','验收']
    sections=[]
    prior=None
    for i,f in enumerate(frames):
        if (f['step'],f['kind'])!=prior:
            sections.append((i,labels[len(sections)]))
            prior=(f['step'],f['kind'])
    assert len(sections)==8
    out.mkdir(parents=True,exist_ok=True)
    panel=SensorPanel(path,report) if report.get('capture') else None
    src=path.parent/report['capture']['video'] if panel else path.parents[2]/'videos'/(path.stem+'.mp4')
    # The bottom 52 and top 56 pixels are the original recording's headers.
    decoder=[FFMPEG,'-v','error','-nostdin','-i',src,'-vf','crop=640:370:640:56',
             '-threads','2','-pix_fmt','rgb24','-f','rawvideo','-']
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        output=Path(tmp)/'sync.mp4'
        encoder=[FFMPEG,'-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
                 '-framerate','20','-i','-','-an','-filter_threads','2','-c:v','libx264','-pix_fmt','yuv420p',
                 '-preset','veryfast','-crf','17','-threads','5','-movflags','+faststart',output]
        ix=-1
        pair_key=None
        with subprocess.Popen(decoder,stdout=subprocess.PIPE) as source, subprocess.Popen(encoder,stdin=subprocess.PIPE) as video:
            for i,f in enumerate(frames):
                key=f['step'],f['kind'],f['call'],f['sim']
                if key!=pair_key:
                    target=f['src'] if f['src'] is not None else 0
                    if ix<target:
                        while ix<target:
                            pixels=source.stdout.read(640*370*3)
                            if len(pixels)!=640*370*3:
                                raise ValueError('Truncated source')
                            ix+=1
                        size=(820,474) if panel and f['kind']=='drive' else (1104,638)
                        photo=Image.frombytes('RGB',(640,370),pixels).resize(size,Image.Resampling.LANCZOS)
                    base=draw_scene(report,rows,f,photo,images,panel)
                    pair_key=key
                pic=base.copy()
                progress(ImageDraw.Draw(pic),i,len(frames),sections)
                video.stdin.write(pic.tobytes())
            video.stdin.close()
            if source.wait() or video.wait():
                raise RuntimeError('Encoder or decoder failed')
        output.replace(out/'sync.mp4')
        (out/'timeline.json').write_text(json.dumps(timeline,ensure_ascii=False)+'\n')
    print('Rendered',len(frames),'frames at 20 fps',out/'sync.mp4')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('report',type=Path)
    ap.add_argument('--output',required=True,type=Path)
    a=ap.parse_args()
    render(a.report.resolve(),a.output.resolve())
