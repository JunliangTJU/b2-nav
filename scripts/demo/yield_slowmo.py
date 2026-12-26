"""放慢交会制动瞬间。逐个物理步展示真实控制指令，画面采用该时刻最新录像帧。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from learning.jetbot_yield import YIELD_CONFIDENCE
from scripts.demo.encounter_clip import BIN, ENCOUNTER_TAG, digest, oneway_report
from scripts.demo.encounter_report import rows
from scripts.demo.render_online_mission import text, BG, BLUE, TEAL, RED, TEXT, MUTED, AMBER

W,H=1920,1200
HEIGHT=H+138


def decision(ticks,controls,brake):
    """Require contiguous actual zero requests immediately before the sensor brake."""
    seq=[]
    for tick in reversed(ticks):
        t=tick['sim_time']
        if t>=brake:
            continue
        if t<brake-2 or tick['step']!=2 or tick['mode']!='ppo':
            break
        c=controls[tick['control_id']]
        if not c['yield_active'] or any(c['requested_command']):
            break
        if not seq or c!=seq[-1]:
            seq.append(c)
    if not seq or seq[-1]['yield_probability']<YIELD_CONFIDENCE:
        return None
    return seq[-1]


def caption(img,tick,control,first,brake,still):
    t=tick['sim_time']
    canvas=Image.new('RGB',(W,HEIGHT),BG)
    canvas.paste(img,(0,0))
    d=ImageDraw.Draw(canvas)
    d.rectangle((1250,1082,1919,1122),BG)
    text(d,1899,1104,'5 倍慢放    /    上方为当时最近一帧同步录像    /    下方为 60 Hz 执行记录',18,BLUE,'rm')
    d.rounded_rectangle((20,H+2,1900,HEIGHT-12),radius=14,fill='#f0f6fc')
    text(d,46,H+33,'交会决策    /    5 倍慢放',22,BLUE,weight='Bold')
    text(d,46,H+85,f"{t:.3f} s",36,TEXT,weight='Bold')
    active=tick['interlock']=='brake'
    if active:
        name='停稳，保持让行' if t>=still else '安全制动，指令归零'
        detail=f"占道检测触发于 {brake['sim_time']:.3f} s    /    深度 {brake['depth_hits']} 点"
        color=RED
    elif control and control['yield_active']:
        name='PPO 选择让行' if control['yield_probability']>=YIELD_CONFIDENCE else 'PPO 保持让行'
        detail=f"首次越过门限 {first['sim_time']:.3f} s    /    按加速度限制减速"
        color=AMBER
    else:
        name='沿规划路径行驶'
        detail='PPO V3    /    第 2700 轮    /    时序让行'
        color=TEAL
    text(d,320,H+36,name,29,color,weight='Bold')
    text(d,320,H+87,detail,20,TEXT)
    text(d,884,H+34,'让行概率    /    门限 80%',21,MUTED)
    if control:
        prob=control['yield_probability']
        text(d,884,H+84,f'{prob:.1%}',32,color,weight='Bold')
        d.rounded_rectangle((1006,H+77,1196,H+92),6,'#d8e4f0')
        d.rectangle((1006,H+77,1006+int(prob*190),H+92),color)
        d.line((1158,H+69,1158,H+100),TEXT,3)
    else:
        text(d,884,H+84,'本步未调用 PPO',24,RED)
    for x,key,val in ((1255,'请求',control['requested_command'][0] if control else None),
                      (1470,'下发',tick['command'][0]),(1685,'实测',tick['measured'][0])):
        text(d,x,H+34,key+'速度  m/s',20,MUTED)
        text(d,x,H+84,f'{val:+.3f}' if val is not None else '—',31,TEXT,weight='Bold')
    return canvas


def render(tag):
    folder=ROOT/'outputs/runs/slam'/tag
    videos=ROOT/'outputs/videos'
    report=json.loads((folder/'encounter.json').read_text())
    single=oneway_report(folder,json.loads((folder/'result.json').read_text()))
    ticks,controls,frames,events=[rows(folder,k) for k in ('ticks','controls','frames','events')]
    for encounter in report['encounters']:
        brake_s=encounter['brake_s']
        if single is not None and single.get('oneway',{}).get('brake_s') not in (None,brake_s):
            continue
        first=decision(ticks,controls,brake_s)
        if first and encounter['step']==2 and encounter['stationary'] and encounter['zero_commands_throughout']:
            break
    else:
        print('没有紧接占道制动前的连续 PPO 让行记录，跳过决策慢放。')
        return
    brake=next(e for e in events if e['event']=='brake' and e['sim_time']==brake_s)
    still=encounter['stationary']['sim_s']
    movie=videos/(tag+'.mp4')
    audit=json.loads((videos/(tag+'_decode.json')).read_text())
    video=audit['video']
    if (not audit['ok'] or audit['tag']!=report['tag'] or report['tag']!=tag or video['fps']!=12
            or abs(report['dt_s']*60-1)>1.e-6 or video['sha256']!=digest(movie)
            or (video['width'],video['height'])!=(W,H)):
        raise ValueError('源视频或仿真时钟不匹配')
    i=next(f['frame'] for f in frames if f['sim_time']>=first['sim_time']-1.35)
    selected=[t for t in ticks if frames[i]['sim_time']<=t['sim_time']<still+1.8]
    dest=videos/(tag+'_yield.mp4')
    meta=dest.with_suffix('.json')
    with TemporaryDirectory(dir=videos) as tmp:
        out=Path(tmp)/dest.name
        ff=[BIN/'ffmpeg','-v','error','-xerror','-nostdin','-threads','4']
        reader=ff+['-ss',f'{i/12:.9f}','-i',movie,'-frames:v',str((len(selected)+4)//5),
                   '-f','rawvideo','-pix_fmt','rgb24','pipe:1']
        writer=ff+['-f','rawvideo','-s',f'{W}x{HEIGHT}','-pix_fmt','rgb24','-r','12','-i','pipe:0',
                   '-c:v','libx264','-threads','5','-preset','veryfast','-crf','16','-pix_fmt','yuv420p',
                   '-movflags','+faststart',out]
        with subprocess.Popen(reader,stdout=subprocess.PIPE) as src, subprocess.Popen(writer,stdin=subprocess.PIPE) as dst:
            for n,t in enumerate(selected):
                if n%5==0:
                    if t['sim_time']!=frames[i+n//5]['sim_time']:
                        raise ValueError('录像和控制时间不一致')
                    image=Image.frombytes('RGB',(W,H),src.stdout.read(W*H*3))
                control=controls[t['control_id']] if t['control_id'] is not None else None
                dst.stdin.write(caption(image,t,control,first,brake,still).tobytes())
            dst.stdin.close()
            if src.wait() or dst.wait():
                raise RuntimeError('慢放视频编码异常')
        subprocess.run(ff+['-i',out,'-f','null','-'],check=True)
        data=dict(tag=tag,source_sha256=video['sha256'],sha256=digest(out),source_first_frame=i,
                  first_sim_s=selected[0]['sim_time'],frames=len(selected),fps=12,speed=.2,
                  first_yield_s=first['sim_time'],first_probability=first['yield_probability'],
                  threshold=YIELD_CONFIDENCE,brake=brake,still_s=still)
        if single is not None:
            data.update(oneway=single.get('oneway',{}),truck_speed_mps=single['truck_speed_mps'])
        details=Path(tmp)/meta.name
        details.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        if dest.exists() or meta.exists():
            raise FileExistsError('保留已有慢放')
        dest.hardlink_to(out)
        meta.hardlink_to(details)
        print(dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    args=parser.parse_args()
    if not ENCOUNTER_TAG.fullmatch(args.tag):
        parser.error('请指定单程或往复测试标签')
    render(args.tag)
