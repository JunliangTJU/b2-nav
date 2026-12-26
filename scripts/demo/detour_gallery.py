"""Build a standalone Demo 2 viewer and real-time detour excerpt from one verified P5 video."""
import argparse
from bisect import bisect_left
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.demo.final_gallery import FinalRun, EXTRA, PLAYER, SCRIPT, STYLE, VIDEOS
from scripts.demo.mission_gallery import tag_name

BIN=ROOT/'.runtime/media/bin'


class Detour(FinalRun):
    def moments(self):
        marks=super().moments()
        marks.extend([(self.m['truck_start_s'],'叉车驶入主通道'),
                      (self.m['truck_reverse_s'],'叉车开始退回作业区')])
        return sorted(marks)

    def excerpt(self, path):
        start=self.m['truck_start_s']-2.
        end=self.m['truck_return_s']+1.
        i,j=(bisect_left(self.stamps,t) for t in (start,end))
        if not (0<=i<j<=len(self.stamps) and start<self.m['brake_s']<self.m['blocked_at_s']
                <self.m['side_passage_s'][0]<self.m['side_passage_s'][1]<end):
            raise ValueError('缺少完整的封路、制动与侧道通行记录')
        subprocess.run([BIN/'ffmpeg','-nostdin','-v','error','-xerror','-n',
                        '-ss',f'{i/self.fps:.9f}','-i',self.video,'-frames:v',str(j-i),
                        '-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p',
                        '-threads','6','-an','-movflags','+faststart',path],check=True)
        stream=json.loads(subprocess.check_output([BIN/'ffprobe','-v','error','-count_frames',
            '-show_entries','stream=nb_read_frames,width,height,duration','-of','json',path]))['streams'][0]
        if (int(stream['nb_read_frames'])!=j-i or abs(float(stream['duration'])-(j-i)/self.fps)>.001
                or any(stream[k]!=self.p5['video'][k] for k in ('width','height'))):
            raise ValueError('绕行片段未通过解码验证')
        return dict(tag=self.tag,source_sha256=self.p5['video']['sha256'],
                    sha256=sha256(path.read_bytes()).hexdigest(),first_frame=i,frames=j-i,
                    fps=self.fps,first_sim_s=self.stamps[i],last_sim_s=self.stamps[j-1],
                    side_passage_s=self.m['side_passage_s'],main_return_s=self.m['return_main_passage_s'])


def generate(tag):
    dest=VIDEOS/('p5_'+tag[3:]+'.html')
    run=Detour(tag,dest)
    if run.scene!='detour' or not run.p4['checks']['full_detour_and_return']:
        raise ValueError('仅接受 Demo 2 连续三站实跑')
    panel=run.panel('detour').replace(' hidden>', '>',1)
    clip=dest.with_name(dest.stem+'_bypass.mp4')
    meta=clip.with_suffix('.json')
    if any(f.exists() for f in (dest,clip,meta)):
        raise FileExistsError('保留已有观看页和绕行片段')
    html=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>JetBot · Demo 2 · 主通道封闭与侧道绕行</title><style>{STYLE}{EXTRA}
.instruction span{{display:inline-block}}.inspect span{{overflow-wrap:anywhere}}.jumps{{max-height:none}}
@media(max-width:720px){{.proof code{{overflow-wrap:anywhere}}.stage{{grid-template-columns:minmax(0,1fr)}}}}
</style></head><body><main><header><h1 id="tab-detour"><span class="brand">JetBot</span>Demo 2 · 主通道封闭与侧道绕行</h1>
<nav><a href="{escape(clip.name)}">看封路与绕行片段 ↗</a><a href="{escape(run.video.name)}">三站全片 ↗</a></nav></header>
{panel}
<footer>Isaac Sim 无头实跑　/　在线 SLAM　/　Nav2　/　VLM大脑　/　PPO V3 第 2700 轮</footer>
</main><script>{SCRIPT}{PLAYER}</script></body></html>"""
    with TemporaryDirectory(dir=VIDEOS) as tmp:
        base=Path(tmp)
        stats=run.excerpt(base/clip.name)
        (base/meta.name).write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
        (base/dest.name).write_text(html,encoding='utf8')
        for f in (clip,meta,dest):
            f.hardlink_to(base/f.name)
            print(f)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag',type=tag_name)
    generate(parser.parse_args().tag)
