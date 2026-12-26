"""Offline P5 player. Labels and image links are derived from the certified timeline."""
import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.demo.mission_gallery import Run, read, records, STYLE, SCRIPT, TITLES, VIDEOS

class FinalRun(Run):
    def __init__(self, tag, output):
        if not re.fullmatch(r'p4_(revisit|detour)_\d{8}_\d{6}_\d{6}',tag):
            raise ValueError('需要独立 P4 标签')
        super().__init__(tag,output)
        self.stem='p5_'+tag[3:]
        self.video=VIDEOS/(self.stem+'.mp4')
        self.summary=VIDEOS/(self.stem+'_summary.png')
        self.p4 = read(self.folder/'p4.json')
        self.p5 = read(self.folder/'sync.json')
        trace=self.folder/'timeline.jsonl'
        if (not all(r['ok'] and r['tag']==tag for r in (self.p4,self.p5))
            or sha256(self.video.read_bytes()).hexdigest()!=self.p5['video']['sha256']
            or sha256(trace.read_bytes()).hexdigest()!=self.p5['timeline_sha256']
            or not self.summary.is_file()):
            raise ValueError('实跑或成片证据未通过校验')
        self.trace=list(records(trace))

    def links(self, short=False):
        return ''.join(self.anchor(p,k) for p,k in [
            (self.video,'同步视频'),(self.summary,'三站复核图'),
            (self.folder/'check.json','导航验收'),(self.folder/'p4.json','P4 实测'),
            (self.folder/'sync.json','P5 同步核验'),(self.folder/'timeline.jsonl','逐帧索引')])

    def panel(self, scene):
        body=super().panel(scene).replace('DeepSeek 大脑','VLM大脑')
        data=[]
        for r in self.trace:
            image=None
            if r['image']:
                path=(self.folder/r['image']).resolve()
                if path.parent != self.folder.parent.parent/'navigation'/(self.tag+'_semantic') or not path.is_file():
                    raise ValueError('请求图像不属于本局')
                image=self.relative(path)
            data.append([r[k] for k in ('frame','camera_frame','map_id','path_id','control_id',
                                        'depth_id','call_id')]+[image])
        encoded=json.dumps(data,separators=(',',':'))
        bar=f"""<div class="inspect" data-fps="{self.fps}">
          <button type="button" data-delta="-1" aria-label="前一帧">◀</button>
          <button type="button" data-delta="1" aria-label="后一帧">▶</button>
          <span></span><a target="_blank" rel="noopener" hidden>最近请求原图 ↗</a></div>
          <script type="application/json" class="frames">{encoded}</script>"""
        return body.replace('<dl class="stats">',bar+'<dl class="stats">')

    def moments(self):
        marks=super().moments()
        if self.m.get('main_route_proposals'):
            marks.append((next(p['sim_time'] for p in records(self.folder/'paths.jsonl')
                              if p['path_id']==self.m['active_at_trigger']),'复扫后沿同一主路起步'))
        if self.m.get('side_known_at_blockage'):
            marks=[m for m in marks if '首次连通' not in m[1]]
        return sorted(marks)

EXTRA = """
video{aspect-ratio:16/10}
.inspect{display:flex;align-items:center;flex-wrap:wrap;gap:10px;color:var(--muted);
font-size:13px;margin:12px 0 0}
.inspect button{border:1px solid var(--line);color:var(--blue);border-radius:6px;padding:3px 11px}
.inspect a{margin-left:auto}.inspect span{white-space:pre-wrap}
"""
PLAYER = """
panels.forEach(section=>{
 const bar=section.querySelector(".inspect"), fps=Number(bar.dataset.fps);
 const trace=JSON.parse(section.querySelector(".frames").textContent);
 const movie=section.querySelector("video"), link=bar.querySelector("a");
 const shown=()=>Math.min(trace.length-1, Math.max(0,Math.floor(movie.currentTime*fps+1e-5)));
 function draw(i){
   const row=trace[i];
   bar.querySelector("span").textContent=["视频帧","相机","地图","路径","PPO","深度","最近请求"]
     .map((title,k)=>title+" "+(row[k]===null?"—":"#"+row[k])).join("    /    ");
   link.hidden=!row[7]; if(row[7])link.href=row[7]; else link.removeAttribute("href");
 }
 bar.querySelectorAll("button").forEach(b=>b.addEventListener("click",()=>{
   movie.pause();
   const i=Math.max(0,Math.min(trace.length-1, shown()+Number(b.dataset.delta)));
   movie.currentTime=(i+.05)/fps; draw(i);
 }));
 ["seeked","loadedmetadata","pause","ended"].forEach(ev=>movie.addEventListener(ev,()=>draw(shown())));
 if(movie.requestVideoFrameCallback){
   const paint=(_,frame)=>{draw(Math.min(trace.length-1,Math.round(frame.mediaTime*fps)));movie.requestVideoFrameCallback(paint)};
   movie.requestVideoFrameCallback(paint);
 }else movie.addEventListener("timeupdate",()=>draw(shown()));
 draw(0);
});
"""

def generate(first,second,dest):
    dest=dest.resolve()
    if dest.suffix!='.html':
        raise ValueError('请指定 HTML 输出路径')
    sections=[FinalRun(tag,dest).panel(scene) for scene,tag in [('revisit',first),('detour',second)]]
    tabs=''.join(f'<button type="button" class="tab" id="tab-{s}" aria-controls="{s}" aria-pressed="{str(i==1).lower()}"><small>0{i}</small>{escape(TITLES[s])}</button>'
                 for i,s in enumerate(('revisit','detour'),1))
    html=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>JetBot · 未知仓库三站动态导航</title><style>{STYLE}{EXTRA}</style></head>
<body><main><header><h1><span class="brand">JetBot</span>未知仓库三站动态导航</h1>
<div class="tabs" role="group" aria-label="切换任务">{tabs}</div></header>
{''.join(sections)}
<footer>Isaac Sim 无头实跑　/　ROS 2　/　SLAM Toolbox　/　Nav2　/　VLM大脑　/　PPO V3 第 2700 轮</footer>
</main><script>{SCRIPT}{PLAYER}</script></body></html>"""
    with dest.open('x',encoding='utf8') as stream:
        stream.write(html)
    print(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('revisit')
    p.add_argument('detour')
    p.add_argument('output',type=Path)
    args=p.parse_args()
    generate(args.revisit,args.detour,args.output)
