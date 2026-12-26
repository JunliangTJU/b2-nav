#!/usr/bin/env python3
"""为一局环视导航生成离线复盘页，所有媒体链接均相对 outputs/videos。"""
import argparse
from bisect import bisect_left
from html import escape
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

if __package__:
    from .render_panorama import Sweep, read_stream, rows, selected, p5
else:
    from render_panorama import Sweep, read_stream, rows, selected, p5

DEST = p5.ROOT/'outputs/videos'
EPS = 1.e-7


def safe(value):
    value = str(value)
    if re.search(r'(?i)bearer\s+|(?:api.?key|authorization)\b|\bsk-[\w-]{16,}|https?://',value):
        return '内容已隐藏'
    return escape(value)


def raw_output(r):
    """Only accepted visual answers enter the HTML, never gateway envelopes or errors."""
    if r.get('event') not in ('reply','choice'):
        return ''
    keys = ('carts','forklifts','summary') if r['event']=='reply' else ('point_id','yaw_deg','reason')
    body = (r.get('response') or {}).get('text','')
    try:
        obj = json.loads(body)
    except (ValueError, TypeError):
        return ''
    if not isinstance(obj,dict) or set(obj)!=set(keys) or any(obj[k]!=r[k] for k in keys):
        return ''
    raw = safe(body)
    if raw == '内容已隐藏':
        return ''
    return f'<details><summary>原始回复 JSON</summary><pre>{raw}</pre></details>'


def timing(r):
    if not r or r.get('wall_s') is None:
        return ''
    parts = []
    if r.get('transport') == 'sse':
        parts.append(f"SSE {int(r['chunks'])} 段")
        if r.get('first_content_s') is not None:
            parts.append(f"首段 {r['first_content_s']:.2f} s")
    elif r.get('transport') == 'json':
        parts.append('JSON')
    parts.append(f"耗时 {r['wall_s']:.2f} s")
    return '<div class="timing">'+'　·　'.join(parts)+'</div>'


def picture(r, title, *, wide=False):
    rel = os.path.relpath(r['_image'], DEST)
    size = 'width="1920" height="1080"' if wide else 'width="640" height="480"'
    return (f'<a class="original" href="{safe(rel)}" target="_blank" rel="noopener">'
            f'<img src="{safe(rel)}" alt="{safe(title)}" {size} loading="lazy">'
            '<span>原图 ↗</span></a>')


class Gallery:
    def __init__(self, folder, info):
        self.tag = folder.name
        self.info = info
        self.stamps = [f['sim_time'] for f in rows(folder/'frames.jsonl')]
        self.events = rows(folder/'events.jsonl')
        self.stream = read_stream(folder)
        self.sweeps = {}
        for r in self.stream:
            if r['event']=='start':
                self.sweeps[r['sweep']] = Sweep(r['sweep'], r)
            self.sweeps[r['sweep']].accept(r)
        if info['tag']!=self.tag or len(self.stamps)!=info['frames'] or not self.stamps:
            raise ValueError('录像与帧记录不符')
        self.fps = info['fps']
        self.confirmed = [r for r in self.events if r['event']=='confirmed']

    def jump(self, label, r, stamp='sim_time'):
        if not r:
            return ''
        t = r[stamp]
        i = bisect_left(self.stamps,t-EPS)
        # The first photographed state at or after this event is the first eligible frame.
        data = f'data-seek="{(i+.05)/self.fps:.8f}" data-frame="{i}"' if i<len(self.stamps) else 'disabled'
        return f'<button {data}>{safe(label)} <time>{t:.2f} s</time></button>'

    def navigation(self, s, stop):
        if not s.choice:
            return self.jump('请求异常',s.error)
        if s.invalidated:
            return self.jump('选点撤销',s.invalidated)
        available = [r for r in self.events if s.choice['sim_time']<=r['sim_time']<=stop
                     and r['step']==1 and r['phase'] in ('search','observe','turn')]
        buttons = ''
        for key,label in [('accept','发布路径'),('arrival','到达观察点'),('stationary','转向停稳'),('vision','重新观察')]:
            found = next((r for r in available if r['event']==key),None)
            if not found:
                continue
            if key=='vision':
                label = {'NO_MATCH':'未匹配','ACCEPT':'观测匹配','AMBIGUOUS':'需消歧'}.get(found.get('decision'),label)
            buttons += self.jump(label,found)
        return buttons

    def round_menu(self, s, stop):
        choice = s.choice
        value = f"P{choice['point_id']}　{choice['yaw_deg']:+.1f}°" if choice else '未选点'
        return f'''<article class="menu">
         <header><b>第 {s.number} 圈　<span>{value}</span></b>
         <button class="link" data-round="{s.number}">查看本圈证据 ↓</button></header>
         <div class="actions">{self.jump('开始',s.start)}{self.jump('转完',s.circle)}
         {self.jump('读图',s.plan)}{self.jump('选点',choice)}{self.navigation(s,stop)}</div></article>'''

    def direction(self, s, i):
        view = s.samples[i]
        r = s.replies.get(i)
        title = f"V{i}　{view['yaw_deg']:+.1f}°"
        stamp = f"相机帧 {view['frame']}　·　请求 #{view['seq']}"
        response = '<p>未取得有效回复</p>'
        if r:
            response = f'''<strong>蓝车 {r['carts']}　叉车 {r['forklifts']}</strong>
                        <p>{safe(r['summary'])}</p>{timing(r)}{raw_output(r)}'''
        return f'''<article class="shot">{picture(view,title)}
          <div class="pad"><h3>{title}</h3><div class="meta">{stamp}</div>
          <div class="actions">{self.jump('采集',view,'capture_s')}{self.jump('返回',r)}</div>
          {response}</div></article>'''

    def decision(self, s):
        if not s.plan:
            return '<p class="empty">本圈未发出读图请求。</p>'
        plan, choice = s.plan, s.choice
        output = '<h3>未取得有效选点</h3>'
        if choice:
            x,y = selected(choice)
            output = f'''<h2>选择 P{choice['point_id']}　<span>绝对朝向 {choice['yaw_deg']:+.1f}°</span></h2>
            <div class="meta">地图坐标 ({x:.2f}, {y:.2f}) m　·　读图请求 #{plan['seq']}</div>
            <blockquote>{safe(choice['reason'])}</blockquote>{timing(choice)}{raw_output(choice)}'''
        if s.invalidated:
            output += f'<p class="warn">选点已撤销　{safe(s.invalidated["reason"])}</p>'
        options = ''.join(f'<li class="{"picked" if choice and c["id"]==choice["point_id"] else ""}">'
                          f'P{c["id"]}　({c["xy"][0]:.2f}, {c["xy"][1]:.2f}) m</li>' for c in plan['candidates'])
        return f'''<div class="decision">
          <div>{picture(plan,'VLM大脑读图选点输入',wide=True)}
          <div class="meta">实际请求拼图　·　地图 #{plan['map_id']}　·　{len(plan['candidates'])} 个候选点</div></div>
          <div>{output}
          <div class="actions">{self.jump('发送地图',plan)}{self.jump('选点返回',choice)}
          {self.jump('撤销',s.invalidated)}</div>
          <details><summary>候选点坐标</summary><ul>{options}</ul></details></div></div>'''

    def evidence(self, s, first):
        cards = ''.join(self.direction(s,i) for i in sorted(s.samples))
        failures = [r for r in self.stream if r['sweep']==s.number and r['event']=='error']
        notes = ''.join(self.jump(f"请求 #{r['seq']} 异常",r) for r in failures)
        return f'''<section class="round" id="round-{s.number}" {'' if first else 'hidden'}>
        {self.decision(s)}<h2>环视原帧与识别结果　<span>已返回 {len(s.replies)} / {len(s.samples)}</span></h2>
        <div class="actions">{notes}</div><div class="shots">{cards}</div></section>'''

    def page(self):
        sweeps = list(self.sweeps.values())
        menus, tabs, panels = [],[],[]
        for i,s in enumerate(sweeps):
            end = sweeps[i+1].start['sim_time'] if i+1<len(sweeps) else math.inf
            menus.append(self.round_menu(s,end))
            tabs.append(f'<button data-round="{s.number}" aria-pressed="{str(i==0).lower()}">第 {s.number} 圈</button>')
            panels.append(self.evidence(s,i==0))
        markers = ''.join(self.jump(label,r) for r in self.events for label in [{
            'selected':f"第 {r.get('step')} 站锁定",'confirmed':f"第 {r.get('step')} 站复核",
            'brake':'停车让行','resume':'复扫放行'}.get(r['event'])] if label)
        total = sum(len(s.samples) for s in sweeps)
        req = sum(r['event'] in ('sample','plan') for r in self.stream)
        return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
          <meta name="viewport" content="width=device-width, initial-scale=1">
          <meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' file:; media-src 'self' file:; base-uri 'none'">
          <title>JetBot · 环视与观察点选择</title><style>{CSS}</style></head><body><main>
          <header class="hero"><h1><span>JetBot</span>　环视与观察点选择</h1>
          <nav><a href="{self.tag}.mp4">原视频 ↗</a><a href="{self.tag}_storyboard.png">故事板 ↗</a>
          <a href="{self.tag}_decode.json">解码核对 ↗</a></nav></header>
          <p class="instruction">{safe(self.info['instruction'])}</p>
          <div class="stage" id="stage"><div>
          <video controls preload="metadata" playsinline src="{self.tag}.mp4" aria-label="本局同步实测视频"></video>
          <div class="videofoot"><div id="position" aria-live="polite">选择事件后定位到对应画面</div>
          <label><input id="autoplay" type="checkbox"> 跳转后继续播放</label></div></div>
          <aside><h2>本局事件　<span>停车复核 {len(self.confirmed)} / 3</span></h2>
          <div class="meta">环视 {len(sweeps)} 圈　·　采集 {total} 帧　·　环视与读图请求 {req} 次</div>
          {''.join(menus)}<div class="actions tail">{markers or '未完成目标锁定与复核'}</div></aside></div>
          <section id="evidence"><header><h2>VLM大脑　<span>逐圈复盘</span></h2>
          <nav class="tabs">{''.join(tabs)}</nav></header>
          <p class="meta">按钮标注仿真时刻，跳转到事件发生后的首个录像帧。首段和请求耗时采用墙钟时间。角度相对本局地图 +X 轴，逆时针为正。</p>
          {''.join(panels)}</section><footer>{self.tag}</footer>
          </main><script>{JS}</script></body></html>'''


CSS = """
:root{--ink:#132c46;--secondary:#53697e;--blue:#1556ac;--teal:#006d5c;--line:#d7e2ed;--soft:#eff6ff}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:white;font:16px/1.62 system-ui,"Noto Sans CJK SC",sans-serif}
main{max-width:1650px;padding:24px clamp(16px,3vw,50px);margin:auto}
h1,h2,h3,p,blockquote{margin:0} h1{font-size:clamp(23px,2vw,32px);line-height:1.3}
h2{font-size:21px}h3{font-size:19px}h1 span,h2 span,b span{color:var(--blue)}
a,button,summary,label{cursor:pointer} a,summary{color:var(--blue);text-decoration:none}
summary:hover,a:hover{text-decoration:underline}
header,.videofoot{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
nav,.actions{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
nav a{font-size:14px;padding:4px 7px}
button{font:inherit;font-size:14px;line-height:1.4;color:var(--blue);background:var(--soft);
border:1px solid #dde9f7;border-radius:7px;padding:7px 10px}
button:hover{background:#d9eaff}
button[aria-pressed=true],button[aria-current=true]{color:white;background:var(--blue);border-color:var(--blue)}
button.link{background:white;border-color:white;padding:2px}
time{font-variant-numeric:tabular-nums;font-weight:600}
.instruction{font-size:17px;margin:18px 0 22px;padding:13px 18px;background:#f4f8fd;border-radius:10px}
.stage,.decision{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(360px,1fr);gap:22px;align-items:start}
video{width:100%;aspect-ratio:16/10;display:block;border:1px solid var(--line);border-radius:12px;background:white}
.stage{scroll-margin-top:10px}
.videofoot,.meta,footer,.timing{font-size:14px;color:var(--secondary)}
.videofoot,.actions,.meta,.timing{margin-top:10px}.videofoot label{white-space:nowrap}
aside,.decision,.shot{border:1px solid var(--line);border-radius:13px;background:white}
aside,.decision{padding:20px}
aside{max-height:max(480px,min(78vh,665px));overflow:auto}
.menu,.tail{border-top:1px solid var(--line);margin-top:15px;padding-top:15px}
.tail{font-size:14px;color:var(--secondary)}
#evidence{margin-top:30px;border-top:1px solid var(--line);padding-top:20px}
.round{margin-top:20px}.tabs button{padding:8px 16px}
.decision{margin:0 0 24px;grid-template-columns:minmax(0,1.35fr) minmax(340px,1fr)}
.original{display:block;position:relative}
img{width:100%;height:auto;display:block;border-radius:8px}
.original span{background:#ffffffed;position:absolute;right:8px;top:8px;padding:2px 7px;font-size:13px;border-radius:5px}
blockquote{margin-top:16px;line-height:1.8;padding-left:15px;border-left:3px solid #83b6f4}
details{margin:12px 0 4px;font-size:14px;overflow-wrap:anywhere}
pre{white-space:pre-wrap;margin:9px 0 0;padding:12px;background:#f3f7fc;border-radius:8px;overflow-wrap:anywhere}
ul{display:grid;grid-template-columns:repeat(auto-fit,minmax(164px,1fr));list-style:none;padding:0;gap:5px}
.picked,strong{color:var(--teal);font-weight:600}.warn{color:#a53b17}
.shots{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-top:15px;align-items:start}
.shot{padding:9px}.pad{padding:11px 5px 6px}.shot p{font-size:15px}.shot strong{font-size:14px;display:block;margin:14px 0 4px}
.shot button{padding:6px 8px}.shot .timing{font-size:13px}
footer{border-top:1px solid var(--line);margin-top:26px;padding-top:15px;overflow-wrap:anywhere}
@media(max-width:1200px){.shots{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:980px){.stage,.decision{grid-template-columns:1fr}aside{max-height:none}.shots{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:680px){.shots{grid-template-columns:1fr}aside,.decision{padding:13px}.instruction{font-size:15px}h2{font-size:19px}}
"""

JS = """
const movie = document.querySelector("video");
const marker = document.getElementById("position");
const stage = document.getElementById("stage");
const evidence = document.getElementById("evidence");
let target;
function seek(){
  if (!target || movie.readyState < 1) return;
  movie.pause();
  movie.currentTime = Number(target.dataset.seek);
  marker.textContent = target.textContent.trim() + "    /    视频帧 #" + target.dataset.frame;
  if (document.getElementById("autoplay").checked) movie.play().catch(()=>movie.focus());
}
movie.addEventListener("loadedmetadata",seek);
movie.addEventListener("error",()=>{marker.textContent="无法加载同目录的 MP4，请检查视频文件。"});
document.querySelectorAll("[data-seek]").forEach(button=>button.addEventListener("click",()=>{
  if(target) target.removeAttribute("aria-current");
  target = button;
  target.setAttribute("aria-current","true");
  stage.scrollIntoView({block:"start"});
  seek();
}));
document.querySelectorAll("[data-round]").forEach(button=>button.addEventListener("click",()=>{
  const n = button.dataset.round;
  document.querySelectorAll(".round").forEach(area=>{area.hidden=area.id!=="round-"+n;});
  document.querySelectorAll(".tabs button").forEach(tab=>tab.setAttribute("aria-pressed",String(tab.dataset.round===n)));
  evidence.scrollIntoView({block:"start"});
}));
"""


def generate(tag):
    folder = p5.RUNS/tag
    dest = DEST/(tag+'.html')
    if dest.exists():
        raise FileExistsError('保留已生成的环视复盘页')
    for ext in ('.mp4','_storyboard.png','_decode.json'):
        if not (DEST/(tag+ext)).is_file():
            raise FileNotFoundError('未找到本局完整的渲染输出')
    info = json.loads((folder/'result.json').read_text())
    content = Gallery(folder,info).page()
    with TemporaryDirectory(dir=DEST) as tmp:
        file = Path(tmp)/dest.name
        file.write_text(content,encoding='utf-8')
        dest.hardlink_to(file)
    print(dest)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    args = parser.parse_args()
    if not re.fullmatch(r'pano_revisit_[0-9]{8}_[0-9]{6}_[0-9]{6}',args.tag):
        parser.error('须提供有效的本局环视标签')
    generate(args.tag)
