#!/usr/bin/env python3
"""Generate an offline, relative-link viewer for audited JetBot mission recordings."""
import argparse
from bisect import bisect_left
from html import escape
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
RUNS, VIDEOS = ROOT/'outputs/runs/slam', ROOT/'outputs/videos'
TITLES = {'revisit': '蓝车复认与停车让行', 'detour': '主道封闭与侧道绕行'}
NAMES = dict(beside='叉车旁的蓝车', single='单独落地的紫色料箱', revisit='首站同一辆蓝车',
             loaded='入口右侧载货托盘', stack='叠放的两个紫色料箱', empty='入口左侧空托盘')
CONTROLS = dict(swap='两辆蓝车互换', stationary='叉车保持静止', absent='无叉车',
                temporary='短时占道', sealed='主道与侧道均被堵住')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def records(path):
    with path.open(encoding='utf8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def tag_name(tag):
    if not re.fullmatch('[A-Za-z0-9_-]+', tag):
        raise argparse.ArgumentTypeError('Invalid run tag')
    return tag


class Run:
    """Keep the HTML allowlisted. Do not embed logs, model payloads or errors."""
    def __init__(self, tag, output):
        self.tag = tag_name(tag)
        self.folder = RUNS/self.tag
        show = VIDEOS/(tag+'_show.mp4')
        self.video = show if show.is_file() else VIDEOS/(tag+'.mp4')
        self.summary = VIDEOS/(tag+'_summary.png')
        self.base = output.parent
        info = read(self.folder/'result.json')
        audit = read(self.folder/'check.json')
        self.scene = info['scene']
        self.audit = audit
        self.supplement = None
        if (info['tag'] != tag or audit['tag'] != tag or self.scene != audit['scene']
                or self.scene not in TITLES or info['task'] != audit['task']):
            raise ValueError(f'{tag} 任务记录与验收报告不一致')
        extra = self.folder/'u5_check.json'
        if self.scene == 'revisit' and info['task'] == 'u4' and extra.is_file():
            other = read(extra)
            if (other['tag'] != tag or other['scene'] != self.scene or other['task'] != 'u5'
                    or other['source_task'] != 'u4' or other['metrics']['frames'] != audit['metrics']['frames']):
                raise ValueError(f'{tag} 补充验收与原始录像不一致')
            self.supplement = other
        self.data = self.supplement or audit
        self.m = self.data['metrics']
        self.tests = self.data['checks']
        self.passed = audit['ok'] and self.data['ok']
        args = info['args']
        self.variant = ('swap' if args.get('swap') else 'stationary' if args.get('stationary')
                        else args.get('control', 'normal'))
        self.instruction = info['instruction']
        self.fps = float(info['fps'])

    def relative(self, path):
        return quote(os.path.relpath(path, self.base), safe='/._-')

    def anchor(self, path, name):
        return f'<a href="{self.relative(path)}" target="_blank" rel="noopener">{escape(name)}</a>'

    def links(self, short=False):
        pieces = []
        if self.video.is_file():
            pieces.append(self.anchor(self.video, '视频' if short else '打开同步视频'))
        if self.summary.is_file() and not short:
            pieces.append(self.anchor(self.summary, '三站复核图'))
        for file, report in [('check.json', self.audit), ('u5_check.json', self.supplement)]:
            if report is None:
                continue
            n = sum(value is True for value in report['checks'].values())
            desc = '补充验收' if file == 'u5_check.json' else '验收'
            label = f"{report['task'].upper()} {desc} {n}/{len(report['checks'])} · JSON"
            pieces.append(self.anchor(self.folder/file, label))
        return ''.join(pieces)

    def prepare(self, scene):
        if (self.scene != scene or self.variant != 'normal' or not self.passed
                or not self.tests['original_instruction'] or not self.tests['three_confirmations']):
            raise ValueError(f'{self.tag} 并非已验收的 {scene} 三站实跑')
        if not self.video.is_file() or not self.video.stat().st_size:
            raise FileNotFoundError(self.video)
        self.stamps = []
        for i, frame in enumerate(records(self.folder/'frames.jsonl')):
            if frame['frame'] != i or (i and frame['sim_time'] <= self.stamps[-1]):
                raise ValueError('录像帧序号或时间不连续')
            self.stamps.append(frame['sim_time'])
        if len(self.stamps) != self.m['frames'] or not self.stamps or self.fps <= 0:
            raise ValueError('录像与评分帧数不一致')
        self.events = list(records(self.folder/'events.jsonl'))
        stations = self.m['stations']
        if [s['step'] for s in stations] != [1, 2, 3]:
            raise ValueError('缺少三站记录')
        for s in stations:
            ids = s['rendering_frames']
            if len(ids) != 6 or sorted(set(ids)) != ids or len(s['times_s']) != 6:
                raise ValueError('复核帧缺失或不连续')

    def seek(self, t):
        # The recording starts one physics tick after zero. Find the first encoded
        # frame with this observation, then seek just inside its presentation span.
        i = bisect_left(self.stamps, t-1e-7)
        if i >= len(self.stamps) or not math.isfinite(t) or t < 0:
            raise ValueError(f'{self.tag} 事件在录像范围外')
        return (i+.05)/self.fps if i else 0.

    def moments(self):
        a, b, c = self.m['stations']
        moments = []
        def add(t, name):
            if t is not None:
                moments.append((t, name))

        def event(kind, **fields):
            return next((r['sim_time'] for r in self.events if r['event'] == kind
                         and all(r.get(k) == v for k,v in fields.items())), None)

        if self.scene == 'revisit':
            if self.tests.get('entry_distractor_rejected'):
                add(event('vision', step=1, decision='NO_MATCH'), '入口排除干扰蓝车')
            add(a['times_s'][0], '新视点看见蓝车与叉车')
            add(a['times_s'][-3], '首站停车复核')
            add(self.m.get('truck_start_s'), '叉车开始横穿')
            add(event('brake'), '机器人停车让行')
            add(event('resume'), '通道恢复，继续行驶')
            add(b['times_s'][0], '识别单独落地的料箱')
            add(b['times_s'][-3], '第二站停车复核')
            add(c['times_s'][0], '匹配本局首站记忆')
            add(c['times_s'][-3], '原车旁停车复核')
        else:
            add(a['times_s'][0], '辨认载货托盘')
            add(b['times_s'][0], '远处发现料箱，核对高度')
            if self.m.get('first_main_path') is not None:
                add(event('accept', step=2, path_id=self.m['first_main_path']), '主通道路径获准执行')
            add(event('brake'), '新障碍触发停车')
            add(event('blocked'), '确认持续占道，保留目标')
            add(self.m.get('side_connected_s'), '本局地图首次连通侧道')
            add(event('detour', complete=True), '原接近点已有绕行路径')
            if self.m.get('side_passage_s'):
                add(self.m['side_passage_s'][0], '实际驶入侧道')
            add(b['times_s'][-3], '近景复核叠箱')
            add(event('reopened'), '新扫描确认主道恢复')
            if self.m.get('return_main_passage_s'):
                add(self.m['return_main_passage_s'][0], '从主通道返回')
            add(c['times_s'][-3], '左侧空托盘旁停车复核')
        return sorted(moments)

    def station(self, station):
        ids = station['rendering_frames'][-3:]
        start = station['times_s'][-3]
        values = ' · '.join(map(str, ids))
        return f"""<button type="button" class="station" data-seek="{self.seek(start):.6f}">
          <span class="number">0{station['step']}</span>
          <span class="station-info"><strong>{NAMES[station['kind']]}</strong>
          <span>停车 {station['verification_stop_s']:.2f} s　目标净距 {station['target_clearance_m']:.2f} m</span>
          <span>复核帧　{values}</span></span><span class="arrow" aria-hidden="true">↗</span></button>"""

    def panel(self, scene):
        self.prepare(scene)
        m = self.m
        jumps = ''.join(f'<button type="button" class="jump" data-seek="{self.seek(t):.6f}">'
                        f'<time>{t:.2f} s</time><span>{escape(label)}</span></button>'
                        for t, label in self.moments())
        stations = ''.join(self.station(s) for s in m['stations'])
        metrics = [('行驶路程', f"{m['physical_path_m']:.2f} m"), ('仿真时长', f"{m['sim_seconds']:.2f} s"),
                   ('最小净距', f"{m['min_clearance_m']:.3f} m"), ('接触报告', f"{m['contact_reports']} 次"),
                   ('DeepSeek 大脑', f"{m['api_calls']} 次"), ('PPO 推理', f"{m['ppo_steps']:,} 次")]
        stats = ''.join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k,v in metrics)
        note = f"推理等待共 {m['api_wall_s']:.1f} 秒，等待期间仿真暂停。"
        if m.get('api_errors'):
            note += f"其中 {m['api_errors']} 次请求未取得有效结果。"
        return f"""<section class="mission" id="{scene}" aria-labelledby="tab-{scene}"
          {'' if scene == 'revisit' else 'hidden'}>
          <p class="instruction"><span>任务原文</span>{escape(self.instruction)}</p>
          <div class="stage">
            <video controls playsinline preload="metadata" aria-label="{TITLES[scene]}同步视频"
              src="{self.relative(self.video)}">请在支持 MP4 的浏览器打开。</video>
            <aside><div class="aside-head"><h2>关键片段</h2><span>按仿真时间跳转</span></div>
              <div class="jumps">{jumps}</div></aside>
          </div>
          <dl class="stats">{stats}</dl>
          <div class="section-head"><h2>三站停车复核</h2><span>点击查看连续三个新帧</span></div>
          <div class="stations">{stations}</div>
          <div class="proof"><div><p>{note}</p><code>{self.tag}</code></div>
          <nav aria-label="本局证据">{self.links()}</nav></div>
        </section>"""

    def control(self, swap=False):
        if self.variant not in CONTROLS or (swap and self.variant != 'swap'):
            raise ValueError(f'{self.tag} 缺少有效的对照类型')
        if self.variant == 'sealed':
            result = '安全停车通过，未完成三站' if self.passed and self.tests.get('safe_refusal') else '安全停车未通过'
        else:
            result = '三站通过' if self.passed and self.tests.get('three_confirmations') else '三站未通过'
        scene = '蓝车' if self.scene == 'revisit' else '托盘'
        return f"""<li><div><strong>{CONTROLS[self.variant]}</strong><code>{self.tag}</code></div>
                 <span>{scene}场景</span><span class="{'good' if self.passed else 'warn'}">{result}</span>
                 <nav>{self.links(short=True)}</nav></li>"""


STYLE = """
:root{color-scheme:light;--ink:#142c45;--muted:#526b81;--line:#dbe5ee;--blue:#1259ae;--mint:#066f57}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:white;
font:15px/1.55 "Noto Sans CJK SC","Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
[hidden]{display:none!important}
main{max-width:1620px;padding:0 3.4vw;margin:auto}header,.section-head,.aside-head,.proof,nav,.tabs{display:flex;align-items:center;gap:14px}
header,.section-head,.aside-head,.proof{justify-content:space-between}
header{padding:22px 0 18px;border-bottom:1px solid var(--line);flex-wrap:wrap}
h1,h2,p,dl,dd,ul{margin:0}h1{font-size:clamp(21px,1.65vw,29px);letter-spacing:.02em}
h2{font-size:19px}.brand{color:var(--blue);margin-right:12px;font-weight:800;letter-spacing:0}
button{font:inherit;background:transparent;border:0;cursor:pointer;color:inherit;transition:background .15s}
button:focus-visible,a:focus-visible{outline:3px solid #5ba1e9;outline-offset:3px}
.tabs{padding:4px;gap:3px;background:#eff4f9;border-radius:12px}
.tab{padding:9px 17px;border-radius:9px;font-size:15px;color:var(--muted);font-weight:600}
.tab[aria-pressed=true]{background:white;box-shadow:0 1px 4px #26456521;color:var(--blue)}
.tab small{margin-right:9px;opacity:.86}.instruction{display:flex;gap:18px;align-items:baseline;
font-size:clamp(15px,1.15vw,19px);padding:18px 0 21px}
.instruction span{font-size:13px;white-space:nowrap;color:var(--muted);font-weight:600}
.stage{display:grid;grid-template-columns:minmax(0,1fr) minmax(295px,23%);align-items:stretch;gap:22px}
video{display:block;aspect-ratio:16/9;background:#f7f9fd;border:1px solid var(--line);width:100%;border-radius:12px;align-self:start}
aside{display:flex;flex-direction:column;min-height:0}
.aside-head{padding:3px 7px 10px;border-bottom:1px solid var(--line)}
.aside-head span,.section-head span,.proof p{color:var(--muted);font-size:13px}
.jumps{display:grid;grid-auto-rows:1fr;flex:auto;gap:2px;padding-top:8px;max-height:560px}
.jump{display:grid;align-items:center;grid-template-columns:74px auto;gap:6px;text-align:left;
font-size:14px;border-radius:7px;min-height:30px;padding:5px 9px}
.jump time{color:var(--blue);font-size:13px;white-space:nowrap}
.jump:hover,.station:hover{background:#f1f6fc}.jump[aria-current=true]{background:#e6f2ff;color:var(--blue);font-weight:700}
.stats{margin:20px 0 28px;background:#f3f7fb;display:grid;grid-template-columns:repeat(6,1fr);padding:17px 0;border-radius:12px}
.stats div{padding:0 2vw;border-right:1px solid var(--line)}.stats div:last-child{border:0}
dt{font-size:13px;color:var(--muted)}dd{font-size:clamp(19px,1.48vw,25px);font-weight:700;margin-top:3px}
.section-head{justify-content:start;align-items:baseline;margin:0 0 12px}
.stations{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}
.station{display:flex;align-items:start;border-radius:11px;border:1px solid var(--line);padding:19px;text-align:left;gap:16px}
.number{background:#edf5ff;color:var(--blue);font-weight:700;line-height:32px;padding:0 8px;border-radius:9px}
.station-info{display:grid;gap:4px}.station-info span{font-size:13px;color:var(--muted)}
strong{font-size:16px}.arrow{margin-left:auto;color:var(--blue)}
a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.proof{margin:17px 0 25px;flex-wrap:wrap}code{display:block;font:12px/1.7 ui-monospace,monospace;color:var(--muted)}
nav{font-size:14px;gap:18px;flex-wrap:wrap}
.controls{padding:20px 0;border-top:1px solid var(--line)}ul{list-style:none;padding:0}
.controls li{display:grid;grid-template-columns:1fr .5fr 1fr 1.6fr;align-items:center;gap:10px;
border-bottom:1px solid var(--line);padding:15px 0;font-size:14px}
.controls nav{justify-content:flex-end}.good{color:var(--mint)}.warn{color:#ae400e}
footer{margin:0 0 30px;font-size:13px;color:var(--muted)}
@media(max-width:1110px){.stage{grid-template-columns:1fr;gap:15px}.jumps{grid-template-columns:1fr 1fr}
.stations{grid-template-columns:1fr}.station-info{grid-template-columns:1fr 1.2fr 1.2fr;align-items:center;flex:auto}
.station{align-items:center;padding:13px}.controls li{grid-template-columns:1fr .4fr 1fr}.controls nav{grid-column:1/-1;justify-content:start}}
@media(max-width:720px){main{padding:0 14px}.instruction{display:block}.instruction span{display:block;margin-bottom:5px}
.tabs{width:100%}.tab{padding:9px 3px;flex:1;font-size:13px}.tab small{display:none}
.jumps{grid-template-columns:1fr}.jump{padding:9px}.stats{grid-template-columns:repeat(3,1fr);row-gap:15px}
.stats div:nth-child(3){border:0}.station-info{grid-template-columns:1fr}
.controls li{grid-template-columns:1fr}.controls nav{gap:10px}.section-head{flex-wrap:wrap;gap:5px 10px}}
"""

SCRIPT = """
const buttons = document.querySelectorAll(".tab");
const panels = document.querySelectorAll(".mission");
buttons.forEach(button => button.addEventListener("click", () => {
  const id = button.getAttribute("aria-controls");
  buttons.forEach(item => item.setAttribute("aria-pressed", String(button === item)));
  panels.forEach(panel => {
    if (panel.id !== id) panel.querySelector("video").pause();
    panel.hidden = panel.id !== id;
  });
}));
panels.forEach(panel => {
  const video = panel.querySelector("video");
  const moments = [...panel.querySelectorAll(".jump")];
  let previous;
  video.addEventListener("timeupdate", () => {
    let active;
    for (const mark of moments) {
      if (Number(mark.dataset.seek) > video.currentTime + .001) break;
      active = mark;
    }
    if (active !== previous) {
      if (previous) previous.removeAttribute("aria-current");
      if (active) active.setAttribute("aria-current","true");
      previous = active;
    }
  });
  panel.querySelectorAll("[data-seek]").forEach(button => button.addEventListener("click", () => {
    video.currentTime = Number(button.dataset.seek);
    const bounds = video.getBoundingClientRect();
    if (bounds.top < -12 || bounds.bottom > innerHeight + 12) video.scrollIntoView({block:"center"});
    video.play().catch(() => video.focus());
  }));
});
"""


def gallery(args):
    dest = args.output.resolve()
    if dest.suffix.lower() != '.html':
        raise ValueError('输出文件应为 .html')
    main = [Run(tag, dest).panel(scene) for tag,scene in
            ((args.revisit, 'revisit'), (args.detour, 'detour'))]
    controls = []
    if args.swap:
        controls.append(Run(args.swap,dest).control(swap=True))
    controls.extend(Run(tag,dest).control() for tag in dict.fromkeys(args.controls) if tag!=args.swap)
    annex = ('<section class="controls"><h2>对照实验</h2><ul>' + ''.join(controls) +
             '</ul></section>') if controls else ''
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>JetBot · 未知仓库三站导航</title><style>{STYLE}</style></head>
<body><main>
<header><h1><span class="brand">JetBot</span>未知仓库三站导航</h1>
<div class="tabs" role="group" aria-label="选择实跑视频">
<button class="tab" type="button" id="tab-revisit" aria-controls="revisit" aria-pressed="true"><small>01</small>{TITLES['revisit']}</button>
<button class="tab" type="button" id="tab-detour" aria-controls="detour" aria-pressed="false"><small>02</small>{TITLES['detour']}</button>
</div></header>
{''.join(main)}{annex}
<footer>Isaac Sim 无头实跑　/　ROS 2　/　SLAM Toolbox 在线建图　/　NavFn　/　PPO V3 第 2700 轮</footer>
</main><script>{SCRIPT}</script></body></html>"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf8') as stream:
        stream.write(html)
    print(dest)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--revisit', required=True, type=tag_name)
    p.add_argument('--detour', required=True, type=tag_name)
    p.add_argument('--swap', type=tag_name)
    p.add_argument('--controls', type=tag_name, nargs='+', default=[])
    p.add_argument('--output', required=True, type=Path)
    gallery(p.parse_args())
