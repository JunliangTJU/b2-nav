#!/usr/bin/env python3
"""生成一局增量读图、导航与停车记忆的离线复盘页。只链接现有证据。"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from brain.agent import _response_object
from navigation.incremental_brain import parse
from scripts.demo.encounter_clip import PassageTrace, STAGES, digest, oneway_report
from scripts.demo.panorama_gallery import CSS, DEST, JS, Gallery, picture, safe, timing
from scripts.demo.render_incremental import (LOW, HIGH, ONEWAY_EVENTS, SENSOR_EVENTS, bin_mark, rejected_stack, requests, rows,
                                              sensor_note, surface_distance, measured_updates, staging_events)

RUNS = ROOT / 'outputs/runs/slam'
TAG = re.compile(r'inc_(?:revisit|shuttle|oneway)_[0-9]{8}_[0-9]{6}_[0-9]{6}')
STATIONS = ('叉车旁的蓝车', '单独落地的紫色料箱', '回到同一辆蓝车旁')
TRUCK = dict(crossing='首次横穿', dwell_b='对侧停留', returning='返程',
             dwell_a='原侧停留', final_crossing='再次横穿', parked='叉车停妥')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def link(path, title):
    href = safe(os.path.relpath(path, DEST))
    return f'<a target="_blank" rel="noopener" href="{href}">{safe(title)} ↗</a>'


def xy(point):
    return f'({point[0]:.3f}, {point[1]:.3f}) m' if point is not None else '暂无记录'


def first(records, event, step=None):
    return next((r for r in records if r['event'] == event and
                 (step is None or r.get('step') == step)), None)


class IncrementalGallery:
    # 复用环视页相同的帧定位与播放控制。按钮标注仿真时间，视频以首帧为零点。
    jump = Gallery.jump

    def __init__(self, folder):
        self.folder, self.tag = folder, folder.name
        self.info = info = load(folder / 'result.json')
        self.close = info.get('args',{}).get('close_stop') is True
        self.oneway = oneway_report(folder,info)
        self.title = '单程交会与同车重访' if self.oneway is not None else '增量读图与同车重访'
        self.motion = PassageTrace(folder) if info['args'].get('moving_pass') else None
        if info['tag'] != self.tag or info['scene'] != 'revisit' or not info['args']['incremental']:
            raise ValueError('录像与本局增量任务不符')
        self.fps = info['fps']
        with (folder / 'frames.jsonl').open(encoding='utf-8') as f:
            self.stamps = [json.loads(line)['sim_time'] for line in f if line.strip()]
        if (len(self.stamps) != info['frames'] or not self.stamps or self.fps <= 0 or
                any(not math.isfinite(t) or abs((t-self.stamps[0])*self.fps-i) > 1.e-5
                    for i, t in enumerate(self.stamps))):
            raise ValueError('视频帧时钟不连续')
        self.events = rows(folder / 'events.jsonl')
        self.paths = rows(folder / 'paths.jsonl')
        self.stream = requests(folder)
        self.queries = [r for r in self.stream if r['event'] == 'request']
        self.bin_stream = requests(folder,bins=True)
        self.bin_count = sum(r['event']=='request' for r in self.bin_stream)
        self.staging = staging_events(folder)
        self.stops = [r for r in self.staging if r['event']=='request']
        calls = rows(folder/'vision.jsonl')
        self.sync_count = len(calls)
        self.vision = {r['rendering_frame']: r for r in calls
                       if 'rendering_frame' in r}
        self.semantic = folder.parents[1] / 'navigation' / (self.tag + '_semantic')
        self.reports = {}
        self.report_titles = {'check':'三站导航','incremental_check':'增量读图'}
        if self.stops and (folder/'staging_check.json').is_file():
            self.report_titles['staging_check'] = '观察点净空'
        for name in self.report_titles:
            path = self.folder / (name + '.json')
            if path.is_file():
                report = load(path)
                if report['tag'] != self.tag:
                    raise ValueError('报告运行标签不符')
                self.reports[name] = report

    def reports_panel(self):
        links, failures = [], []
        for name, title in self.report_titles.items():
            report = self.reports.get(name)
            if not report:
                links.append(f'<span class="meta">{title}报告未生成</span>')
                continue
            state = '通过' if report['ok'] else '未通过'
            links.append(link(self.folder / (name + '.json'), f'{title} · {state}'))
            if not report['ok']:
                failed = '、'.join(report.get('failed', []))
                failures.append(f'<p>{title}未通过　{safe(failed)}</p>')
        if not self.info['ok']:
            stop = first(self.events, 'failed')
            reason = stop['reason'] if stop else self.info.get('error', '任务未完成')
            failures.insert(0, f'<p>任务未完成　{safe(reason)} {self.jump("停止", stop)}</p>')
        if failures:
            state, style = '未通过', 'warn'
        elif len(self.reports) < len(self.report_titles):
            state, style = '验收未齐', 'pending'
        else:
            state, style = '验收通过', 'pass'
        detail = '<div class="failure">' + ''.join(failures) + '</div>' if failures else ''
        return f'''<header><h1><span>JetBot</span>　{self.title}</h1>
        <nav><b class="status {style}">{state}</b>
        {link(DEST / (self.tag + '.mp4'), '原视频')}{''.join(links)}</nav></header>
        <p class="instruction">{safe(self.info['instruction'])}</p>{detail}'''

    def menu(self):
        done = len([e for e in self.events if e['event'] == 'confirmed'])
        parts = [f'<h2>关键时刻　<span>停车复核 {done} / 3</span></h2>']
        if self.motion is not None:
            record = self.motion.data
            buttons = ''.join(self.jump(label,record,key) for key,label in STAGES if key in self.motion.indices)
            title = '运动穿越完成' if self.motion.confirmed else '交汇区实测'
            parts.append(f'<article class="menu"><b>{title}</b><div class="actions">{buttons}'
                         '<a href="#passage">两车速度 ↓</a></div></article>')
        for step, title in enumerate(STATIONS, 1):
            events = [e for e in self.events if e['step'] == step]
            marks = []
            if step == 1:
                marks.append(self.jump('开始读图', first(self.stream, 'start')))
                marks.extend(self.jump('停转', e) for e in self.stream if e['event'] == 'settled')
            elif not first(events, 'direct_revisit'):
                marks.append(self.jump('开始', first(events, 'advance')))
            if step==2 and self.stops:
                for r in self.staging:
                    if r['event']=='request':
                        marks.append(self.jump(f"选点请求 #{r['seq']}",r))
                    elif r['event']=='reply':
                        marks.append(self.jump(f"选定 P{r['point_id']}",r))
                marks.append('<a href="#staging">查看禁停带与选点依据 ↓</a>')
            if step==2 and self.bin_stream:
                marks.extend(self.jump(bin_mark(r),r) for r in self.bin_stream if bin_mark(r))
                marks.append('<a href="#bin-sweeps">原地环视逐帧记录 ↓</a>')
            names = dict(direct_revisit='调用停车记忆', revisit_arrived='到达记忆位',
                         selected='同车复认' if step == 3 else '锁定目标',
                         confirmed='停车复核', brake='停车让行', resume='复扫放行')
            if self.close:
                names.update(SENSOR_EVENTS,close_stop='近景制动',range_correction='超距再靠近',
                             change_approach='侧向接近')
            marks.extend(self.jump(names[e['event']], e) for e in events if e['event'] in names)
            parts.append(f'''<article class="menu"><b>0{step}　{title}</b>
            <div class="actions">{''.join(marks) or '<span class="meta">尚无关键事件</span>'}</div></article>''')
        names = ONEWAY_EVENTS if self.oneway is not None else TRUCK
        truck = ''.join(self.jump(names[e['event']], e)
                        for e in self.info.get('forklift', {}).get('events', []) if e['event'] in names)
        if truck:
            parts.append(f'<article class="menu"><b>叉车动态</b><div class="actions">{truck}</div></article>')
        return ''.join(parts)

    def passage_panel(self):
        if self.motion is None:
            return ''
        m=self.motion
        r=m.data
        cards=[]
        for key,label in STAGES:
            if key not in m.indices:
                cards.append(f'<div><p>{label}</p><b>无实测记录</b></div>')
                continue
            robot,truck=m.at(r[key])
            cards.append(f'''<div><p>{label}</p><b>机器人 {robot:.3f} m/s</b>
              <b>叉车 {truck:.3f} m/s</b>{self.jump('定位',r,key)}</div>''')
        if m.confirmed:
            title='叉车持续运动期间，机器人完成穿越'
            note=(f"从进入至驶出共 {r['duration_s']:.2f} s，机器人行驶 {r['robot_path_m']:.2f} m，"
                  f"叉车行驶 {r['truck_path_m']:.2f} m。"
                  f"区间内 {r['checked_steps']} 个物理步的叉车速度为 "
                  f"{r['truck_min_speed_mps']:.3f}–{r['truck_max_speed_mps']:.3f} m/s，"
                  f"两车最小净距 {r['min_gap_m']*100:.1f} cm。")
        else:
            title='交汇区实测记录'
            note='本局未证实机器人在叉车持续运动期间完整通过。'
        return f'''<section id="passage"><h2>{title}</h2>
          <p>{note}</p><div class="coords">{''.join(cards)}</div>
          <p class="meta">交汇区按本次停车让行期间叉车实际扫过的范围计算。
          入场取机器人轮廓首次进入，中线取机器人中心越过叉车运动轴，驶出取轮廓完全离开对侧。
          两车速度取该时刻与前一物理步的位置差，采样频率 60 Hz。视频跳转至随后首个录像帧。</p></section>'''

    def crossing_links(self):
        path=self.folder/'encounter.json'
        if not path.exists():
            return ''
        report=load(path)
        if report['tag']!=self.tag:
            raise ValueError('交会报告标签不符')
        links=[link(path,'逐步交会证据')]
        details=[]
        for suffix,label in (('_encounter','原速交会片段'),('_yield','PPO 让行慢放')):
            clip=DEST/(self.tag+suffix+'.mp4')
            if not clip.exists() or not clip.with_suffix('.json').exists():
                continue
            meta=load(clip.with_suffix('.json'))
            if meta['tag']!=self.tag:
                raise ValueError('交会录像标签不符')
            links.append(link(clip,label))
            if suffix=='_yield':
                details.append(f"PPO 在 {meta['first_yield_s']:.3f} s 请求停车，让行概率 {meta['first_probability']:.1%}。"
                               f"{meta['brake']['sim_time']:.3f} s 由路径占道检测接管制动。")
        for e in report['encounters']:
            if not e.get('passage',{}).get('passed'):
                continue
            if self.oneway is not None:
                selected = self.oneway.get('oneway',{})
                if not selected.get('passed') or e['brake_s'] != selected.get('brake_s'):
                    continue
            if self.motion is not None and (not self.motion.confirmed or e['brake_s']!=self.motion.data['brake_s']):
                continue
            details.append(f"停车期间收到 {e['distinct_scans']} 个不同时间戳的扫描，"
                           f"与叉车最小净距 {e['closest']['gap_m']*100:.1f} cm。")
            timing=[('实测停稳',e['stationary']['sim_s']),('恢复前进',e['resumed_motion']['sim_s'])]
            if self.motion is None:
                timing.extend([('进入交汇区',e['passage']['entry_s']),('驶离交汇区',e['passage']['exit_s'])])
            for label,stamp in timing:
                links.append(self.jump(label,dict(sim_time=stamp)))
        return '<div class="actions">'+''.join(links)+'</div><p>'+''.join(details)+'</p>'

    def oneway_summary(self):
        audit = self.oneway.get('oneway',{})
        checks = self.reports.get('check',{})
        passed = (audit.get('passed') is True and checks.get('checks',{}).get('oneway') is True
                  and checks.get('metrics',{}).get('oneway') == audit)
        speed = self.oneway.get('truck_speed_mps')
        note = '叉车路线设为单程 A→B，抵达 B 后停放，不折返。'
        if speed is not None:
            note += f'设定速度 {speed:.2f} m/s。'
        lo,hi = audit.get('truck_min_speed_mps'),audit.get('truck_max_speed_mps')
        if lo is not None and hi is not None:
            drive = f'{lo:.3f}' if math.isclose(lo,hi,abs_tol=1.e-6) else f'{lo:.3f}–{hi:.3f}'
            note += f'途中实测速度 {drive} m/s，抵达 B 时最后一步只走剩余距离，单独核对。'
        note += '单程交会核对通过。' if passed else '本局尚未证实完整单程交会。'
        events = self.info['forklift']['events']
        start, end = first(events,'crossing'), first(events,'parked')
        def value(n,unit):
            return f'{n:.2f} {unit}' if n is not None else '暂无记录'
        elapsed = end['sim_time']-start['sim_time'] if start and end else None
        wait = self.oneway.get('truck_measured_wait_s') if start and end else None
        cards = [
            f'''<div><p>单程里程　·　A→B</p><b>{value(audit.get('truck_distance_m'),'m')}</b>
               <div class="actions">{self.jump('从 A 出发',start)}{self.jump('停在 B',end)}</div></div>''',
            f'''<div><p>从出发到停妥</p><b>{value(elapsed,'s')}</b>
               <span class="meta">途中实测等待　{value(wait,'s')}</span></div>''',
            f'''<div><p>到达 B 后停放</p><b>{value(audit.get('parked_hold_s'),'s')}</b>
               <span class="meta">统计至本局记录结束</span></div>''']
        return note,cards

    def shuttle_summary(self):
        truck = self.info.get('forklift',{})
        events = truck.get('events',[])
        keys = (('dwell_b','returning','对侧驻留'),('dwell_a','final_crossing','原侧驻留'))
        cards = []
        for start,end,label in keys:
            a,b = first(events,start),first(events,end)
            actual = f"{b['sim_time']-a['sim_time']:.2f} s" if a and b else '未完成'
            target = truck.get(start+'_s')
            note = f"　·　设定 {target:.2f} s" if target is not None else ''
            cards.append(f'''<div><p>{label}{note}</p><b>{actual}</b>
                <div class="actions">{self.jump('到达',a)}{self.jump('离开',b)}</div></div>''')
        wait = truck.get('safety_wait_s')
        total = f"{wait:.2f} s" if wait is not None else '暂无记录'
        waits = [e for e in events if e['event'] in ('safety_stop','safety_resume')]
        cards.append(f'''<div><p>叉车额外等待</p><b>{total}</b>
            <span class="meta">安全停车事件 {sum(e['event']=='safety_stop' for e in waits)} 次</span></div>''')
        speed = truck.get('speed_mps')
        proof = self.reports.get('check',{}).get('checks',{})
        independent = all(proof.get('shuttle_'+k) for k in ('clock','speed','no_safety_stops'))
        note = f"叉车设定速度 {speed:.2f} m/s。" if speed is not None else ''
        if self.motion is not None:
            profile=truck.get('speed_profile',{})
            note='分段速度设定缺少记录，具体车速请见同步视频。'
            if profile:
                cruise,slow=profile['cruise_mps'],profile['approach_mps']
                note=(f"叉车首段巡航设定为 {cruise:.2f} m/s，后 {profile['approach_fraction']:.0%} 路程"
                      f"减至 {slow:.2f} m/s，返程和再次横穿均以 {cruise:.2f} m/s 巡航。"
                      "视频同步显示两车的实测平移速度。")
            if independent:
                note += '独立核对通过，叉车按仿真时钟行驶，未因机器人停车。'
        elif independent:
            note += '独立核对通过，叉车按仿真时钟匀速往返，未因机器人停车。'
        return note,cards

    def traffic(self):
        """Separate the independent truck trace from JetBot's own sensor decisions."""
        note,cards = self.oneway_summary() if self.oneway is not None else self.shuttle_summary()
        records = []
        for e in sorted(self.events+measured_updates(self.folder),key=lambda item:item['sim_time']):
            if e['event'] not in SENSOR_EVENTS:
                continue
            label = SENSOR_EVENTS[e['event']]
            records.append(f'''<div class="sensor">
              {self.jump(label,e)}<div><b>{safe(e.get('reason') or label)}</b>
              <p class="meta">扫描 {e['scan_time']:.2f} s　·　{safe(sensor_note(e))}</p></div></div>''')
        return f'''<section id="traffic"><h2>机器人让行　<span>激光与深度观测</span></h2>
          <p class="meta">按记录顺序展示机器人的制动和通行判断。点击时刻可核对画面中的实测车速。</p>
          {self.crossing_links()}{self.passage_panel()}
          <div class="sensor-list">{''.join(records) or '<p>本局未记录让行事件。</p>'}</div>
          <h2>叉车运动　<span>独立评分</span></h2>
          <p class="meta">{note}叉车位置仅用于离线评分。</p>
          <div class="coords">{''.join(cards)}</div></section>'''

    def ranges(self,step,verify):
        """Bind independent distances by camera frame, never just by station index."""
        if not self.close or not verify:
            return ''
        stations = self.reports.get('check',{}).get('metrics',{}).get('stations',[])
        match = next((r for r in stations if r['step']==step),{})
        physical = dict(zip(match.get('rendering_frames',[])[-3:],match.get('physical_ranges_m',[])))
        columns = []
        for row in verify:
            num = row['rendering_frame']
            distance = surface_distance(row)
            valid = distance is not None and LOW<=distance<=HIGH
            now = f'{distance:.3f} m' if distance is not None else '无测距'
            check = f'{physical[num]:.3f} m' if num in physical else '未核对'
            columns.append(f'''<div><span>帧 #{num}</span>
              <b class="{'pass' if valid else 'warn'}">{now}</b><span>{check}</span></div>''')
        return f'''<div class="ranges"><div><span>复核</span><b>RGB-D</b><span>物理包络</span></div>
          {''.join(columns)}</div>'''

    def query(self, q):
        n = q['seq']
        # requests() 已核验本局 PNG 哈希、尺寸、消息时序和回复绑定。
        name = f"inc_{n}_map_{q['map_id']}.png"
        if (q['_image'] != self.semantic / name or
                q['_raw_image'] != self.semantic / f"inc_raw_{q['frame']}.png"):
            raise ValueError('拼图或相机帧与本局编号不符')
        group = [r for r in self.stream if r.get('seq') == n]
        reply = first(group, 'reply')
        settled = first(group, 'settled')
        error = first(group, 'error')
        invalid = first(group, 'invalidated')
        buttons = self.jump('发送', q) + self.jump('返回', reply) + self.jump('请求失败', error)
        output = '<p class="warn">未取得有效返回</p>'
        if reply:
            raw = reply['response']['text']
            answer = parse(raw, q['candidates'])
            if any(reply[k] != v for k, v in answer.items()):
                raise ValueError('模型返回与决策字段不符')
            action = answer['action']
            if action == 'scan':
                label = '继续旋转观察'
            else:
                label = '原地复看' if action == 'target' else f"前往 P{answer['point_id']}"
                label += f"　朝向 {answer['yaw_deg']:+.1f}°"
            output = f'''<h3>{label}</h3><p>{safe(answer['summary'])}</p>
            <blockquote>{safe(answer['reason'])}</blockquote>{timing(reply)}
            <details><summary>原始返回 JSON</summary><pre>{safe(raw)}</pre></details>'''
        if settled:
            buttons += self.jump('停稳', settled)
            output += f'<p class="meta">停稳时已转 {settled["progress_deg"]:.1f}°</p>'
        if invalid:
            buttons += self.jump('撤销', invalid)
            output += f'<p class="warn">{safe(invalid["reason"])}</p>'
        return f'''<article class="decision" id="request-{n}">
          <div>{picture(q, f'第 {n} 次真实读图请求', wide=True)}
          <div class="meta">地图 #{q['map_id']}　·　{len(q['candidates'])} 个候选点　·　
          {link(q['_raw_image'], f"车载帧 {q['frame']}")}</div></div>
          <div><header><b class="request">请求 #{n}　/　第 {q['sweep']} 轮 V{q['id']}</b>
          <span class="meta">采图朝向 {q['yaw_deg']:+.1f}°</span></header>
          <div class="actions">{buttons}</div>{output}
          <details><summary>实际发送的任务和地图说明</summary>
          <pre>{safe(q['request']['prompt'])}</pre></details></div>
          </article>'''

    def stage_query(self, q):
        seq = q['seq']
        group = [r for r in self.staging if r['seq']==seq]
        reply = first(group,'reply')
        buttons = self.jump('发送选点请求',q)+self.jump('取得回复',reply)+self.jump('请求失败',first(group,'error'))
        choices = []
        for point in q['candidates']:
            selected = reply and reply['point_id']==point['id']
            choices.append(f"<p>{'✓ ' if selected else ''}P{point['id']}　{xy(point['xy'])}　"
                           f"净空 {point['clearance_m']:.2f} m　带外余量 {point['margin_m']:.2f} m</p>")
        decision = '<p class="warn">未取得有效回复</p>'
        if reply:
            point = reply['_point']
            decision = f'''<h3>选择 P{point['id']}　地图朝向 {reply['yaw_deg']:+.1f}°</h3>
              <p>{xy(point['xy'])}　·　离估计禁停带 {point['margin_m']:.2f} m</p>
              <blockquote>{safe(reply['reason'])}</blockquote>{timing(reply)}'''
            body = (reply.get('response') or {}).get('text','')
            try:
                parsed = json.loads(body)
            except (TypeError,ValueError):
                parsed = None
            if parsed == {k:reply[k] for k in ('point_id','yaw_deg','reason')}:
                decision += f'<details><summary>原始返回 JSON</summary><pre>{safe(body)}</pre></details>'
        prompt = (q.get('request') or {}).get('prompt')
        if prompt:
            decision += f'<details><summary>实际发送的选点任务</summary><pre>{safe(prompt)}</pre></details>'
        return f'''<article class="decision" id="stage-request-{seq}">
          <div>{picture(q,f'第二站第 {seq} 次真实选点输入',wide=True)}
          <p class="meta">地图 #{q['map_id']}　·　相机帧 {q['frame']}　·　禁停带半宽 {q['band']['half_width_m']:.2f} m</p></div>
          <div><b class="request">第二站选点 #{seq}</b><div class="actions">{buttons}</div>{decision}
          <details><summary>本次 {len(choices)} 个候选点</summary>{''.join(choices)}</details></div>
          </article>'''

    def staging_section(self):
        if not self.stops:
            return ''
        evidence = self.reports.get('staging_check')
        proof = ''
        if evidence:
            metrics = evidence['metrics']
            gap = metrics.get('min_staging_gap_m')
            if gap is not None:
                proof = (f'<p class="meta">离线复核　·　观察停车期间，车身与叉车实际扫过区域的最小净距为 {gap:.3f} m。'
                         f'{link(self.folder/"staging_check.json","查看实测报告")}</p>')
        return f'''<section id="staging"><h2>VLM大脑　<span>第二站观察点选择</span></h2>
          <p class="meta">浅橙色是根据本局观测估计的叉车通道。机器人可以穿越，停车观察点选在带外。
          遇到障碍仍需制动。视频地图的紫色箭头标出选定的观察方向，地图 +X 为 0°，逆时针为正。
          选点采用流式回复，推理时仿真暂停。发送和返回可能对应同一仿真帧，分段和耗时按墙钟记录。</p>
          {proof}{''.join(self.stage_query(q) for q in self.stops)}</section>'''

    def bin_query(self,q,events):
        """Show one genuine streamed observation and only the result bound to its frame."""
        seq = q['seq']
        related = [r for r in events if r.get('seq')==seq]
        r = first(related,'reply')
        buttons = self.jump('发送',q)+self.jump('返回',r)+self.jump('请求失败',first(related,'error'))
        body = '<p class="warn">未取得有效回复</p>'
        if r:
            label = '继续环视' if r['action']=='scan' else f"发现线索　·　复看方向 {r['yaw_deg']:+.1f}°"
            if first(related,'rejected'):
                label = '该方向已复看排除，继续环视'
            stack = rejected_stack(r)
            model = r['proposal'] if stack else r
            if stack:
                label = 'VLM大脑建议复看　·　target'
            body = f'''<h3>{label}</h3><p>{safe(model['summary'])}</p>
              <blockquote>{safe(model['reason'])}</blockquote>{timing(r)}'''
            if stack:
                body += (f"<p>RGB-D 测高 {r['height_m']:.2f} m，排除叠箱。</p>"
                         "<p><b>机器人执行 scan，继续原地环视。</b></p>")
            if r['action']=='target':
                basis = {'board':'拼图中的当前视角框与深度','now':'当前视角框与深度','ray':'当前视角框中心射线'}.get(r.get('box_space'))
                if basis:
                    body += f'<p class="meta">复看朝向依据　{basis}</p>'
            raw = (r.get('response') or {}).get('text','')
            try:
                parsed = _response_object({'text':raw})
            except (ValueError,TypeError):
                parsed = None
            if (isinstance(parsed,dict) and parsed.get('action')==model['action']
                    and (not stack or parsed==model)
                    and set(parsed)<= {'action','summary','reason','bbox','yaw_deg','point_id'}):
                body += f'<details><summary>原始返回 JSON</summary><pre>{safe(raw)}</pre></details>'
        prompt = (q.get('request') or {}).get('prompt')
        if prompt:
            body += f'<details><summary>实际发送的任务</summary><pre>{safe(prompt)}</pre></details>'
        return f'''<article class="decision" id="bin-request-{seq}">
          <div>{picture(q,f'第 {seq} 次单箱环视输入',wide=True)}
          <p class="meta">地图 #{q['map_id']}　·　{link(q['_raw_image'],f"原始相机帧 {q['frame']}")}
         　·　采图朝向 {q['yaw_deg']:+.1f}°</p></div>
          <div><b class="request">环视请求 #{seq}　·　视角 {q['id']}　·　累计转角 {q['progress_deg']:.1f}°</b>
          <div class="actions">{buttons}</div>{body}</div></article>'''

    def bin_section(self):
        if not self.bin_stream:
            return ''
        clip = DEST/(self.tag+'_bin_sweep.mp4')
        clip_links = ''
        if clip.is_file() and clip.with_suffix('.json').is_file():
            meta = load(clip.with_suffix('.json'))
            decode = load(DEST/(self.tag+'_decode.json'))
            if (meta['tag']!=self.tag or decode['tag']!=self.tag or not decode['ok']
                    or meta['source_sha256']!=decode['video']['sha256']
                    or meta['sha256']!=digest(clip) or 'bin_sweep' not in meta):
                raise ValueError('第二站环视片段与本局成片不一致')
            clip_links = (f'<div class="actions">{link(clip,"原速环视片段")}'
                          f'{link(clip.with_suffix(".json"),"片段时刻与校验")}</div>')
        sections = []
        for start in self.bin_stream:
            if start['event']!='start':
                continue
            turn = '逆时针' if start['turn_sign']>0 else '顺时针'
            events = [r for r in self.bin_stream if r['sweep']==start['sweep']]
            buttons = ''.join(self.jump(f"{bin_mark(r)}　{r['progress_deg']:.1f}°",r)
                              for r in events if bin_mark(r))
            cards = ''.join(self.bin_query(q,events) for q in events if q['event']=='request')
            seq = start['stage_seq']
            anchor = f'<a href="#stage-request-{seq}">查看选点 #{seq} ↑</a>' if self.stops else ''
            sections.append(f'''<h3>第 {start['sweep']} 轮　·　{turn}　{anchor}</h3>
              <div class="actions">{buttons}</div>{cards}''')
        return f'''<section id="bin-sweeps"><h2>VLM大脑　<span>第二站原地环视找单箱</span></h2>
          <p class="meta">首个视角受阻后，机器人边转动边发送本局地图与当前视角。
          流式回复中的线索用于转向复看，锁定目标需要新的三帧观测。
          复看未确认时继续环视，转满一圈仍未确认才换点。</p>
          {clip_links}{''.join(sections)}</section>'''

    def station(self, step):
        path = self.folder / f'instance_{step}.json'
        title = f'0{step}　{STATIONS[step-1]}'
        confirmed = first(self.events, 'confirmed', step)
        if not path.is_file() or not confirmed:
            if self.close:
                recent = [r for r in self.vision.values() if r['step']==step and r['stage']=='verification'][-3:]
                return f'''<article class="shot"><h3>{title}</h3><p class="meta">无完整停车复核记录</p>
                  {self.ranges(step,recent)}<div class="actions">
                  {''.join(self.jump('复核',r) for r in recent)}</div></article>'''
            return f'<article class="shot"><h3>{title}</h3><p class="meta">无完整停车复核记录</p></article>'
        data = load(path)
        ids = data['rendering_frames']
        frames = [self.vision[f] for f in ids]
        if (data['source_step'] != step or len(ids) != 6 or ids != sorted(set(ids))
                or any(r['step'] != step for r in frames) or
                data['sim_times'] != [r['sim_time'] for r in frames] or
                data['call_ids'] != [r['call_id'] for r in frames] or
                confirmed['sim_time'] != frames[-1]['sim_time']):
            raise ValueError('本局停车记忆与视觉记录不一致')
        view = data['views'][-1]
        crop = self.semantic / f'instance_{ids[-1]}.png'
        if (view['rendering_frame'] != ids[-1] or view['crop'] != crop.name or crop.resolve() != crop
                or sha256(crop.read_bytes()).hexdigest() != view['crop_sha256']):
            raise ValueError('停车复核裁图与原始记录不一致')
        url = safe(os.path.relpath(crop, DEST))
        detail = ''
        if step == 3:
            matches = [c['memory_match'] for r in frames for c in r['candidates']
                       if c.get('reason') == 'ACCEPT' and c.get('memory_match')]
            if len(matches) == 6:
                delta = max(c['distance_m'] for c in matches)
                passed = sum(c['position_ok'] and c['appearance_ok'] for c in matches)
                detail = f'<p class="meta">位置与外观符合 {passed} / 6　·　最大表面位置差 {delta:.3f} m</p>'
        buttons = ''.join(self.jump(f'{"初识" if i<3 else "复核"} {i%3+1}', r) for i,r in enumerate(frames))
        return f'''<article class="shot"><h3>{title}</h3>
          <a href="{url}" target="_blank" rel="noopener">
          <img loading="lazy" src="{url}" alt="{title}的末次停车复核裁图"></a>
          <div class="meta">末帧 #{ids[-1]}　·　{link(path,'实例证据')}</div>{detail}{self.ranges(step,frames[-3:])}
          <div class="actions">{buttons}</div></article>'''

    def memory(self):
        start = first(self.events, 'confirmed', 1)
        end = first(self.events, 'confirmed', 3)
        direct = first(self.events, 'direct_revisit')
        plans = [p for p in self.paths if p['step'] == 3]
        # 获取实际被接受的导航目标，不将记忆中的期望点或物体表面点当成规划结果。
        origin = start and start['pose'][:2]
        final = end and end['pose'][:2]
        goal = plans[-1]['goal'] if plans else None
        labels = [('首站实际停车', origin, start), ('第三站导航目标', goal, plans[-1] if plans else None),
                  ('第三站实际停稳', final, end)]
        cards = ''.join(f'<div><p>{title}</p><b>{xy(p)}</b>{self.jump("定位", event)}</div>'
                        for title, p, event in labels)
        details = ['坐标取自本局 SLAM，目标取第三站最后一次已接受的导航请求。']
        if direct:
            details.append(f"调用首站复核帧 #{direct['source_frame']}。")
        if origin and goal:
            details.append(f'导航目标距首站停车位 {math.dist(origin, goal):.3f} m。')
        if origin and final:
            details.append(f'两次实际停车相距 {math.dist(origin, final):.3f} m。')
        if self.close:
            details.append(f'每站三个新帧的 RGB-D 水平测距均须在 {LOW:.2f}–{HIGH:.2f} m 内。'
                           '第一行测距取车体中心至目标估计可见表面，第二行取车体中心至目标物理包络，由独立评分计算。')
        return f'''<section><h2>本局停车记忆与三站复核</h2>
        <div class="coords">{cards}</div><p class="meta">{''.join(details)}</p>
        <div class="shots">{''.join(self.station(step) for step in range(1,4))}</div></section>'''

    def page(self):
        queries = ''.join(self.query(q) for q in self.queries)
        queries_link = f'<a href="#evidence">查看 {len(self.queries)} 次增量请求 ↓</a>'
        counts = ''
        if self.stops:
            inc, stage = len(self.queries), len(self.stops)
            queries_link = (f'<a href="#evidence">首站增量读图 {inc} 次 ↓</a>'
                            f'<a href="#staging">二站选点 {stage} 次 ↓</a>')
            counts = (f'<p>共请求 {inc+stage+self.sync_count} 次　·　首站增量读图 {inc} 次　·　'
                      f'第二站选点 {stage} 次　·　同步请求 {self.sync_count} 次</p>')
        if self.bin_stream:
            inc, stage = len(self.queries), len(self.stops)
            queries_link += f'<a href="#bin-sweeps">二站环视 {self.bin_count} 次 ↓</a>'
            counts = (f'<p>共请求 {inc+stage+self.bin_count+self.sync_count} 次　·　首站增量读图 {inc} 次　·　'
                      f'第二站选点 {stage} 次　·　第二站环视 {self.bin_count} 次　·　同步请求 {self.sync_count} 次</p>')
        close_note = (f'<p class="stop-limit">停车复核上限 {HIGH:.2f} m　·　'
                      f'每站连续三帧均须在 {LOW:.2f}–{HIGH:.2f} m 内</p>') if self.close else ''
        traffic_link = '<a href="#traffic">复查机器人让行与叉车驻留 ↓</a>' if self.close else ''
        if self.oneway is not None:
            speed = self.oneway.get('truck_speed_mps')
            setting = f'，设定 {speed:.2f} m/s' if speed is not None else ''
            close_note = (f'<p class="stop-limit">叉车单程 A→B{setting}，抵达后不折返　·　'
                          f'每站连续三帧停车测距均须在 {LOW:.2f}–{HIGH:.2f} m 内</p>')
            traffic_link = '<a href="#traffic">复查让行与单程交会 ↓</a>'
        return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
          <meta name="viewport" content="width=device-width, initial-scale=1">
          <meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' file:; media-src 'self' file:; base-uri 'none'">
          <title>JetBot · {self.title}</title>
          <style>{CSS}{EXTRA}{CLOSE_STYLE if self.close else ''}</style></head><body><main>
          {self.reports_panel()}{close_note}
          <div class="stage" id="stage"><div>
          <video controls preload="metadata" playsinline src="{self.tag}.mp4" aria-label="本局同步实测视频"></video>
          <div class="videofoot"><span id="position" aria-live="polite">选择事件可跳转到对应画面</span>
          <label><input id="autoplay" type="checkbox"> 跳转后继续播放</label></div>
          <nav class="quick">{queries_link}
          <a href="#memory">核对停车位置与视觉证据 ↓</a>{traffic_link}</nav>
          </div><aside>{self.menu()}</aside></div>
          <section id="evidence"><h2>{'VLM大脑' if self.close else 'VLM 大脑'}　<span>增量读图</span></h2>
          {counts}<p class="meta">点击拼图可查看实际输入。按钮标注仿真时间，定位到事件发生后首个录像帧。推理耗时采用墙钟时间。相机朝向以本局地图 +X 为 0°，逆时针为正。</p>
          {queries or '<p>本局没有增量读图请求。</p>'}</section>
          {self.staging_section()}{self.bin_section()}<div id="memory">{self.memory()}</div>{self.traffic() if self.close else ''}
          <footer>{self.tag}</footer></main><script>{JS}</script></body></html>'''


EXTRA = """
.status{padding:4px 12px;font-size:14px;border-radius:20px}
.pass{color:var(--teal);background:#e7f8f2}
.warn,.failure{color:#9d3821;background:#fff2ec}
.failure{margin:-8px 0 22px;padding:14px 18px;border-radius:10px;overflow-wrap:anywhere}
.pending{color:#81540f;background:#fff6e0}
.quick,.decision,.decision h3,.shot img{margin-top:16px}
.request{color:var(--blue)}.decision h3{margin-bottom:6px}
.decision .meta{margin:7px 0}.decision>div{min-width:0;overflow-wrap:anywhere}
#memory{border-top:1px solid var(--line);padding-top:22px}
.coords,.shots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:16px}
.coords>div{background:#f2f7fc;border-radius:12px;padding:14px 18px}
.coords p{color:var(--secondary);font-size:15px}
.coords b{font-size:clamp(17px,1.5vw,23px);display:block;font-variant-numeric:tabular-nums;margin:4px 0}
.coords button{background:white}.shot{padding:16px}
.shot img{height:196px;object-fit:contain;background:#f4f8fc}
.shot .actions{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
.shot .actions button{font-size:13px}
@media(max-width:960px){.coords,.shots{grid-template-columns:1fr}}
"""

CLOSE_STYLE = """
.stop-limit{margin:0 0 15px;color:var(--blue);font-weight:600}
.ranges{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px;
 font-variant-numeric:tabular-nums;font-size:14px;margin:14px 0;text-align:center}
.ranges div{display:grid;gap:5px;align-items:center}
.ranges b{border-radius:5px;padding:4px 0}
.ranges span{color:var(--secondary);font-size:13px}
#traffic{margin-top:28px;padding-top:22px;border-top:1px solid var(--line)}
.sensor-list{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));margin:18px 0 24px;gap:12px}
.sensor{display:flex;gap:15px;align-items:center;border:1px solid var(--line);padding:12px;border-radius:10px}
.sensor button{flex:none}.sensor .meta{margin:4px 0 0}
@media(max-width:1100px){.sensor-list{grid-template-columns:1fr}}
@media(max-width:590px){.sensor{align-items:flex-start;flex-direction:column}.ranges{font-size:12px}.ranges span{font-size:11px}}
"""


def generate(tag):
    if not TAG.fullmatch(tag):
        raise ValueError('需要有效的本局增量读图标签')
    dest = DEST / (tag + '.html')
    if dest.exists() or dest.is_symlink():
        raise FileExistsError('保留已生成的增量复盘页')
    movie = DEST / (tag + '.mp4')
    folder = RUNS / tag
    if not movie.is_file() or movie.resolve() != movie or folder.resolve() != folder:
        raise ValueError('本局录像或运行目录无效')
    content = IncrementalGallery(folder).page()
    with TemporaryDirectory(dir=DEST) as tmp:
        page = Path(tmp) / dest.name
        page.write_text(content, encoding='utf-8')
        dest.hardlink_to(page)
    print(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    generate(parser.parse_args().tag)
