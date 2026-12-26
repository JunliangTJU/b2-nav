"""Cut a real-time clip of a confirmed crossing or an independent bin search."""
import argparse
from bisect import bisect_left, bisect_right
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / '.runtime/media/bin'
STAGES = (('entry_s','进入交汇区'),('axis_crossing_s','越过中线'),('exit_s','完全驶出'))
EPS = 1.e-6
ENCOUNTER_TAG = re.compile(r'inc_(?:shuttle|oneway)_[0-9]{8}_[0-9]{6}_[0-9]{6}')


def oneway_report(folder, info):
    """Use the run's recorded mode and speed. Never infer a pass from the label."""
    if not folder.name.startswith('inc_oneway_'):
        return None
    args = info['args']
    if (info['tag'] != folder.name or not args.get('incremental') or not args.get('close_stop')
            or args.get('shuttle') or args.get('moving_pass')):
        raise ValueError('单程叉车标签与实跑配置不符')
    path = folder/'encounter.json'
    report = json.loads(path.read_text()) if path.is_file() else {'tag':folder.name}
    if report['tag'] != folder.name or 'moving_pass' in report:
        raise ValueError('单程交会报告与录像不符')
    report.setdefault('truck_speed_mps', info.get('forklift',{}).get('speed_mps'))
    return report


class PassageTrace:
    """Read-only presentation of the offline crossing audit and 60 Hz motion."""
    def __init__(self, folder, report=None, world=None):
        if report is None:
            path = folder/'encounter.json'
            report = json.loads(path.read_text()) if path.is_file() else {'tag':folder.name}
        if report['tag'] != folder.name:
            raise ValueError('交会报告与录像标签不一致')
        self.data = report.get('moving_pass') or {}
        if world is None:
            with (folder/'evaluation.jsonl').open() as src:
                world = [json.loads(line) for line in src if line.strip()]
        self.times = [row['sim_time'] for row in world]
        with (folder/'ticks.jsonl').open() as src:
            stamps = [json.loads(line)['sim_time'] for line in src if line.strip()]
        if (not self.times or self.times != stamps or
                any(abs(b-a-1/60)>EPS for a,b in zip(stamps,stamps[1:]))):
            raise ValueError('交会物理采样与控制时钟不一致')
        self.speed = [(0.,0.)]
        for a,b in zip(world,world[1:]):
            dt = b['sim_time']-a['sim_time']
            self.speed.append(tuple(math.dist(a[k][:2],b[k][:2])/dt for k in ('position','truck')))
        self.indices = {}
        for key,_ in STAGES:
            t = self.data.get(key)
            if t is None:
                continue
            i = bisect_right(self.times,t+EPS)-1
            if i<1 or abs(self.times[i]-t)>EPS:
                raise ValueError('交会时刻不在本局物理采样内')
            self.indices[key] = i
        self.confirmed = self._confirmed()

    def _confirmed(self):
        if (self.data.get('passed') is not True or len(self.indices)!=3 or
                not all(self.data.get('checks',{}).values())):
            return False
        entry, axis, end = self.indices.values()
        if not entry < axis < end:
            return False
        # The speed at each labeled instant uses only that tick and its predecessor.
        speeds = [s[1] for s in self.speed[entry:end+1]]
        if not all(math.isfinite(v) and v>EPS for v in speeds):
            return False
        for k,actual in (('truck_min_speed_mps',min(speeds)),('truck_max_speed_mps',max(speeds))):
            if not math.isclose(self.data.get(k,math.nan),actual,abs_tol=EPS):
                return False
        for i,key in zip((entry,axis,end),('robot_entry_speed_mps','robot_axis_speed_mps','robot_exit_speed_mps')):
            actual = self.speed[i][0]
            if not (actual>EPS and math.isclose(self.data.get(key,math.nan),actual,abs_tol=EPS)):
                return False
        return True

    def at(self,t):
        i = bisect_right(self.times,t+EPS)-1
        if i<0:
            return None
        return self.speed[i]

    def phase(self,t):
        """Never label success before the robot has fully cleared the far edge."""
        if 'entry_s' not in self.indices or t+EPS < self.data['entry_s']:
            return None
        if 'exit_s' in self.indices and t+EPS >= self.data['exit_s']:
            return 'exit_s' if t <= self.data['exit_s']+2+EPS else None
        return 'axis_crossing_s' if 'axis_crossing_s' in self.indices and t+EPS >= self.data['axis_crossing_s'] else 'entry_s'


def clip_bounds(report, times, *, moving=None):
    measured = report.get('moving_pass') or {}
    single = report.get('oneway')
    if report.get('tag','').startswith('inc_oneway_') and not single:
        return None
    if single is not None and single.get('passed') is not True:
        return None
    if moving is None:
        moving = 'moving_pass' in report
    if moving and measured.get('passed') is not True:
        return None
    for e in report['encounters']:
        passage = e.get('passage', {})
        if not (e['step'] == 2 and e.get('stationary') and e.get('resumed_motion')
                and e['zero_commands_throughout'] and passage.get('passed')
                and report.get('truck_trigger_s') is not None and e['brake_s'] >= report['truck_trigger_s']):
            continue
        if single is not None and (e['brake_s'] != single.get('brake_s')
                or any(key not in single or passage.get(key) != single[key] for key,_ in STAGES)):
            continue
        if moving:
            if (e['brake_s']!=measured.get('brake_s') or
                    any(key not in measured or passage.get(key)!=measured[key] for key,_ in STAGES)):
                continue
            start = e['brake_s'] - 3
        else:
            start = min(report['truck_trigger_s'] - 1, e['brake_s'] - 4)
        end = passage['exit_s'] + 2
        return bisect_left(times,start), bisect_left(times,end), e
    return None


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def passage_window(passage, times):
    # Show the start of actual movement without replaying the entire brake
    # interval, and include the seconds after clearing the lane.
    return (bisect_left(times,passage['resume_s']-1.),
            bisect_left(times,passage['exit_s']+10.))


def render(tag, *, pass_only=False, bin_only=False):
    folder = ROOT / 'outputs/runs/slam' / tag
    videos = ROOT / 'outputs/videos'
    report = json.loads((folder/'encounter.json').read_text())
    info = json.loads((folder/'result.json').read_text())
    single = oneway_report(folder, info)
    moving = info.get('args',{}).get('moving_pass') is True
    times = [json.loads(line)['sim_time'] for line in (folder/'frames.jsonl').read_text().splitlines()]
    if moving and not PassageTrace(folder,report).confirmed:
        print('未证实叉车持续运动期间完成穿越，保留全程录像。')
        return
    bounds = clip_bounds(report,times,moving=moving)
    if not bounds and not bin_only:
        print('本局无完整的停车让行和横穿记录，保留全程录像。')
        return
    i, j, e = bounds or (0, len(times), None)
    staging = None
    if single is not None and (folder/'staging_check.json').is_file():
        check = json.loads((folder/'staging_check.json').read_text())
        requests = [json.loads(line) for line in (folder/'staging.jsonl').read_text().splitlines()]
        if check['ok'] and check['tag']==tag and requests:
            # Keep the entire decision, crossing, turn and observation in the same excerpt.
            staging = check['metrics']['search_arrivals']
            i = min(i,bisect_left(times,requests[0]['sim_time']-1.5))
            j = max(j,bisect_left(times,staging[-1]['departure_s']+1.5))
    if pass_only:
        if not moving:
            raise ValueError('运动穿越短片仅适用于移动交会模式')
        i,j = passage_window(report['moving_pass'],times)
    if bin_only:
        if pass_only or not staging:
            print('未核实第二站观察点，保留原始录像。')
            return
        turns=[json.loads(row) for row in (folder/'bin_sweep.jsonl').read_text().splitlines()]
        if not any(q['event']=='start' for q in turns):
            return
        i=bisect_left(times,staging[0]['arrival_s']-1.)
        j=bisect_left(times,staging[-1]['departure_s']+2.)
    movie = videos / (tag+'.mp4')
    audit = json.loads((videos/(tag+'_decode.json')).read_text())
    video = audit['video']
    fps = video['fps']
    if (report['tag'] != tag or audit['tag'] != tag or not audit['ok']
        or digest(movie) != video['sha256'] or len(times) != video['frames']
        or any(abs(t-times[0]-k/fps)>1.e-5 for k,t in enumerate(times))):
        raise ValueError('全片校验或时间轴不一致')
    dest = videos / (tag+('_bin_sweep.mp4' if bin_only else '_pass.mp4' if pass_only else '_encounter.mp4'))
    manifest = dest.with_suffix('.json')
    with TemporaryDirectory(dir=videos) as tmp:
        clip = Path(tmp)/dest.name
        subprocess.run([BIN/'ffmpeg','-v','error','-xerror','-n','-ss',f'{i/fps:.9f}',
                        '-i',movie,'-frames:v',str(j-i),'-an','-c:v','libx264','-crf','16',
                        '-threads','6','-preset','veryfast','-pix_fmt','yuv420p',
                        '-movflags','+faststart',clip],check=True)
        stream = json.loads(subprocess.check_output([BIN/'ffprobe','-v','error','-count_frames',
            '-show_entries','stream=nb_read_frames,width,height,duration','-of','json',clip]))['streams'][0]
        if (int(stream['nb_read_frames']) != j-i or abs(float(stream['duration'])-(j-i)/fps)>.001
            or any(stream[key]!=video[key] for key in ('width','height'))):
            raise ValueError('交会片段时长、画幅或解码帧数不符')
        stats = dict(tag=tag, source_sha256=video['sha256'], sha256=digest(clip),
                     first_frame=i, frames=j-i, fps=fps, first_sim_s=times[i], last_sim_s=times[j-1])
        if not bin_only:
            stats.update(brake_s=e['brake_s'], resume_s=e['resume_s'], passage=e['passage'])
        if moving and not bin_only:
            stats['moving_pass']=report['moving_pass']
        if single is not None and not bin_only:
            stats.update(oneway=single['oneway'],truck_speed_mps=single['truck_speed_mps'])
        if staging:
            stats['search_arrivals']=staging
        if bin_only:
            stats['bin_sweep']=[dict(event=r['event'],sim_time=r['sim_time'],progress_deg=r['progress_deg'])
                                for r in turns if r['event'] not in ('request','reply')]
        meta = Path(tmp)/manifest.name
        meta.write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n')
        if dest.exists() or manifest.exists():
            raise FileExistsError('保留已有交会片段')
        dest.hardlink_to(clip)
        manifest.hardlink_to(meta)
        print(dest)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--pass-only',action='store_true')
    group.add_argument('--bin-only',action='store_true')
    args = p.parse_args()
    if not ENCOUNTER_TAG.fullmatch(args.tag):
        p.error('请输入 Demo 1 单程或往复叉车标签')
    render(args.tag,pass_only=args.pass_only,bin_only=args.bin_only)
