"""Check a dual navigation run against the original static run in leg-relative time."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.forklift_crossing import footprint_gap


def analyze(path, baseline):
    record = json.loads(path.read_text())
    ref = json.loads(baseline.read_text())
    data = record['forklift_crossing']
    config = record['scene_config_snapshot']['forklift_crossing']
    step = config['trigger_step']-1
    base = ref['brain']['steps'][step]
    assert not ref['obstacles_enabled'] and base['state'] == 'SUCCEEDED'
    sample = np.array(data['samples'], dtype=float)
    assert len(sample) and np.isfinite(sample).all() and (np.diff(sample[:,0]) > 0).all()
    t, x, y, yaw, fx, fy, gap, v, w = sample.T
    dx,dy = np.subtract(config['waypoints'][1], config['waypoints'][0])
    angle = np.arctan2(dy, dx)
    def distance(px, py):
        return np.array([footprint_gap((a,b), (c,d,angle), *config['size'][:2], radius=data['robot_radius_m'])
                         for a,b,c,d in zip(px,py,fx,fy)])
    np.testing.assert_allclose(distance(x,y),gap,atol=1e-5)
    bt,bx,by,_ = np.array(base['trajectory_samples']).T
    bt -= base['execution']['started_sim_time']
    base_gap = distance(np.interp(t,bt,bx),np.interp(t,bt,by))
    base_gap[(t<bt[0])|(t>bt[-1])] = np.nan
    overlap = t[base_gap<=0]
    at = int(np.argmin(gap))
    crossing = (t >= config['initial_delay_s']) & (t <= data['end_time']-data['start_time'])
    i = int(np.flatnonzero(by >= fy[0])[0])
    base_lane_time = float(np.interp(fy[0], by[max(i-1,0):i+1], bt[max(i-1,0):i+1]))
    summary = dict(run=path.stem, baseline=baseline.stem, nav_ok=record.get('task_status')=='SUCCEEDED',
                   original_path_overlap_s=[float(overlap[0]),float(overlap[-1])] if len(overlap) else None,
                   original_path_min_gap_m=float(np.nanmin(base_gap)),
                   gap_m=float(gap[at]), time_of_min_s=float(t[at]), robot_xy_m=[x[at],y[at]],
                   forklift_xy_m=[fx[at],fy[at]], contact_reports=data['contact_reports'],
                   finished_crossing=data['finished_crossing'], passed=data.get('passed',False),
                   speed_at_min_gap_m_s=v[at], min_speed_during_crossing_m_s=float(v[crossing].min()),
                   lane_reached_s=float(t[y>=fy[0]][0]) if np.any(y>=fy[0]) else None,
                   baseline_lane_reached_s=base_lane_time, first_contact_s=data.get('first_contact_elapsed_s'))
    trace = path.with_name(path.stem + '_ppo.jsonl')
    if trace.exists() and record['ppo'].get('adaptation'):
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        threshold = record['ppo']['adaptation']['yield_confidence']
        active = [r for r in rows if r['sim_time'] >= data['start_time'] and
                  r.get('yield_active', r['yield_probability'] >= threshold)]
        if active:
            start = active[0]['sim_time'] - data['start_time']
            stop = np.flatnonzero((t >= start) & (v <= .001))
            summary['first_yield_s'] = start
            if len(stop):
                z = stop[0]
                resume = np.flatnonzero((t > t[z]) & (v > .001))
                if len(resume):
                    end = resume[0]
                    drift = np.hypot(x[z:end]-x[z], y[z:end]-y[z])
                    summary.update(first_zero_command_s=t[z], next_motion_command_s=t[end],
                        zero_command_duration_s=t[end]-t[z], max_translation_during_stop_m=float(drift.max()))
    dest = path.with_name(path.stem+'_crossing')
    dest.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                         'axes.spines.right':False,'axes.spines.top':False,'axes.unicode_minus':False})
    fig,axes = plt.subplots(2,1,figsize=(10,5.6),dpi=160,sharex=True,layout='constrained')
    fig.suptitle('横穿叉车  /  第二段行驶过程',fontsize=15)
    a,b = axes
    a.plot(t,base_gap,'--',color='#bd6731',label='沿用上次静态场景里程计轨迹（估算）')
    a.plot(t,gap,color='#126f83',linewidth=2,label='本次外包络净距（仿真位姿）')
    a.axhline(0,color='#a53846',linewidth=1)
    a.scatter(t[at],gap[at],c='#126f83',zorder=4)
    a.annotate(f'{gap[at]:.3f} m',(t[at],gap[at]),xytext=(10,12),textcoords='offset points')
    a.set_ylabel('轮廓间距 (m)')
    a.legend(frameon=False,fontsize=9)
    b.plot(t,v,color='#136789',lw=2,label='JetBot 执行线速度指令')
    b.axvspan(config['initial_delay_s'],data['end_time']-data['start_time'],color='#f6d18a',alpha=.32,label='叉车移动期间')
    b.set_ylabel('线速度指令 (m/s)')
    b.set_xlabel('前往蓝色运输小车，出发后时间 (s)')
    b.legend(frameon=False,fontsize=9)
    for ax in axes:
        ax.grid(alpha=.18)
        ax.set_xlim(0, min(t[-1], max(t[at]+4,bt[-1]+2, (summary['lane_reached_s'] or 0)+2)))
    fig.savefig(dest.with_suffix('.png'))
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result',type=Path)
    parser.add_argument('--baseline',type=Path,default=ROOT/'outputs/runs/navigation/api_v3_2700_20261222_115941_97235.json')
    args=parser.parse_args()
    analyze(args.result,args.baseline)
