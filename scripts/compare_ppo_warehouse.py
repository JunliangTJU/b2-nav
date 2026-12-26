#!/usr/bin/env python3
"""Compare recorded V1/V2 warehouse runs without modifying policies or results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def switches(values, threshold=.3):
    signs=np.sign(np.asarray(values)[np.abs(values)>threshold])
    return int(np.sum(signs[1:]*signs[:-1]<0))


def summarize(tag):
    folder=ROOT/'outputs/runs/navigation'
    result=json.loads((folder/(tag+'.json')).read_text())
    trace=folder/(tag+'_ppo.jsonl')
    rows=[json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
    summary=dict(tag=tag,success=result.get('ok',False),reason=result.get('reason'),
                 goal=result.get('goal_odom'),goal_error_m=result.get('final_err_m'),
                 controller=result.get('ppo'),stop_check=result.get('stop_check'),
                 task_state=result.get('task_status'),driving_samples=len(rows))
    if not rows:return summary,None
    t=np.array([r['sim_time'] for r in rows]);cmd=np.array([r['command'] for r in rows])
    requested=np.array([r.get('requested_command',r['command']) for r in rows])
    pose=np.array([r['pose'] for r in rows]);velocity=np.array([r['velocity'] for r in rows])
    dt=np.diff(t);valid=(dt>1e-6)&(dt<.15)
    def accel(values):return np.abs(np.diff(values)[valid]/dt[valid])
    angular=accel(cmd[:,1]);desired=accel(requested[:,1])
    summary.update(driving_seconds=float(t[-1]-t[0]),
                   executed_sign_changes=switches(cmd[:,1]),requested_sign_changes=switches(requested[:,1]),
                   mean_abs_yaw_accel=float(angular.mean()) if len(angular) else None,
                   max_abs_yaw_accel=float(angular.max()) if len(angular) else None,
                   requested_mean_abs_yaw_accel=float(desired.mean()) if len(desired) else None,
                   mean_linear_command=float(cmd[:,0].mean()),mean_abs_yaw_command=float(np.abs(cmd[:,1]).mean()),
                   measured_mean_abs_yaw_rate=float(np.abs(velocity[:,1]).mean()),
                   yaw_limit_fraction=float((np.abs(cmd[:,1])>=1.49).mean()),
                   path_length_m=float(np.linalg.norm(np.diff(pose[:,:2],axis=0),axis=-1).sum()),
                   discontinuous_pairs_excluded=int((~valid).sum()))
    return summary,dict(time=t-t[0],command=cmd,requested=requested,pose=pose)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v2-prefix',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    report={'scope':'Selected same-scene language tasks, not a statistical benchmark. VLM-derived goals may differ. Driving traces exclude terminal heading/stop phases; acceleration values refer to commands, not physical guarantees. Sign changes retain direction across the +/-0.3 rad/s deadzone.','cases':{}}
    fig,axes=plt.subplots(2,3,figsize=(16,9),constrained_layout=True)
    for row,case in enumerate(['pallet','dolly']):
        baseline=f'ppo_warehouse_20261130_{case}_v2'
        latest=f'{a.v2_prefix}_{case}'
        before,b=summarize(baseline);after,n=summarize(latest)
        report['cases'][case]={'v1':before,'v2':after}
        for label,data,color in [('V1',b,'C1'),('V2',n,'C0')]:
            if data is None:continue
            axes[row,0].plot(data['time'],data['command'][:,1],label=label,color=color,linewidth=1)
            axes[row,1].plot(data['time'],data['command'][:,0],label=label,color=color,linewidth=1)
            axes[row,2].plot(data['pose'][:,0],data['pose'][:,1],label=label,color=color)
            if label=='V2':
                axes[row,0].plot(data['time'],data['requested'][:,1],label='V2 requested',
                                  color=color,alpha=.35,linestyle='--',linewidth=.8)
        axes[row,0].set(title=case+' / executed yaw rate',xlabel='Driving time (s)',ylabel='rad/s')
        axes[row,1].set(title=case+' / executed forward speed',xlabel='Driving time (s)',ylabel='m/s')
        axes[row,2].set(title=case+' / wheel-odometry path',xlabel='Map x (m)',ylabel='Map y (m)',aspect='equal')
        for axis in axes[row]:axis.grid(alpha=.2);axis.legend()
    fig.suptitle('Warehouse PPO: original V1 vs trained V2 (same scenes and instructions)')
    fig.savefig(a.output/'v1_v2_comparison.png',dpi=160);plt.close(fig)
    (a.output/'comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report['cases'],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
