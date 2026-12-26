#!/usr/bin/env python3
"""Run the missing purple-box and active-search videos with PPO V1 and V2.

Launch this supervisor detached for long runs; each owned language task cleans
up its own model and simulator processes. No user processes are terminated.
"""
import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.verify_vlm_sim_coexistence import terminate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--job',choices=['v1_bin','v2_bin','v1_search','v2_search'])
    args=parser.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'summary.json').exists():raise FileExistsError('Use a fresh output directory')
    jobs=[(version,case) for case in ['bin','search'] for version in [1,2]]
    results=[];current=None
    def write(status,entry=None):
        data=dict(status=status,supervisor_pid=__import__('os').getpid(),current=entry,cases=results)
        temporary=output/'summary.json.tmp';temporary.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
        temporary.replace(output/'summary.json')
    def stop(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        for version,case in jobs:
            job=f'v{version}_{case}'
            if args.job and args.job!=job:continue
            tag=f'{args.prefix}_{job}'
            result=ROOT/'outputs/runs/navigation'/f'{tag}.json'
            if result.exists():raise FileExistsError(tag)
            policy='outputs/training/jetbot_ppo/'+('jetbot_16g_run01' if version==1 else 'jetbot_16g_v2_run01')+'/exported/policy.pt'
            instruction='去地面上单独放置的矮紫色塑料箱旁停下' if case=='bin' else '找到蓝色运输小车并靠近停下'
            scene='configs/scenes/demos/warehouse_complex_bins.yaml' if case=='bin' else 'configs/scenes/warehouse_search.yaml'
            map_file='outputs/maps/warehouse_complex.yaml' if case=='bin' else 'outputs/maps/warehouse_search.yaml'
            video=output/f'{job}.mp4'
            command=[sys.executable,str(ROOT/'scripts/run_language_navigation.py'),
                     '--controller','ppo','--ppo-policy',policy,'--instruction',instruction,
                     '--scene-config',scene,'--map',map_file,'--tag',tag,'--record',str(video)]
            if case=='search':command.append('--active-search')
            entry=dict(job=job,version=version,case=case,tag=tag,command=command,video=str(video),result=str(result))
            began=time.monotonic();deadline=began+(1450 if case=='search' else 780)
            print('START',json.dumps(entry,ensure_ascii=False),flush=True)
            with (output/f'{job}.log').open('w') as log:
                current=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                entry['pid']=current.pid
                while current.poll() is None and time.monotonic()<deadline:
                    write('running',dict(entry,wall_seconds=time.monotonic()-began))
                    try:current.wait(timeout=10)
                    except subprocess.TimeoutExpired:pass
                if current.poll() is None:
                    terminate(current);entry['supervisor_timeout']=True
                entry['exit_code']=current.returncode
            current=None
            data=json.loads(result.read_text()) if result.exists() else {}
            entry.update(wall_seconds=time.monotonic()-began,ok=bool(data.get('ok')),
                         reason=data.get('reason') or (data.get('semantic_task') or {}).get('reason'))
            results.append(entry);write('running')
            print('DONE',json.dumps(entry,ensure_ascii=False),flush=True)
        write('completed' if results and all(r['ok'] for r in results) else 'completed_with_failures')
    finally:
        if current is not None:terminate(current)
    return 0 if results and all(r['ok'] for r in results) else 1


if __name__=='__main__':sys.exit(main())
