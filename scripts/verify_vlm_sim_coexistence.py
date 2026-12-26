#!/usr/bin/env python3
"""启动两个隔离进程，采集整卡显存与仿真步进，验证实时截图的本地 VLM 推理。"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlm.client import request, parse_grounding


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def wait_for(callback, processes, timeout=180):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if any(p.poll() is not None for p in processes):
            raise RuntimeError('测试进程提前退出，请查 sim.log / vlm.log')
        try:
            result = callback()
            if result:
                return result
        except (OSError, ValueError):
            pass
        time.sleep(0.25)
    raise TimeoutError('等待测试组件超时')


def terminate(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def rate(a, b):
    dt = b['wall_monotonic'] - a['wall_monotonic']
    return {'wall_seconds': dt, 'step_hz': (b['steps'] - a['steps']) / dt,
            'real_time_factor': (b['sim_time'] - a['sim_time']) / dt,
            'rendering_frame_delta': b['rendering_frame'] - a['rendering_frame'],
            'lidar_frame_delta': b['lidar_rendering_frame'] - a['lidar_rendering_frame']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', default=None)
    parser.add_argument('--port', type=int, default=8008)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('端口必须在 1..65535')
    try:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(('127.0.0.1', args.port))
    except OSError as exc:
        parser.error(f'本地端口不可用，请换 --port：{exc}')
    run_dir = ROOT / 'outputs/runs/vlm' / (args.tag or ('coexistence_' + uuid.uuid4().hex[:8]))
    run_dir.mkdir(parents=True, exist_ok=False)
    result = {'ok': False, 'run_dir': str(run_dir), 'cases': [],
              'scope': 'stationary robot, RGB-D and RTX lidar; no Nav2 or robot actuation',
              'gpu_sampling_interval_s': 0.5}
    samples, phase = [], {'value': 'startup'}
    stop_sampling = threading.Event()

    def sample():
        while not stop_sampling.is_set():
            query = subprocess.run(['nvidia-smi', '--query-gpu=memory.total,memory.used,memory.free',
                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
            if query.returncode == 0:
                total, used, free = map(float, query.stdout.strip().splitlines()[0].split(','))
                samples.append({'wall_monotonic': time.monotonic(), 'phase': phase['value'],
                                'total_mib': total, 'used_mib': used, 'free_mib': free})
            stop_sampling.wait(0.5)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    endpoint = f'http://127.0.0.1:{args.port}'
    try:
        with ExitStack() as resources:
            sim_log = resources.enter_context((run_dir / 'sim.log').open('w'))
            sim = subprocess.Popen([str(ROOT / 'scripts/isaac_python.sh'), str(ROOT / 'scripts/vlm_sim_worker.py'),
                '--run-dir', str(run_dir)], cwd=ROOT, stdout=sim_log, stderr=subprocess.STDOUT,
                start_new_session=True)
            resources.callback(terminate, sim)
            status_path = run_dir / 'sim_status.json'
            def ready_sim():
                state = read_json(status_path)
                return state if state and state['ready'] else None
            first = wait_for(ready_sim, [sim])
            phase['value'] = 'simulation_baseline'
            time.sleep(5)
            baseline = wait_for(ready_sim, [sim])
            result['simulation_baseline'] = rate(first, baseline)
            print('SIM_BASELINE', result['simulation_baseline'], flush=True)
            phase['value'] = 'model_load'
            model_env = dict(os.environ)
            for key in ('PYTHONPATH', 'PYTHONHOME'):
                model_env.pop(key, None)
            model_env.update(PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
            vlm_log = resources.enter_context((run_dir / 'vlm.log').open('w'))
            vlm = subprocess.Popen([str(ROOT / '.venv-vlm/bin/python'), str(ROOT / 'scripts/serve_qwen_vlm.py'),
                '--port', str(args.port)], cwd=ROOT, env=model_env, stdout=vlm_log,
                stderr=subprocess.STDOUT, start_new_session=True)
            resources.callback(terminate, vlm)
            result['service'] = wait_for(lambda: request(endpoint, '/health', timeout=1), [sim, vlm])
            phase['value'] = 'concurrent_inference'
            nonce = uuid.uuid4().hex[:8]
            temp = run_dir / 'capture_request.tmp'
            temp.write_text(json.dumps({'nonce': nonce}))
            temp.replace(run_dir / 'capture_request.json')
            def captured():
                response = read_json(run_dir / 'capture_response.json')
                return response if response and response['nonce'] == nonce else None
            capture = wait_for(captured, [sim, vlm], timeout=20)
            result['capture'] = capture
            prompts = [('describe', '请识别图中地面上颜色鲜明的箱体。只输出JSON，格式：{"objects":[{"color":"颜色中文","position":"左/中/右"}]}。不要把货架算作目标。')]
            for name, chinese in [('red', '红色'), ('blue', '蓝色'), ('green', '绿色'), ('missing_yellow', '黄色')]:
                prompts.append((name, f'找出图中地面上的{chinese}箱体。只输出JSON：{{"found":true,"bbox":[x1,y1,x2,y2]}}。bbox是左上角到右下角，坐标归一化为0到1000。没有目标则输出{{"found":false,"bbox":null}}。不要猜测不可见的目标。'))
            for name, prompt in prompts:
                before = wait_for(ready_sim, [sim, vlm])
                answer = request(endpoint, '/infer', {'image_path': capture['image_path'],
                                                     'prompt': prompt}, timeout=120)
                finished = time.monotonic()
                after = wait_for(lambda: (s if (s := ready_sim()) and s['wall_monotonic'] >= finished else None), [sim, vlm], timeout=10)
                case = {'name': name, 'response': answer, 'simulation_progress': rate(before, after),
                        'before': before, 'after': after}
                if name != 'describe':
                    try:
                        case['grounding'] = parse_grounding(answer['text'], capture['width'], capture['height'])
                        case['presence_check_passed'] = case['grounding']['found'] == (name != 'missing_yellow')
                    except (ValueError, TypeError, KeyError) as exc:
                        case['grounding_error'] = str(exc)
                        case['presence_check_passed'] = False
                result['cases'].append(case)
                print('CASE', name, json.dumps(case, ensure_ascii=False), flush=True)
            result['ok'] = all(c['response']['text'].strip() and
                c['simulation_progress']['step_hz'] > 0 and
                c['simulation_progress']['rendering_frame_delta'] > 0 and
                c['simulation_progress']['lidar_frame_delta'] > 0 and
                c['after']['lidar_returns'] > 0 for c in result['cases'])
            result['grounding_presence_probe_passed'] = all(c.get('presence_check_passed', True) for c in result['cases'])
            (run_dir / 'stop').touch()
            try:
                sim.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    except Exception as exc:
        result['error'] = str(exc)
        raise
    finally:
        stop_sampling.set()
        sampler.join(timeout=12)
        result['gpu_samples'] = samples
        if samples:
            peak = max(samples, key=lambda s: s['used_mib'])
            result['sampled_peak_gpu_used_mib'] = peak['used_mib']
            result['minimum_gpu_free_mib'] = min(s['free_mib'] for s in samples)
        (run_dir / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print('RESULT', run_dir / 'result.json', 'ok=', result['ok'], flush=True)
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
