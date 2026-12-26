#!/usr/bin/env python3
"""一条命令启动可切换的大脑和导航。默认 OpenAI-compatible API + PPO V2。"""
import argparse
from contextlib import contextmanager, ExitStack
import json
import math
import os
from pathlib import Path
import re
import socket
import signal
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain import NavigationAgent, UnsupportedInstruction
from brain.defaults import DEFAULT_PPO_POLICY, DEFAULT_VLM_BACKEND
from scripts.verify_vlm_sim_coexistence import wait_for, terminate
from vlm.client import InferenceClient, request
from vlm.deepseek import DEFAULT_MODEL, DeepSeekClient
from vlm.gateway import cloud_gateway
from vlm.openai_compatible import (DEFAULT_BASE_URL as API_DEFAULT_BASE_URL,
                                   DEFAULT_MODEL as API_DEFAULT_MODEL,
                                   OpenAICompatibleClient,
                                   get_api_key as get_api_key_generic)

CLOUD_CLIENTS = {'api': OpenAICompatibleClient, 'deepseek': DeepSeekClient}


def cloud_key(backend):
    if backend == 'api':
        return get_api_key_generic()
    return os.environ.get(CLOUD_CLIENTS[backend].key_name, '').strip()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--vlm-backend', choices=['qwen', *CLOUD_CLIENTS], default=DEFAULT_VLM_BACKEND,
                        help='api 使用 OpenAI-compatible Chat Completions，qwen 使用本地模型')
    parser.add_argument('--api-model', default=os.environ.get('VLM_API_MODEL', API_DEFAULT_MODEL))
    parser.add_argument('--api-base-url', default=os.environ.get('VLM_API_BASE_URL', API_DEFAULT_BASE_URL))
    parser.add_argument('--deepseek-model', default=DEFAULT_MODEL)
    parser.add_argument('--vlm-timeout', type=float, default=60, help='单次推理超时（秒）')
    parser.add_argument('--multi-step', action='store_true', help='允许 1 至 4 个有序接近停车任务')
    check = parser.add_mutually_exclusive_group()
    check.add_argument('--plan-only', action='store_true', help='只验证指令解析，不启动仿真或驱动底盘')
    check.add_argument('--check-image', type=Path, help='仅验证单步指令与指定的 outputs 内 RGB 图像，不启动仿真')
    parser.add_argument('--tag', default=None)
    parser.add_argument('--scene-config', default=None)
    parser.add_argument('--map', default=None)
    parser.add_argument('--active-search', action='store_true')
    parser.add_argument('--crossing-forklift', action='store_true', help='启用双目标场景的单程横穿叉车')
    parser.add_argument('--port', type=int, default=8008, help='仅本地 Qwen 服务使用')
    parser.add_argument('--record', default=None)
    parser.add_argument('--headless', action='store_true', help='使用无窗口渲染，保留相机和 RTX 激光')
    parser.add_argument('--timeout', type=float, default=180, help='每步最终接近的仿真秒数')
    parser.add_argument('--controller', choices=['rpp', 'ppo'], default='ppo')
    parser.add_argument('--ppo-policy', default=DEFAULT_PPO_POLICY)
    parser.add_argument('--ppo-lookahead', type=float, default=1.2)
    args = parser.parse_args(argv)
    if not args.instruction.strip() or len(args.instruction) > 2000:
        parser.error('指令不能为空，且不能超过 2000 字符')
    if not 1 <= args.port <= 65535:
        parser.error('端口必须在 1..65535')
    if not all(math.isfinite(t) and t > 0 for t in (args.timeout, args.vlm_timeout)):
        parser.error('超时必须为正的有限值')
    if args.tag is None:
        args.tag = 'language_nav_' + uuid.uuid4().hex[:12]
    if not re.fullmatch(r'[\w-][\w.-]{0,127}', args.tag):
        parser.error('tag 只能包含字母、数字、下划线、短横线和非首位的小数点')
    if (args.plan_only or args.check_image) and args.record:
        parser.error('检查模式不支持 --record')
    if args.check_image:
        if args.multi_step:
            parser.error('--check-image 仅支持单步指令')
        args.check_image = (ROOT / args.check_image).resolve()
        if not args.check_image.is_relative_to(ROOT / 'outputs') or not args.check_image.is_file():
            parser.error('检查图像必须是工程 outputs 目录内的文件')
        from PIL import Image
        try:
            with Image.open(args.check_image, formats=('PNG', 'JPEG')) as image:
                if image.mode != 'RGB' or getattr(image, 'is_animated', False):
                    parser.error('请选择单帧 RGB 图像')
                args.image_size = image.size
                image.verify()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            parser.error('需要有效的 PNG 或 JPEG 图像')
    if args.vlm_backend in CLOUD_CLIENTS:
        client_type = CLOUD_CLIENTS[args.vlm_backend]
        if not cloud_key(args.vlm_backend):
            if args.vlm_backend == 'api':
                parser.error('选择 OpenAI-compatible API 需要设置 VLM_API_KEY 或 OPENAI_API_KEY')
            parser.error(f'选择 {client_type.label} 需要设置 {client_type.key_name}')
        if not getattr(args, args.vlm_backend + '_model').strip():
            parser.error('模型名不能为空')
        if args.vlm_backend == 'api':
            try:
                OpenAICompatibleClient('placeholder', args.api_model,
                                       image_root=ROOT, base_url=args.api_base_url)
            except Exception as exc:
                parser.error(str(exc))
    return args


@contextmanager
def inference_backend(args, runs):
    """只启动选中的后端。导航进程仅能访问本轮云端会话的临时转发器。"""
    if args.vlm_backend in CLOUD_CLIENTS:
        # 检查模式只接受指定文件。仿真模式只接受本次任务的图像目录。
        image_root = args.check_image or runs / (args.tag + '_semantic')
        client_type = CLOUD_CLIENTS[args.vlm_backend]
        client_kwargs = dict(image_root=image_root)
        if args.vlm_backend == 'api':
            client_kwargs['base_url'] = args.api_base_url
        client = client_type(cloud_key(args.vlm_backend),
                             getattr(args, args.vlm_backend + '_model'), **client_kwargs)
        with cloud_gateway(client, args.vlm_timeout) as (endpoint, token):
            yield InferenceClient(endpoint, token=token), client.model
        return

    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', args.port))
    env = dict(os.environ)
    for key in ('PYTHONPATH', 'PYTHONHOME', 'VLM_API_KEY', 'OPENAI_API_KEY',
                'DEEPSEEK_API_KEY', 'VLN_GATEWAY_TOKEN'):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    endpoint = f'http://127.0.0.1:{args.port}'
    with ExitStack() as resources:
        log = resources.enter_context((runs / f'{args.tag}_vlm.log').open('x'))
        server = subprocess.Popen([str(ROOT / '.venv-vlm/bin/python'), str(ROOT / 'scripts/serve_qwen_vlm.py'),
                                   '--port', str(args.port)], cwd=ROOT, env=env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        resources.callback(terminate, server)
        health = wait_for(lambda: request(endpoint, '/health', timeout=1), [server], timeout=120)
        if not health.get('ready') or health.get('model') != 'Qwen3-VL-4B-Instruct':
            raise RuntimeError('本地 Qwen 服务未就绪或模型不匹配')
        yield InferenceClient(endpoint), health['model']


def navigation_command(args, endpoint, model):
    cmd = [str(ROOT / 'scripts/isaac_python.sh'), str(ROOT / 'scripts/run_nav2_warehouse.py'),
           '--instruction', args.instruction, '--vlm-endpoint', endpoint,
           '--vlm-backend', args.vlm_backend, '--vlm-model', model, '--vlm-timeout', str(args.vlm_timeout),
           '--crossing-forklift' if args.crossing_forklift else '--no-obstacles',
           '--tag', args.tag, '--timeout', str(args.timeout),
           '--controller', args.controller, '--ppo-policy', args.ppo_policy,
           '--ppo-lookahead', str(args.ppo_lookahead)]
    if args.headless:
        cmd.append('--headless')
    if args.active_search:
        cmd.append('--active-search')
    if args.multi_step:
        cmd.append('--multi-step')
    for option, value in (('--scene-config', args.scene_config), ('--map', args.map), ('--record', args.record)):
        if value:
            cmd += [option, value]
    return cmd


def launch(args):
    runs = ROOT / 'outputs/runs/navigation'
    runs.mkdir(parents=True, exist_ok=True)
    result_path = runs / f'{args.tag}.json'
    if result_path.exists() or any(runs.glob(f'{args.tag}_*')):
        raise FileExistsError('该 tag 已有运行产物，请使用新 tag')
    if args.record and (ROOT / args.record).exists():
        raise FileExistsError('录像文件已存在，请使用新路径')
    if not (args.plan_only or args.check_image) and args.controller == 'ppo' and not (ROOT / args.ppo_policy).is_file():
        raise FileNotFoundError('找不到 PPO 权重，请检查 --ppo-policy')
    # 同一 tag 不能并发启动两个任务，退出时释放本次占用。
    with ExitStack() as resources:
        lock = runs / f'.{args.tag}.lock'
        lock.touch(exist_ok=False)
        resources.callback(lock.unlink, missing_ok=True)
        backend, model = resources.enter_context(inference_backend(args, runs))
        print(f'BRAIN backend={args.vlm_backend} model={model} tag={args.tag}', flush=True)
        if args.plan_only or args.check_image:
            agent = NavigationAgent(lambda payload, stage: backend.infer(payload, args.vlm_timeout))
            try:
                plan = agent.plan(args.instruction, active_search=args.active_search, multi_step=args.multi_step)
            except UnsupportedInstruction as exc:
                print(json.dumps(exc.spec, ensure_ascii=False))
                return 1
            if args.check_image:
                detection = agent.ground(plan[0]['target_description'], args.check_image,
                                         *args.image_size, phase='initial')
                print(json.dumps({'steps': plan, 'grounding': detection}, ensure_ascii=False))
                return 0 if detection['found'] else 1
            print(json.dumps({'steps': plan}, ensure_ascii=False))
            return 0
        env = dict(os.environ)
        for key in ('VLM_API_KEY', 'OPENAI_API_KEY', 'DEEPSEEK_API_KEY'):
            env.pop(key, None)
        env.pop('VLN_GATEWAY_TOKEN', None)
        if backend.token:
            env['VLN_GATEWAY_TOKEN'] = backend.token
        cmd = navigation_command(args, backend.endpoint, model)
        nav = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True)
        resources.callback(terminate, nav)
        nav.wait(timeout=(1200 if args.active_search else 600) * (4 if args.multi_step else 1))
        if not result_path.exists():
            raise RuntimeError('导航未产生结果，请检查日志')
        result = json.loads(result_path.read_text())
        print('LANGUAGE_RESULT', result_path, 'ok=', result['ok'], flush=True)
        return 0 if result['ok'] and nav.returncode == 0 else 1


def main():
    args = parse_args()

    def terminate_requested(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate_requested)
    try:
        return launch(args)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f'语言导航失败：{exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
