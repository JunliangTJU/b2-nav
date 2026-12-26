#!/usr/bin/env python3
"""顺序录制仓库语言任务。默认使用通用 VLM API 和 PPO V2。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.defaults import DEFAULT_PPO_POLICY, DEFAULT_VLM_BACKEND
from vlm.deepseek import DEFAULT_MODEL
from vlm.openai_compatible import (DEFAULT_BASE_URL as API_DEFAULT_BASE_URL,
                                   DEFAULT_MODEL as API_DEFAULT_MODEL,
                                   get_api_key as get_api_key_generic)


CASES = [
    {'id': 'pallet', 'instruction': '去前方左侧地面上最近的空木托盘旁停下',
     'scene': 'configs/scenes/demos/warehouse_complex_pallet.yaml'},
    {'id': 'dolly', 'instruction': '去蓝色运输小车旁边停下',
     'scene': 'configs/scenes/demos/warehouse_complex_dolly.yaml'},
    {'id': 'bin', 'instruction': '去地面上单独放置的矮紫色塑料箱旁停下',
     'scene': 'configs/scenes/demos/warehouse_complex_bins.yaml'},
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    ids = [case['id'] for case in CASES]
    parser.add_argument('--prefix')
    parser.add_argument('--case', choices=ids)
    parser.add_argument('--skip-case', action='append', default=[], choices=ids)
    parser.add_argument('--vlm-backend', choices=['api', 'qwen', 'deepseek'], default=DEFAULT_VLM_BACKEND,
                        help='api 使用 OpenAI-compatible Chat Completions，qwen 使用本地模型')
    parser.add_argument('--api-model', default=os.environ.get('VLM_API_MODEL', API_DEFAULT_MODEL))
    parser.add_argument('--deepseek-model', default=DEFAULT_MODEL)
    parser.add_argument('--api-base-url', default=os.environ.get('VLM_API_BASE_URL', API_DEFAULT_BASE_URL))
    parser.add_argument('--controller', choices=['rpp', 'ppo'], default='ppo')
    parser.add_argument('--ppo-policy', default=DEFAULT_PPO_POLICY)
    parser.add_argument('--ppo-lookahead', type=float, default=1.2)
    args = parser.parse_args(argv)
    if args.vlm_backend == 'api' and not get_api_key_generic():
        parser.error('API 后端需要设置 VLM_API_KEY 或 OPENAI_API_KEY')
    if args.vlm_backend == 'deepseek' and not os.environ.get('DEEPSEEK_API_KEY', '').strip():
        parser.error('DeepSeek 后端需要设置环境变量 DEEPSEEK_API_KEY')
    args.prefix = args.prefix or time.strftime(args.controller + '_complex_tasks_%Y%m%d_%H%M%S')
    if Path(args.prefix).name != args.prefix or args.prefix == '..':
        parser.error('prefix 应为标签，不应包含目录')
    return args


def case_command(args, case, tag):
    cmd = [
        sys.executable, str(ROOT / 'scripts/run_language_navigation.py'),
        '--instruction', case['instruction'], '--scene-config', case['scene'],
        '--map', 'outputs/maps/warehouse_complex.yaml',
        '--tag', tag, '--record', f'outputs/videos/{tag}.mp4',
        '--vlm-backend', args.vlm_backend,
        '--controller', args.controller, '--ppo-policy', args.ppo_policy,
        '--ppo-lookahead', str(args.ppo_lookahead),
    ]
    if args.vlm_backend == 'api':
        cmd.extend(['--api-model', args.api_model, '--api-base-url', args.api_base_url])
    elif args.vlm_backend == 'deepseek':
        cmd.extend(['--deepseek-model', args.deepseek_model])
    return cmd


def main(argv=None):
    args = parse_args(argv)
    # 只向语言导航启动器传递本次选择的后端所需的凭据。
    env = dict(os.environ)
    env.pop('VLN_GATEWAY_TOKEN', None)
    for key in ('VLM_API_KEY', 'OPENAI_API_KEY', 'DEEPSEEK_API_KEY'):
        if (args.vlm_backend == 'api' and key not in ('VLM_API_KEY', 'OPENAI_API_KEY')) or \
                (args.vlm_backend == 'deepseek' and key != 'DEEPSEEK_API_KEY') or \
                args.vlm_backend == 'qwen':
            env.pop(key, None)
    directory = ROOT / 'outputs/runs/demo_suite' / args.prefix
    directory.mkdir(parents=True, exist_ok=False)
    summary = []
    for case in CASES:
        case_id = case['id']
        if (args.case and args.case != case_id) or case_id in args.skip_case:
            continue
        tag = f'{args.prefix}_{case_id}'
        result = ROOT / 'outputs/runs/navigation' / f'{tag}.json'
        if result.exists() or (ROOT / 'outputs/videos' / f'{tag}.mp4').exists():
            raise FileExistsError('已有同名结果，请更换 prefix ' + tag)
        print('START', tag, case['instruction'], flush=True)
        started = time.monotonic()
        with (directory / f'{case_id}.log').open('x') as log:
            proc = subprocess.Popen(case_command(args, case, tag), cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=660)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                code = 124
        data = json.loads(result.read_text()) if result.exists() else {}
        entry = dict(case, tag=tag, exit_code=code, wall_seconds=time.monotonic() - started,
                     ok=code == 0 and bool(data.get('ok')),
                     reason=data.get('reason') or (data.get('semantic_task') or {}).get('reason'),
                     result=str(result.relative_to(ROOT)), vlm_backend=args.vlm_backend,
                     controller=args.controller)
        if args.vlm_backend == 'api':
            entry['api_model'] = args.api_model
            entry['api_base_url'] = args.api_base_url
        elif args.vlm_backend == 'deepseek':
            entry['deepseek_model'] = args.deepseek_model
        if args.controller == 'ppo':
            entry['ppo_policy'] = args.ppo_policy
        summary.append(entry)
        (directory / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print('DONE', json.dumps(entry, ensure_ascii=False), flush=True)
    return 0 if summary and all(entry['ok'] for entry in summary) else 1


if __name__ == '__main__':
    sys.exit(main())
