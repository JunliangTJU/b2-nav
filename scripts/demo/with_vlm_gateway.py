#!/usr/bin/env python3
"""Run a simulator command behind a provider-neutral VLM gateway."""
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from navigation.online_vision import INSTRUCTION
from scripts.run_language_navigation import inference_backend, parse_args, terminate


def main(tag, cmd):
    if not cmd:
        raise ValueError('需要仿真启动命令')
    args = parse_args([
        '--tag', tag,
        '--vlm-backend', 'api',
        '--api-base-url', os.environ.get('VLM_API_BASE_URL', 'https://api.openai.com/v1'),
        '--api-model', os.environ.get('VLM_API_MODEL', 'gpt-4o-mini'),
        '--multi-step', '--active-search', '--instruction', INSTRUCTION,
    ])
    if tag.startswith(('u4_', 'u5_', 'p4_')):
        args.vlm_timeout = 120.
    if '--close-stop' in cmd:
        args.vlm_timeout = 75.
    runs = ROOT / 'outputs/runs/navigation'
    runs.mkdir(parents=True, exist_ok=True)
    if (runs / f'{tag}_semantic').exists():
        raise FileExistsError('此标签已有语义数据，请使用新标签')
    with ExitStack() as stack:
        backend, _ = stack.enter_context(inference_backend(args, runs))
        env = {k: v for k, v in os.environ.items()
               if k not in ('VLM_API_KEY', 'OPENAI_API_KEY', 'DEEPSEEK_API_KEY')}
        env.update(VLN_GATEWAY_TOKEN=backend.token, VLN_U3_ENDPOINT=backend.endpoint,
                   VLN_U3_TIMEOUT=str(args.vlm_timeout + (6. if '--close-stop' in cmd else 0.)),
                   VLN_U3_TAG=tag)
        sim = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True)
        stack.callback(terminate, sim)
        return sim.wait()


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit('用法 with_vlm_gateway.py TAG bash scripts/isaac_python.sh -B ...')

    def stop(sig, _frame):
        raise SystemExit(128 + sig)

    signal.signal(signal.SIGTERM, stop)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
