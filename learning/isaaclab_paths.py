"""Register Isaac's bundled modules after venv site-packages, without shadowing stdlib."""
import json
import os
from pathlib import Path
import sys
import sysconfig


def main():
    if sys.prefix == sys.base_prefix:
        raise RuntimeError('必须使用训练venv的Python执行此脚本')
    default_sim = Path(__file__).resolve().parents[1] / '.runtime/isaacsim'
    sim = Path(os.environ.get('VLN_ISAACSIM_DIR', default_sim)).resolve()
    paths = []
    for raw in os.environ.get('PYTHONPATH', '').split(os.pathsep):
        if not raw:
            continue
        path = Path(raw).resolve()
        if path.is_dir() and path.is_relative_to(sim) and not path.is_relative_to(sim/'kit/python'):
            if str(path) not in paths:
                paths.append(str(path))
    if not paths:
        raise RuntimeError('缺少Isaac Python路径，请先加载setup_conda_env.sh')
    target = Path(sysconfig.get_paths()['purelib'])/'zz_isaac_sim_45.pth'
    target.write_text('\n'.join(paths)+'\n')
    marker = Path(sys.prefix)/'isaac_runtime_paths.json'
    marker.write_text(json.dumps({'isaac_sim': str(sim), 'paths': paths, 'pth': str(target)}, indent=2))
    print('Isaac模块路径已登记至训练venv:', target)


if __name__ == '__main__':
    main()
