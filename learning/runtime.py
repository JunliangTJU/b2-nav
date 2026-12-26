"""Load PPO's thin dependency overlay without modifying Isaac or VLM packages."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / '.deps-ppo'
if OVERLAY.is_dir():
    sys.path.insert(0, str(OVERLAY))


def require_ppo():
    try:
        import stable_baselines3
    except ImportError as exc:
        raise RuntimeError('请先运行 bash scripts/setup_ppo.sh 安装轻量训练依赖') from exc
    if stable_baselines3.__version__ != '2.4.1':
        raise RuntimeError('此训练入口固定使用 stable-baselines3==2.4.1')
    return stable_baselines3
