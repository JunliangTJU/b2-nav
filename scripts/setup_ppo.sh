#!/usr/bin/env bash
# Earlier standalone-SB3 experiment. The selected training route is now
# Isaac Lab v2.0.2 + RSL-RL; use install_isaaclab_45.sh instead.
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC_PYTHON="${ISAAC_PYTHON:-$TASK_ROOT/scripts/isaac_python.sh}"
cd "$TASK_ROOT"
"$ISAAC_PYTHON" -m pip install --no-deps --target "$TASK_ROOT/.deps-ppo" \
  --index-url "${PPO_PIP_INDEX_URL:-https://pypi.org/simple}" -r configs/learning/ppo_dependencies.txt
"$ISAAC_PYTHON" scripts/check_ppo_environment.py
