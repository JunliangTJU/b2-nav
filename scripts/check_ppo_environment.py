#!/usr/bin/env python3
from pathlib import Path
import sys,json,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learning.runtime import require_ppo
import torch,numpy,gymnasium
import yaml
sb3=require_ppo()
m=yaml.safe_load((ROOT/'configs/runtime_manifest.yaml').read_text())
robot=Path(m['simulation']['asset_root']+m['assets']['robots']['jetbot']['path'])
if not robot.is_file():raise RuntimeError('JetBot资产不存在: '+str(robot))
print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,
 'numpy':numpy.__version__,'gymnasium':gymnasium.__version__,'stable_baselines3':sb3.__version__,
 'torch_path':torch.__file__,'jetbot_asset':str(robot),'default_policy_device':'cpu',
 'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used','--format=csv,noheader'],text=True).strip()},ensure_ascii=False,indent=2))
