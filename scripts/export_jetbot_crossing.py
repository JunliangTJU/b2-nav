"""Combine a trained yield option with its immutable V3 checkpoint for CPU deployment."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning.jetbot_yield import YieldPolicy, YieldHead
from scripts.export_jetbot_v3_checkpoint import sha256, write_json


@torch.inference_mode()
def export(weights, output):
    settings = json.loads((weights.parent / 'settings.json').read_text())
    base = Path(settings['base'])
    metadata = json.loads((base / 'metadata.json').read_text())
    original = base / 'exported/policy.pt'
    if not settings['base_sha256'] == sha256(original) == metadata['policy_sha256']:
        raise RuntimeError('Yield option trained with a different base')
    actor = torch.jit.load(str(original), map_location='cpu').eval()
    head = YieldHead(settings.get('wide', False), settings.get('temporal', False))
    head.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError('Invalid model')
    model = YieldPolicy(actor, head).eval()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp)
        for f in ('policy_contract.json','run_config.yaml'):
            shutil.copyfile(base / f, staging / f)
        path = staging / 'exported/policy.pt'
        path.parent.mkdir()
        torch.jit.script(model).save(str(path))
        deployed = torch.jit.load(str(path), map_location='cpu').eval()
        samples = Path(metadata['checkpoint']).parent/'sensor_samples.npz'
        if sha256(samples) != metadata['sensor_samples_sha256']:
            raise ValueError('Base sensor samples changed')
        with np.load(samples, allow_pickle=False) as data:
            obs = torch.from_numpy(data['after'])
        clear, blocked = obs.clone(), obs.clone()
        clear[:, :36] = blocked[:, :36] = 1.
        blocked[:, 0] = .35/5.
        batch = torch.cat((obs, clear, blocked))
        result = torch.cat([deployed(x) for x in batch.split(1)])
        torch.testing.assert_close(result, model(batch), atol=1e-5, rtol=0)
        torch.testing.assert_close(deployed(clear), actor(clear), atol=1e-5, rtol=0)
        torch.testing.assert_close(deployed(blocked), torch.tensor([[-1.,0.]]).expand(len(obs),2))
        history = clear[:, None, :36].repeat(1, model.history_length, 1)
        hold = torch.zeros(len(clear), dtype=torch.long)
        for frame in [blocked] + [clear] * (model.history_length + 1):
            reference = model.decide(frame, history, hold)
            sequence = deployed.decide(frame, history, hold)
            torch.testing.assert_close(sequence, reference, atol=1e-5, rtol=0)
            _, _, history, hold = sequence
        torch.testing.assert_close(sequence[0], actor(clear), atol=1e-5, rtol=0)
        write_json(staging/'validation.json', dict(samples=len(batch), status='passed',
                   max_action_error=(result-model(batch)).abs().max().item()))
        metadata.update(policy_sha256=sha256(path), torch_version=str(torch.__version__),
                        adaptation=dict(wide=head.wide, temporal=head.temporal, release_ticks=model.release_ticks, yield_confidence=model.confidence, method=settings['objective'], weights=str(weights),
                            sha256=sha256(weights), base_policy_sha256=settings['base_sha256']))
        write_json(staging/'metadata.json',metadata)
        staging.rename(output)
    print('EXPORTED',output,metadata['policy_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.weights.resolve(), args.output.resolve())
