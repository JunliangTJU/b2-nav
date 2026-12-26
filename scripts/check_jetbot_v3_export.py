#!/usr/bin/env python3
"""Compare a trusted JetBot V3 run's TorchScript policy and checkpoint on CPU.

Rotate one sensor's samples across rows, keeping the other inputs fixed.
The resulting action changes measure sensitivity on this batch only.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning.jetbot_policy import NUM_RAYS, OBS_SIZE
from learning.jetbot_v3_actor import JetbotDepthActorCritic


@torch.inference_mode()
def check_export(run: Path):
    config = yaml.safe_load((run / "run_config.yaml").read_text())
    policy = config["runner"]["policy"]
    if config.get("policy_version") != 3 or policy.pop("class_name") != "JetbotDepthActorCritic":
        raise ValueError("Expected a JetBot V3 training run")
    if config["runner"]["empirical_normalization"]:
        raise ValueError("This check requires the V3 policy's built-in observation scaling")

    with np.load(run / "sensor_samples.npz", allow_pickle=False) as samples:
        if samples["depth_shape"].tolist() != [policy["depth_height"], policy["depth_width"]]:
            raise ValueError("Saved depth shape differs from the policy configuration")
        obs = torch.from_numpy(samples["after"])
        batch = "after"
        if len(obs) == 1:
            obs = torch.cat((torch.from_numpy(samples["before"]), obs))
            batch = "before+after"
    if obs.ndim != 2 or len(obs) < 2 or not torch.isfinite(obs).all():
        raise ValueError("Need at least two finite sensor observations")

    model = JetbotDepthActorCritic(obs.size(1), obs.size(1), 2, **policy).eval()
    checkpoint = torch.load(run / "final_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    exported = torch.jit.load(str(run / "exported/policy.pt"), map_location="cpu").eval()

    def predict(inputs):
        actions = exported(inputs)
        if actions.shape != (len(inputs), 2) or not (actions.abs() <= 1).all():
            raise ValueError("Expected two finite, bounded actions per sample")
        return actions

    baseline = predict(obs)
    reference = model.act_inference(obs)
    if not torch.isfinite(reference).all():
        raise ValueError("Non-finite actions from the checkpoint")
    max_error = (baseline - reference).abs().max().item()
    changes = {}
    for name, columns in (("scan", slice(0, NUM_RAYS)), ("depth", slice(OBS_SIZE, None))):
        changed = obs.clone()
        changed[:, columns] = obs[:, columns].roll(1, dims=0)
        changes[name] = (predict(changed) - baseline).abs().mean().item()

    passed = max_error <= 1e-5 and all(delta > 0 for delta in changes.values())
    return dict(status="passed" if passed else "failed", device="cpu", sample_batch=batch,
                samples=len(obs), observation_size=obs.size(1), checkpoint_iteration=checkpoint["iter"],
                max_abs_action_error=max_error, permutation_mean_abs_action_change=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Trusted local V3 training output directory")
    args = parser.parse_args()
    try:
        result = check_export(args.run)
    except Exception as error:
        result = dict(status="failed", error=str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
