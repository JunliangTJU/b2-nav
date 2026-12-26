#!/usr/bin/env python3
"""Export a JetBot V3 training checkpoint as a deterministic CPU TorchScript policy."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning.jetbot_policy import depth_contract
from learning.jetbot_v3_actor import JetbotDepthActorCritic


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


@torch.inference_mode()
def verify(model, policy_path, samples_path, contract):
    exported = torch.jit.load(str(policy_path), map_location="cpu").eval()
    depth = contract["depth"]
    with np.load(samples_path, allow_pickle=False) as samples:
        if samples["depth_shape"].tolist() != [depth["height"], depth["width"]]:
            raise ValueError("Sensor samples do not match the configured camera")
        obs = torch.from_numpy(samples["after"])
    if (obs.ndim != 2 or not len(obs) or obs.size(1) != contract["observations"]
            or obs.dtype != torch.float32 or not torch.isfinite(obs).all()):
        raise ValueError("Invalid sensor sample batch")

    reference = model.act_inference(obs)
    batch = exported(obs)
    # The controller makes one prediction at a time.
    single = torch.cat([exported(row) for row in obs.split(1)])
    for actions in (batch, single):
        if actions.shape != (len(obs), 2) or not (actions.abs() <= 1).all():
            raise ValueError("Expected two finite bounded actions per sample")
        torch.testing.assert_close(actions, reference, rtol=0, atol=1e-5)
    return dict(status="passed", device="cpu", sample_batch="after", samples=len(obs),
                observation_size=obs.size(1), absolute_tolerance=1e-5,
                max_abs_action_error=(batch - reference).abs().max().item(),
                single_max_abs_action_error=(single - reference).abs().max().item(),
                checkpoint_actions=reference.tolist(), torchscript_actions=batch.tolist(),
                single_actions=single.tolist())


def export(checkpoint, output):
    if output.exists():
        raise FileExistsError(f"Choose a new deployment directory: {output}")
    run = checkpoint.parent
    config = yaml.safe_load((run / "run_config.yaml").read_text())
    contract = json.loads((run / "policy_contract.json").read_text())
    policy = config["runner"]["policy"].copy()
    if (config.get("policy_version") != 3 or policy.pop("class_name") != "JetbotDepthActorCritic"
            or config["runner"]["empirical_normalization"] or config["environment"]["control_version"] != 2):
        raise ValueError("Expected the V3 depth policy with V2 actuation and built-in scaling")
    if (contract != depth_contract(config["depth"]) or
            any(policy[f"depth_{key}"] != config["depth"][key] for key in ("height", "width"))):
        raise ValueError("Policy contract, camera, and network configuration must agree")

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    iteration = int(state["iter"])
    if checkpoint.stem.startswith("model_") and checkpoint.stem != f"model_{iteration}":
        raise ValueError("Checkpoint filename and saved iteration differ")
    size = contract["observations"]
    model = JetbotDepthActorCritic(size, size, 2, **policy).eval()
    model.load_state_dict(state["model_state_dict"], strict=True)
    if not all(torch.isfinite(p).all() for p in model.actor.parameters()):
        raise ValueError("Non-finite actor weights")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        policy_path = staging / "exported/policy.pt"
        policy_path.parent.mkdir()
        torch.jit.script(model.actor).save(str(policy_path))
        samples = run / "sensor_samples.npz"
        validation = verify(model, policy_path, samples, contract)
        for name in ("policy_contract.json", "run_config.yaml"):
            shutil.copyfile(run / name, staging / name)
        metadata = dict(policy_version=3, checkpoint=str(checkpoint.resolve()),
                        checkpoint_iteration=iteration, checkpoint_sha256=sha256(checkpoint),
                        run_config_sha256=sha256(staging / "run_config.yaml"),
                        contract_sha256=sha256(staging / "policy_contract.json"),
                        sensor_samples_sha256=sha256(samples), policy_sha256=sha256(policy_path),
                        torch_version=torch.__version__, device="cpu", deterministic=True)
        write_json(staging / "metadata.json", metadata)
        write_json(staging / "validation.json", validation)
        staging.rename(output)
    return dict(output=str(output), **metadata, validation=validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local V3 model_N.pt or final_model.pt")
    parser.add_argument("--output", required=True, type=Path, help="New deployment directory")
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint.resolve(), args.output.resolve()), indent=2))


if __name__ == "__main__":
    main()
