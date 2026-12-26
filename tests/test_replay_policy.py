"""CPU-only, in-memory recording with a real scripted temporal decision method."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from learning.jetbot_policy import apply_command, normalized_command, velocity_command
from learning.jetbot_yield import YieldPolicy
from scripts.demo import replay_policy


class Actor(torch.nn.Module):
    def forward(self, obs):
        return torch.stack((obs[:, 43], obs[:, -1]), dim=1)


class TemporalHead(torch.nn.Module):
    temporal = True

    def forward(self, state):
        return (state[:, 43] - state[:, 0]) * 10


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        buffer = io.BytesIO()
        torch.jit.save(torch.jit.script(YieldPolicy(Actor(), TemporalHead())), buffer)
        cls.weights = buffer.getvalue()

    def setUp(self):
        self.report = {"ppo": dict(policy="/recorded/policy.pt", control_steps=4,
                                   plans=2, depth_frames=3, yield_steps=2,
                                   sha256=hashlib.sha256(self.weights).hexdigest())}
        self.plans = [dict(plan_id=i, sim_time=t, points=[[0., 0.], [2., 0.]], goal=[2., 0.])
                      for i, t in enumerate([1., 1.1])]
        self.depths, self.controls = [], []
        self.raw = b""
        for i, t in enumerate([1., 1.1, 3.]):
            values = np.full((96, 128), .25 + i/8, dtype="<f4")
            values[0, 0], values[-1, -1] = .75, .125
            frame = values.tobytes()
            self.raw += frame
            self.depths.append(dict(depth_id=i, sim_time=t, depth_frame=100+i,
                                    sha256=hashlib.sha256(frame).hexdigest(), valid_fraction=1.))
        # Tick 1 detects a new object. Tick 2 holds braking across a plan change
        # even though the probability has fallen. Tick 3 starts a new goal.
        for i, (t, d, ray) in enumerate([(1., 0, .9), (1.05, 0, .1),
                                         (1.1, 1, .9), (3., 2, .1)]):
            reset = i in (0, 3)
            if reset:
                previous = torch.tensor([-1., 0.])
            active = i in (1, 2)
            state = [ray] * 36 + [.2, 1., 0., 0., 0.] + previous.tolist()
            action = torch.tensor([-1., 0.] if active else [.75, .125])
            command = apply_command(action, velocity_command(previous))
            previous = normalized_command(command)
            self.controls.append(dict(
                control_id=i, sim_time=t, plan_id=int(i >= 2), path_index=0,
                pose=[0., 0., 0.], goal_distance=2., policy_state=state, policy_reset=reset,
                ranges=[5*ray]*36, local_goal=[1.2, 0.], velocity=[0., 0.], scan_time=t,
                depth_id=d, depth_age_s=t-self.depths[d]["sim_time"], depth_frame=d+100,
                depth_valid_fraction=1., depth_mean=float(np.frombuffer(self.raw, dtype="<f4")
                                                        .reshape(3, -1)[d].mean()),
                action=action.tolist(), command=command.tolist(), executed_action=previous.tolist(),
                requested_command=velocity_command(action).tolist(), yield_active=active,
                yield_probability=float(torch.sigmoid(torch.tensor(8. if i == 1 else 0.)))))
        self.files = {"depth.f32": self.raw, "policy.pt": self.weights}

        def open_file(path, mode="r", **kwargs):
            if "b" in mode:
                return io.BytesIO(self.files[path.name])
            if path.name == "run.json":
                return io.StringIO(json.dumps(self.report))
            records = {"plans.jsonl": self.plans, "depth.jsonl": self.depths,
                       "run_ppo.jsonl": self.controls}[path.name]
            return io.StringIO("".join(json.dumps(r) + "\n" for r in records))

        self.opener = patch.object(Path, "open", open_file)
        self.opener.start()
        self.addCleanup(self.opener.stop)

    def test_real_decide_hold_reset_replan_and_cache(self):
        self.controls[0]["command"][0] += 1e-7
        result = replay_policy.replay("run.json")
        self.assertTrue(result["ok"])
        self.assertEqual((result["resets"], result["yield_steps"], result["depth_frames"]), (2, 2, 3))
        self.assertLess(result["max_abs_error"]["command"], 1e-5)

    def test_override_checked_before_deserialization(self):
        self.files["relocated.pt"] = self.weights + b"changed"
        with patch("torch.jit.load") as load, self.assertRaisesRegex(ValueError, "Policy SHA256"):
            replay_policy.replay("run.json", "relocated.pt")
        load.assert_not_called()

    def test_hash_and_byte_length(self):
        for raw, message in [(self.raw[:-1], "size"), (self.raw + b"x", "size"),
                             (self.raw[:-1] + b"x", "depth_id=2: SHA256")]:
            self.files["depth.f32"] = raw
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                replay_policy.replay("run.json")

    def test_input_and_output_corruption(self):
        for key, value in (("action", [0., 0.]), ("executed_action", [0., 0.]),
                           ("command", [1., 0.]), ("requested_command", [0., 1.]),
                           ("yield_active", False), ("yield_probability", .2),
                           ("policy_state", [0.] * 42), ("depth_age_s", .3),
                           ("ranges", [4.] * 36), ("local_goal", [1., 1.]),
                           ("velocity", [1., 0.]), ("scan_time", 1.1),
                           ("depth_frame", 999), ("control_id", 2), ("policy_reset", True)):
            with self.subTest(key=key), patch.dict(self.controls[1], {key: value}):
                with self.assertRaises(ValueError):
                    replay_policy.replay("run.json")

    def test_sample_context_and_layout(self):
        for item, key, value in [(self.depths[0], "offset", 4), (self.depths[0], "shape", [128, 96]),
                                 (self.plans[0], "requested_at", 1.1), (self.plans[0], "leg_id", 3),
                                 (self.depths[0], "phase", "other")]:
            with self.subTest(key=key), patch.dict(item, {key: value}):
                with self.assertRaises(ValueError):
                    replay_policy.replay("run.json")

    def test_latest_sample_only(self):
        for i, key, bad in [(1, "plan_id", 1), (1, "depth_id", 1), (2, "depth_id", 0),
                            (2, "plan_id", 0), (1, "sim_time", 1.)]:
            with self.subTest(i=i, key=key), patch.dict(self.controls[i], {key: bad}):
                with self.assertRaisesRegex(ValueError, key):
                    replay_policy.replay("run.json")

    def test_cli_json_and_error_status(self):
        self.files["copy.pt"] = self.weights
        out = io.StringIO()
        with contextlib.redirect_stdout(out), patch.object(Path, "mkdir"), patch.object(Path, "write_text") as write:
            status = replay_policy.main(["run.json", "--policy", "copy.pt", "--output", "check.json"])
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(out.getvalue()), json.loads(write.call_args.args[0]))
        self.controls.pop()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(replay_policy.main(["run.json"]), 1)
        self.assertFalse(json.loads(out.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()
