"""No simulator or stored weights required."""
import unittest
import torch
from torch import nn
from learning.jetbot_yield import YieldHead, YieldPolicy, select_action
from learning.jetbot_policy import apply_command


class YieldTests(unittest.TestCase):
    def test_braking_obeys_shared_acceleration_limits(self):
        drive = torch.tensor([[1., .2], [.8, -.1]])
        request = select_action(drive, torch.tensor([True, False]))
        torch.testing.assert_close(request[0], torch.tensor([-1., 0.]))
        torch.testing.assert_close(request[1], drive[1])
        actual = apply_command(request, torch.tensor([[.35, .25], [.30, -.15]]))
        torch.testing.assert_close(actual[0], torch.tensor([.325, .15]))

    def test_head_symmetric_and_has_no_privileged_inputs(self):
        obs = torch.rand(4, 12331)
        mirror = obs.clone()
        mirror[:, 1:36] = mirror[:, 1:36].flip(1)
        mirror[:, 36:] = 0.
        for wide in (True, False):
            model = YieldHead(wide)
            torch.testing.assert_close(model(obs), model(mirror))

    def test_cpu_torchscript_composition(self):
        obs = torch.rand(4, 12331)
        for wide in (True, False):
            head = YieldHead(wide)
            actor = nn.Sequential(nn.Linear(12331, 2), nn.Tanh())
            deployed = torch.jit.script(YieldPolicy(actor, head))
            torch.testing.assert_close(deployed.yield_probability(obs), head(obs).sigmoid())
            torch.testing.assert_close(deployed(obs), select_action(actor(obs),
                                       head(obs).sigmoid() >= deployed.confidence))

    def test_flicker_suppression_and_release(self):
        head = YieldHead(temporal=True)
        actor = nn.Sequential(nn.Linear(12331, 2), nn.Tanh())
        with torch.no_grad():
            for p in head.parameters():
                p.zero_()
        model = torch.jit.script(YieldPolicy(actor, head))
        obs = torch.rand(2, 12331)
        history = torch.zeros((2, model.history_length, 36))
        hold = torch.tensor([model.release_ticks, 0])
        for i in range(model.history_length + 1):
            action, _, history, hold = model.decide(obs, history, hold)
            torch.testing.assert_close(action[1], actor(obs)[1])
            if i < model.release_ticks:
                torch.testing.assert_close(action[0], torch.tensor([-1., 0.]))
            else:
                torch.testing.assert_close(action[0], actor(obs)[0])
        torch.testing.assert_close(history[:, 0], obs[:, :36])

    def test_temporal_head_never_reads_camera_as_previous_scan(self):
        model = torch.jit.script(YieldPolicy(nn.Sequential(nn.Linear(12331, 2), nn.Tanh()),
                                             YieldHead(temporal=True)))
        obs = torch.rand(2, 12331)
        history = torch.rand(2, model.history_length, 36)
        hold = torch.zeros(2, dtype=torch.long)
        _, probability, _, _ = model.decide(obs, history, hold)
        obs[:, 43:] = 0.
        _, other, _, _ = model.decide(obs, history, hold)
        torch.testing.assert_close(probability, other)
