"""CPU policy checks independent of Isaac Sim and a running environment."""
import io
import unittest

import torch
from torch.distributions import TanhTransform, TransformedDistribution

from learning.jetbot_policy import NUM_RAYS, OBS_SIZE
from learning.jetbot_v3_actor import JetbotDepthActorCritic


class DepthPolicyTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(42)

    def test_default_forward_and_squashed_likelihood(self):
        size = OBS_SIZE + 48 * 64
        model = JetbotDepthActorCritic(size, size, 2)
        obs = torch.rand(8, size)
        actions = model.act(obs)
        self.assertEqual(actions.shape, (8, 2))
        self.assertTrue((actions.abs() <= 1).all())
        self.assertEqual(model.evaluate(obs).shape, (8, 1))
        torch.testing.assert_close(model.act_inference(obs), model.action_mean.tanh())
        torch.testing.assert_close(model.action_std, torch.full_like(actions, 0.35))
        expected = TransformedDistribution(model.distribution, [TanhTransform()])
        torch.testing.assert_close(model.get_actions_log_prob(actions),
                                   expected.log_prob(actions).sum(-1))

    def test_both_networks_respond_to_scan_and_spatial_depth(self):
        size = OBS_SIZE + 48 * 64
        model = JetbotDepthActorCritic(size, size, 2)
        obs = torch.ones(3, size)
        depth = obs[:, OBS_SIZE:].reshape(3, 48, 64)
        depth[:2, :, :32] = 0.1
        depth[2, :, 32:] = 0.1
        obs[1, :NUM_RAYS] = 0.1
        for prediction in (model.act_inference(obs), model.evaluate(obs)):
            # Only the scan changes in row 1. Row 2 mirrors the depth image.
            self.assertFalse(torch.allclose(prediction[0], prediction[1]))
            self.assertFalse(torch.allclose(prediction[0], prediction[2]))

    def test_ppo_minibatch_updates_both_encoders_and_heads(self):
        size = OBS_SIZE + 17 * 23
        model = JetbotDepthActorCritic(size, size, 2, depth_height=17, depth_width=23,
                                       actor_hidden_dims=[32], critic_hidden_dims=[16])
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        obs = torch.rand(8, size)
        with torch.no_grad():
            actions = model.act(obs)
            old_log_prob = model.get_actions_log_prob(actions)
        advantages = torch.linspace(-1, 1, len(obs))
        model.act(obs, masks=None, hidden_states=None)
        ratio = (model.get_actions_log_prob(actions) - old_log_prob).exp()
        surrogate = torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages)
        values = model.evaluate(obs, masks=None, hidden_states=None).squeeze(-1)
        loss = -surrogate.mean() + (values - advantages).square().mean() - 0.001 * model.entropy.mean()
        loss.backward()
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        optimizer.step()
        for name, param in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertTrue(torch.isfinite(param).all())
                self.assertFalse(torch.equal(before[name], param))

    def test_deterministic_torchscript_round_trip(self):
        size = OBS_SIZE + 48 * 64
        model = JetbotDepthActorCritic(size, size, 2)
        buffer = io.BytesIO()
        torch.jit.save(torch.jit.script(model.actor), buffer)
        buffer.seek(0)
        policy = torch.jit.load(buffer)
        for batch in (1, 5):
            obs = torch.rand(batch, size)
            torch.testing.assert_close(policy(obs), model.act_inference(obs))

    def test_rejects_incompatible_shapes(self):
        size = OBS_SIZE + 48 * 64
        for args in ((OBS_SIZE, size, 2), (size, OBS_SIZE, 2), (size, size, 1),
                     (OBS_SIZE, OBS_SIZE, 2, 0, 64)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                JetbotDepthActorCritic(*args)
        model = JetbotDepthActorCritic(size, size, 2)
        with self.assertRaises(ValueError):
            model.act_inference(torch.rand(2, OBS_SIZE))


if __name__ == "__main__":
    unittest.main()
