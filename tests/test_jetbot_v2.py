import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.distributions import TransformedDistribution,TanhTransform

from learning.jetbot_actor import JetbotSquashedActorCritic
from learning.jetbot_paths import plan_path,path_target
from learning.jetbot_policy import apply_command,contract,normalized_command,velocity_command,clearance
from navigation.ppo_controller import PpoPolicy


class SmoothPolicyTests(unittest.TestCase):
    def test_v1_contract_and_commands_unchanged(self):
        old=Path('outputs/training/jetbot_ppo/jetbot_16g_run01/policy_contract.json')
        if old.exists():
            self.assertEqual(contract(1),json.loads(old.read_text()))
        action=torch.tensor([[3.,-4.]])
        self.assertTrue(torch.equal(apply_command(action,torch.zeros_like(action),version=1),velocity_command(action)))

    def test_acceleration_and_executed_feedback(self):
        command=torch.zeros((1,2))
        for i in range(80):
            requested=torch.tensor([[1.,1. if i<40 else -1.]])
            nxt=apply_command(requested,command,.05,2)
            self.assertTrue(((nxt-command).abs()<=torch.tensor([.025,.1])+1e-6).all())
            torch.testing.assert_close(velocity_command(normalized_command(nxt)),nxt)
            command=nxt

    def test_squashed_likelihood_has_jacobian_and_finite_gradients(self):
        actor=JetbotSquashedActorCritic(43,43,2)
        obs=torch.randn(64,43)
        action=actor.act(obs)
        self.assertTrue((action.abs()<=1).all())
        expected=TransformedDistribution(actor.distribution,[TanhTransform()]).log_prob(action).sum(-1)
        torch.testing.assert_close(actor.get_actions_log_prob(action),expected,atol=2e-5,rtol=2e-5)
        loss=-actor.get_actions_log_prob(action).mean()-.001*actor.entropy.mean()
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None))
        self.assertTrue(torch.isfinite(actor.get_actions_log_prob(torch.tensor([[1.,-1.]]).expand(64,-1))).all())
        scripted=torch.jit.script(actor.actor)
        torch.testing.assert_close(scripted(obs),actor.act_inference(obs))

    def test_deployment_uses_exact_v2_limiter_and_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);(run/'exported').mkdir()
            (run/'policy_contract.json').write_text(json.dumps(contract(2)))
            actor=JetbotSquashedActorCritic(43,43,2)
            with torch.no_grad():
                for p in actor.actor.parameters():p.zero_()
                actor.actor[-2].bias.copy_(torch.tensor([1.,1.]))
            path=run/'exported/policy.pt';torch.jit.script(actor.actor).save(str(path))
            # Avoid an external map fixture; the map adapter is independently tested.
            from unittest.mock import patch
            from types import SimpleNamespace as NS
            with patch('navigation.ppo_controller.MapScanner',return_value=NS(ranges=lambda pose:np.ones(36,dtype=np.float32)*5)):
                policy=PpoPolicy(path,'unused')
            previous=torch.zeros((1,2))
            for _ in range(20):
                cmd,_,action=policy.command((0,0,0),(1,0),(0,0),np.ones(36,dtype=np.float32)*5)
                expected=apply_command(torch.tensor([action]),previous,.05,2)
                torch.testing.assert_close(torch.tensor([cmd]),expected)
                torch.testing.assert_close(policy.previous,normalized_command(expected))
                previous=expected

    def test_moving_target_does_not_fake_progress_reward(self):
        paths=torch.tensor([[[0.,0.],[1.,0.],[1.,2.],[1.,2.]]])
        xy=torch.tensor([[.4,.1]])
        target,potential=path_target(paths,xy,1.2)
        torch.testing.assert_close(target,torch.tensor([[1.,.6]]))
        _,changed=path_target(paths,xy,.6)
        torch.testing.assert_close(changed,potential)
        self.assertAlmostEqual(potential.item(),2.7,places=5)

    def test_paths_do_not_cut_through_boxes(self):
        rng=np.random.default_rng(42)
        anchors=np.array([[-.9,-.85],[.9,.85],[-.9,.85],[.9,-.85]])
        for _ in range(40):
            boxes=anchors+rng.uniform(-.25,.25,(4,2))
            active=np.ones(4,bool)
            def free():
                while True:
                    p=rng.uniform(-2.05,2.05,2)
                    if clearance(torch.tensor(p[None]),torch.tensor(boxes[None]),torch.tensor(active[None]),.3,2.5).item()>.25:return p
            path=plan_path(free(),free(),boxes,active)
            samples=np.concatenate([a[None]+np.linspace(0,1,11)[:,None]*(b-a) for a,b in zip(path[:-1],path[1:])])
            gap=clearance(torch.tensor(samples),torch.tensor(boxes[None]).expand(len(samples),-1,-1),
                           torch.tensor(active[None]).expand(len(samples),-1),.3,2.5)
            self.assertTrue((gap>0).all())


if __name__=='__main__':unittest.main()
