import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
import yaml

from learning.jetbot_policy import depth_contract, normalized_command
from navigation.ppo_controller import DepthInput, PpoPolicy


ROOT = Path(__file__).resolve().parents[1]


class DepthDeploymentTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT/'configs/learning/jetbot_ppo_v3.yaml').read_text())['depth']
        self.raw = np.full((480, 640), 2.5, np.float32)
        self.frame = dict(rendering_frame=15, distance_to_image_plane=self.raw)
        cfg = dict(mount=dict(translate=[.115, 0, .65], pitch_deg=-20),
                   optics=dict(focal_length=.75, horizontal_aperture=2.0955))
        self.rig = NS(camera=NS(get_current_frame=Mock(return_value=self.frame)), cfg_camera={'camera': cfg})
        self.sensor = DepthInput(self.rig, self.config)

    def test_pixel_centers_and_invalid_values(self):
        self.raw[2, 2:32:5] = [1., 0., np.inf, np.nan, -1., 8.]
        self.raw[7, 2] = 4.
        self.frame['distance_to_image_plane'] = self.raw[..., None]
        out = self.sensor.read(0.)
        self.assertEqual(out.shape, (1, 12288))
        torch.testing.assert_close(out[0, :7], torch.tensor([.2, 1., 1., 1., 1., 1., .5]))
        self.assertAlmostEqual(float(out[0, 128]), .8)
        self.assertEqual(self.raw[2, 2], 1.)
        self.assertTrue(np.isnan(self.raw[2, 17]))

    def test_cache_lifetime_and_reset(self):
        first = self.sensor.read(1.)
        self.frame['rendering_frame'] = 16
        self.raw.fill(1.)
        self.assertIs(self.sensor.read(1.05), first)
        self.assertAlmostEqual(float(self.sensor.read(1.10)[0, 0]), .2)
        self.assertEqual(self.sensor.frames, 2)
        with self.assertRaisesRegex(RuntimeError, 'stale'):
            self.sensor.read(1.4)
        self.sensor.reset()
        self.frame['distance_to_image_plane'] = None
        with self.assertRaisesRegex(RuntimeError, 'missing'):
            self.sensor.read(1.41)

    def test_incompatible_mast_or_absent_depth(self):
        self.rig.cfg_camera['camera']['mount']['pitch_deg'] = -15
        with self.assertRaisesRegex(ValueError, 'mount'):
            DepthInput(self.rig, self.config)
        self.raw.fill(np.inf)
        with self.assertRaisesRegex(RuntimeError, 'invalid depth'):
            self.sensor.read(1.)

    def test_policy_fuses_the_depth_and_limits_actions(self):
        scan = np.full(36, 2., dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'policy_contract.json').write_text(json.dumps(depth_contract(self.config)))
            path = root/'exported/policy.pt'
            path.parent.mkdir()
            path.touch()
            model = Mock(return_value=torch.tensor([[1., 1.]]))
            with patch('navigation.ppo_controller.MapScanner',return_value=NS(ranges=lambda pose:scan)), \
                 patch('torch.jit.load',return_value=NS(eval=lambda:model)):
                policy = PpoPolicy(path, 'unused')
            args = ((0,0,0), (1,0), (0,0), scan)
            with self.assertRaisesRegex(RuntimeError, 'requires live depth'):
                policy.command(*args)
            cmd, _, _ = policy.command(*args, self.sensor.read(.1))
            obs = model.call_args.args[0]
            self.assertEqual(tuple(obs.shape), (1, 12331))
            torch.testing.assert_close(obs[:, :36], torch.full((1, 36), .4))
            torch.testing.assert_close(obs[:, 43:], torch.full((1, 12288), .5))
            torch.testing.assert_close(torch.tensor([cmd]), torch.tensor([[.025, .1]]))
            torch.testing.assert_close(policy.previous, normalized_command(torch.tensor([cmd])))
