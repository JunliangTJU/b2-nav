"""Online sensor fusion, controller and deterministic audit, without ROS or Kit."""
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from navigation.online_policy import ObservedScanner, OnlinePolicy
from scripts.demo.replay_policy import replay


WEIGHTS = (Path(__file__).resolve().parents[1] /
           'outputs/training/jetbot_ppo/v3_2700_temporal_deploy/exported/policy.pt')


class EvidenceTests(unittest.TestCase):
    def test_expansion_relocates_bins_and_ignores_unknowns(self):
        scanner = ObservedScanner()
        with self.assertRaises(RuntimeError):
            scanner.ranges([0., 0., 0.])
        origin = [-.05, -.05, 0.]
        cells = np.full((3, 11), -1, np.int8)
        cells[0, -1] = 100
        scanner.update(cells, dict(map_id=1, resolution=.1, origin=origin))
        expected = np.full(36, 5.)
        expected[0] = 1.
        np.testing.assert_allclose(scanner.ranges([0., 0., 0.]), expected)
        cells = np.pad(cells, ((5,0),(5,0)), constant_values=-1)
        scanner.update(cells, dict(map_id=2, resolution=.1, origin=[-.55,-.55,0.]))
        np.testing.assert_allclose(scanner.ranges([0., 0., math.pi/2]), np.roll(expected, -9))


@unittest.skipUnless(WEIGHTS.is_file(), 'Temporal V3 export required')
class PolicyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.raw = np.full((480, 640), 2.5, np.float32)
        self.frame = dict(rendering_frame=45, distance_to_image_plane=self.raw)
        config = dict(mount=dict(translate=[.115, 0, .65], pitch_deg=-20),
                      optics=dict(focal_length=.75, horizontal_aperture=2.0955))
        rig = NS(cfg_camera={'camera': config},
                 camera=NS(get_current_frame=Mock(return_value=self.frame)),
                 get_intrinsics=lambda: np.array([[229., 0., 320.], [0., 229., 240.], [0., 0., 1.]]))
        with patch('navigation.ppo_controller.ApproachMap.load', side_effect=AssertionError):
            self.drive = OnlinePolicy(self.root, WEIGHTS, rig)
        self.addCleanup(self.drive.close)
        self.drive.plan_id = 0
        self.drive.laser(NS(ranges=np.full(720, 4.), angle_min=0., angle_increment=math.pi/360,
                            range_min=.05, range_max=30., header=NS(stamp=NS(sec=1, nanosec=0))))
        meta = dict(map_id=1, resolution=.1, origin=[-.05, -.05, 0.], file='grid.npy', sim_time=.9)
        cells = np.zeros((30, 30), np.int8)
        cells[-1, 0] = 100
        self.drive.set_map(cells, meta)
        np.save(self.root/meta['file'], cells)
        (self.root/'maps.jsonl').write_text(json.dumps(meta))
        self.path = [[0., 0.], [2., 0.]]
        self.pose = [0., 0., 0.]

    def tick(self, now):
        return self.drive.follow(now, self.pose, self.path, None, [0., 0.])

    def test_no_motion_on_missing_input_and_obstacle(self):
        self.assertEqual(self.tick(1.)[1]['mode'], 'ppo')
        self.assertEqual(self.tick(1.29)[1]['interlock'], 'depth')
        self.frame['rendering_frame'] += 1
        self.raw.fill(.22)
        self.assertEqual(self.tick(1.3)[1]['interlock'], 'obstacle')
        self.assertEqual(self.tick(1.4)[1]['interlock'], 'laser')
        self.pose = None
        self.assertEqual(self.tick(1.5)[0], (0., 0.))
        self.assertEqual(self.tick(1.5)[1]['interlock'], 'localization')

    def test_alignment_never_claims_policy_inference(self):
        self.pose[2] = math.pi
        command, trace = self.tick(1.)
        self.assertEqual((command[0], trace['mode']), (0., 'path_alignment'))
        self.assertIsNone(trace['control_id'])
        self.assertEqual(self.drive.stats['control_steps'], 0)

    def test_cadence_record_replay_and_map_corruption(self):
        self.assertEqual(self.tick(1.)[1]['control_id'], 0)
        self.assertEqual(self.tick(1.02)[1]['control_id'], 0)
        self.assertEqual(self.tick(1.05)[1]['control_id'], 1)
        self.drive.stop()
        self.frame['rendering_frame'] += 1
        self.assertEqual(self.tick(1.1)[1]['control_id'], 2)
        self.drive.close()
        path = dict(path_id=0, requested_at=.93, sim_time=.96, map_id=1,
                    goal=[2.02, .01], path=self.path, phase='approach')
        (self.root/'paths.jsonl').write_text(json.dumps(path))
        report = self.root/'result.json'
        report.write_text(json.dumps(dict(ppo=self.drive.stats)))
        result = replay(report)
        self.assertTrue(result['ok'])
        self.assertEqual((result['control_steps'], result['depth_frames'], result['resets']), (3,2,2))
        np.save(self.root/'grid.npy', np.zeros((30, 30), np.int8))
        with self.assertRaisesRegex(ValueError, 'map_ranges'):
            replay(report)


if __name__ == '__main__':
    unittest.main()
