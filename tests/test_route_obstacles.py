"""Offline sensor tests for route blockage and direct free-space observations."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from perception.approach import ApproachMap
from perception.rgbd import optical_to_map
from perception.route_obstacles import observed_clear, observed_obstacles


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / 'outputs/runs/scenes/p1_detour_final'
MAP = ROOT / 'outputs/maps/warehouse_detour.yaml'


def laser(ranges, start=0.):
    return SimpleNamespace(ranges=ranges, angle_min=start, angle_increment=math.tau / len(ranges),
                           range_min=.05, range_max=30.)


class SensorEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.grid = ApproachMap(np.zeros((200, 200), bool), .05, (-5., -5., 0.), .10)
        self.pose = (0., 0., 0.)
        self.k = np.array([[100., 0., 50.], [0., 100., 40.], [0., 0., 1.]])
        self.transform = optical_to_map(self.pose, {'translate': [0., 0., .65]})

    def test_low_fork_survives_but_floor_overhead_and_isolated_pixels_do_not(self):
        depth = np.full((80, 100, 1), np.inf)
        depth[70, 48:53] = 2.     # z = .05 m
        depth[72:, :] = 2.       # z <= .01 m
        depth[:15] = 2.          # above robot and camera
        depth[60, 25] = 2.       # single noisy pixel
        depth[63, 45] = np.nan
        result = observed_obstacles(self.grid, self.pose, None, depth, self.k, self.transform)
        self.assertTrue(result['depth'])
        self.assertTrue(all(abs(x - 2.) < 1e-6 and abs(y) < .05 for x, y in result['depth']))
        self.assertEqual(result['scan'], [])
        self.assertFalse(self.grid.occupied.any())
        self.grid.occupied[self.grid.cell((2., 0.))] = True
        static = observed_obstacles(self.grid, self.pose, None, depth, self.k, self.transform)
        self.assertEqual(static['depth'], [])

    def test_full_scan_rotated_frame_static_margin_and_range_limits(self):
        r = np.full(720, np.inf)
        r[0], r[180], r[360], r[540] = 1., 1.2, 1.3, 1.4
        r[5:10] = [np.nan, .01, 31., -1., 5.9]
        self.grid.occupied[self.grid.cell((1.25, 0.))] = True
        result = observed_obstacles(self.grid, (0., 0., math.pi/2), laser(r, -math.pi),
                                    None, None, None)
        np.testing.assert_allclose(result['scan'], [[.0058, -1.], [-1.3942, 0.], [.0058, 1.3]],
                                   atol=1e-6)
        self.assertEqual(result['depth'], [])
        json.dumps(result, allow_nan=False)

    def test_scan_reversal_and_obstructions(self):
        # The same old point can be seen behind the current robot, outside camera FOV.
        r = np.full(720, np.inf)
        for value, expected in [(np.inf, False), (np.nan, False), (1., False), (2., False),
                                (2.08, False), (40., False), (3., True)]:
            r[0] = value
            evidence = observed_clear([[2., 0.]], (0., 0., math.pi), laser(r, -math.pi),
                                      None, None, None)
            self.assertEqual(evidence['clear'], expected)
        self.assertFalse(observed_clear([], self.pose, laser(r), None, None, None)['clear'])
        self.assertFalse(observed_clear([[2., 0.]], self.pose, None, None, None, None)['clear'])
        for bad in ([[2., np.nan]], [[2., 0., .05], [2., 0., .2]]):
            with self.assertRaises(ValueError):
                observed_clear(bad, self.pose, laser(r), None, None, None)

    def test_unseen_footprint_and_sparse_rays_are_not_clear(self):
        r = np.full(720, np.inf)
        r[0] = 4.
        evidence = observed_clear([[2., 0.], [0., 2.]], self.pose, laser(r), None, None, None)
        self.assertEqual(evidence['clear_fraction'], .5)
        self.assertFalse(evidence['clear'])
        coarse = laser([4.] * 8)
        self.assertFalse(observed_clear([[2., .5]], self.pose, coarse, None, None, None)['clear'])

    def test_low_obstacle_vetoes_laser_and_depth_requires_both_heights(self):
        depth = np.full((80, 100), 4.)
        old = [[2., 0.]]
        scan = laser(np.full(720, 4.))
        self.assertTrue(observed_clear(old, self.pose, None, depth, self.k, self.transform)['clear'])
        depth[69:73] = 2.
        result = observed_clear(old, self.pose, scan, depth, self.k, self.transform)
        self.assertEqual((result['scan_clear'], result['depth_hits']), (1, 1))
        self.assertFalse(result['clear'])
        depth[69:73] = np.inf
        self.assertFalse(observed_clear(old, self.pose, None, depth, self.k, self.transform)['clear'])
        depth[:] = 4.
        depth[61:64] = 1.  # foreground occlusion at body height
        self.assertFalse(observed_clear(old, self.pose, None, depth, self.k, self.transform)['clear'])


@unittest.skipUnless(SAMPLES.is_dir() and MAP.is_file(), 'Local P1 detached sensor captures unavailable')
class RecordedRouteTests(unittest.TestCase):
    def test_blockage_then_reopening_from_both_directions(self):
        grid = ApproachMap.load(MAP, .1)
        inputs, detections = {}, {}
        for name in ('blocked', 'encounter', 'open', 'reopened', 'return'):
            with np.load(SAMPLES / f'{name}.npz', allow_pickle=False) as data:
                # Sensor calibration used to collect this dataset. No scene objects or routes.
                pose = data['pose']
                transform = optical_to_map(pose, {'translate': [.115, 0., .65], 'pitch_deg': -20})
                inputs[name] = pose, laser(data['scan']), data['depth'], data['intrinsics'], transform
            detections[name] = observed_obstacles(grid, *inputs[name])
        # A parked vehicle outside the route still has visible low returns.
        for name in ('open', 'reopened', 'return'):
            for point in detections[name]['depth']:
                self.assertFalse(observed_clear([point], *inputs[name])['clear'])
        for old in ('blocked', 'encounter'):
            depth = detections[old]['depth']
            scan = detections[old]['scan']
            self.assertTrue(scan and depth)
            self.assertGreater(np.ptp(np.asarray(depth)[:, 0]), np.ptp(np.asarray(scan)[:, 0]))
            for name, sensors in inputs.items():
                with self.subTest(old=old, new=name):
                    evidence = observed_clear(depth + scan, *sensors)
                    json.dumps(evidence, allow_nan=False)
                    if name in ('blocked', 'encounter'):
                        self.assertFalse(evidence['clear'])
                        self.assertGreater(evidence['hit_points'], 0)
                    else:
                        self.assertTrue(evidence['clear'])
                        self.assertEqual(evidence['hit_points'], 0)
                        self.assertGreater(evidence['scan_clear'], 0)
                        self.assertGreater(evidence['depth_clear'], 0)
                        # Low returns remain in view but are outside the old footprint.
                        self.assertTrue(detections[name]['depth'])
                        self.assertGreater(min(x for x, _ in detections[name]['depth']),
                                           max(x for x, _ in depth))


if __name__ == '__main__':
    unittest.main()
