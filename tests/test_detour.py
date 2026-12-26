"""P3 route monitoring. Simulated sensor streams, no simulator or ROS runtime."""
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from navigation.detour import RouteMonitor, corridor


ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT/'outputs/maps/warehouse_detour.yaml'


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.watch = RouteMonitor(MAP)
        self.origin = [4.43, 3.8, 1.57]
        self.goal = [4.43, 9.92, 1.57]
        self.watch.begin(self.goal)
        self.initial, _ = self.watch.plan(0., self.origin, [self.origin[:2], self.goal[:2]])
        self.occupied = [[float(x), 7.] for x in np.arange(3.49, 5.43, .05)]
        self.free = dict(depth=[], scan=[])

    def frame(self, index, blocked=True, clear=False, path=None):
        return self.watch.update(index*.15, self.origin, self.initial if path is None else path,
                                 dict(depth=self.occupied, scan=[]) if blocked else self.free,
                                 {'clear': clear}, index, index*.15)

    def block(self):
        for i in range(1, 16):
            self.assertEqual(self.frame(i), 'brake')
        self.assertEqual(self.frame(16), 'replan')
        self.assertIsNone(self.watch.hold)
        self.assertTrue(self.watch.rerouting)
        self.assertTrue(self.watch.memory)

    def test_persistent_block_same_goal_reject_stale_navfn_path(self):
        self.block()
        path, source = self.watch.plan(2.5, self.origin, self.initial)
        self.assertEqual(source, 'Astar_fused')
        self.assertEqual(path[-1], self.goal[:2])
        self.assertTrue(self.watch.planner.valid(path, self.occupied))
        self.assertLess(min(p[0] for p in path), 2.)
        self.assertEqual([event['event'] for event in self.watch.data['events']],
                         ['planned', 'brake', 'blocked', 'rerouted'])
        self.assertEqual(self.watch.data['plans'][1]['goal'], self.watch.data['plans'][0]['goal'])

    def test_transient_and_discontinuous_detection_do_not_force_reroute(self):
        for i in range(1, 5):
            self.assertEqual(self.frame(i), 'brake')
        self.assertEqual(self.frame(30), 'brake')
        for i in range(31, 33):
            self.assertEqual(self.frame(i, False), 'brake')
        self.assertEqual(self.frame(33, False), 'drive')
        self.assertFalse(self.watch.memory)
        self.assertEqual(self.watch.data['events'][-1]['event'], 'transient')

    def test_memory_survives_new_leg_until_confirmed_by_fresh_clear_observations(self):
        self.block()
        self.watch.begin(self.origin)
        for i in range(30, 40):
            self.frame(i, False, path=[])
        self.assertTrue(self.watch.memory)
        for i in range(40, 42):
            self.frame(i, False, True, path=[])
        self.frame(42, True, True, path=[])
        self.assertTrue(self.watch.memory)
        for i in range(43, 46):
            self.frame(i, False, True, path=[])
        self.assertFalse(self.watch.memory)
        self.assertEqual(self.watch.data['events'][-1]['event'], 'cleared')

    def test_no_safe_route(self):
        self.block()
        self.watch.memory += [[float(x), 7.] for x in np.arange(-10., 9., .05)]
        self.assertFalse(self.watch.plan(2.5, self.origin, self.initial)[0])
        self.assertEqual(self.watch.data['events'][-1]['event'], 'no_route')

    def test_only_upcoming_corridor(self):
        path = [[0., y] for y in range(12)]
        self.assertEqual(corridor(path, [0., 3., 0.], [[0., 1.], [0., 4.], [1., 4.], [0., 10.]], .4),
                         [[0., 4.]])

    def test_stale_scan_or_frozen_depth_cannot_supply_evidence(self):
        frame = dict(rendering_frame=10, distance_to_image_plane=np.ones((2, 2)))
        rig = NS(camera=NS(get_current_frame=lambda **kw: frame),
                 get_intrinsics=lambda: np.eye(3), cfg_camera={'camera':{'mount':{'translate':[0,0,.65]}}})
        def sample(t, stamp):
            return self.watch.sample(t, self.origin, self.initial, NS(), stamp, rig)
        with patch('navigation.detour.observed_obstacles', return_value=dict(depth=self.occupied, scan=[])):
            self.assertEqual(sample(1., .2), 'wait_sensor')
            self.assertEqual(sample(1., 1.), 'brake')
            self.assertEqual(sample(2., 2.), 'wait_sensor')
            frame['rendering_frame'] = 11
            self.assertEqual(sample(2.1, 1.), 'wait_sensor')
        self.assertEqual(len(self.watch.data['observations']), 1)

    def test_alignment_checks_nearby_points_and_refreshes_full_corridor(self):
        def probe(now, points, turning):
            return self.watch.update(now, self.origin, self.initial, dict(depth=points, scan=[]),
                                     {}, int(now*10), now, turning=turning)
        self.assertEqual(probe(1., self.occupied, True), 'drive')
        self.assertEqual(probe(1.2, self.occupied, False), 'brake')
        self.watch.begin(self.goal)
        close = [[x, self.origin[1]+.5] for x in (4.3, 4.4, 4.5, 4.6)]
        self.assertEqual(probe(2., close, True), 'brake')

    def test_mid_scan_heading_compensation(self):
        rig = NS(camera=NS(get_current_frame=lambda **kw: dict(
                     rendering_frame=52, distance_to_image_plane=np.ones((2, 2)))),
                 get_intrinsics=lambda: np.eye(3), cfg_camera={'camera':{'mount':{'translate':[0,0,.65]}}})
        self.watch.data['trajectory'] = [[t, 1., 2., angle, 1, 0., 1.] for t, angle in
                                         ((.85, 0.), (.9, .05), (.95, .10), (1., .15))]
        with patch('navigation.detour.observed_obstacles', return_value=self.free) as detector:
            self.watch.sample(1., [1., 2., .15], self.initial, NS(scan_time=.1), .95, rig)
        self.assertEqual(detector.call_args.kwargs['scan_pose'], [1., 2., .05])
