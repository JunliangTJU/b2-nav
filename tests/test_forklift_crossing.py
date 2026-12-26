import math
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from scripts import run_language_navigation as runner
from sim.forklift_crossing import ForkliftCrossing, footprint_gap


class ForkliftTests(unittest.TestCase):
    def test_switch_is_opt_in(self):
        args = ['--instruction', '先到空木托盘，再到蓝色小车', '--headless', '--multi-step']
        with patch.object(runner, 'cloud_key', return_value='unused'):
            for flag in (False, True):
                opts = runner.parse_args(args + (['--crossing-forklift'] if flag else []))
                cmd = runner.navigation_command(opts, 'http://127.0.0.1', 'test')
                self.assertEqual('--crossing-forklift' in cmd, flag)
                self.assertEqual('--no-obstacles' in cmd, not flag)
                self.assertIn('--headless', cmd)

    def test_oriented_distance(self):
        for yaw in [0., math.pi/3, math.pi]:
            p = (2., 3., yaw)
            c,s = math.cos(yaw),math.sin(yaw)
            self.assertAlmostEqual(footprint_gap((2+1.2*c,3+1.2*s), p, 2., .8), .1)
            self.assertAlmostEqual(footprint_gap((2-.7*s,3+.7*c), p, 2., .8), .2)
            self.assertLess(footprint_gap(p, p, 2., .8), 0.)
        self.assertAlmostEqual(footprint_gap((1.3,.8), (0,0,0), 2., .8), .4)

    def test_clock_ignores_api_wait_and_contact_fails(self):
        root = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((root/'configs/scenes/demos/warehouse_complex_pallet.yaml').read_text())['forklift_crossing']
        truck = ForkliftCrossing.__new__(ForkliftCrossing)
        truck.step = cfg['trigger_step']
        truck.start_time = None
        truck.loop = False
        truck.size = cfg['size']
        truck.waypoints = cfg['waypoints']
        truck.delay = cfg['initial_delay_s']
        truck.speed = cfg['speed_mps']
        truck._timeline = truck._build_timeline()
        truck.total_T = truck._timeline[-1][1]
        truck.data = dict(samples=[], min_clearance_m=None, finished_crossing=False, contact_reports=0)
        truck.trigger(1, 10.)
        truck.advance(99.)
        self.assertIsNone(truck.start_time)
        truck.trigger(2, 120.)
        self.assertEqual(truck.pose_at(.5)[:2], tuple(truck.waypoints[0]))
        self.assertAlmostEqual(truck.pose_at(truck.delay+1.)[0],truck.waypoints[0][0]-truck.speed)
        truck.last_pose = truck.pose_at(30.)
        self.assertEqual(truck.last_pose[:2], tuple(truck.waypoints[-1]))
        truck.observe(150., (3.,6.,0.), (0.,0.))
        self.assertTrue(truck.passed())
        truck.data['contact_reports'] = 1
        self.assertFalse(truck.passed())
