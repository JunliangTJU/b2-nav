"""CPU checks of the scene state machine and the existing crossing recorder."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import yaml

from scripts import run_nav2_warehouse as runner
from sim.forklift_crossing import ForkliftCrossing, footprint_gap
from sim.mission_forklift import MissionForklift, MissionForkliftMotion


def config(mode='revisit', **overrides):
    result = dict(mode=mode, size=[2., .8, 1.2], waypoints=[[3., 4.], [-1., 4.]],
                  speed_mps=1., initial_delay_s=0., trigger_step=2,
                  trigger_zone=[-1., .5, 1., 2.], min_travel_m=1.)
    if mode == 'detour':
        result.update(side_zone=[2., 3., 4., 6.], release_zone=[2., 7., 5., 9.])
    result.update(overrides)
    return result


def advance(truck, now, x=0., y=1., *, step=2, plan=True, yaw=0.):
    return truck.advance(now, step=step, robot=(x, y, yaw), has_plan=plan)


class MissionForkliftTests(unittest.TestCase):
    def test_start_requires_second_step_plan_real_travel_and_zone(self):
        truck = MissionForkliftMotion(config())
        initial = (3., 4., math.pi)
        self.assertEqual(advance(truck, 0., y=-5., step=1), initial)
        self.assertEqual(advance(truck, 100., step=1), initial)
        self.assertEqual(advance(truck, 200., plan=False), initial)
        advance(truck, 201., y=0.)
        for i in range(20):
            advance(truck, 202. + i, y=.9 if i % 2 else .1, yaw=math.pi * i)
        advance(truck, 222., x=2.)    # moved enough, outside bounds
        advance(truck, 223., plan=False)
        advance(truck, 224., step=3)
        self.assertIsNone(truck.start_time)
        self.assertEqual(advance(truck, 225.), initial)
        self.assertEqual(truck.start_time, 225.)
        self.assertEqual(truck.data['events'][-1]['travel_m'], 1.)
        self.assertEqual(truck.phase, 'crossing')

    def test_revisit_continues_without_a_plan_then_stays_at_b(self):
        truck = MissionForkliftMotion(config())
        advance(truck, 0., y=0.)
        advance(truck, 1.)
        self.assertEqual(advance(truck, 2.5, plan=False), (1.5, 4., math.pi))
        self.assertEqual(advance(truck, 5.), (-1., 4., math.pi))
        for now, step in [(50., 3), (100., 2)]:
            self.assertEqual(advance(truck, now, step=step), (-1., 4., math.pi))
        self.assertEqual(truck.data['end_time'], 5.)
        self.assertEqual([(e['event'], e['sim_time']) for e in truck.data['events']],
                         [('plan_ready', 0.), ('crossing', 1.), ('parked', 5.)])

    def test_blockage_cannot_time_out_or_release_on_a_shortcut(self):
        truck = MissionForkliftMotion(config('detour'))
        advance(truck, 0., y=0.)
        advance(truck, 1.)
        advance(truck, 2., 3., 4.)  # too early, crossing still in progress
        advance(truck, 5.)
        advance(truck, 1000., 3., 8.)  # north end without a side passage
        advance(truck, 1001., 3., 4.)
        advance(truck, 1002., 3., 2.)  # turned around
        advance(truck, 1003., 3., 8.)
        advance(truck, 1004., 3., 4., step=3)
        advance(truck, 1005., 3., 4.)
        advance(truck, 1006., 1., 4.)  # exited laterally before reaching the north end
        self.assertEqual(advance(truck, 10000., 3., 8.), (-1., 4., math.pi))
        self.assertEqual(truck.phase, 'blocked')
        self.assertIsNone(truck.data['end_time'])
        self.assertTrue(math.isinf(truck.total_T))
        json.dumps(truck.data, allow_nan=False)

    def test_real_side_passage_then_reverse_without_turning(self):
        truck = MissionForkliftMotion(config('detour'))
        advance(truck, 0., y=0.)
        advance(truck, 1.)
        advance(truck, 5.)
        advance(truck, 7., 3., 4.)
        advance(truck, 8., 3., 6.)
        self.assertEqual(advance(truck, 9., 3., 7.), (-1., 4., math.pi))
        self.assertEqual(truck.phase, 'reversing')
        self.assertEqual(advance(truck, 11., step=3), (1., 4., math.pi))
        self.assertEqual(advance(truck, 13., step=3), (3., 4., math.pi))
        self.assertEqual(advance(truck, 30.), (3., 4., math.pi))
        self.assertEqual(truck.total_T, 12.)
        self.assertEqual(truck.data['end_time'], 13.)
        self.assertEqual([e['event'] for e in truck.data['events']],
                         ['plan_ready', 'crossing', 'blocked', 'side_entered',
                          'reversing', 'returned'])
        self.assertEqual(truck.data['events'][-1]['step'], 3)
        self.assertEqual(truck.data['events'][-1]['truck'], [3., 4., math.pi])

    def test_constant_speed_on_both_legs_at_physics_cadence(self):
        truck = MissionForkliftMotion(config('detour', speed_mps=.75,
                                              waypoints=[[4., 6.], [1., 2.]]))
        advance(truck, 0., y=0.)
        initial = last = advance(truck, 1.)
        for frame in range(1, 1201):
            t = 1. + frame / 60.
            x, y = (0., 1.) if t < 8. else (3., min(8., 4. + t - 8.))
            pose = advance(truck, t, x, y)
            self.assertEqual(pose[2], initial[2])
            self.assertLessEqual(math.dist(last[:2], pose[:2]), .75 / 60 + 1e-12)
            last = pose
        self.assertEqual(last, initial)
        self.assertEqual(truck.phase, 'returned')

    def test_reject_ambiguous_geometry_and_bad_trigger(self):
        for override in [dict(mode='other'), dict(trigger_step=1), dict(speed_mps=0),
                         dict(min_travel_m=0), dict(waypoints=[[0, 0], [0, 0]]),
                         dict(trigger_zone=[0, 1, 0, 2]), dict(initial_delay_s=math.nan)]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                MissionForkliftMotion(config(**override))

    def test_isaac_adapter_initial_pose_and_inherited_clearance_and_contact_checks(self):
        # Replace just the USD construction and transform write. Keep the production
        # adapter, interpolation, sample schema and safety verdict in this test.
        def init(truck, cfg, asset_root, floor_z):
            truck.start_time = None
            truck.size = cfg['size']
            truck.delay = cfg['initial_delay_s']
            truck.data = dict(contact_reports=0, samples=[], min_clearance_m=None,
                              finished_crossing=False)
            truck.update(0.)

        def update(truck, elapsed):
            truck.last_pose = truck.pose_at(elapsed)

        with patch.object(ForkliftCrossing, '__init__', init), patch.object(ForkliftCrossing, 'update', update):
            truck = MissionForklift(config('detour', waypoints=[[3., 1.], [3., 5.]]), '', 0.)
            truck.trigger(2, 0.)
            self.assertIsNone(truck.start_time)
            self.assertEqual(truck.last_pose, (3., 1., math.pi / 2))
            advance(truck, 1., y=0.)
            advance(truck, 2.)
            advance(truck, 6.)
            truck.observe(6., (0., 1., 0.), (.1, 0.))
            gap = footprint_gap((0., 1.), truck.last_pose, *truck.size[:2])
            self.assertEqual(truck.data['samples'][0], [4., 0., 1., 0., 3., 5., gap, .1, 0.])
            self.assertFalse(truck.passed())
            advance(truck, 9., 4., 4.)
            advance(truck, 12., 4., 8.)
            advance(truck, 16., 4., 8.)
            truck.observe(16., (4., 8., 0.), (0., 0.))
            self.assertEqual(truck.last_pose, (3., 1., math.pi / 2))
            self.assertEqual(truck.data['phase'], 'returned')
            self.assertTrue(truck.passed())
            truck.data['contact_reports'] = 1
            self.assertFalse(truck.passed())
            truck.data['contact_reports'] = 0
            truck.observe(17., truck.last_pose, (0., 0.))
            self.assertFalse(truck.passed())
            json.dumps(truck.data, allow_nan=False)


class MissionRunnerTests(unittest.TestCase):
    def test_scene_map_and_forklift_are_independent_of_scoring_annotations(self):
        scenes = Path(__file__).resolve().parents[1] / 'configs/scenes/demos'
        for mode in ('revisit', 'detour'):
            snapshot = yaml.safe_load((scenes / f'warehouse_{mode}.yaml').read_text())
            runtime, path, enabled = runner.navigation_scene(snapshot, None, True, 'ppo')
            self.assertIn('validation', snapshot)
            self.assertNotIn('validation', runtime)
            self.assertEqual(path, snapshot['scene']['map'])
            self.assertEqual(enabled, mode)
            self.assertEqual(MissionForkliftMotion(runtime['forklift_crossing']).phase, 'ready')
            with self.assertRaisesRegex(ValueError, 'RPP'):
                runner.navigation_scene(snapshot, None, True, 'rpp')
            self.assertEqual(runner.navigation_scene(snapshot, None, False, 'rpp')[1:], (path, None))
            self.assertEqual(runner.navigation_scene(snapshot, 'override.yaml', True, 'ppo')[1:],
                             ('override.yaml', mode))
        legacy = yaml.safe_load((scenes / 'warehouse_complex_pallet.yaml').read_text())
        self.assertEqual(runner.navigation_scene(legacy, None, True, 'rpp')[1:],
                         ('outputs/maps/wh_map.yaml', None))

    def test_only_the_current_ppo_submission_can_trigger_a_search_or_drive(self):
        from navigation.execution import NavigationExecution
        from navigation.ppo_controller import PpoGoalHandle, PpoNavigationClient

        client = PpoNavigationClient.__new__(PpoNavigationClient)
        client.policy = Mock()
        client.bridge = NS(motion_enabled=True, apply_velocity=Mock())
        client.depth_input = client.handle = None
        client.stats = {}
        truck = MissionForkliftMotion(config())
        origin, zone = (0., 0., 0.), (0., 1., 0.)
        move = runner.advance_mission_forklift
        move(truck, 0., 0, origin, None)
        first = NavigationExecution(client, lambda *args: NS(pose=args), backend='ppo')
        first.submit(1., 2., 'map', 1., origin)
        client.path = [(0., 0.), (1., 2.)]
        client.plan_started = 1.
        move(truck, 1., 1, origin, first)
        move(truck, 2., 1, zone, first)
        self.assertEqual(truck.data['events'], [])
        client.finish(4, 'PPO_GOAL_REACHED')
        self.assertFalse(runner.active_ppo_path(first))
        second = NavigationExecution(client, lambda *args: NS(pose=args), backend='ppo')
        move(truck, 100., 2, zone, second)  # old path still on the shared client
        search_id = second.submit(0., 2., 'map', 101., origin)
        self.assertIsNone(client.path)
        move(truck, 101., 2, zone, second)
        client.path = [(0., 0.), (0., 2.)]
        self.assertFalse(runner.active_ppo_path(second))  # request still predates submission
        client.plan_started, client.plan_id = 101.1, 4
        with patch.object(client, 'handle', PpoGoalHandle(client)):  # live, different goal
            self.assertFalse(runner.active_ppo_path(second))
        self.assertTrue(runner.active_ppo_path(second))  # first pump before update()
        move(truck, 101.2, 2, origin, second)
        second.update(101.3, origin)
        client.bridge.motion_enabled = False
        move(truck, 102., 2, zone, second)
        self.assertIsNone(truck.start_time)
        client.bridge.motion_enabled = True
        move(truck, 103., 2, zone, second)
        self.assertEqual(truck.start_time, 103.)
        event = truck.data['events'][-1]
        self.assertEqual((event['navigation_task_id'], event['plan_id']), (search_id, 4))
        client.finish(4, 'PPO_GOAL_REACHED')
        second.update(104., zone)
        move(truck, 105., 2, zone, second)
        self.assertEqual(truck.pose_at(2.), (1., 4., math.pi))
        second.submit(0., 3., 'map', 106., zone)
        self.assertFalse(runner.active_ppo_path(second))
        move(truck, 107., 2, zone, second)
        self.assertEqual(truck.phase, 'parked')
        self.assertEqual(truck.start_time, 103.)

    def test_forklift_captions_follow_actual_state(self):
        legacy = NS(data={}, delay=1., total_T=5.)
        self.assertEqual([runner.forklift_caption(legacy, t) for t in (0., 1., 5.)],
                         ['等待横穿', '横穿中', '已驶过'])
        for mode, expected in [('detour', ['驶入主道', '占道作业', '倒车退回', '已退回']),
                               ('revisit', ['横穿中', '已停靠', '已停靠', '已停靠'])]:
            truck = MissionForkliftMotion(config(mode))
            advance(truck, 0., y=0.)
            captions = []
            for t, y in [(1., 1.), (10., 4.), (1000., 8.), (1004., 8.)]:
                advance(truck, t, 0. if t == 1. else 3., y)
                captions.append(runner.forklift_caption(truck, t - truck.start_time))
            self.assertEqual(captions, expected)


if __name__ == '__main__':
    unittest.main()
