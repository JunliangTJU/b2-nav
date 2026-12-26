"""CPU-only check of Demo 1 motion selection, independent of parking control."""
from contextlib import redirect_stderr
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from navigation.close_stop import CloseStopDrive, OneWayDrive
from navigation.incremental_drive import IncrementalDrive
from navigation.moving_pass import MovingPassDrive, CrossingTrialDrive
from navigation.shuttle_drive import ShuttleDrive
from scripts.demo import run_online_slam
from scripts.demo.check_incremental import entry_miss

with patch.dict(sys.modules, run_online_slam=run_online_slam):
    from scripts.demo.run_online_nav import parse_args, truck_profile, incremental_controller


class OneWayEntryTests(unittest.TestCase):
    def mission(self, mode, *opts):
        return parse_args(['u5', f'inc_{mode}_20261223_000000_000000', '--incremental', *opts])

    def test_close_stop_and_scene_motion_are_independent(self):
        for tag, opts, scene, driver in (
            ('oneway', ['--close-stop'], False, OneWayDrive),
            ('revisit', [], False, IncrementalDrive),
            ('shuttle', ['--shuttle'], True, ShuttleDrive),
            ('shuttle', ['--shuttle','--close-stop'], 'close', CloseStopDrive),
            ('shuttle', ['--shuttle','--close-stop','--moving-pass'], 'moving', MovingPassDrive),
            ('shuttle', ['--shuttle','--close-stop','--moving-pass','--crossing-trial'],
             'moving', CrossingTrialDrive),
        ):
            with self.subTest(opts=opts):
                args = self.mission(tag, *opts)
                self.assertEqual(truck_profile(args), scene)
                self.assertIs(incremental_controller(args), driver)

    def test_oneway_rejects_ambiguous_labels_and_scene_controls(self):
        for opts in ([], ['--close-stop','--shuttle'], ['--close-stop','--moving-pass'],
                     ['--close-stop','--stationary'], ['--close-stop','--scene','detour']):
            with self.subTest(opts=opts), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.mission('oneway', *opts)

    def test_retry_must_not_initiate_a_sweep_or_move(self):
        def look(t,decision):
            return dict(sim_time=t, step=1, stage='initial', decision=decision,
                        xy=None, initial_ready=False, verification_ready=False)
        logs=[{},look(1.,'API_ERROR'),look(1.5,'NO_MATCH')]
        ticks={t:dict(command=[0.,0.]) for t in (1.,1.25,1.5)}
        start=[dict(sim_time=1.5)]
        self.assertTrue(entry_miss(logs,start,ticks))
        self.assertFalse(entry_miss(logs,[dict(sim_time=1.)],ticks))
        self.assertFalse(entry_miss(logs[:-1],start,ticks))
        ticks[1.25]['command']=[0.,.1]
        self.assertFalse(entry_miss(logs,start,ticks))
        ticks[1.25]['command']=[0.,0.]
        logs[1]['decision']='ACCEPT'
        self.assertFalse(entry_miss(logs,start,ticks))

    def test_only_stable_live_ranges_can_start_early_verification(self):
        drive=object.__new__(OneWayDrive)
        drive.vision=SimpleNamespace(kind='beside')
        drive.path_id=3
        drive.vel=[0.,0.]
        def sample(i, frame=None, distance=.482):
            drive.now=i/15.
            return drive.brake_range(distance, i if frame is None else frame)
        self.assertEqual([sample(i,0) for i in range(8)], [.466]*8)
        self.assertEqual([sample(i) for i in range(8,13)], [.466]*4+[.49])
        self.assertEqual(sample(13,distance=.501), .466)
        self.assertEqual(sample(14), .466)
        drive.vel=[.02,0.]
        self.assertEqual([sample(i) for i in range(15,23)], [.466]*8)
        drive.vel=[0.,0.]
        self.assertEqual([sample(i) for i in range(23,27)], [.466]*4)
        drive.path_id=4
        self.assertEqual(sample(27), .466)
        drive.vision.kind='single'
        drive.path_id=5
        self.assertEqual([sample(i) for i in range(28,34)], [.466]*4+[.49]*2)
        drive.vision.kind='revisit'
        self.assertEqual(sample(34), .50)

    def test_only_bin_can_switch_to_an_observed_clear_side(self):
        drive=object.__new__(OneWayDrive)
        drive.step_index=2
        drive.vision=SimpleNamespace(kind='beside')
        drive.locked=True
        drive.goal=[.65,0.]
        drive.pose=[.43,0.,0.]
        drive.target=[1.,0.]
        drive.choose,drive.event=Mock(),Mock()
        drive.grid=Mock()
        self.assertFalse(drive.change_approach())
        drive.vision.kind='revisit'
        self.assertFalse(drive.change_approach())
        drive.vision.kind='single'
        drive.grid.path_gap.return_value=-.1
        self.assertFalse(drive.change_approach())
        drive.choose.assert_not_called()
        drive.grid.path_gap.side_effect=lambda segment: .15 if segment[-1][1]>.1 else -.1
        self.assertTrue(drive.change_approach())
        self.assertEqual(drive.choose.call_args.args[0],'approach')
        self.assertGreater(drive.choose.call_args.args[1][0][1],.1)
        self.assertTrue(drive.locked)
        self.assertEqual(drive.target,[1.,0.])

    def test_face_on_range_is_rechecked_before_accepting_bin(self):
        drive=object.__new__(OneWayDrive)
        drive.phase='verify'
        drive.vision=SimpleNamespace(kind='single',call_id=8,
            row=dict(decision='ACCEPT',xy=[.512,0.],checks=[dict(surface_distance_m=.512)]))
        drive.grid=Mock()
        drive.grid.path_gap.side_effect=lambda path:.135 if path[-1][1]>.1 else -.05
        drive.pose=[0.,0.,0.]
        drive.locked=True
        drive.choose,drive.event=Mock(),Mock()
        def camera():
            drive.vision.call_id+=1
            return (0.,0.)
        with patch.object(CloseStopDrive,'decide',side_effect=camera):
            self.assertEqual(drive.decide(),(0.,0.))
            self.assertEqual(drive.choose.call_args.args[0],'approach')
            self.assertGreater(drive.choose.call_args.args[1][0][1],.1)
            self.assertEqual(drive.event.call_args.args[0],'range_correction')
            self.assertTrue(drive.locked)
            drive.vision.row['decision']='NO_MATCH'
            drive.decide()
            drive.vision.row['decision']='ACCEPT'
            drive.vision.row['checks'][-1]['surface_distance_m']=.50
            drive.decide()
            drive.choose.assert_called_once()
            drive.vision.row['checks'][-1]['surface_distance_m']=.52
            drive.decide()
            drive.decide()
            self.assertEqual(drive.choose.call_count,2)
