"""Offline tests of the opt-in shuttle, simulator adapter and physical replay."""
from itertools import groupby
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from sim.forklift_crossing import ForkliftCrossing
from sim.mission_forklift import MissionForklift, MissionForkliftMotion, ShuttleMotion
from scripts.demo.score_shuttle import PHASES, score_shuttle
from scripts.demo.score_online_mission import dynamics

SCENES = Path(__file__).resolve().parents[1]/'configs/scenes/demos'


def scene(name='revisit'):
    return yaml.safe_load((SCENES/f'warehouse_{name}.yaml').read_text())


def recording(block=False, close=False):
    cfg = scene()
    spec = cfg['forklift_crossing']
    motion = ShuttleMotion(spec,shuttle='close' if close else True)
    motion.data['finished_crossing']=False
    d = SimpleNamespace(cfg=cfg,ticks=[],evaluation=[],events=[],vision=[dict(step=3,stage='initial',sim_time=34.)],
        result=dict(scene='revisit',task='u5',dt=1/60.,forklift=motion.data,args=dict(shuttle=True)))
    if close:
        d.result['args']['close_stop'] = True
    robot = [4.2,4.6,0.]
    for i in range(1,2101):
        step = 1 if i<30 else 2 if i<2000 else 3
        t = i/60.
        pose = motion.advance(t,step=step,robot=robot,has_plan=step==2)
        if i>=30:
            robot=[4.2,5.2,0.]
        if block and 10.<t<13.:
            robot=[4.2,6.75,0.]
        d.ticks.append(dict(sim_time=t,step=step,command=[.2 if i==30 else 0.,0.]))
        d.evaluation.append(dict(sim_time=t,truck=pose,truck_phase=motion.phase,position=robot))
        if motion.start_time is not None and t-motion.start_time>=motion.total_T:
            motion.data['finished_crossing']=True
    return d


def score(d):
    phases=[k for k,_ in groupby(r['truck_phase'] for r in d.evaluation)]
    checks,metrics = {},{}
    score_shuttle(d,phases,checks,metrics)
    return checks,metrics


class ShuttleTests(unittest.TestCase):
    def test_clock_shuttle_does_not_yield_even_if_robot_blocks(self):
        free = recording(close=True)
        blocked = recording(close=True,block=True)
        self.assertEqual([s['truck'] for s in free.evaluation],[s['truck'] for s in blocked.evaluation])
        checks,metrics = score(blocked)
        self.assertTrue(all(checks.values()),checks)
        self.assertEqual(metrics['shuttle_stops'],0)
        self.assertEqual(metrics['shuttle_safety_wait_s'],0.)
        self.assertAlmostEqual(metrics['shuttle_dwell_b_s'],.4)
        self.assertAlmostEqual(metrics['shuttle_dwell_a_s'],.4)
        self.assertAlmostEqual(metrics['shuttle_elapsed_s'],3*4.61/.58+.8,delta=1/60)
        self.assertAlmostEqual(metrics['shuttle_distance_m'],13.83)
        self.assertEqual(blocked.result['forklift']['start_time'],31/60)
        self.assertEqual(tuple(e['event'] for e in blocked.result['forklift']['events'][1:]),PHASES[1:])
        json.dumps(metrics,allow_nan=False)

    def test_clock_replay_rejects_unlogged_pause_catch_up_and_stale_flags(self):
        d = recording(close=True)
        i = next(i for i,s in enumerate(d.evaluation) if s['truck_phase']=='returning')
        original = d.evaluation[i]['truck']
        d.evaluation[i]['truck'] = d.evaluation[i-1]['truck']
        checks,_ = score(d)
        self.assertFalse(checks['shuttle_speed'])
        self.assertFalse(checks['shuttle_no_safety_stops'])
        d.evaluation[i]['truck'] = original
        d.result['forklift']['events'].append(dict(event='safety_stop',sim_time=11.))
        self.assertFalse(score(d)[0]['shuttle_no_safety_stops'])
        d.result['forklift']['events'].pop()
        d.result['forklift']['dwell_b_s'] = 3.
        self.assertFalse(score(d)[0]['shuttle_timing'])
        del d.result['args']['close_stop']
        self.assertFalse(score(d)[0]['shuttle_enabled'])

    def test_one_round_trip_and_final_parking(self):
        d = recording()
        checks,metrics = score(d)
        self.assertTrue(all(checks.values()),checks)
        self.assertEqual(metrics['shuttle_stops'],0)
        self.assertAlmostEqual(metrics['shuttle_distance_m'],13.83)
        self.assertEqual([r['phase'] for r in metrics['shuttle_legs']],['crossing','returning','final_crossing'])
        self.assertAlmostEqual(metrics['shuttle_parked_s']-31/60,3*4.61/.58+4.,delta=.1)
        full = {}
        dynamics(d,full,{})
        self.assertTrue(full['complete_truck_motion'])
        self.assertTrue(full['forklift_changed_cart'])
        self.assertTrue(full['crossing_during_step2'])
        self.assertFalse(full['actual_encounter'])  # Shuttle completion alone cannot prove robot yielding.
        json.dumps(d.result,allow_nan=False)

    def test_stationary_robot_delays_departure_without_catch_up(self):
        d = recording(block=True)
        checks,metrics = score(d)
        self.assertTrue(all(checks.values()),checks)
        self.assertEqual(metrics['shuttle_stops'],1)
        self.assertGreater(metrics['shuttle_safety_wait_s'],1.)
        self.assertTrue(all(math.dist(row['truck'][:2],[1.81,6.75])<1.e-5 for row in d.evaluation
                            if 11.6<row['sim_time']<13.))
        d.result['forklift']['events'] = [r for r in d.result['forklift']['events'] if r['event']!='safety_resume']
        self.assertFalse(score(d)[0]['shuttle_guard'])

    def test_swept_box_stops_mid_leg(self):
        spec = scene()['forklift_crossing']
        truck = ShuttleMotion(spec)
        truck.advance(0.,step=2,robot=(4.,4.5,0.),has_plan=True)
        truck.advance(1.,step=2,robot=(4.,5.,0.),has_plan=True)
        truck.advance(2.,step=2,robot=(4.,5.,0.),has_plan=True)
        p = truck.advance(4.,step=2,robot=(4.,6.75,0.),has_plan=True)
        self.assertAlmostEqual(p[0],6.42-.58)
        self.assertEqual(truck.data['events'][-1]['event'],'safety_stop')
        q = truck.advance(40.,step=2,robot=(4.,6.75,0.),has_plan=True)
        self.assertEqual(q,p)
        q = truck.advance(40.+1/60,step=2,robot=(4.,8.,0.),has_plan=True)
        self.assertAlmostEqual(math.dist(p,q),.58/60)
        self.assertEqual(truck.data['events'][-1]['event'],'safety_resume')
        json.dumps(truck.data,allow_nan=False)

    def test_partial_path_teleport_and_early_revisit_fail(self):
        d = recording()
        d.evaluation[100]['truck']=d.evaluation[101]['truck']
        self.assertFalse(score(d)[0]['shuttle_speed'])
        d.vision[0]['sim_time']=11.
        self.assertFalse(score(d)[0]['shuttle_cart_change_visible'])
        d.evaluation=d.evaluation[:800]
        self.assertFalse(score(d)[0]['shuttle_full_round_trip'])

    def test_default_adapter_is_unchanged_and_shuttle_is_opt_in(self):
        spec=scene()['forklift_crossing']
        def init(truck,cfg,assets,floor):
            truck.data=dict(finished_crossing=False,contact_reports=0,samples=[],min_clearance_m=None)
            truck.size=cfg['size']
            truck.update(0.)
        def update(truck,t):
            truck.last_pose=truck.pose_at(t)
        with patch.object(ForkliftCrossing,'__init__',init),patch.object(ForkliftCrossing,'update',update):
            standard=MissionForklift(spec,'',0.)
            shuttle=MissionForklift(spec,'',0.,shuttle=True)
            close=MissionForklift(spec,'',0.,shuttle='close')
            self.assertTrue(close.data['close_stop'])
            self.assertNotIn('close_stop',shuttle.data)
            self.assertIs(type(standard.motion),MissionForkliftMotion)
            self.assertFalse('shuttle' in standard.data)
            self.assertEqual(shuttle.last_pose,standard.last_pose)
            for i in range(2000):
                t=i/60.
                robot=[4.,5.2 if i else 4.5,0.]
                for truck in (standard,shuttle,close):
                    truck.advance(t,step=2,robot=robot,has_plan=True)
                    truck.observe(t,robot,[0.,0.])
                if i==900:
                    self.assertTrue(standard.passed())
                    self.assertFalse(shuttle.passed())
                    self.assertEqual(shuttle.phase,'returning')
            self.assertEqual(shuttle.last_pose,standard.last_pose)
            self.assertTrue(shuttle.passed())
            self.assertTrue(close.passed())
            self.assertLess(close.data['end_time'],shuttle.data['end_time'])
            self.assertEqual(tuple(e['event'] for e in shuttle.data['events'][1:]),PHASES[1:])
        with self.assertRaises(ValueError):
            ShuttleMotion(scene('detour')['forklift_crossing'])
