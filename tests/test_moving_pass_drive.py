"""The truck is independent of robot motion, and only new observations can release the brake."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from navigation.close_stop import CloseStopDrive
from navigation.mission_traffic import Traffic
from navigation.moving_pass import MovingPassDrive
from sim.mission_forklift import ShuttleMotion


class MotionTests(unittest.TestCase):
    def setUp(self):
        scene=Path(__file__).resolve().parents[1]/'configs/scenes/demos/warehouse_revisit.yaml'
        self.config=yaml.safe_load(scene.read_text())['forklift_crossing']

    def test_slowdown_is_continuous_and_independent_of_robot(self):
        spec=self.config['moving_pass']
        cruise,slow,share=spec['cruise_mps'],spec['approach_mps'],spec['approach_fraction']
        self.assertLess(slow,cruise)
        self.assertLess(cruise,self.config['speed_mps'])
        traces=[]
        for robot in ([4.2,4.3,0.],[4.2,6.75,0.]):
            m=ShuttleMotion(self.config,shuttle='moving')
            m.advance(0.,step=2,robot=[4.,4.6,0.],has_plan=True)
            m.advance(.4,step=2,robot=[4.,5.2,0.],has_plan=True)
            poses=[]
            for i in range(1,4201):
                poses.append(m.advance(.4+i/60.,step=2,robot=robot,has_plan=False))
            self.assertEqual(m.phase,'parked')
            self.assertEqual(m.data['safety_wait_s'],0.)
            self.assertEqual(m.data['speed_profile'],spec)
            self.assertFalse([e for e in m.data['events'] if e['event'].startswith('safety_')])
            traces.append(poses)
        self.assertEqual(traces[0],traces[1])
        a,b=np.array(self.config['waypoints'])
        length=np.linalg.norm(b-a)
        first=length*((1-share)/cruise+share/slow)
        t=np.arange(1,4201)/60.
        v=np.linalg.norm(np.diff(np.asarray(traces[0])[:,:2],axis=0),axis=1)*60
        self.assertTrue(np.allclose(v[t[1:]<length*(1-share)/cruise],cruise))
        self.assertTrue(np.allclose(v[(t[:-1]>length*(1-share)/cruise)&(t[1:]<first)],slow))
        self.assertLessEqual(max(v),cruise+1e-7)
        self.assertTrue(np.all(v[t[1:]<first]>0))
        self.assertEqual(ShuttleMotion(self.config,shuttle='close').data['speed_mps'],
                         self.config['speed_mps'])

    def test_reject_stop_or_unbounded_speed(self):
        for key,value in [('approach_mps',0.),('approach_fraction',1.),('cruise_mps',float('inf'))]:
            cfg=dict(self.config,moving_pass=dict(self.config['moving_pass'],**{key:value}))
            with self.assertRaises(ValueError):
                ShuttleMotion(cfg,shuttle='moving')

    def test_scan_control_checks_occupancy_and_fresh_rays(self):
        traffic=Traffic()
        events=[]
        d=SimpleNamespace(path=[[0.,0.],[4.,0.]],reference=object(),grid=object(),
            vel=[0.,0.],now=0.,last_scan=-1.,brake_at=None,step_index=2,phase='search',
            crossing_only=True,clear_interval_s=MovingPassDrive.clear_interval_s,
            crossing_timeout_s=MovingPassDrive.crossing_timeout_s,
            policy=SimpleNamespace(scan_time=0.,stop=lambda reason:reason),
            rig=SimpleNamespace(camera=SimpleNamespace(get_current_frame=lambda **kw:dict(rendering_frame=120))),
            event=lambda name,**kw:events.append(name))
        blocked=dict(scan=np.ones((12,2)),depth=np.zeros((0,2)))
        free=dict(scan=np.empty((0,2)),depth=np.empty((0,2)))
        self.assertLess(d.clear_interval_s,CloseStopDrive.clear_interval_s)
        with patch('navigation.mission_traffic.current_hits',return_value=blocked) as detect, \
             patch('navigation.mission_traffic.evidence',return_value={'clear':False}) as evidence:
            self.assertEqual(traffic.monitor(d),'brake')
            detect.return_value=free
            d.now=d.policy.scan_time=.7
            self.assertEqual(traffic.monitor(d),'brake')
            evidence.return_value={'clear':True}
            for t in (.8,.8,.8,.9):
                d.now=d.policy.scan_time=t
                self.assertEqual(traffic.monitor(d),'brake')
            detect.return_value=blocked
            d.now=d.policy.scan_time=1.
            self.assertEqual(traffic.monitor(d),'brake')
            detect.return_value=free
            for t in (1.1,1.2,1.3,1.4):
                d.now=d.policy.scan_time=t
                self.assertEqual(traffic.monitor(d),'brake')
            d.now=d.policy.scan_time=1.5
            self.assertIsNone(traffic.monitor(d))
        self.assertEqual(events,['brake','clear_candidate','recross','clear_candidate','resume'])


class ApproachTests(unittest.TestCase):
    def test_mirrored_openings_come_from_current_observations(self):
        from navigation.observed_grid import ObservedGrid
        grid=ObservedGrid(np.zeros((200,200),dtype=np.int8),dict(
            height=200,width=200,origin=[-5.,-5.,0.],resolution=.05,map_id=7))
        for side in (-1.,1.):
            for yaw in (0.,.8,2.6):
                d=object.__new__(MovingPassDrive)
                d.ingress=yaw
                d.grid=grid
                forward=np.array([np.cos(yaw),np.sin(yaw)])
                right=side*np.array([forward[1],-forward[0]])
                camera=np.array([.3,-.6])
                d.pose=[*(camera+2.*right),yaw]
                d.vision=SimpleNamespace(memory=dict(observed_poses=[camera.tolist()],
                                                     position=(camera+2.6*right).tolist()))
                d.views=SimpleNamespace(hints=[camera+1.5*forward])
                d.viewpoint=lambda xy,heading,reason: (xy,heading)
                xy,heading=d.aisle()
                self.assertAlmostEqual((xy-camera)@right,.30,delta=.06)
                self.assertAlmostEqual((xy-camera)@forward,1.97,delta=.06)
                self.assertGreater(grid.path_gap([d.pose[:2],xy]),.12)
                look=np.array([np.cos(heading),np.sin(heading)])
                self.assertLess(look@right,-.8)
                self.assertGreater(look@forward,.5)

    def test_change_keeps_locked_bin_and_uses_only_connected_free_path(self):
        d=object.__new__(MovingPassDrive)
        d.step_index=2
        d.locked=True
        d.target=[2.,0.]
        d.goal=[1.65,0.]
        d.pose=[1.41,0.,0.]
        d.grid=SimpleNamespace(path_gap=lambda segment:-.05 if segment[1][1]<.10 else .21)
        recorded=[]
        d.choose=lambda phase,goals,reason:recorded.append([phase,goals])
        d.event=lambda name,**fields:recorded.append([name,fields])
        self.assertTrue(d.change_approach())
        self.assertEqual(recorded[0][0],'approach')
        self.assertGreater(recorded[0][1][0][1],.10)
        self.assertAlmostEqual(np.linalg.norm(np.subtract(d.target,recorded[0][1][0])),.405)
        self.assertEqual(recorded[1][1]['target'],[2.,0.])
        self.assertTrue(d.locked)
        d.grid.path_gap=lambda segment:-.01
        self.assertFalse(d.change_approach())
        self.assertEqual(len(recorded),2)

    def test_short_clip_starts_before_release_and_includes_truck_return(self):
        from scripts.demo.encounter_clip import passage_window
        times=np.arange(1,301)*.1
        self.assertEqual(passage_window(dict(resume_s=5.,exit_s=8.),times),(39,179))
