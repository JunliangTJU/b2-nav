"""Synthetic proximity and crossing feedback for the short dwell demo."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np

from navigation.close_stop import CloseStopDrive, surface_range
from navigation.mission_traffic import Traffic, current_hits
from navigation.observed_grid import ObservedGrid


class ProximityTests(unittest.TestCase):
    def test_near_blue_surface_is_not_camera_depth(self):
        rgb=np.zeros((60,90,3),np.uint8)
        rgb[:]=[20,50,180]
        depth=np.full(rgb.shape[:2],.335)
        k=np.array([[100.,0.,45.],[0.,100.,30.],[0.,0.,1.]])
        mount=dict(translate=[.115,0.,.65],pitch_deg=0.)
        pose=[0.,0.,0.]
        target=[.45,0.,.65]
        def estimate():
            return surface_range('beside',rgb,depth,k,mount,pose,target)
        self.assertAlmostEqual(estimate(),.45,places=4)
        target[1]=1.5
        self.assertIsNone(estimate())
        target[1]=0.
        depth[:]=np.nan
        self.assertIsNone(estimate())

    def test_different_object_does_not_end_drive(self):
        rgb=np.full((60,90,3),[20,50,180],np.uint8)
        k=np.array([[100.,0.,45.],[0.,100.,30.],[0.,0.,1.]])
        self.assertIsNone(surface_range('single',rgb,np.full((60,90),.35),k,
                          dict(translate=[.1,0.,.25]),[0.,0.,0.],[.45,0.,.25]))
        rgb[:]=[180,20,155]
        self.assertAlmostEqual(surface_range('single',rgb,np.full((60,90),.35),k,
                          dict(translate=[.1,0.,.25]),[0.,0.,0.],[.45,0.,.25]),.45,places=4)

    def test_new_partial_cart_gets_one_local_look(self):
        d=object.__new__(CloseStopDrive)
        d.vision=Mock(kind='beside',call_id=5,row=dict(candidates=[
            dict(reason='NO_FORKLIFT_EVIDENCE',position=[2.,2.,.6])]))
        d.sweep=1
        d.pose=[2.,1.,0.]
        d.phase='observe'
        d.look=Mock()
        d.event=Mock()
        d.explore()
        self.assertAlmostEqual(d.look.call_args.args[0],np.pi/2)
        self.assertEqual(d.event.call_args.args[0],'center_edge')
        with patch('navigation.incremental_drive.IncrementalDrive.explore') as fallback:
            d.explore()
            fallback.assert_called_once()
        d.look.assert_called_once()

    def test_departing_cart_is_behind_planned_motion(self):
        grid=ObservedGrid(np.zeros((200,200),np.int8),dict(
            origin=[-4.,-4.,0.],resolution=.05,width=200,height=200,map_id=1))
        ctx=SimpleNamespace(pose=[0.,0.,np.pi],reference=grid,
            vision=SimpleNamespace(mount=dict(translate=[.115,0.,.65]),intrinsics=None),
            policy=SimpleNamespace(scan_msg=None),path=[[x,0.] for x in np.arange(0.,2.,.025)],
            route_limits=True,crossing_margin_m=.21)
        rear=[[-.44,i*.01] for i in range(12)]
        front=[[.75,.30+i*.01] for i in range(12)]
        past=[[2.34,i*.01] for i in range(12)]
        with patch('navigation.mission_traffic.observed_obstacles',
                   return_value=dict(depth=rear+front+past,scan=[])):
            self.assertEqual(len(current_hits(ctx,dict(distance_to_image_plane=None))['depth']),0)
            ctx.pose[2]=0.
            np.testing.assert_allclose(current_hits(ctx,dict(distance_to_image_plane=None))['depth'],front)

    def test_returning_obstacle_resets_release(self):
        events=[]
        traffic=Traffic()
        ctx=SimpleNamespace(reference=object(),grid=object(),last_scan=-1.,phase='search',
            policy=SimpleNamespace(scan_time=0.,stop=lambda why:why),path_id=4,
            rig=SimpleNamespace(camera=SimpleNamespace(get_current_frame=lambda **kw:dict(rendering_frame=24))),
            vel=[0.,0.],path=[[0.,0.],[4.,0.]],step_index=2,brake_at=None,
            now=0.,pose=[0.,0.,0.],goal=[4.,0.],event=lambda name,**kw:events.append(name),
            clear_interval_s=CloseStopDrive.clear_interval_s,
            crossing_timeout_s=CloseStopDrive.crossing_timeout_s,crossing_only=True)
        occupied=dict(scan=np.ones((10,2)),depth=np.zeros((0,2)))
        free=dict(scan=np.zeros((0,2)),depth=np.zeros((0,2)))
        with patch('navigation.mission_traffic.current_hits',return_value=occupied) as detect, \
             patch('navigation.mission_traffic.evidence',side_effect=lambda d,f:{'clear':d.now!=.8}):
            self.assertEqual(traffic.monitor(ctx),'brake')
            for t in (.2,.4,.6,.8,1.,1.2,1.4,2.,3.,4.,4.8):
                ctx.now=ctx.policy.scan_time=t
                detect.return_value=occupied if t==1. else free
                self.assertEqual(traffic.monitor(ctx),'brake')
            ctx.now=ctx.policy.scan_time=5.1
            self.assertIsNone(traffic.monitor(ctx))
        self.assertEqual(events,['brake','clear_candidate','recross','clear_candidate','resume'])
        self.assertIsNone(ctx.hazard)

    def test_close_scan_changes_view_not_goal_or_translation(self):
        d=object.__new__(CloseStopDrive)
        d.vision=SimpleNamespace(kind='single')
        d.policy=Mock()
        d.policy.stop.return_value=((0.,0.),{'mode':'stop'})
        d.phase='approach'
        d.goal=[1.,0.]
        d.pose=[.8,0.,.9]
        d.path=[[.8,0.],[1.,0.]]
        d.inspect_yaw=d.brake_at=None
        d.event=Mock()
        d.now,d.progress_at=1.1,0.
        d.vel=[0.,0.]
        with patch('navigation.incremental_drive.IncrementalDrive.decide',return_value=None):
            self.assertEqual(d.decide()[0],(0.,0.))
            self.assertGreater(d.inspect_yaw,0)
            d.inspect_yaw=None
            self.assertEqual(d.decide()[0],(0.,0.))
            self.assertLess(d.inspect_yaw,0)
            d.inspect_yaw=None
            d.brake_at=1.
            self.assertIsNone(d.decide())
            self.assertIsNone(d.inspect_yaw)
        self.assertEqual(d.goal,[1.,0.])
        self.assertEqual(d.policy.stop.call_count,2)

    def test_revisit_stops_in_memory_tolerance_only_with_a_close_live_cart(self):
        d=object.__new__(CloseStopDrive)
        d.phase='search'
        d.vision=SimpleNamespace(kind='revisit',memory={'position':[1.45,0.]},
                                 intrinsics=None,mount=None)
        d.policy=SimpleNamespace(terminal_depth_limit=.43)
        d.now=1.
        d.goal=[1.,0.]
        d.pose=[.914,0.,0.]
        d.rig=Mock()
        d.rig.camera.get_current_frame.return_value=dict(distance_to_image_plane=[[.4]],rendering_frame=2)
        d.event=Mock()
        with patch('navigation.close_stop.surface_range',return_value=.4993) as sample:
            self.assertGreaterEqual(d.tolerance(),.086)
            sample.return_value=.5001
            self.assertLess(d.tolerance(),.086)
            sample.return_value=.46
            d.pose=[.86,0.,0.]
            self.assertLess(d.tolerance(),.14)
        self.assertEqual([r.args[0] for r in d.event.call_args_list].count('close_stop'),1)
