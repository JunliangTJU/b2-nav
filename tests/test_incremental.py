"""No service, quota, scene, recorded map or simulator required."""
from concurrent.futures import Future
import json
import math
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

from navigation.incremental_brain import board,parse,prompt
from navigation.incremental_drive import IncrementalDrive
from navigation.observed_grid import ObservedGrid
from navigation.mission_traffic import current_hits
from navigation.shuttle_drive import ShuttleDrive


class IncrementalTests(unittest.TestCase):
    def setUp(self):
        self.options=[dict(id=7,xy=[1.,1.],clearance_m=.5)]
        self.pose=[0.,0.,0.]
        self.views=[dict(id=n,frame=n+50,pose=[0.,0.,.1*n],
            rgb=np.full((480,640,3),(n,120,200),np.uint8)) for n in range(1,5)]
        self.meta=dict(width=200,height=200,resolution=.05,origin=[-5.,-5.,0.],map_id=1)
        self.data=np.zeros((200,200),dtype=np.int8)

    def answer(self,action,p,yaw):
        return json.dumps(dict(action=action,point_id=p,yaw_deg=yaw,summary='近处纸箱',reason='检查通道'))

    def test_no_unapproved_motion(self):
        for values in [('scan',7,0),('target',7,0),('move',8,1),('move',7,True),
                       ('move',7,float('nan')),('move',7,181.),('left',None,None)]:
            with self.assertRaises(ValueError):
                parse(self.answer(*values),self.options)

    def test_frames_and_memory_are_bounded(self):
        grid=ObservedGrid(self.data,self.meta)
        pixels=board(grid,self.pose,self.views,self.options)
        self.assertEqual(pixels.shape,(1080,1920,3))
        self.assertEqual(pixels[410,1060,0],4)
        for i in range(3):
            self.assertEqual(pixels[860,1050+i*302,0],i+1)
        text=prompt('三站',self.pose,self.views,self.options,[],list(range(12)),75.,False)
        data=json.loads(text.splitlines()[-1])
        self.assertEqual(data['prior_updates'],list(range(7,12)))
        self.assertEqual(data['recent'][-1]['frame'],54)
        self.assertEqual(data['instruction'],'三站')
        with self.assertRaises(ValueError):
            board(grid,self.pose,self.views+self.views,self.options)

    def controller(self,action,point,yaw):
        d=object.__new__(IncrementalDrive)
        d.phase='incremental'
        d.now=2.
        d.previous=d.sweep_start=0.
        d.angle=.65
        d.turn_sign=d.sweep=1
        d.updates=[]
        d.blocked_points=[]
        d.log_pano=Mock()
        d.pose=self.pose
        d.grid=ObservedGrid(self.data,self.meta)
        d.policy=Mock()
        d.policy.stop.return_value=(0.,0.)
        d.look,d.viewpoint,d.explore=Mock(),Mock(),Mock()
        d.vel=[0.,.6]
        job=Future()
        job.set_result(dict(response=dict(text=self.answer(action,point,yaw))))
        d.inflight=(job,dict(seq=1,id=1,final=False,frame=51,yaw_deg=10.,capture_s=1.,candidates=self.options))
        return d

    def test_target_first_update_stops_and_reobserves(self):
        d=self.controller('target',0,44.)
        self.assertEqual(d.decide(),(0.,0.))
        self.assertIsNone(d.inflight)
        self.assertEqual(d.phase,'inc_stop')
        d.now+=.2
        self.assertEqual(d.decide(),(0.,0.))
        d.look.assert_not_called()
        d.vel=[0.,0.]
        d.decide()
        self.assertAlmostEqual(d.look.call_args.args[0],math.radians(44.))
        d.viewpoint.assert_not_called()

    def test_scan_waits_for_new_heading(self):
        d=self.controller('scan',None,None)
        d.budget=65
        d.vision=Mock(call_id=2)
        d.next_angle=1.
        d.refresh=Mock()
        d.decide()
        d.policy.turn.assert_called_once()
        d.policy.stop.assert_not_called()
        self.assertEqual(d.updates[-1]['summary'],'近处纸箱')
        d.refresh.assert_not_called()
        d.angle=1.01
        d.decide()
        d.refresh.assert_called_once_with(False)

    def test_stop_then_revalidate_grid(self):
        d=self.controller('move',7,-59.)
        self.assertEqual(d.decide(),(0.,0.))
        d.viewpoint.assert_not_called()
        self.data[120,120]=-1
        d.grid=ObservedGrid(self.data,dict(self.meta,map_id=2))
        d.vel=[0.,0.]
        d.now+=.2
        d.decide()
        d.explore.assert_called_once()
        d.viewpoint.assert_not_called()
        self.assertEqual(d.blocked_points,[[1.,1.]])

    def test_near_crossing_uses_extra_margin_only_on_shuttle(self):
        d=SimpleNamespace(pose=self.pose,reference=ObservedGrid(self.data,self.meta),
            path=[[x,0.] for x in np.arange(0.,4.,.05)],policy=Mock(scan_msg=None),
            vision=Mock(mount=dict(translate=[.1,0,.65],pitch_deg=-20.),intrinsics=None))
        side=[[1.1+i*.01,.45] for i in range(10)]
        far=[[3.+i*.01,.45] for i in range(10)]
        with patch('navigation.mission_traffic.observed_obstacles',
                   return_value=dict(scan=[],depth=side+far)):
            self.assertEqual(len(current_hits(d,dict(distance_to_image_plane=None))['depth']),0)
            d.crossing_margin_m=ShuttleDrive.crossing_margin_m
            np.testing.assert_allclose(current_hits(d,dict(distance_to_image_plane=None))['depth'],side)

    def test_move_preserves_heading(self):
        d=self.controller('move',7,-59.)
        d.decide()
        d.vel=[0.,0.]
        d.now+=.2
        d.decide()
        xy,heading,_=d.viewpoint.call_args.args
        self.assertEqual(xy,[1.,1.])
        self.assertAlmostEqual(heading,math.radians(-59.))


if __name__=='__main__':
    unittest.main()
