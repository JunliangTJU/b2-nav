"""The bin sweep must never move on an unconfirmed or stale clue."""
from concurrent.futures import Future
import io
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from navigation.bin_sweep import BinSweepMixin, resolve, turn_sign
from perception.rgbd import optical_to_map


class BinTurnTests(unittest.TestCase):
    def setUp(self):
        self.d=d=object.__new__(BinSweepMixin)
        d.now=2.
        d.pose=[.2,.3,-math.pi/2]
        d.grid=SimpleNamespace(version=12)
        d.stage_band=dict(normal=[1.,0.])
        d.policy=Mock()
        d.policy.stop.return_value=(0.,0.)
        d.policy.turn.return_value=(0.,.5)
        d.stage_seq=1
        d.vision=Mock(kind='single',call_id=10,last_frame=100)
        d.bin_sweep=0
        d.bin_seq=0
        d.budget=65
        d.phase='observe'
        d.locked=False
        d.vel=(0.,0.)
        d.bin_log=io.StringIO()
        d.aisle=Mock(return_value=(0.,0.))
        d.look=Mock(return_value=(0.,0.))
        d.explore()
        self.intrinsics=np.array([[230.,0,320.],[0,230.,240.],[0,0,1.]])
        self.rgb=np.zeros((480,640,3),np.uint8)
        self.depth=np.ones((480,640))
        self.transform=optical_to_map(d.pose,dict(translate=[.1,0.,.6],pitch_deg=-20.))

    def send(self,action,box):
        d=self.d
        job=Future()
        job.set_result(dict(response={'text':json.dumps(dict(action=action,bbox=box,
            reason='车载图',summary='检查落地料箱'))}))
        d.bin_pending=(job,dict(seq=1,frame=111,capture_s=2.,id=1),
            dict(pose=[.2,.3,-math.pi/2],rgb=self.rgb,id=1),self.depth,self.intrinsics,
            self.transform,d.bin_progress_deg)
        return d.bin_consume()

    def test_miss_starts_turn_without_translation(self):
        d=self.d
        self.assertTrue(d.bin_active)
        self.assertEqual(d.bin_turn(),(0.,.5))
        d.aisle.assert_not_called()
        self.assertEqual(turn_sign(math.pi/2,d.stage_band),-1)
        self.assertEqual(d.bin_direction,1)

    def test_target_bearing_uses_capture_not_reply_pose(self):
        d=self.d
        d.pose=[.2,.3,.4]
        d.bin_progress_deg=100.
        self.assertEqual(self.send('target',[400,300,600,700]),(0.,0.))
        self.assertEqual(d.phase,'bin_stop')
        self.assertAlmostEqual(d.bin_choice['yaw_deg'],-90.)
        d.bin_turn()
        d.look.assert_not_called()
        d.now+=.2
        d.bin_turn()
        self.assertAlmostEqual(d.look.call_args.args[0],-math.pi/2)
        # Repeated false clues may not restart the sweep at zero or move the robot.
        d.phase='observe'
        d.explore()
        self.assertEqual(d.bin_progress_deg,100.)
        self.assertEqual(d.phase,'bin_sweep')
        d.aisle.assert_not_called()
        self.assertFalse(d.locked)

    def test_full_circle_then_fresh_miss_required(self):
        d=self.d
        d.bin_progress_deg=325.
        self.send('scan',None)
        d.bin_next=361.
        d.bin_turn()
        d.aisle.assert_not_called()
        d.look.assert_not_called()
        d.bin_progress_deg=360.
        d.bin_turn()
        d.look.assert_called_once()
        d.aisle.assert_not_called()
        d.phase='observe'
        d.explore()
        self.assertFalse(d.bin_active)
        d.aisle.assert_called_once()

    def test_inflight_reply_before_changing_view(self):
        d=self.d
        d.bin_pending=(Future(),)
        d.bin_progress_deg=360.
        self.assertEqual(d.bin_turn(),(0.,0.))
        self.assertEqual(d.phase,'bin_wait')
        d.look.assert_not_called()
        d.aisle.assert_not_called()

    def test_no_target_across_yaw_wrap_and_slow_replies(self):
        d=self.d
        shots=[]
        def take_frame():
            shots.append(d.bin_progress_deg)
            frame=110+len(shots)
            stamp=dict(seq=len(shots),frame=frame,capture_s=d.now,id=len(shots))
            view=dict(pose=d.pose.copy(),rgb=self.rgb,id=len(shots))
            d.bin_pending=(Future(),stamp,view,self.depth,self.intrinsics,
                           self.transform,d.bin_progress_deg)
            d.bin_next=d.bin_progress_deg+36.
        d.bin_request=take_frame
        pending_since=None
        waits=0
        for _ in range(500):
            d.now+=.1
            if d.bin_pending:
                if pending_since is None:
                    pending_since=d.now
                if d.now-pending_since>2.:
                    d.bin_pending[0].set_result(dict(response={'text':json.dumps(
                        dict(action='scan',bbox=None,summary='纸箱',reason='未见单箱'))}))
                    pending_since=None
            v,w=d.decide()
            self.assertEqual(v,0.)
            d.aisle.assert_not_called()
            if d.look.called:
                break
            if d.phase=='bin_wait':
                waits+=1
                self.assertEqual(w,0.)
            d.pose[2]=math.remainder(d.pose[2]+w*.1,math.tau)
        self.assertGreater(waits,0)
        self.assertGreaterEqual(d.bin_progress_deg,360.)
        self.assertGreaterEqual(shots[-1],320.)
        self.assertLess(max(np.diff([0.]+shots)),72.)
        self.assertIsNone(d.bin_pending)
        d.look.assert_called_once()
        d.phase='observe'
        d.explore()
        d.aisle.assert_called_once()

    def test_bad_reply_cannot_move(self):
        for action,box in [('move',None),('target',None),('scan',[10,10,20,30]),
                           ('target',[0,0,1,False]),('target',[1,1,2,1001])]:
            with self.subTest(action=action,box=box):
                self.d.bin_errors=0
                self.send(action,box)
                self.assertEqual(self.d.bin_errors,1)
                self.d.aisle.assert_not_called()
                self.d.look.assert_not_called()

    @patch('navigation.bin_sweep.measure',return_value=dict(observed_kind='stack',height_m=.62))
    def test_measured_stack_continues_sweep(self,measure):
        self.send('target',[400,300,600,700])
        d=self.d
        self.assertEqual(d.phase,'bin_sweep')
        d.look.assert_not_called()
        d.aisle.assert_not_called()
        reply=json.loads(d.bin_log.getvalue().splitlines()[-1])
        self.assertEqual(reply['proposal']['action'],'target')
        self.assertEqual(reply['action'],'scan')
        self.assertIsNone(reply['yaw_deg'])
        self.assertEqual(reply['height_m'],.62)
        self.assertEqual(d.bin_history[-1]['action'],'scan')
        measure.assert_called_once()

    def test_color_and_depth_grounding(self):
        self.rgb[280:350,290:370]=[155,20,160]
        k=self.intrinsics
        # A cropped view of a low bin. Keep its visible body under the shelf gate.
        self.depth[280:350,290:370]=.71
        r=resolve(json.dumps(dict(action='target',bbox=[430,570,610,760],summary='箱',reason='落地')),
                  self.rgb,self.depth,k,self.transform,self.d.pose)
        self.assertEqual(r['box_space'],'now')
        self.assertLess(r['yaw_deg'],-90)
