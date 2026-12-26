import math
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import numpy as np
import torch

from navigation.ppo_controller import (MapScanner, PpoGoalHandle, PpoNavigationClient,
                                       local_target, scan_sectors)
from sim.ros2_bridge import Ros2Bridge


class Bridge:
    motion_enabled = True
    v = w = 0.
    def __init__(self):
        self.commands = []
    def apply_velocity(self, v, w, source):
        self.commands.append((v,w,source))


class ControllerTests(unittest.TestCase):
    def test_tf_fanout_matches_published_odometry_and_respects_dropout(self):
        def transform():
            return NS(header=NS(), transform=NS(translation=NS(), rotation=NS()))
        bridge = Ros2Bridge.__new__(Ros2Bridge)
        bridge._msgs = {'TFMessage': lambda: NS(transforms=[])}
        bridge._stamp = lambda t: t
        bridge.odom = NS(x=1.2, y=3.4, yaw=.5)
        bridge.odom_frame, bridge.base_frame = 'odom', 'base_link'
        bridge.publish_static_tf = False
        published, observed = [], []
        bridge.pub_tf = NS(publish=published.append)
        bridge.tf_observer = observed.append
        with patch.dict('sys.modules', {'geometry_msgs.msg': NS(TransformStamped=transform)}):
            bridge.publish_odom_tf = True
            bridge._publish_tf(7.)
            self.assertIs(published[0], observed[0])
            tf = observed[0].transforms[0]
            self.assertEqual(tf.header.stamp, 7.)
            self.assertEqual(tf.transform.translation.x, 1.2)
            self.assertEqual(tf.child_frame_id, 'base_link')
            bridge.publish_odom_tf = False
            bridge._publish_tf(8.)
            self.assertEqual(observed[1].transforms, [])

    def test_scan_forward_and_counterclockwise(self):
        ranges = np.full(720, np.inf)
        ranges[[0,180,360,540]] = [1,2,3,4]
        scan = scan_sectors(NS(ranges=ranges,angle_min=0,angle_increment=math.pi/360,
                               range_min=.05,range_max=30),offset=(0,0))
        np.testing.assert_allclose(scan[[0,9,18,27]], [1,2,3,4])
        self.assertEqual(scan[1], 5)

    def test_arc_length_target_does_not_cut_corner(self):
        target,index = local_target([(0,0),(1,0),(1,2)],(.4,.1,0),1.2)
        np.testing.assert_allclose(target,[1,.6])
        self.assertEqual(index,0)

    def test_map_rays_include_low_static_obstacles(self):
        scanner = MapScanner.__new__(MapScanner)
        occupied = np.zeros((10,10),bool)
        occupied[:,5] = True
        scanner.grid = NS(occupied=occupied,resolution=.1,origin=np.zeros(3))
        scanner.distances = np.arange(0,5.01,.1)
        ranges = scanner.ranges((.25,.25,0))
        self.assertAlmostEqual(ranges[0],.3,places=5)
        self.assertAlmostEqual(ranges[18],.3,places=5)  # map boundary is blocked

    def client(self):
        client = PpoNavigationClient.__new__(PpoNavigationClient)
        client.bridge = Bridge()
        client.handle = PpoGoalHandle(client)
        client.goal = NS(pose=NS(position=NS(x=2.,y=0.),orientation=NS(w=1.,z=0.)))
        client.feedback = lambda msg: None
        client.path = [(0,0),(2,0)]
        client.pending_plan = client.pending_result = None
        client.last_control = -math.inf
        client.last_plan = 1.
        client.scan_time = 1.
        client.scan = np.ones(36,dtype=np.float32)*5
        client.lookahead = 1.2
        client.stats = dict(control_steps=0,heading_steps=0,outcome=None)
        import io
        client.trace = io.StringIO()
        client.policy = NS(command=lambda *args: ((.2,.1),[5]*36,[.14,.066]),
                           previous=torch.tensor([[-1.,0.]]),reset=lambda:None)
        return client

    def test_driving_comes_from_policy(self):
        client = self.client()
        client.tick(1,(0,0,0))
        self.assertEqual(client.bridge.commands[-1],(.2,.1,'ppo'))
        self.assertEqual(client.stats['control_steps'],1)
        self.assertFalse(client.handle.result.done())

    def test_stale_scan_stops_without_success(self):
        client = self.client()
        client.scan_time = 0
        client.tick(1,(0,0,0))
        self.assertEqual(client.bridge.commands[-1],(0,0,'ppo'))
        self.assertEqual(client.stats['control_steps'],0)
        self.assertFalse(client.handle.result.done())

    def test_goal_requires_position_and_terminal_yaw(self):
        client = self.client()
        client.tick(1,(1.9,0,1))
        self.assertFalse(client.handle.result.done())
        self.assertEqual(client.stats['heading_steps'],1)
        client.tick(1.1,(1.9,0,0))
        self.assertEqual(client.handle.result.result().status,4)

    def test_cancel_and_motion_gate(self):
        client = self.client()
        client.bridge.motion_enabled = False
        client.tick(1,(0,0,0))
        self.assertEqual(client.stats['control_steps'],0)
        self.assertEqual(client.bridge.commands,[])
        client.handle.cancel_goal_async()
        self.assertEqual(client.handle.result.result().status,5)
        client.bridge.motion_enabled = True
        client.tick(2,(0,0,0))
        self.assertEqual(client.stats['control_steps'],0)

    def test_ros_commands_cannot_override_ppo(self):
        bridge = Ros2Bridge.__new__(Ros2Bridge)
        calls = []
        bridge.bot = NS(drive=lambda *args:calls.append(args),stop=lambda:calls.append((0,0)))
        bridge.velocity_source='ppo'
        bridge.motion_enabled=True
        bridge.last_cmd=(0.,0.)
        bridge.counters={'cmd':0}
        bridge._on_cmd_vel(NS(linear=NS(x=1.),angular=NS(z=2.)))
        self.assertEqual(calls,[])
        bridge.apply_velocity(.2,.3,source='ppo')
        self.assertEqual(calls[-1],(.2,.3))
        with self.assertRaises(ValueError):
            bridge.apply_velocity(.5,0,source='ros')
        bridge.set_motion_enabled(False)
        bridge.apply_velocity(.3,1,source='ppo')
        self.assertEqual(bridge.last_cmd,(0.,0.))


if __name__=='__main__':
    unittest.main()
