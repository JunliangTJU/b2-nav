"""Offline controller capture tests with synthetic ROS messages and RGB-D frames."""
import io
import json
import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import torch

from navigation.ppo_controller import DepthInput, PpoNavigationClient, PpoPolicy, ready


class CaptureTests(unittest.TestCase):
    def setUp(self):
        c = self.client = PpoNavigationClient.__new__(PpoNavigationClient)
        c.bridge = NS(motion_enabled=True, v=.12, w=-.25, apply_velocity=Mock())
        c.trace = io.StringIO()
        c.stats = dict(control_steps=0, plans=0, heading_steps=0)
        c.handle = None
        c.lookahead = 1.2
        c.plan_type = NS(Goal=NS)
        c.planner = Mock()
        c.scan_time = .95
        c.scan = np.linspace(.25, 5., 36, dtype=np.float32)
        c.capture = Mock()
        c.capture.plan.side_effect = [0, 1, 2]
        c.capture.depth.side_effect = [0, 1, 2]
        c.capture.control.side_effect = lambda row: row.update(step=2, leg_id=3)

        config = dict(height=2, width=3, max_range_m=5., camera_period_steps=2,
                      pitch_deg=-20., translation_m=[.115, 0, .65],
                      focal_length_mm=7.5, horizontal_aperture_mm=20.)
        self.frame = dict(rendering_frame=17, distance_to_image_plane=np.full((10,15), 2.5, np.float32))
        self.frame['distance_to_image_plane'][2,2] = np.inf
        camera = dict(mount=dict(translate=config['translation_m'], pitch_deg=-20.),
                      optics=dict(focal_length=7.5, horizontal_aperture=20.))
        rig = NS(camera=NS(get_current_frame=Mock(return_value=self.frame)), cfg_camera={'camera': camera})
        c.depth_input = DepthInput(rig, config)
        c.policy = PpoPolicy.__new__(PpoPolicy)
        c.policy.version, c.policy.control_version = 3, 2
        c.policy.depth = config
        c.policy.previous = torch.zeros((1, 2))
        c.policy.model = Mock(return_value=torch.tensor([[.8, -.4]]))
        c.policy.scanner = NS(ranges=lambda pose: np.full(36, 3., np.float32))
        self.goal = NS(pose=NS(pose=NS(position=NS(x=2., y=1.), orientation=NS(w=1., z=0.))))
        self.pose = (0., 0., .1)
        c.send_goal_async(self.goal, lambda feedback: None)

    def accept(self, now, points, status=4):
        c = self.client
        header = NS(frame_id='map', stamp=NS(sec=1, nanosec=250000000))
        path = NS(header=header, poses=[NS(pose=NS(position=NS(x=x,y=y))) for x,y in points])
        c.pending_result = ready(NS(status=status, result=NS(path=path)))
        c.last_plan = c.plan_started = now - .1
        c._tick(now, self.pose)

    def rows(self):
        return [json.loads(line) for line in self.client.trace.getvalue().splitlines()]

    def test_replay_exact_inputs_and_link_replans_to_new_controls(self):
        c = self.client
        points = [(0.,0.), (1.,0.), (2.,1.)]
        self.accept(1., points)
        c.capture.plan.assert_called_once_with(1., points, (2.,1.), .9, frame_id='map', header_stamp_s=1.25)
        self.frame['rendering_frame'] = 18
        self.frame['distance_to_image_plane'].fill(1.)
        c._tick(1.05, self.pose)
        self.accept(1.1, [(0.,0.), (2.,1.)])
        rows = self.rows()
        self.assertEqual(c.capture.plan.call_count, 2)
        self.assertEqual(c.capture.depth.call_count, 2)
        self.assertEqual([row['plan_id'] for row in rows], [0,0,1])
        self.assertEqual([row['depth_id'] for row in rows], [0,0,1])
        self.assertEqual([row['policy_reset'] for row in rows], [True,False,False])
        self.assertEqual([row['depth_frame'] for row in rows], [17,17,18])
        stamp, frame, image, valid = c.capture.depth.call_args_list[0].args
        self.assertEqual((stamp, frame, image.shape, valid), (1.,17,(2,3),5/6))
        self.assertEqual(image[0,0], 1.)
        self.assertEqual(image[0,1], .5)
        self.assertEqual(rows[1]['policy_state'][-2:], rows[0]['executed_action'])
        for index,row in enumerate(rows):
            self.assertEqual((row['control_id'], row['step'], row['leg_id'], row['scan_time']), (index,2,3,.95))
            self.assertEqual(row, c.capture.control.call_args_list[index].args[0])
            self.assertEqual(len(row['policy_state']), 43)
            depth = c.capture.depth.call_args_list[row['depth_id']].args[2]
            reconstructed = torch.cat((torch.tensor(row['policy_state']), torch.from_numpy(depth).flatten()))
            self.assertTrue(torch.equal(reconstructed, c.policy.model.call_args_list[index].args[0][0]))

    def test_idle_ticks_and_reset_on_stale_scan_and_new_goal(self):
        c = self.client
        c.last_plan = .9
        c._tick(.95, self.pose)
        c.capture.idle.assert_called_with('wait_plan')
        self.accept(1., [(0.,0.), (2.,1.)])
        c.scan_time = 0.
        c._tick(1.05, self.pose)
        c.capture.idle.assert_called_with('wait_scan')
        c.scan_time = 1.1
        c._tick(1.1, self.pose)
        c._tick(1.15, (2.,1.,math.pi))
        c.capture.idle.assert_called_with('terminal_heading')
        c._tick(1.2, (2.,1.,0.))
        c.capture.idle.assert_called_with('finish')
        c.send_goal_async(self.goal, lambda feedback: None)
        self.frame['rendering_frame'] = 19
        self.accept(1.3, [(0.,0.), (2.,1.)])
        rows = self.rows()
        self.assertEqual([r['control_id'] for r in rows], [0,1,2])
        self.assertEqual([r['plan_id'] for r in rows], [0,0,1])
        self.assertEqual([r['depth_id'] for r in rows], [0,0,1])
        self.assertTrue(all(r['policy_reset'] and r['policy_state'][-2:] == [-1.,0.] for r in rows))

    def test_invalid_path_never_captured(self):
        self.accept(1., [(0.,0.)])
        c = self.client
        c.capture.plan.assert_not_called()
        c.capture.depth.assert_not_called()
        c.capture.control.assert_not_called()
        c.capture.idle.assert_called_with('finish')
        self.assertEqual(self.rows(), [])

    def test_no_capture_preserves_original_trace(self):
        del self.client.capture
        self.accept(1., [(0.,0.), (2.,1.)])
        row, = self.rows()
        self.assertEqual(row['depth_frame'], 17)
        self.assertNotIn('policy_state', row)
        self.assertNotIn('control_id', row)


if __name__ == '__main__':
    unittest.main()
