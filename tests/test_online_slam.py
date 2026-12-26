"""U1 map and TF timeline tests without a simulator or running ROS graph."""
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

from navigation.online_slam import _SlamLog


def header(t, frame='map'):
    return NS(frame_id=frame, stamp=NS(sec=int(t), nanosec=round((t - int(t)) * 1e9)))


def quaternion(yaw):
    return NS(x=0., y=0., z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def grid(stamp=0., x=0., cells=(-1, 0, 100, 0)):
    origin = NS(position=NS(x=x, y=0.), orientation=quaternion(0.))
    info = NS(width=2, height=len(cells)//2, resolution=.05, origin=origin)
    return NS(header=header(stamp), info=info, data=cells)


def transform(t, x=1., yaw=0., parent='map', child='odom'):
    return NS(transforms=[NS(header=header(t, parent), child_frame_id=child,
                             transform=NS(translation=NS(x=x, y=3.), rotation=quaternion(yaw)))])


class OnlineSlamTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.stream = _SlamLog(self.root)
        self.addCleanup(self.stream.close)

    def test_maps_retain_order_origin_and_original_grid(self):
        s = self.stream
        self.assertIsNone(s._sample((0., 0., 0.))['map_id'])
        s.now = .5
        s._on_map(grid(.3))
        s.now = 1.25
        s._on_map(grid(1., -1., [0, 100, -1, -1, 0, 0]))
        maps = [json.loads(line) for line in (self.root / 'maps.jsonl').read_text().splitlines()]
        self.assertEqual([m['map_id'] for m in maps], [1, 2])
        self.assertEqual([m['sim_time'] for m in maps], [.5, 1.25])
        self.assertEqual([m['known_cells'] for m in maps], [3, 4])
        self.assertEqual(maps[1]['origin'][0], -1.)
        np.testing.assert_array_equal(np.load(self.root / maps[0]['file']), [[-1, 0], [100, 0]])
        self.assertEqual(s.grid.shape, (3, 2))

    def test_pose_requires_both_map_and_current_tf(self):
        s = self.stream
        pose = (2., 0., math.pi)
        s._on_tf(transform(0., parent='odom', child='base_link'))
        self.assertEqual(s._sample(pose)['tf_status'], 'waiting_tf')
        s._on_tf(transform(.2, yaw=math.pi/2))
        self.assertIsNone(s._sample(pose)['map_pose'])
        s._on_map(grid())
        now = s._sample(pose)
        np.testing.assert_allclose(now['map_pose'], [1., 5., -math.pi/2])
        self.assertEqual(now['tf_age_s'], 0.)
        s.now = .61
        self.assertIsNone(s._sample(pose)['map_pose'])

    def test_discard_during_tf_loss_and_require_new_correction(self):
        s = self.stream
        pose = (0., 0., 0.)
        s._on_map(grid())
        s._on_tf(transform(0.))
        s.force_tf_loss = True
        s._on_tf(transform(.1))
        self.assertIsNone(s._sample(pose)['map_pose'])
        s.force_tf_loss = False
        self.assertIsNone(s._sample(pose)['map_pose'])
        s.now = .5
        s._on_tf(transform(.5, x=-1.))
        s._on_tf(transform(.2))
        self.assertEqual(s._sample(pose)['map_pose'], [-1., 3., 0.])
        trace = [json.loads(line) for line in (self.root / 'tf.jsonl').read_text().splitlines()]
        self.assertEqual([r['tf_status'] for r in trace], ['forced_loss', 'waiting_tf', 'ok'])

    def test_live_tf_with_processing_delay_then_stream_loss(self):
        s = self.stream
        s.now = 1.
        s._on_map(grid(1.))
        s._on_tf(transform(.25))
        self.assertEqual(s._sample((0.,0.,0.))['tf_status'], 'ok')
        s._on_tf(transform(1.))
        s.now = 1.65
        self.assertEqual(s._sample((0.,0.,0.))['tf_status'], 'stale')

    def test_late_packets_do_not_revive_expired_corrections(self):
        s = self.stream
        s.now = 3.
        s._on_map(grid(3.))
        s._on_tf(transform(2.))
        state = s._sample((0., 0., 0.))
        self.assertEqual(state['tf_status'], 'stale')
        self.assertIsNone(state['map_pose'])
