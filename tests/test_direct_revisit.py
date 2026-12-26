"""合成停车位和 RGB-D。只替代模型的二维框，保留三帧、同车及近景检查。"""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from navigation.direct_revisit import DirectRevisitMixin
from navigation.incremental_drive import IncrementalDrive
from navigation.mission_vision import MissionVision
from navigation.observed_grid import ObservedGrid


class Drive(DirectRevisitMixin, IncrementalDrive):
    pass


class SyntheticVision(MissionVision):
    def __init__(self, folder):
        self.output = self.folder = folder
        self.log = StringIO()
        self.kinds = ('beside', 'single', 'revisit')
        self.steps = [{}, {}, dict(target_category='dolly', target_color='blue',
                                   same_instance_as_step=1)]
        self.memory = dict(source_step=1, kind='beside', target_category='dolly',
                           target_color='blue', rendering_frames=list(range(1, 7)),
                           observed_poses=[[-2., 1., 0.], [0., 0., 0.]], position=[1., 0., .6],
                           appearance=dict(blue_hue=120., trim_contrast=.8))
        self.step, self.kind, self.confirmed = 2, 'single', True
        self.call_id, self.last_time, self.last_frame = 12, 6., 12
        self.mount = dict(translate=[0., 0., .75])
        self.intrinsics = np.array([[100., 0., 100.], [0., 100., 50.], [0., 0., 1.]])

    def _detect(self, path, shape, stage):
        self.call_id += 1
        self.row.update(stage=stage, step=self.step, call_id=self.call_id)
        return dict(carts=[dict(bbox_xyxy_pixels=[80, 30, 120, 110])], forklifts=[])


class RevisitTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(StringIO()))
        self.folder = Path(stack.enter_context(TemporaryDirectory()))
        self.v = SyntheticVision(self.folder)
        self.rgb = np.zeros((125, 250, 3), np.uint8)
        self.rgb[30:110, 80:120] = [0, 0, 200]
        self.rgb[88:97, 80:120] = 160
        depth = np.zeros((125, 250), np.float32)
        depth[30:110, 80:120] = 1.
        self.frame = dict(rendering_frame=12, distance_to_image_plane=depth)
        rig = SimpleNamespace(camera=SimpleNamespace(get_current_frame=lambda clone: self.frame),
                              get_rgb=lambda: self.rgb)
        policy = Mock(scan_time=0.)
        policy.stop.return_value = 'stop'
        policy.turn.return_value = 'turn'
        self.d = d = Drive(Mock(), policy, self.folder, stack, self.v, rig, 100, 0,
                           instruction='回到刚才那辆蓝色小车旁停好。')
        d.grid = ObservedGrid(np.zeros((200, 200), np.int8),
                              dict(width=200, height=200, map_id=25, resolution=.05, origin=[-5., -5., 0.]))
        d.now, d.pose, d.vel, d.step_index = 7., [3., -2., 0.], [0., 0.], 2
        d.phase, d.target = 'verify', [3.8, -2.]

    def events(self):
        return [json.loads(line) for line in (self.folder / 'events.jsonl').read_text().splitlines()]

    def arrive(self):
        d = self.d
        self.assertEqual(d.verified(), 'stop')
        self.assertEqual(d.step_index, 3)
        self.assertEqual(d.goal, [0., 0.])
        self.assertEqual(d.phase, 'search')
        d.pose = [.06, .04, math.pi / 2]
        d.arrival()
        self.assertAlmostEqual(d.yaw, math.atan2(-.04, .94))
        self.assertEqual(d.decide(), 'turn')
        d.pose[2] = d.yaw
        self.assertEqual(d.decide(), 'stop')
        self.assertEqual(d.phase, 'observe')

    def sample(self, frame):
        self.d.now += 2.
        self.frame['rendering_frame'] = frame
        self.assertEqual(self.d.decide(), 'stop')

    def test_stopped_reacquisition_and_verification(self):
        self.arrive()
        d = self.d
        self.sample(12)  # 上站旧帧
        d.vel = [.1, 0.]
        self.sample(13)  # 运动中
        self.assertEqual(self.v.call_id, 12)
        d.vel = [0., 0.]
        for n in (14, 15, 16):
            self.sample(n)
        self.assertTrue(d.locked)
        self.assertEqual(d.phase, 'turn')
        self.assertEqual(self.v.task.data['selected']['approach']['position'], d.pose[:2])
        self.assertEqual(d.decide(), 'stop')
        self.assertEqual(d.phase, 'verify')
        self.sample(17)
        self.sample(18)
        self.assertFalse(self.v.confirmed)
        self.assertFalse((self.folder / 'instance_3.json').exists())
        self.sample(19)
        self.assertTrue(self.v.confirmed)
        self.assertEqual(d.phase, 'finish')
        record = json.loads((self.folder / 'instance_3.json').read_text())
        self.assertEqual(record['rendering_frames'], [14, 15, 16, 17, 18, 19])
        self.assertEqual(record['observed_poses'], [d.pose, d.pose])
        events = self.events()
        self.assertEqual([e['step'] for e in events if e['event'] == 'confirmed'], [2, 3])
        self.assertEqual([e['goal'] for e in events if e['event'] == 'choose'], [[0., 0.]])
        self.assertEqual([e['source_frame'] for e in events if e['event'] == 'direct_revisit'], [6])
        self.assertEqual([e['event'] for e in events].count('revisit_in_place'), 1)
        self.assertEqual([e['event'] for e in events].count('selected'), 1)
        d.policy.follow.assert_not_called()

    def test_wrong_trim_stops_without_excursion(self):
        self.arrive()
        self.rgb[88:97, 80:120] = 8
        for frame in range(13, 23):
            self.sample(frame)
            if self.d.phase == 'failed':
                break
        self.assertEqual(self.d.phase, 'failed')
        self.assertFalse(self.v.confirmed)
        self.assertFalse((self.folder / 'instance_3.json').exists())
        self.assertEqual([e['goal'] for e in self.events() if e['event'] == 'choose'], [[0., 0.]])
        self.assertTrue(all(json.loads(row)['candidates'][0]['reason'] == 'APPEARANCE_MISMATCH'
                            for row in self.v.log.getvalue().splitlines()))

    def test_blocked_position(self):
        self.d.grid.clearance[:] = 0
        self.assertEqual(self.d.verified(), 'stop')
        self.assertEqual(self.d.phase, 'failed')
        self.assertFalse(self.v.confirmed)
        self.assertFalse(any(e['event'] == 'choose' for e in self.events()))

    def test_no_path_does_not_search_another_position(self):
        self.d.verified()
        self.assertEqual(self.d.no_path(), 'stop')
        self.assertEqual(self.d.phase, 'failed')
        self.assertEqual(self.d.goal, [0., 0.])
        self.assertFalse(self.v.confirmed)


if __name__ == '__main__':
    unittest.main()
