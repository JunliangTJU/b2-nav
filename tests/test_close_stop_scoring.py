"""Close-stop audit using synthetic RGB-D and physical traces, without a gateway."""
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from brain.agent import NavigationAgent
from navigation.mission_vision import MissionVision
from scripts.demo.replay_mission_vision import replay_row
from scripts.demo.score_online_mission import _stop_ranges


class CloseStopScore(unittest.TestCase):
    def scores(self, distances, physical, *, close=True, scene='revisit'):
        args = {} if close is None else dict(close_stop=close)
        d = SimpleNamespace(result=dict(scene=scene, args=args),
                            evaluation=[dict(position=[x+.5, 0., 0.]) for x in physical])
        index = {i: i for i in range(3)}
        verify = [dict(sim_time=i) for i in index]
        station = dict(verified_ranges_m=distances, target_clearance_m=physical[-1]-.10)
        result = _stop_ranges(d, index, verify, ((0., 0., 0.), 1., 1.), station)
        return result, station

    def test_bounds_apply_to_individual_exposures(self):
        result, station = self.scores([.40, .45, .50], [.45, .50, .42])
        self.assertEqual(result, (True, True))
        np.testing.assert_allclose(station['physical_ranges_m'], [.45, .50, .42])
        self.assertEqual(station['verification_max_distance_m'], .50)
        for v in (.3999, .5001):
            self.assertEqual(self.scores([.45, v, .45], [.45]*3)[0], (False, True))
        self.assertEqual(self.scores([.45]*3, [.45, .501, .45])[0], (True, False))
        self.assertEqual(self.scores([.45]*3, [.45, .08, .45])[0], (True, False))

    def test_preexisting_runs_keep_old_rules_and_report_fields(self):
        for close, scene in ((None,'revisit'), (False,'revisit'), (False,'detour')):
            result, station = self.scores([.8, 1., 1.25], [1.1]*3, close=close, scene=scene)
            self.assertEqual(result, (True, True))
            self.assertNotIn('physical_ranges_m', station)
            self.assertNotIn('verification_max_distance_m', station)

    def test_replay_real_measurements_and_retry(self):
        for kind in ('single', 'revisit'):
            with self.subTest(kind=kind), TemporaryDirectory() as folder:
                v = MissionVision.__new__(MissionVision)
                v.folder = v.output = Path(folder).resolve()
                v.close_stop = True
                v.hints = {}
                v.log = StringIO()
                v.kinds = ('beside', 'single', 'revisit')
                v.steps = [{}, dict(target_category='bin', target_color='purple'),
                           dict(target_category='dolly', target_color='blue', same_instance_as_step=1)]
                v.memory = dict(source_step=1, target_category='dolly', target_color='blue',
                                rendering_frames=[1, 2, 3, 4, 5, 6], position=[.45, 0., .4],
                                appearance=dict(blue_hue=120., trim_contrast=.8))
                v.call_id = v.last_frame = 12
                v.last_time = 6.
                v.mount = dict(translate=[0., 0., .39 if kind=='single' else .50])
                v.intrinsics = np.array([[100.,0.,99.5],[0.,100.,50.],[0.,0.,1.]])
                v._begin(2 if kind=='single' else 3)
                rgb = np.zeros((125,250,3), np.uint8)
                if kind=='single':
                    rgb[63:110,80:120] = [170, 10, 200]
                    boxes = dict(single=[[320, 504, 480, 880]], stack=[])
                else:
                    rgb[20:110,80:120] = [0, 0, 200]
                    rgb[73:99,80:120] = 160
                    boxes = dict(carts=[[320, 160, 480, 880]], forklifts=[])

                def fake(payload, stage):
                    v.call_id += 1
                    answer = dict(backend='api', text=json.dumps(boxes))
                    v.row.update(request=payload, response=answer, stage=stage, call_id=v.call_id,
                                 kind=kind, step=v.step)
                    return answer

                v.agent = NavigationAgent(fake)
                for frame, z in enumerate((.45, .45, .45, .55, .45, .45, .45), 13):
                    depth = np.full(rgb.shape[:2], z, np.float32)
                    row = v.observe(frame/2, [0., 0., 0.], rgb, depth, frame>15, rendering_frame=frame)
                    self.assertEqual(row['decision'], 'ACCEPT')
                    self.assertTrue(replay_row(row, v.output, v.mount, close_stop=True))
                    self.assertEqual(row['verification_ready'], frame==19)
                    if frame==15:
                        v.select([0., 0.])
                    if frame==16:
                        # A valid identification at 55 cm cannot count as a close stop.
                        self.assertFalse(row['checks'][-1]['ok'])
                        bogus = deepcopy(row)
                        bogus['checks'][-1]['ok'] = True
                        self.assertFalse(replay_row(bogus, v.output, v.mount, close_stop=True))
                        self.assertTrue(replay_row(bogus, v.output, v.mount))
                bogus = deepcopy(row)
                bogus['checks'][0]['surface_distance_m'] = .501
                self.assertFalse(replay_row(bogus, v.output, v.mount, close_stop=True))
                bogus = deepcopy(row)
                bogus['checks'][-1]['surface_distance_m'] = .48
                self.assertFalse(replay_row(bogus, v.output, v.mount, close_stop=True))


if __name__ == '__main__':
    unittest.main()
