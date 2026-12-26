"""仅使用合成栅格和八幅不同的色卡，不读取任何实跑记录。"""
import json
import math
import unittest

import numpy as np

from navigation.observed_grid import ObservedGrid
from navigation import panorama_brain as brain


class PanoramaBrainTests(unittest.TestCase):
    def setUp(self):
        grid = np.zeros((160, 200), np.int8)
        # 原点平移后，机器人为 (4,-1)，前左有障碍，前右为未知。
        grid[125:145, 145:165] = 100
        grid[15:35, 145:165] = -1
        self.grid = ObservedGrid(grid, dict(width=200, height=160, resolution=.05,
                                            origin=[-1., -5., 0.], map_id=123))
        self.pose = [4., -1., math.pi / 2]
        self.views = [dict(id=i + 1, pose=[4., -1., i * math.pi / 4],
                           rgb=np.full((120, 160, 3), (10 * i, 101, 202), np.uint8),
                           carts=int(i == 1), forklifts=0, summary=f'方向{i + 1}', frame=200 + i)
                      for i in range(8)]
        self.options = [dict(id=1, xy=[4., 1.8], clearance_m=.42),
                        dict(id=4, xy=[1.5, -1.], clearance_m=.56)]

    def test_projection(self):
        m, scale = brain._map(self.grid, self.pose, self.views, self.options)
        mid = m.shape[0] // 2

        def sample(dx, dy):
            return tuple(m[round(mid - scale * dx), round(mid - scale * dy)])

        self.assertEqual(sample(2.75, 2.75), brain._BLOCKED)
        self.assertEqual(sample(2.75, -2.75), brain._UNKNOWN)
        self.assertEqual(sample(-2.75, 2.75), brain._PAPER)
        self.assertEqual(sample(0., -4.1), brain._UNKNOWN)
        self.assertEqual(sample(0., 2.8), brain._POINT)
        self.assertEqual(sample(-2.5, 0.), brain._POINT)
        self.assertEqual(sample(0., .3), brain._BOT)
        self.assertEqual(sample(.7, 0.), brain._VIEW)
        self.assertEqual(sample(0., -.7), brain._VIEW)

    def test_rgb_panel_index_and_repeatability(self):
        out = brain.board(self.grid, self.pose, self.views[::-1], self.options)
        self.assertEqual(out.shape, (1080, 1920, 3))
        self.assertEqual(out.dtype, np.uint8)
        for i, v in enumerate(self.views):
            pixel = out[186 + 252 * (i // 2), 1154 + 460 * (i % 2)]
            np.testing.assert_array_equal(pixel, v['rgb'][0, 0])
        np.testing.assert_array_equal(out, brain.board(self.grid, self.pose, self.views, self.options))

    def test_prompt_preserves_instruction_and_angles(self):
        instruction = '先找到停在叉车旁边的那辆蓝色运输小车，靠近停下。'
        self.options[0]['hidden'] = 'outside-scope'
        text = brain.prompt(instruction, self.pose, self.views, self.options)
        self.assertLessEqual(len(text), 8000)
        self.assertIn('干扰车', text)
        self.assertIn('绝对方位', text)
        self.assertNotIn('outside-scope', text)
        data = json.loads(text.splitlines()[-1])
        self.assertEqual(data['instruction'], instruction)
        self.assertEqual(data['robot'], [4., -1., 90.])
        self.assertEqual([v['pose'][2] for v in data['views']], [0, 45, 90, 135, 180, -135, -90, -45])
        self.assertEqual(data['views'][1]['carts'], 1)
        self.assertEqual([p['P'] for p in data['candidates']], [1, 4])
        self.assertEqual(data['candidates'][0]['distance_m'], 2.8)

    def test_check_inputs(self):
        for bad in [[], self.options * 2, [dict(id=True, xy=[0., 0.])],
                    [dict(id=-1, xy=[0., 0.])], [dict(id=1, xy=[0., np.nan])]]:
            with self.assertRaises(ValueError):
                brain.board(self.grid, self.pose, self.views, bad)
        with self.assertRaises(ValueError):
            brain.board(self.grid, self.pose, self.views[:7], self.options)
        self.views[0]['rgb'] = np.zeros((120, 160, 4), np.uint8)
        with self.assertRaises(ValueError):
            brain.board(self.grid, self.pose, self.views, self.options)

    def test_accepts_exactly_authorized_positions(self):
        item = dict(point_id=4, yaw_deg=-180, reason='V2 有遮挡，换视角')
        answer = brain.parse('```json\n' + json.dumps(item) + '\n```', self.options)
        self.assertEqual(answer, item)
        self.assertIs(type(answer['yaw_deg']), float)
        item.update(point_id=0, yaw_deg=180)
        with self.assertRaises(ValueError):
            brain.parse(json.dumps(item), self.options)
        self.options.append(dict(id=0, xy=self.pose[:2], clearance_m=.3))
        self.assertEqual(brain.parse(json.dumps(item), self.options), item)

    def test_rejects_untrusted_results(self):
        item = dict(point_id=1, yaw_deg=22.5, reason='观察未看清的通道')
        for field, values in dict(point_id=[True, 1., '1', 3, -1, None],
                                  yaw_deg=[True, '10', None, -180.01, 181, np.nan, np.inf],
                                  reason=[' ', None, 1, 'x' * 513],
                                  xy=[[1., 2.]]).items():
            for val in values:
                with self.subTest(field=field, val=val), self.assertRaises(ValueError):
                    brain.parse(json.dumps({**item, field: val}), self.options)
        for raw in ['[]', '{}', json.dumps(item) + '额外说明',
                    '{"point_id":4,"point_id":1,"yaw_deg":0,"reason":"重复键"}']:
            with self.assertRaises(ValueError):
                brain.parse(raw, self.options)


if __name__ == '__main__':
    unittest.main()
