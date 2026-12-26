"""Check the two public mission contracts without loading a simulator or navigation stack."""
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
INSTRUCTIONS = {
    'warehouse_revisit': (
        '先找到停在叉车旁边的那辆蓝色运输小车，靠近停下。'
        '然后去货架另一侧，找到单独放在地上的紫色料箱，在旁边停一下。'
        '最后回到刚才那辆蓝色小车旁停好。'
    ),
    'warehouse_detour': (
        '先到入口右边装着纸箱的木托盘旁停下。'
        '再去对面货架尽头，找到上下叠放的两个紫色料箱，在旁边停一下。'
        '最后回到入口左边的空木托盘旁停好。'
    ),
}


class FinalMissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = yaml.safe_load((ROOT / 'configs/demos/final_missions.yaml').read_text(encoding='utf-8'))
        cls.missions = cls.contract['missions']

    def test_fixed_scenes_and_verbatim_instructions(self):
        self.assertEqual(self.contract['status'], 'design_only')
        self.assertEqual(list(self.missions), list(INSTRUCTIONS))
        for scene, expected in INSTRUCTIONS.items():
            with self.subTest(scene=scene):
                mission = self.missions[scene]
                self.assertEqual(mission['instruction'], expected)
                self.assertEqual([s['step'] for s in mission['steps']], [1, 2, 3])
                self.assertEqual(mission['dynamic_event']['during_step'], 2)

    def test_continuous_session_and_stop_checks(self):
        common = self.contract['requirements']
        self.assertEqual(common['instructions_per_session'], 1)
        self.assertIs(common['continuous_session'], True)
        self.assertEqual(common['station_stop_min_s'], 1)
        self.assertEqual(common['verification_frames_per_station'], 3)
        self.assertEqual(common['max_physical_contacts'], 0)
        self.assertIs(common['require_positive_clearance'], True)

    def test_revisit_tracks_the_cart_not_the_moving_forklift(self):
        mission = self.missions['warehouse_revisit']
        first, second, last = mission['steps']
        self.assertEqual(first['target'], '蓝色运输小车')
        self.assertEqual(first['relation'], '停在叉车旁边')
        self.assertEqual((second['target'], second['location'], second['arrangement']),
                         ('紫色料箱', '货架另一侧', '单独落地'))
        self.assertEqual(last['same_instance_as_step'], first['step'])
        self.assertEqual(last['target'], first['target'])
        self.assertEqual(last['verification'], '重新观察并与首站证据匹配')
        event = mission['dynamic_event']
        self.assertEqual(event['type'], 'forklift_crossing')
        self.assertEqual(event['trigger'], '离开第一站后驶向第二站')
        self.assertEqual(event['crossings'], 1)
        self.assertEqual(event['response'], ['停车让行', '恢复行驶'])
        scoring = mission['evaluation_only']
        self.assertEqual(scoring['stationary_blue_carts'], ['A', 'B'])
        self.assertEqual(scoring['forklift_count'], 1)
        self.assertEqual((scoring['forklift_starts_beside'], scoring['forklift_finishes_beside']), ('A', 'B'))
        self.assertEqual((scoring['first_cart'], scoring['last_cart']), ('A', 'A'))
        self.assertGreaterEqual(scoring['min_viewpoint_changes_due_to_occlusion'], 1)

    def test_detour_requires_both_side_passage_and_reopened_main_aisle(self):
        mission = self.missions['warehouse_detour']
        first, second, last = mission['steps']
        self.assertEqual(mission['reference_frame'], '进入仓库时的朝向')
        self.assertEqual((first['target'], first['location'], first['load']), ('木托盘', '入口右边', '纸箱'))
        self.assertEqual((second['target'], second['location'], second['arrangement'], second['count']),
                         ('紫色料箱', '对面货架尽头', '上下叠放', 2))
        self.assertEqual((last['target'], last['location'], last['load']), ('木托盘', '入口左边', '空置'))
        self.assertNotIn('same_instance_as_step', last)
        event = mission['dynamic_event']
        self.assertEqual(event['type'], 'sustained_main_aisle_blockage')
        self.assertEqual(event['trigger'], '已规划主通道路径且开始移动，尚未到达岔口')
        self.assertEqual(event['blocked_until'], '机器人经侧通道到达北端')
        self.assertEqual(event['response'], ['停车', '确认持续受阻', '保持目标并改道', '实际通过侧通道'])
        self.assertEqual(event['reopening'], '叉车退回作业区后通过新观测确认主通道畅通')
        scoring = mission['evaluation_only']
        self.assertEqual(scoring['initial_route_to_step_2'], '主通道')
        self.assertIs(scoring['same_approach_goal'], True)
        self.assertIs(scoring['waiting_only_accepted'], False)
        self.assertEqual(scoring['actual_route_to_step_2'], '侧通道')
        self.assertEqual(scoring['actual_route_to_step_3'], '主通道')


if __name__ == '__main__':
    unittest.main()
