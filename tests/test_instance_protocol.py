"""Validate model replies offline. No image service, simulator or ROS required."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from brain import NavigationAgent, UnsupportedInstruction
from brain.agent import MAX_INSTANCE_BOXES


REVISIT = ("先找到停在叉车旁边的那辆蓝色运输小车，靠近停下。"
           "然后去货架另一侧，找到单独放在地上的紫色料箱，在旁边停一下。"
           "最后回到刚才那辆蓝色小车旁停好。")
DETOUR = ("先到入口右边装着纸箱的木托盘旁停下。"
          "再去对面货架尽头，找到上下叠放的两个紫色料箱，在旁边停一下。"
          "最后回到入口左边的空木托盘旁停好。")
CART = dict(action="approach_and_stop", target_category="dolly", target_color="blue",
            target_description="蓝色运输小车")
FIRST = dict(CART, relation="beside_forklift", target_description="停在叉车旁的蓝色运输小车")
BACK = dict(CART, same_instance_as_step=1)
BIN = dict(CART, target_category="bin", target_color="purple", target_description="货架另一侧单独落地的紫色料箱")
PALLET = dict(CART, target_category="pallet", target_color=None, target_description="入口右边装着纸箱的木托盘")


class InstanceProtocolTests(unittest.TestCase):
    def setUp(self):
        self.infer = Mock()
        self.agent = NavigationAgent(self.infer)

    def answer(self, obj):
        self.infer.return_value = {"text": json.dumps(obj, ensure_ascii=False)}

    def plan(self, steps, text=REVISIT):
        self.answer({"steps": steps})
        return self.agent.plan(text, multi_step=True, active_search=True)

    def test_relation_and_return_are_different_constraints(self):
        stale = dict(BACK, target_description="刚才停在叉车旁的蓝色小车")
        self.assertEqual(self.plan([FIRST, BIN, stale]), [FIRST, BIN, BACK])
        self.infer.assert_called_once()
        payload, stage = self.infer.call_args.args
        self.assertEqual(stage, "instruction")
        self.assertIn("beside_forklift", payload["prompt"])
        self.assertIn("same_instance_as_step", payload["prompt"])
        self.assertTrue(payload["prompt"].endswith(json.dumps(REVISIT, ensure_ascii=False)))
        self.assertEqual(self.plan([FIRST], "找到紧挨着叉车的蓝色运输小车并停下"), [FIRST])

    def test_reference_to_an_arbitrary_earlier_stop(self):
        text = "先去托盘，再找蓝色运输小车，然后去紫色料箱，最后返回第二站那辆小车"
        steps = [PALLET, CART, BIN, dict(BACK, same_instance_as_step=2)]
        self.assertEqual(self.plan(steps, text), steps)
        text = "先去左侧蓝车，再找右侧蓝车，最后回到第二站那辆小车"
        with self.assertRaises(ValueError):
            self.plan([CART, CART, BACK], text)
        with self.assertRaises(ValueError):
            self.plan([CART, CART, BACK], text.replace("第二站", "刚才"))

    def test_no_fabricated_relations_or_references(self):
        text = "先去蓝色小车，再去紫色料箱，最后到蓝色运输小车旁"
        for steps in ([FIRST, BIN, CART], [CART, BIN, BACK], [FIRST, BIN, BACK]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                self.plan(steps, text)
        with self.assertRaises(ValueError):
            self.plan([FIRST, BIN, BACK], "先去叉车旁边的蓝色小车，再去紫色料箱，最后去蓝车")
        separate = [dict(PALLET, target_category="forklift", target_description="叉车"), CART]
        self.assertEqual(self.plan(separate, "先去叉车旁停好，再去蓝色运输小车"), separate)
        self.assertNotIn("same_instance_as_step", self.infer.call_args.args[0]["prompt"])

    def test_missing_condition_wrong_category_and_shortcuts(self):
        invalid = [
            [CART, BIN, BACK], [FIRST, BIN, CART], [FIRST, BACK], [FIRST, BIN],
            [FIRST, CART, BACK], [FIRST, dict(BIN, target_color="red"), BACK],
            [dict(FIRST, relation="nearest"), BIN, BACK],
            [dict(FIRST, target_category="forklift"), BIN, BACK],
            [dict(FIRST, target_color=None), BIN, BACK],
            [FIRST, BIN, dict(BACK, target_color="red")],
            [FIRST, BIN, dict(BACK, target_category="bin")],
            [FIRST, BIN, dict(BACK, relation="beside_forklift")],
            [FIRST, BIN, dict(BACK, position=[1, 2])],
        ]
        for steps in invalid:
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                self.plan(steps)
        with self.assertRaises(ValueError):
            self.plan([FIRST, FIRST], "先去叉车旁的蓝车，再去叉车旁的蓝车")

    def test_strict_back_reference_type_and_origin(self):
        for ref in (True, False, None, 0, -1, 1.0, "1", [], {}, 2, 3, 4):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                self.plan([FIRST, BIN, dict(BACK, same_instance_as_step=ref)])
        with self.assertRaises(ValueError):
            self.plan([CART, BACK, dict(BACK, same_instance_as_step=2)],
                      "先去蓝色小车，再回到刚才那辆小车，最后返回第二站的蓝车")
        with self.assertRaises(ValueError):
            self.plan([BIN, dict(BIN, same_instance_as_step=1)], "先找紫色料箱，再回到刚才的紫色料箱")
        with self.assertRaises(ValueError):
            self.plan([CART, BIN, BACK], "先去蓝车，再去紫色料箱，最后返回上一站的小车")

    def test_location_qualifiers_do_not_require_a_parking_direction(self):
        steps = [PALLET, dict(BIN, target_description="对面货架尽头上下叠放的两个紫色料箱"),
                 dict(PALLET, target_description="入口左边的空木托盘")]
        self.assertEqual(self.plan(steps, DETOUR), steps)
        prompt = self.infer.call_args.args[0]["prompt"]
        self.assertIn("物体所在位置", prompt)
        self.assertIn("逐项保留", prompt)
        self.assertNotIn("same_instance_as_step", prompt)
        self.answer({"action": "reject", "reason": "限制机器人朝向"})
        with self.assertRaises(UnsupportedInstruction):
            self.agent.plan("去入口右边的托盘旁停下，车头必须朝北", multi_step=True)

    def test_relative_location_and_same_cart_in_one_instruction(self):
        self.answer({"steps":[FIRST, BIN, BACK]})
        plan=self.agent.plan(REVISIT, multi_step=True, active_search=True, instance_locations=True)
        self.assertEqual(plan,[FIRST, BIN, BACK])
        text=self.infer.call_args.args[0]["prompt"]
        self.assertIn("下一目标在货架另一侧",text)
        self.assertIn("same_instance_as_step",text)
        self.assertIn("beside_forklift",text)
        self.assertTrue(text.endswith(json.dumps(REVISIT,ensure_ascii=False)))
        self.answer({"action":"reject","reason":"限制机器人朝向"})
        with self.assertRaises(UnsupportedInstruction):
            self.agent.plan(REVISIT+"车头必须朝北",multi_step=True,instance_locations=True)

    def detect(self, obj, include=True, phase="initial"):
        self.answer(obj)
        return self.agent.ground_instances(Path("rgb.png"), 640, 480, phase=phase,
                                           include_forklifts=include)

    def test_all_visible_instances_in_one_request(self):
        raw = {"carts": [[0, 125, 250, 1000], [300, 0, 500, 600]],
               "forklifts": [[600, 100, 1000, 900]]}
        result = self.detect(raw)
        self.infer.assert_called_once()
        payload, stage = self.infer.call_args.args
        self.assertEqual((payload["image_path"], stage), ("rgb.png", "initial"))
        self.assertEqual(result["carts"][0]["bbox_xyxy_pixels"], [0, 60, 160, 480])
        self.assertEqual(result["forklifts"][0]["bbox_xyxy_pixels"], [384, 48, 640, 432])
        for category in raw:
            self.assertEqual([item["bbox_xyxy_1000"] for item in result[category]], raw[category])
        empty = {"carts": [], "forklifts": []}
        self.assertEqual(self.detect(empty, False, "verification"), empty)
        self.assertEqual(self.infer.call_args.args[1], "verification")
        self.assertIn("forklifts 必须返回空数组", self.infer.call_args.args[0]["prompt"])
        with self.assertRaises(ValueError):
            self.detect(raw, False)

    def test_malformed_or_unrequested_detections_are_rejected(self):
        box = [1, 2, 3, 4]
        invalid = [[], {}, {"carts": []}, {"carts": [], "forklifts": [], "coords": [0, 0]},
                   {"carts": None, "forklifts": []}, {"carts": [], "forklifts": {}},
                   {"carts": [box], "forklifts": [box]}, {"carts": [box, box], "forklifts": []},
                   {"carts": [[x, 0, x+1, 20] for x in range(MAX_INSTANCE_BOXES+1)], "forklifts": []}]
        invalid += [{"carts": [bad], "forklifts": []} for bad in (
            {"bbox": box}, None, [1, 2, 3], [0, 0, 0, 1], [1, 3, 2, 2], [0, 1, 4, 1001],
            [False, 1, 3, 4], ["0", 1, 3, 4], [-1, 0, 1, 1], [0, 0, float("nan"), 1],
            [0, 0, 10**500, 1])]
        for obj in invalid:
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                self.detect(obj)
        self.infer.return_value = {"text": '{"carts":[],"carts":[],"forklifts":[]}'}
        with self.assertRaises(ValueError):
            self.agent.ground_instances("rgb.png", 1, 1, phase="initial", include_forklifts=True)

    def test_bad_observation_inputs_never_invoke_service(self):
        for path, w, h, phase, include in [("", 1, 2, "initial", True), ("a", True, 1, "initial", True),
                                         ("a", 1, 0, "initial", False), ("a", 1, 2, "other", False),
                                         ("a", 1, 2, "verification", 1)]:
            with self.assertRaises(ValueError):
                self.agent.ground_instances(path, w, h, phase=phase, include_forklifts=include)
        self.infer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
