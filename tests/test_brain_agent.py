"""无需 GPU、仿真、API Key 的大脑协议回归。"""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from brain import NavigationAgent, UnsupportedInstruction
from vlm.instructions import INSTRUCTION_PROMPT, SEARCH_INSTRUCTION_PROMPT, grounding_prompt


PALLET = {"action": "approach_and_stop", "target_category": "pallet",
          "target_color": None, "target_description": "左侧最近的空木托盘"}
DOLLY = {"action": "approach_and_stop", "target_category": "dolly",
         "target_color": "blue", "target_description": "蓝色运输小车"}
REJECT = {"action": "reject", "reason": "不支持抓取"}


class NavigationAgentTests(unittest.TestCase):
    def setUp(self):
        self.infer = Mock()
        self.agent = NavigationAgent(self.infer)

    def answer(self, obj):
        self.infer.return_value = {"text": json.dumps(obj, ensure_ascii=False)}

    def test_legacy_instruction_and_search_payloads(self):
        instruction = '去“蓝色运输小车”旁边停下'
        for search, prompt in [(False, INSTRUCTION_PROMPT), (True, SEARCH_INSTRUCTION_PROMPT)]:
            self.answer(DOLLY)
            self.assertEqual(self.agent.plan(instruction, active_search=search), [DOLLY])
            self.infer.assert_called_with(
                {"prompt": prompt + json.dumps(instruction, ensure_ascii=False),
                 "max_new_tokens": 192}, "instruction")

    def test_multi_step_keeps_order_and_search_mode(self):
        self.answer({"steps": [PALLET, DOLLY, PALLET, DOLLY]})
        for search in (False, True):
            steps = self.agent.plan("依次去四个物体", active_search=search, multi_step=True)
            self.assertEqual(steps, [PALLET, DOLLY, PALLET, DOLLY])
            payload, stage = self.infer.call_args.args
            self.assertEqual(stage, "instruction")
            self.assertIn("允许寻找" if search else "不支持寻找", payload["prompt"])
            self.assertLessEqual(payload["max_new_tokens"], 512)
        self.answer({"steps": [DOLLY]})
        self.assertEqual(self.agent.plan("去小车", multi_step=True), [DOLLY])

    def test_explicit_rejection_is_distinct_from_a_malformed_reply(self):
        for multi in (True, False):
            self.answer(REJECT)
            with self.assertRaises(UnsupportedInstruction) as exc:
                self.agent.plan("把箱子抓起来", multi_step=multi)
            self.assertEqual(exc.exception.spec, REJECT)
            for obj in (dict(REJECT, goal=[1, 2]), dict(REJECT, reason=" ")):
                self.answer(obj)
                with self.assertRaises(ValueError) as err:
                    self.agent.plan("抓箱子", multi_step=multi)
                self.assertNotIsInstance(err.exception, UnsupportedInstruction)

    def test_invalid_plan_never_returns_a_valid_prefix(self):
        invalid_steps = [
            dict(DOLLY, speed=1), dict(PALLET, goal=[0, 1]), dict(PALLET, action="drive"),
            dict(DOLLY, target_category="unsupported"), {"steps": [DOLLY]}, REJECT, None,
        ]
        bad_plans = [DOLLY, [], {}, {"steps": PALLET}, {"steps": []},
                     {"steps": [PALLET] * 5}, {"steps": [PALLET], "yaw": 1.0}]
        bad_plans.extend({"steps": [PALLET, x]} for x in invalid_steps)
        for plan in bad_plans:
            with self.subTest(plan=plan), self.assertRaises(ValueError) as err:
                self.answer(plan)
                self.agent.plan("先去托盘，再找小车", multi_step=True)
            self.assertNotIsInstance(err.exception, UnsupportedInstruction)
        self.answer({"steps": [DOLLY]})
        with self.assertRaises(ValueError):
            self.agent.plan("没有开启多步")

    def test_reject_duplicate_keys_in_all_protocols(self):
        step = json.dumps(DOLLY)
        duplicate = '{"action":"drive",' + step[1:]
        for text, multi in [(duplicate, False), ('{"steps":[' + duplicate + ']}', True),
                            ('{"steps":[],"steps":[' + step + ']}', True)]:
            self.infer.return_value = {"text": text}
            with self.assertRaises(ValueError):
                self.agent.plan("去小车", multi_step=multi)
        self.infer.return_value = {"text": '{"found":false,"found":true,"bbox":[1,2,3,4]}'}
        with self.assertRaises(ValueError):
            self.agent.ground("小车", "one.png", 640, 480, phase="initial")

    def test_grounding_both_phases_and_legacy_missing_ambiguous_flag(self):
        description = DOLLY["target_description"]
        self.infer.return_value = {"text": '```json\n{"found":true,"bbox":[100,200,500,600]}\n```'}
        for phase in ("initial", "verification"):
            result = self.agent.ground(description, Path("rgb.png"), 640, 480, phase=phase)
            self.assertEqual(result["bbox_xyxy_pixels"], [64, 96, 320, 288])
            self.infer.assert_called_with(
                {"prompt": grounding_prompt(description), "image_path": "rgb.png",
                 "max_new_tokens": 128}, phase)
        self.answer({"found": False, "ambiguous": True, "bbox": None})
        self.assertTrue(self.agent.ground(description, "a.png", 640, 480, phase="initial")["ambiguous"])

    def test_invalid_grounding_fails_closed(self):
        for result in ({"found": True, "bbox": [0, 0, 1001, 999]},
                       {"found": False, "speed": 0.1}, {"found": False, "bbox": [0, 1, 2, 3]},
                       {"found": True, "ambiguous": True, "bbox": [1, 2, 3, 4]}):
            self.answer(result)
            with self.subTest(result=result), self.assertRaises(ValueError):
                self.agent.ground("小车", "one.png", 640, 480, phase="verification")

    def test_invalid_inputs_never_call_infer(self):
        for instruction in (" ", "x" * 2001):
            with self.assertRaises(ValueError):
                self.agent.plan(instruction)
        for phase, path, width in (("other", "a.png", 10), ("initial", "", 10), ("initial", "a.png", 0)):
            with self.assertRaises(ValueError):
                self.agent.ground("小车", path, width, 480, phase=phase)
        self.infer.assert_not_called()

    def test_invalid_reply_shape_and_transport_error(self):
        for reply in (None, [], {}, {"text": False}, {"text": "not json"}, {"text": "```json```"}):
            self.infer.return_value = reply
            with self.assertRaises(ValueError):
                self.agent.plan("去托盘")
        error = RuntimeError("VLM_REQUEST_FAILED")
        self.infer.side_effect = error
        with self.assertRaises(RuntimeError) as raised:
            self.agent.plan("去托盘", multi_step=True)
        self.assertIs(raised.exception, error)


if __name__ == "__main__":
    unittest.main()
