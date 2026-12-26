import unittest
from vlm.instructions import parse_instruction
from vlm.client import parse_grounding


class LanguageInstructionTests(unittest.TestCase):
    def test_valid_single_task(self):
        result = parse_instruction('{"action":"approach_and_stop","target_category":"box","target_color":"green","target_description":"绿色箱体"}')
        self.assertEqual(result['target_color'], 'green')

    def test_real_object_without_color(self):
        import json
        for category in ("forklift", "pallet", "dolly", "bin"):
            spec = {"action": "approach_and_stop", "target_category": category, "target_color": None, "target_description": "目标物体"}
            self.assertEqual(parse_instruction(json.dumps(spec)), spec)
        spec["target_category"] = ["forklift"]
        with self.assertRaises(ValueError):
            parse_instruction(json.dumps(spec))

    def test_explicit_rejection(self):
        self.assertEqual(parse_instruction('{"action":"reject","reason":"不支持转圈"}')['action'], 'reject')

    def test_model_coordinates_and_velocities_rejected(self):
        for field in ('"goal":[1,2]', '"velocity":0.2'):
            text = '{"action":"approach_and_stop","target_category":"box","target_color":"red","target_description":"红色箱体",' + field + '}'
            with self.assertRaises(ValueError):
                parse_instruction(text)

    def test_unsupported_or_incomplete_spec_rejected(self):
        for text in ('[]', '{}', '{"action":"forward"}',
                     '{"action":"reject","reason":""}',
                     '{"action":"approach_and_stop","target_category":"box","target_color":["red","blue"],"target_description":"箱体"}',
                     '{"action":"approach_and_stop","target_category":"box","target_color":"unknown","target_description":"箱体"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_instruction(text)

    def test_ambiguous_grounding_cannot_be_used_as_unique(self):
        result = parse_grounding('{"found":false,"ambiguous":true,"bbox":null}', 640, 480)
        self.assertTrue(result['ambiguous'])
        with self.assertRaises(ValueError):
            parse_grounding('{"found":true,"ambiguous":true,"bbox":[1,2,30,40]}', 640, 480)


if __name__ == '__main__':
    unittest.main()
