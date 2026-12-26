import unittest
from vlm.client import parse_grounding


class GroundingValidationTests(unittest.TestCase):
    def test_normalized_box_conversion(self):
        result = parse_grounding('{"found":true,"bbox":[100,200,500,600]}', 640, 480)
        self.assertEqual(result['bbox_xyxy_pixels'], [64, 96, 320, 288])

    def test_missing_target_has_no_coordinates(self):
        self.assertFalse(parse_grounding('{"found":false,"bbox":null}', 640, 480)['found'])
        with self.assertRaises(ValueError):
            parse_grounding('{"found":false,"bbox":[1,2,3,4]}', 640, 480)

    def test_invalid_boxes_are_rejected(self):
        for box in ('[-1,0,2,3]', '[0,0,1001,10]', '[4,1,2,3]', '[1,1,1,2]',
                    '[true,0,3,4]', '[0,0,NaN,3]', '[0,0,1]'):
            with self.subTest(box=box), self.assertRaises(ValueError):
                parse_grounding('{"found":true,"bbox":' + box + '}', 640, 480)

    def test_boolean_presence_required(self):
        for text in ('{"found":"false"}', '{"found":1}', '{}', '[]'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_grounding(text, 640, 480)

    def test_code_fence_allowed_but_prose_not_guessed(self):
        self.assertTrue(parse_grounding('```json\n{"found":true,"bbox":[0,0,100,100]}\n```', 640, 480)['found'])
        for text in ('Maybe a box at [1,2,3,4]', '```json```'):
            with self.assertRaises(ValueError):
                parse_grounding(text, 640, 480)


if __name__ == '__main__':
    unittest.main()
