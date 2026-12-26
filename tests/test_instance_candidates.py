"""Exercise RGB-D instance selection with synthetic frames and in-memory crops."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from perception.instances import match_instances
from perception.rgbd import optical_to_map


class InstanceCandidateTests(unittest.TestCase):
    def setUp(self):
        # At 2 m axial depth each horizontal pixel is 1 cm in map Y.
        # Camera height 75 cm puts rows 89-95 at wheel-trim height.
        self.rgb = np.zeros((128, 460, 3), np.uint8)
        self.depth = np.full(self.rgb.shape[:2], np.nan, np.float32)
        self.k = np.array([[200., 0., 100.], [0., 200., 50.], [0., 0., 1.]])
        self.transform = optical_to_map([0., 0., 0.], {"translate": [0., 0., .75]})
        self.reference = dict(source_step=1, rendering_frames=[1, 2, 3, 4, 5, 6],
                              position=[2., .005, .555],
                              appearance=dict(blue_hue=120., trim_contrast=.8))
        self.data = dict(instance_mode="revisit", instance_reference=self.reference,
                         task_spec={"same_instance_as_step": 1}, instance_observations=[],
                         selected=None)
        self.task = SimpleNamespace(data=self.data, output=Path("in-memory"),
                                    config=dict(max_depth_m=8., verification_association_m=.5))
        self.cart = self.paint(100)
        self.crops = {}
        self.frame = 6

        def save(path, bgr):
            ok, buf = cv2.imencode(".png", bgr)
            self.crops[Path(path)] = buf.tobytes()
            return ok

        write = patch("perception.instances.cv2.imwrite", side_effect=save)
        self.write = write.start()
        self.addCleanup(write.stop)
        read = patch.object(Path, "read_bytes", autospec=True, side_effect=self.crops.__getitem__)
        read.start()
        self.addCleanup(read.stop)

    def paint(self, center, body=(0, 0, 200), trim=160, depth=2.):
        left, right = center - 20, center + 20
        self.rgb[30:110, left:right] = body
        self.rgb[88:97, left:right] = trim
        self.depth[30:110, left:right] = depth
        return {"bbox_xyxy_pixels": [left, 30, right, 110]}

    def first_station(self):
        self.data.update(instance_mode="acquire", instance_reference=None,
                         task_spec={"relation": "beside_forklift"})

    def match(self, carts=None, trucks=(), frame=None, phase="initial"):
        self.frame = self.frame + 1 if frame is None else frame
        boxes = dict(carts=[self.cart] if carts is None else carts, forklifts=list(trucks))
        return match_instances(self.task, boxes, self.rgb, self.depth, self.k,
                               self.transform, self.frame, phase)

    @property
    def log(self):
        return self.data["instance_observations"][-1]

    def assert_rejected(self, reason, **kwargs):
        self.assertEqual(self.match(**kwargs), [])
        self.assertEqual(self.log["decision"], "NO_MATCH")
        self.assertEqual(self.log["candidates"][0]["reason"], reason)
        self.write.assert_not_called()
        return self.log["candidates"][0]

    def test_unique_match_with_far_lookalike_first(self):
        far = self.paint(425)
        match, = self.match(carts=[far, self.cart])
        other, accepted = self.log["candidates"]
        self.assertEqual(other["reason"], "POSITION_MISMATCH")
        self.assertTrue(other["memory_match"]["appearance_ok"])
        self.assertAlmostEqual(other["memory_match"]["distance_m"], 3.25)
        self.assertEqual((self.log["decision"], accepted["reason"]), ("ACCEPT", "ACCEPT"))
        self.assertEqual(match["source_step"], 1)
        self.assertEqual(match["category"], "dolly")
        self.assertEqual(match["bbox_xywh"], [80, 30, 40, 80])
        np.testing.assert_allclose(match["position"], self.reference["position"])
        self.assertEqual(match["appearance"]["blue_hue"], 120.)
        self.assertAlmostEqual(match["appearance"]["trim_contrast"], .8)
        self.write.assert_called_once()
        png = self.crops[self.task.output / match["crop"]]
        self.assertEqual(hashlib.sha256(png).hexdigest(), match["crop_sha256"])
        bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(bgr[:, :, ::-1], self.rgb[30:110, 80:120])

    def test_same_position_wrong_wheel_trim(self):
        self.paint(100, trim=32)
        comparison = self.assert_rejected("APPEARANCE_MISMATCH")["memory_match"]
        self.assertTrue(comparison["position_ok"])
        self.assertEqual(comparison["hue_delta"], 0.)
        self.assertAlmostEqual(comparison["trim_contrast_delta"], .64)

    def test_same_position_wrong_blue_frame(self):
        self.paint(100, body=(0, 130, 200))
        comparison = self.assert_rejected("APPEARANCE_MISMATCH")["memory_match"]
        self.assertTrue(comparison["position_ok"])
        self.assertGreater(comparison["hue_delta"], 10.)
        self.assertAlmostEqual(comparison["trim_contrast_delta"], 0.)

    def test_nearest_cart_loses_to_consistent_trim_under_dimmer_light(self):
        self.paint(100, trim=32)
        dimmer = self.paint(160, body=(0, 0, 100), trim=80)
        match, = self.match(carts=[self.cart, dimmer])
        self.assertEqual(self.log["candidates"][0]["reason"], "APPEARANCE_MISMATCH")
        self.assertEqual(match["vlm_grounding"], dimmer)
        self.assertAlmostEqual(match["memory_match"]["distance_m"], .6)
        self.assertAlmostEqual(match["memory_match"]["trim_contrast_delta"], 0.)

    def test_two_eligible_candidates_are_ambiguous_in_either_order(self):
        other = self.paint(160)
        for pair in ([self.cart, other], [other, self.cart]):
            self.assertEqual(self.match(carts=pair), [])
            self.assertEqual(self.log["decision"], "AMBIGUOUS")
            self.assertEqual([c["reason"] for c in self.log["candidates"]], ["AMBIGUOUS"] * 2)
        self.write.assert_not_called()

    def test_missing_depth_or_missing_wheel_band(self):
        for depth in (np.nan, np.inf, 0., 12.):
            with self.subTest(depth=depth):
                self.paint(100, depth=depth)
                self.assert_rejected("INSUFFICIENT_DEPTH")
        self.paint(100)
        self.depth[88:97, 80:120] = np.nan
        self.assert_rejected("INSUFFICIENT_APPEARANCE")
        self.paint(100, body=(100, 100, 100))
        self.assert_rejected("INSUFFICIENT_APPEARANCE")

    def test_initial_relation_needs_localized_forklift(self):
        self.first_station()
        self.assert_rejected("NO_FORKLIFT_EVIDENCE")
        self.assert_rejected("NO_FORKLIFT_EVIDENCE", trucks=[self.paint(180, depth=np.nan)])
        self.assertEqual(self.log["forklifts"][0]["reason"], "INSUFFICIENT_DEPTH")
        self.assert_rejected("NOT_BESIDE_FORKLIFT", trucks=[self.paint(425)])
        self.assert_rejected("NOT_BESIDE_FORKLIFT", trucks=[self.cart])

    def test_relation_filters_first_station_and_does_not_bind_verification(self):
        self.first_station()
        near, other = self.paint(175), self.paint(425)
        selected, = self.match(carts=[other, self.cart], trucks=[near], frame=1)
        self.assertEqual(self.log["candidates"][0]["reason"], "NOT_BESIDE_FORKLIFT")
        self.assertAlmostEqual(selected["forklift_distance_m"], .75)
        self.data["selected"] = selected
        checked, = self.match(frame=2, phase="verification")
        self.assertTrue(checked["selected_match"]["appearance_ok"])
        self.assertNotIn("forklift_distance_m", checked)

    def test_verification_must_match_both_selection_and_memory(self):
        self.data["selected"] = self.reference
        shifted = self.paint(170)
        rejected = self.assert_rejected("POSITION_MISMATCH", carts=[shifted], phase="verification")
        self.assertTrue(rejected["memory_match"]["position_ok"])
        self.assertFalse(rejected["selected_match"]["position_ok"])
        self.data["selected"] = dict(self.reference, appearance=dict(blue_hue=120., trim_contrast=.16))
        self.paint(100, trim=32)
        rejected = self.assert_rejected("APPEARANCE_MISMATCH", phase="verification")
        self.assertTrue(rejected["selected_match"]["appearance_ok"])
        self.assertFalse(rejected["memory_match"]["appearance_ok"])

    def test_revisit_requires_reference_to_requested_step(self):
        for ref in (None, dict(self.reference, source_step=2)):
            self.data["instance_reference"] = ref
            with self.assertRaises(ValueError):
                self.match()
        self.assertFalse(self.data["instance_observations"])
        self.write.assert_not_called()

    def test_verification_needs_selected_candidate_even_with_valid_memory(self):
        with self.assertRaises(ValueError):
            self.match(phase="verification")
        self.assertFalse(self.data["instance_observations"])
        self.write.assert_not_called()

    def test_old_frames_rejected_before_inspecting_any_candidate(self):
        self.data["selected"] = self.reference
        with patch("perception.instances.localize_bbox") as measure:
            for frame in (1, 5, 6):
                for phase in ("initial", "verification"):
                    for carts in ([], [self.cart]):
                        with self.subTest(frame=frame, phase=phase, carts=carts):
                            with self.assertRaisesRegex(ValueError, "新画面"):
                                self.match(carts=carts, frame=frame, phase=phase)
            measure.assert_not_called()
        self.assertFalse(self.data["instance_observations"])
        self.write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
