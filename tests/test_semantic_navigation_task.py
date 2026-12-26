import tempfile
import unittest
from copy import deepcopy
from unittest.mock import patch, Mock
import numpy as np

from perception.navigation_task import SemanticNavigationTask


class SemanticNavigationTaskTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.task = SemanticNavigationTask("red", {}, "unused", self.temp.name)
        self.target = {"position": [0, 2, 0.25], "approach": {"position": [0, 1.35], "yaw": 1.57}}
        self.task.data["initial"] = [
            {"rendering_frame": i + 1, "matches": [deepcopy(self.target)]} for i in range(3)]

    def test_category_without_color_does_not_match_other_objects(self):
        self.task.color = None
        self.task.target_category = "forklift"
        self.assertTrue(self.task._matches_target({"category": "forklift", "attributes": {"color": None}}))
        self.assertFalse(self.task._matches_target({"category": "pallet", "attributes": {"color": None}}))

    def test_missing_and_ambiguous_targets_never_select_goal(self):
        self.task.data["initial"][0]["matches"] = []
        self.assertIsNone(self.task.select())
        self.assertEqual(self.task.data["reason"], "TARGET_NOT_FOUND")
        self.task.data["initial"][0]["matches"] = [deepcopy(self.target), deepcopy(self.target)]
        self.assertIsNone(self.task.select())
        self.assertEqual(self.task.data["reason"], "TARGET_AMBIGUOUS")

    def test_unstable_or_unreachable_target_rejected(self):
        self.task.data["initial"][0]["matches"][0]["position"][0] = 1
        self.assertIsNone(self.task.select())
        self.assertEqual(self.task.data["reason"], "TARGET_UNSTABLE")
        self.task.data["initial"][0]["matches"][0]["position"][0] = 0
        self.task.data["initial"][-1]["matches"][0]["approach"] = None
        self.assertIsNone(self.task.select())
        self.assertEqual(self.task.data["reason"], "NO_REACHABLE_APPROACH")

    def test_initial_reobservation_keeps_three_consecutive_requirement(self):
        self.assertTrue(self.task.initial_ready())
        good = deepcopy(self.task.data["initial"][-1])
        self.task.data["initial"][-1]["matches"] = []
        self.assertFalse(self.task.initial_ready())
        for _ in range(2):
            self.task.data["initial"].append(deepcopy(good))
            self.assertFalse(self.task.initial_ready())
        self.task.data["initial"].append(deepcopy(good))
        self.assertTrue(self.task.initial_ready())
        self.task.data["initial"][-1]["matches"][0]["position"][0] = 1
        self.assertFalse(self.task.initial_ready())

    def verification(self, position=None, robot_pose=None):
        self.task.data["verification"] = [
            {"rendering_frame": i + 4, "robot_pose": robot_pose or [0, 1.35, 1.57],
             "matches": [{"position": position or [0, 2, 0.25]}]} for i in range(3)]

    def test_nav_success_without_visual_evidence_fails_task(self):
        self.task.select()
        self.assertFalse(self.task.finish("SUCCEEDED", {"passed": True}))
        self.assertEqual(self.task.data["reason"], "TARGET_VERIFICATION_FAILED")

    def test_bounded_reobservation_still_requires_three_geometric_confirmations(self):
        self.task.select()
        self.verification()
        self.task.data["verification"][0]["matches"] = []
        self.assertFalse(self.task.verification_ready())
        self.task.data["verification"].append(deepcopy(self.task.data["verification"][-1]))
        self.task.data["verification"][-1]["rendering_frame"] = 7
        self.assertTrue(self.task.verification_ready())
        self.task.data["verification"][-1]["matches"][0]["position"] = [2, 2, .25]
        self.assertFalse(self.task.verification_ready())

    def test_same_color_wrong_location_rejected(self):
        self.task.select()
        self.verification([1, 2, 0.25], [1, 1.35, 1.57])
        self.assertFalse(self.task.finish("SUCCEEDED", {"passed": True}))

    def test_distance_and_stop_are_required(self):
        self.task.select()
        self.verification(robot_pose=[0, 0, 0])
        self.assertFalse(self.task.finish("SUCCEEDED", {"passed": True}))
        self.verification()
        self.assertFalse(self.task.finish("SUCCEEDED", {"passed": False}))
        self.assertEqual(self.task.data["reason"], "STOP_CHECK_FAILED")

    def test_three_fresh_confirmations_and_stopped_succeed(self):
        self.task.select()
        self.verification()
        self.assertTrue(self.task.finish("SUCCEEDED", {"passed": True}))
        self.assertEqual(self.task.data["reason"], "TARGET_CONFIRMED_STOPPED")

    def test_empty_external_detections_do_not_fall_back_to_color(self):
        self.task.config = {"approach": {"robot_radius_m": 0.22, "standoff_m": 0.65}, "max_depth_m": 8}
        with patch("perception.navigation_task.detect_and_localize") as color_detector, \
                patch("perception.navigation_task.ApproachMap.load", return_value=Mock()):
            frame = self.task.observe(np.zeros((20, 20, 3), np.uint8), np.ones((20, 20)),
                np.eye(3), np.eye(4), (0, 0, 0), 4, 0, "initial", detections_override=[])
        color_detector.assert_not_called()
        self.assertEqual(frame["matches"], [])

    def test_initial_frame_cannot_be_reused_for_verification(self):
        with self.assertRaises(ValueError):
            self.task.observe(None, None, None, None, None, 3, 0, "verification")


if __name__ == "__main__":
    unittest.main()
