import unittest

import numpy as np

from perception.rgbd import backproject, optical_to_map, detect_and_localize
from perception.approach import ApproachMap


class SemanticTests(unittest.TestCase):
    def test_optical_axes_and_rotated_mount_translation(self):
        mount = {"translate": [0.1, 0, 0.2]}
        transform = optical_to_map((4, 1, np.pi / 2), mount)
        points = backproject([[50, 50], [60, 50]], [2, 2],
                             [[100, 0, 50], [0, 100, 50], [0, 0, 1]], transform)
        np.testing.assert_allclose(points[0], [4, 3.1, 0.2], atol=1e-8)
        np.testing.assert_allclose(points[1], [4.2, 3.1, 0.2], atol=1e-8)

    def test_camera_tilt_matches_depth_backprojection_axes(self):
        from unittest.mock import Mock
        from sim.sensor_setup import SensorRig
        camera = Mock()
        mount = {"translate": [.115, 0, .13], "pitch_deg": -15}
        rig = SensorRig(camera, None, {"camera": {"mount": mount}}, {})
        rig.set_camera_pitch(25)
        q = camera.set_local_pose.call_args.kwargs["orientation"]
        w, x, y, z = q
        rendered_forward = np.array([1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)])
        transform = optical_to_map((0, 0, 0), mount)
        np.testing.assert_allclose(transform[:3, 2], rendered_forward, atol=1e-10)
        self.assertGreater(rendered_forward[2], 0)
        with self.assertRaises(ValueError):
            rig.set_camera_pitch(float("nan"))

    def test_axial_depth_is_not_radial_range(self):
        points = backproject([[100, 0]], [2], np.eye(3), np.eye(4))
        np.testing.assert_allclose(points, [[200, 0, 2]])
        with self.assertRaises(ValueError):
            backproject([[0, 0]], [float("inf")], np.eye(3), np.eye(4))

    def test_depth_background_and_invalid_pixels_are_rejected(self):
        image = np.zeros((60, 80, 3), np.uint8)
        image[10:45, 20:55] = [255, 0, 0]
        depth = np.full((60, 80), 7.0)
        depth[10:45, 20:55] = 2.0
        depth[20:24, 25:28] = np.inf
        depth[25:27, 35:38] = 6.0
        config = {"colors": {"red": [[0, 10], [170, 179]]},
                  "min_saturation": 130, "min_value": 50,
                  "min_component_pixels": 60, "min_depth_pixels": 30,
                  "min_depth_m": 0.1, "max_depth_m": 8}
        detections = detect_and_localize(image, depth, [[100, 0, 40], [0, 100, 30], [0, 0, 1]], np.eye(4), config)
        self.assertEqual(len(detections), 1)
        self.assertAlmostEqual(detections[0]["position"][2], 2.0)
        self.assertEqual(detections[0]["position_kind"], "visible_surface")
        self.assertEqual(detect_and_localize(image, np.full_like(depth, np.inf), np.eye(3), np.eye(4), config), [])

    def test_marker_height_prior_rejects_high_shelf(self):
        rgb = np.zeros((30, 30, 3), np.uint8)
        rgb[5:25, 5:25] = [255, 0, 0]
        depth = np.full((30, 30), 2.0)
        config = {"colors": {"red": [[0, 10]]}, "min_saturation": 130,
                  "min_value": 50, "min_component_pixels": 60,
                  "min_depth_pixels": 30, "min_depth_m": 0.1,
                  "max_depth_m": 8, "marker_height_range_m": [0.05, 0.65]}
        self.assertEqual(detect_and_localize(rgb, depth, np.eye(3), np.eye(4), config), [])
        low_transform = np.eye(4)
        low_transform[2, 3] = -1.7
        self.assertEqual(len(detect_and_localize(rgb, depth, np.eye(3), low_transform, config)), 1)

    def test_approach_rejects_disconnected_candidate(self):
        occupied = np.zeros((100, 100), bool)
        occupied[:, 50] = True
        grid = ApproachMap(occupied, 0.05, [0, 0, 0], 0.22)
        self.assertIsNone(grid.propose([4, 2.5, 0.2], [1, 2.5, 0]))

    def test_approach_faces_target_and_stays_clear(self):
        grid = ApproachMap(np.zeros((100, 100), bool), 0.05, [0, 0, 0], 0.22)
        grid.add_observed_obstacles([[3, 2.5, 0.2]])
        proposal = grid.propose([3, 2.5, 0.2], [1, 2.5, 0])
        self.assertIsNotNone(proposal)
        self.assertAlmostEqual(np.linalg.norm(np.array(proposal["position"]) - [3, 2.5]), 0.65)
        self.assertAlmostEqual(proposal["yaw"], 0.0)
        self.assertLess(proposal["position"][0], 3)


if __name__ == "__main__":
    unittest.main()
