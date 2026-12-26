import unittest
import numpy as np
from perception.grounding import localize_bbox


class VLMDepthTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((60, 80), 2.0)
        self.k = np.array([[100, 0, 40], [0, 100, 30], [0, 0, 1]])
        self.transform = np.eye(4)
        self.transform[:3, 3] = [1, 2, 3]

    def test_plane_and_map_translation(self):
        result = localize_bbox([20, 10, 60, 50], self.depth, self.k, self.transform)
        np.testing.assert_allclose(result['position'], [0.99, 1.99, 5.0])
        self.assertEqual(result['position_kind'], 'visible_surface')

    def test_outliers_do_not_replace_foreground_depth(self):
        self.depth[20:22, 35:38] = 7
        self.depth[22:24, 40:42] = np.inf
        result = localize_bbox([20, 10, 60, 50], self.depth, self.k, self.transform)
        self.assertEqual(result['median_depth_m'], 2)
        self.assertAlmostEqual(result['position'][2], 5)

    def test_open_frame_foreground_is_not_replaced_by_background_or_sparse_outliers(self):
        from perception.rgbd import optical_to_map
        depth = np.full_like(self.depth, 6.0)
        depth[26:29, 28:52] = 2.0
        depth[18, 28:34] = 1.0
        transform = optical_to_map((0, 0, 0), {"translate": [0, 0, .6]})
        result = localize_bbox([20, 10, 60, 50], depth, self.k, transform, foreground_mode=True)
        self.assertAlmostEqual(result["median_depth_m"], 2)
        self.assertAlmostEqual(result["position"][0], 2)

    def test_missing_depth_and_tiny_box_rejected(self):
        with self.assertRaises(ValueError):
            localize_bbox([20, 10, 60, 50], np.full_like(self.depth, np.inf), self.k, self.transform)
        with self.assertRaises(ValueError):
            localize_bbox([20, 10, 23, 13], self.depth, self.k, self.transform)

    def test_outside_image_and_mixed_depth_rejected(self):
        with self.assertRaises(ValueError):
            localize_bbox([-1, 0, 60, 50], self.depth, self.k, self.transform)
        self.depth[:, :40] = 1
        with self.assertRaises(ValueError):
            localize_bbox([20, 10, 60, 50], self.depth, self.k, self.transform)


if __name__ == '__main__':
    unittest.main()
