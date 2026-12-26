import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from sim.offscreen import simulation_config, verify_streams


class OffscreenTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        self.rig = SimpleNamespace(
            update=Mock(),
            camera=SimpleNamespace(get_rgb=Mock(return_value=self.rgb)),
            get_depth=Mock(return_value=np.ones((2, 3))),
            lidar=object(),
            scan_ranges=Mock(return_value=(np.ones(16), np.arange(16))),
        )

    def test_delayed_video_camera(self):
        third = SimpleNamespace(get_rgb=Mock(side_effect=[None, self.rgb]))
        verify_streams(object(), self.rig, third)
        self.assertEqual(self.rig.update.call_count, 2)

    def test_blank_camera(self):
        self.rig.camera.get_rgb.return_value = np.zeros_like(self.rgb)
        with self.assertRaisesRegex(RuntimeError, 'RGB'):
            verify_streams(object(), self.rig)

    def test_missing_scan_and_invalid_depth(self):
        self.rig.get_depth.return_value = np.array([[np.inf, 0.0]])
        self.rig.scan_ranges.return_value = (None, None)
        with self.assertRaisesRegex(RuntimeError, '深度.*RTX'):
            verify_streams(object(), self.rig)

    def test_render_mode(self):
        self.assertTrue(simulation_config(True)['headless'])
        self.assertFalse(simulation_config(False)['headless'])
