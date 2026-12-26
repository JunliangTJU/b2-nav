"""Offline checks of P2 probe locations and physical identity, without Kit."""
from copy import deepcopy
import math
import unittest

import yaml

from scripts.demo.capture_revisit import ROOT, setup
from sim.mission_forklift import MissionForkliftMotion


class RevisitCaptureTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((ROOT/"configs/scenes/demos/warehouse_revisit.yaml").read_text())

    def test_swap_carries_the_same_cart_and_reverses_forks(self):
        cfg = deepcopy(self.cfg)
        setup(cfg, True)
        original = {p["id"]: p for p in self.cfg["warehouse_props"]}
        swap = {"east_cart": "west_cart", "west_cart": "east_cart"}
        for obj in cfg["warehouse_props"]:
            key = obj["id"]
            self.assertEqual(obj, dict(original[key], position=original[swap.get(key, key)]["position"]))
        before = MissionForkliftMotion(self.cfg["forklift_crossing"])
        after = MissionForkliftMotion(cfg["forklift_crossing"])
        self.assertEqual(before.origin, after.destination)
        self.assertEqual(before.destination, after.origin)
        self.assertAlmostEqual(math.cos(before.yaw-after.yaw), -1.)

    def test_comparable_views_on_each_side(self):
        for swapped in (False, True):
            cfg = deepcopy(self.cfg)
            views = setup(cfg, swapped)
            target = cfg["validation"]["revisit_target_id"]
            xy = next(p["position"][:2] for p in cfg["warehouse_props"] if p["id"] == target)
            for name, maximum in (("confirm", 1.15), ("verify", 1.1)):
                self.assertTrue(.9 <= math.dist(views[name][:2], xy) <= maximum)
            self.assertNotEqual(views["initial"], views["revisit"])
            for name in ("initial", "confirm", "revisit", "verify"):
                self.assertEqual(views[name][0] > xy[0], swapped)
            self.assertLess(list(views).index("confirm"), list(views).index("bin"))
            self.assertLess(list(views).index("bin"), list(views).index("wrong"))
