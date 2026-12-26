"""Regression checks for P1 scene tests. No GPU or network access."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import yaml

from scripts.demo.check_scene import SCENES, ray_hits
from sim.launch_scene import load_manifest, load_scene_config
from sim.warehouse_layout import write_static_layout_map

ROOT = Path(__file__).resolve().parents[1]


class SceneChecks(unittest.TestCase):
    def test_published_maps_match_scene_and_exclude_unknown(self):
        manifest = load_manifest()
        with tempfile.TemporaryDirectory() as work:
            for name in SCENES:
                ref = manifest["assets"]["scenes"][name]
                cfg = load_scene_config(name, ref["config"])
                self.assertEqual(cfg["scene"]["id"], name)
                self.assertEqual(ref["path"], manifest["assets"]["scenes"]["warehouse_nav"]["path"])
                dest = Path(work) / (name + ".yaml")
                write_static_layout_map(cfg, ROOT/"outputs/maps/wh_map.yaml", dest)
                published = ROOT / cfg["scene"]["map"]
                self.assertEqual(yaml.safe_load(dest.read_text()), yaml.safe_load(published.read_text()))
                self.assertEqual(dest.with_suffix(".pgm").read_bytes(), published.with_suffix(".pgm").read_bytes())
                with Image.open(dest.with_suffix(".pgm")) as image:
                    self.assertEqual(set(np.asarray(image).ravel()), {0, 254})
                # The moving truck never becomes part of the permanent occupancy layer.
                cfg.pop("forklift_crossing")
                write_static_layout_map(cfg, ROOT/"outputs/maps/wh_map.yaml", dest)
                self.assertEqual(dest.with_suffix(".pgm").read_bytes(), published.with_suffix(".pgm").read_bytes())

    def test_live_camera_pose_after_relocation_and_occlusion(self):
        class Query:
            hit = "/target/mesh"
            def raycast_closest(self, start, direction, length):
                return {"hit": True, "collision": self.hit}
        query = Query()
        rig = SimpleNamespace(cfg_camera={"camera": {"mount": {"translate": [0, 0, .65]}}},
                              get_intrinsics=lambda: np.array([[230,0,320],[0,230,240],[0,0,1]]))
        targets = dict(item={"aabb_min": [.8,4.,.3], "aabb_max":[1.2,4.2,.75], "prim_path":"/target"})

        def inspect(yaw):
            pose = np.array([1., 2., 0.]), (math.cos(yaw/2),0,0,math.sin(yaw/2))
            return ray_hits(query, rig, pose, targets, 3)["item"]
        self.assertEqual(inspect(0.)["probes"], 0)
        self.assertEqual(inspect(math.pi/2)["hits"], 27)
        query.hit = "/target_other/mesh"
        self.assertEqual(inspect(math.pi/2)["hits"], 0)


if __name__ == "__main__":
    unittest.main()
