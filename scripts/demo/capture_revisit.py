#!/usr/bin/env python3
"""Scripted P2 RGB-D probes. Run with bash scripts/isaac_python.sh -B.

The JetBot is repositioned between groups. Only the forklift drives across the
aisle. Geometry and ray hits are independent checks, never detector inputs.
"""
import argparse
import fcntl
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.demo.check_scene import SceneCheck, ray_hits
from perception.rgbd import optical_to_map


def setup(config, swap):
    """Configure a fresh in-memory copy; identity, trim and yaw travel together."""
    carts = {p["id"]: p for p in config["warehouse_props"] if p["category"] == "dolly"}
    a, b = carts["east_cart"], carts["west_cart"]
    if swap:
        a["position"], b["position"] = b["position"], a["position"]
        config["forklift_crossing"]["waypoints"].reverse()
    views = config["validation"]["views"]
    return {
        "entry": [6.69, 1.51, 103] if swap else views["entrance"],
        "initial": views["changed"] if swap else views["first"],
        "confirm": [2.65, 5.12, 158] if swap else [5.48, 4.83, 21],
        "bin": views["second"],
        "wrong": views["first"] if swap else views["changed"],
        "revisit": [4.12, 5.08, 169] if swap else [3.92, 4.98, 6],
        "verify": [2.60, 5.45, 183] if swap else [5.53, 5.16, -4],
        "both": [7.53, 3.92, 148],
    }


class Capture(SceneCheck):
    def record(self, name, pose):
        self.set_pose(pose)
        frames = self.result["groups"][name] = []
        for _ in range(3):
            self.tick(9)
            frame = self.rig.camera.get_current_frame(clone=True)
            fid = int(frame["rendering_frame"])
            if fid <= self.last_frame:
                raise RuntimeError(f"Stale camera frame {fid}")
            self.last_frame = fid
            depth, rgb = frame["distance_to_image_plane"], frame["rgba"][:, :, :3]
            if (rgb.shape != (480, 640, 3) or not np.ptp(rgb) or depth.shape != rgb.shape[:2]
                    or (np.isfinite(depth) & (depth > .05)).mean() < .3):
                raise ValueError(f"Invalid RGB-D image at {name}")
            robot = self.bot.pose()
            matrix = optical_to_map(robot, self.rig.cfg_camera["camera"]["mount"], self.floor_z)
            stem = str(self.index)
            self.index += 1
            Image.fromarray(rgb).save(self.out / (stem+".png"))
            np.savez_compressed(self.out / (stem+".npz"), intrinsics=self.rig.get_intrinsics(),
                                depth=depth, map_from_optical=matrix, robot_pose=robot)
            frames.append(dict(image=stem+".png", rgbd=stem+".npz",
                               rendering_frame=fid, sim_time=self.sim_time))
        x, y, _ = self.truck.last_pose
        l, w, h = self.truck.size
        truck = dict(aabb_min=[x-l/2, y-w/2, self.floor_z],
                     aabb_max=[x+l/2, y+w/2, self.floor_z+h], prim_path=self.truck.prim_path)
        objects = {k: self.targets[k] for k in ("east_cart", "west_cart", "west_bin")}
        hits = ray_hits(self.query, self.rig, self.bot.art.get_world_pose(), dict(objects, forklift=truck))
        measured = self.truck.measured_center().tolist()
        if math.dist(measured[:2], (x, y)) > .025:
            raise RuntimeError("Forklift prim did not reach the requested pose")
        self.result["scoring"][name] = dict(visibility=hits, truck_center=measured, phase=self.truck.phase)
        print("P2_VIEW", name, fid, {i: p["hits"] for i, p in hits.items()}, flush=True)

    def capture(self, poses, floor_z):
        self.index = self.last_frame = 0
        self.floor_z = floor_z
        for name, pose in poses.items():
            if name == "bin":
                # Arm the usual P1 trigger and reposition to its safe waiting point.
                self.step, self.has_plan = 2, True
                self.tick()
                self.set_pose(self.views["waiting"])
                self.tick(math.ceil(self.truck.total_T / self.dt) + 6)
                if self.truck.phase != "parked" or not self.truck.passed():
                    raise RuntimeError("Forklift crossing failed")
                self.step, self.has_plan = 3, False
            self.record(name, pose)
        expected = {"entry": ["west_cart"], "initial": ["east_cart", "forklift"],
                    "confirm": ["east_cart", "forklift"], "bin": ["west_bin"],
                    "wrong": ["west_cart", "forklift"], "revisit": ["east_cart"],
                    "verify": ["east_cart"], "both": ["east_cart", "west_cart"]}
        for name, keys in expected.items():
            hits = self.result["scoring"][name]["visibility"]
            self.result["checks"][name] = all(hits[k]["hits"] > 0 for k in keys)
        self.result["ok"] = all(self.result["checks"].values()) and self.truck.passed()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--swap", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in ("", ".", ".."):
        parser.error("Use a fresh output tag without slashes")
    out = ROOT / "outputs/runs/scenes" / args.tag
    out.mkdir(parents=True)
    manifest = yaml.safe_load((ROOT/"configs/runtime_manifest.yaml").read_text())
    cfg = yaml.safe_load((ROOT/"configs/scenes/demos/warehouse_revisit.yaml").read_text())
    poses = setup(cfg, args.swap)
    result = dict(ok=False, swapped=args.swap, scene="warehouse_revisit",
                  scope="P2 scripted pose capture only, no navigation or recognition",
                  groups={}, scoring={}, checks={})
    app = sim = None
    try:
        from isaacsim.simulation_app import SimulationApp
        from sim.offscreen import simulation_config, suspend_viewport
        app = SimulationApp(simulation_config(True))
        suspend_viewport()
        sim = Capture(app, cfg, out, result, manifest)
        sim.capture(poses, cfg["scene"]["floor_z"])
    except Exception as exc:
        result["error"] = repr(exc)
        raise
    finally:
        if sim:
            sim.close()
        (out/"result.json").write_text(json.dumps(result, allow_nan=False, indent=1))
        print("P2_RESULT", out, result["ok"], result["checks"], flush=True)
        if app:
            app.close()
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    with open(__file__, "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sys.exit(main())
