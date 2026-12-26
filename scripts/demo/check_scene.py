#!/usr/bin/env python3
"""P1 geometry and headless sensor acceptance. No semantic or control policy is invoked.

The test intentionally repositions JetBot between observation stations. The trigger and
side passage probes use short, wheel-driven line segments. No test pose goes to Nav2.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim.warehouse_layout import write_static_layout_map, expand_warehouse_props
from sim.mission_routes import verify_routes

SCENES = ("warehouse_revisit", "warehouse_detour")


def ray_hits(query, rig, pose, targets, sample_count=9):
    """Count first hits on the actual asset inside the calibrated robot camera frustum."""
    # PhysX/Fabric drives the articulation. USD's authored base_link transform can
    # remain at spawn even after a physics move. Use the live robot transform.
    from perception.rgbd import optical_to_map
    pos, (w, x, y, z) = pose
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                  [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                  [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
    mount = optical_to_map((0,0,0), rig.cfg_camera["camera"]["mount"])
    center = pos + R @ mount[:3,3]
    basis = R @ mount[:3,:3]
    K = rig.get_intrinsics()
    result = {}
    for label, item in targets.items():
        low, high = np.array(item["aabb_min"]), np.array(item["aabb_max"])
        # A box is only used to aim probes. An unobstructed first PhysX hit is required.
        samples = np.array(np.meshgrid(*[np.linspace(a, b, sample_count)
                                          for a, b in zip(low, high)])).reshape(3, -1).T
        samples = samples[(samples-center) @ basis[:, 2] > .05]
        uvw = (samples-center) @ basis @ K.T
        uv = uvw[:, :2] / uvw[:, 2:]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)
        pts = []
        for p, pixel in zip(samples[inside], uv[inside]):
            direction = p-center
            length = np.linalg.norm(direction)
            hit = query.raycast_closest(tuple(center.tolist()), tuple((direction/length).tolist()),
                                        float(length + .05))
            if hit.get("hit") and str(hit["collision"]).startswith(item["prim_path"] + "/"):
                pts.append(pixel)
        pixels = np.asarray(pts)
        result[label] = dict(probes=int(inside.sum()), hits=len(pts),
                             extent_px=np.ptp(pixels, axis=0).round(1).tolist() if pts else [0, 0])
    return result


class SceneCheck:
    def __init__(self, app, config, out, result, manifest):
        import omni.usd
        import omni.timeline
        import omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from sim.robot_factory import RobotFactory
        from sim.sensor_setup import SensorRig
        from sim.demo_camera import make_camera
        from sim.mission_forklift import MissionForklift
        from sim.warehouse_layout import create_warehouse_layout
        from sim.offscreen import verify_streams
        sc = config["scene"]
        self.app, self.out, self.result = app, out, result
        self.detour = config["forklift_crossing"]["mode"] == "detour"
        self.views = config["validation"]["views"]
        root = manifest["simulation"]["asset_root"]
        world = self.world = World(stage_units_in_meters=1.)
        self.dt = world.get_physics_dt()
        self.sim_time, self.step, self.has_plan = 0., 1, False
        self.frames = 0
        self.video = None
        add_reference_to_stage(root+manifest["assets"]["scenes"][sc["id"]]["path"], "/World/Environment")
        self.bot = RobotFactory.load(world, spawn_translate=sc["spawn"])
        records = create_warehouse_layout(omni.usd.get_context().get_stage(), config, root)
        result["props"] = records
        self.truck = MissionForklift(config["forklift_crossing"], root, sc["floor_z"])
        result["forklift"] = self.truck.data
        world.reset()
        self.rig = SensorRig.attach(with_camera=True, with_lidar=True, with_imu=False, sim_app=app,
                                    world=world, camera_mount=sc["camera_mount"])
        omni.timeline.get_timeline_interface().play()
        self.rig.update(steps=160, sim_app=app)
        self.cam = make_camera("/World/P1Overview", sc["overview_eye"], sc["overview_target"],
                               res=(960, 540), hz=30, hfov_deg=70)
        verify_streams(app, self.rig, self.cam)
        self.query = omni.physx.get_physx_scene_query_interface()
        self.targets = {r["id"]: r for r in records if r["category"] in ("pallet", "dolly", "bin")
                        or r["id"] in ("carton_1", "carton_2")}
        objects = expand_warehouse_props(config)
        checks = result["checks"]
        checks["colliders"] = all(r["collision_shapes"] > 0 for r in records)
        checks["asset_heights"] = all(abs(r["aabb_min"][2]-item["position"][2]) < .015
                                      for r, item in zip(records, objects))
        checks["wheel_brackets"] = all(r.get("wheel_trim_count") == 4 for r in records
                                       if r["category"] == "dolly")
        self.set_pose(self.views["entrance"])
        Image.fromarray(self.cam.get_rgb()).save(out / "overview.png")

    def tick(self, count=1, speed=0.):
        for _ in range(count):
            self.sim_time += self.dt
            self.truck.advance(self.sim_time, step=self.step, robot=self.bot.pose(), has_plan=self.has_plan)
            if speed:
                yaw = self.bot.pose()[2]
                w = float(np.clip((math.pi/2-yaw)*2., -.4, .4))
                self.bot.drive(speed, w)
            else:
                w = 0.
                self.bot.stop()
            self.rig.update(steps=1, sim_app=self.app)
            if self.truck.start_time is not None:
                self.truck.observe(self.sim_time, self.bot.pose(), [speed, w])
            if self.video is not None and self.sim_time + 1e-8 >= self.next_frame:
                self.write_video()
                self.next_frame += 1 / 15.

    def set_pose(self, pose):
        x, y, angle = pose
        yaw = math.radians(angle)
        self.bot.stop()
        self.bot.art.set_world_pose(position=np.array([x, y, .05]),
                                    orientation=np.array([math.cos(yaw/2), 0., 0., math.sin(yaw/2)]))
        self.tick(30)
        if math.dist(self.bot.pose()[:2], (x,y)) > .035:
            raise ValueError(f"Unstable inspection pose {pose}: {self.bot.pose()}")

    def drive_to_y(self, target_y):
        # A wheel-speed probe with heading correction, not the learned controller.
        for _ in range(round(22 / self.dt)):
            if self.bot.pose()[1] >= target_y:
                self.tick(10)
                return
            self.tick(speed=.34)
        raise RuntimeError(f"Did not reach test line y={target_y} from {self.bot.pose()}")

    def picture(self, name):
        """Save RGB-D, an accumulated local scan, independent visibility rays and USD bounds."""
        ranges = np.full(720, np.inf, dtype=np.float32)
        for _ in range(15):
            self.tick()
            d, a = self.rig.scan_ranges()
            if d is None or a is None:
                continue
            d, a = d.ravel(), a.ravel()
            good = np.isfinite(d) & (d > .05) & np.isfinite(a)
            np.minimum.at(ranges, np.rint(np.degrees(a[good])*2).astype(int) % 720, d[good])
        rgb, depth = self.rig.get_rgb(), self.rig.get_depth()
        Image.fromarray(rgb).save(self.out / (name+".png"))
        Image.fromarray(self.cam.get_rgb()).save(self.out / (name+"_overview.png"))
        np.savez_compressed(self.out/(name+".npz"), depth=depth, scan=ranges,
                            intrinsics=self.rig.get_intrinsics(), pose=self.bot.pose())
        x, y, _ = self.truck.last_pose
        length, width, height = self.truck.size
        truck = dict(aabb_min=[x-length/2, y-width/2, 0.], aabb_max=[x+length/2, y+width/2, height],
                     prim_path=self.truck.prim_path)
        hits = ray_hits(self.query, self.rig, self.bot.art.get_world_pose(), dict(self.targets, forklift=truck))
        front = float(np.min(ranges[np.r_[-12:13]]))
        view = dict(pose=self.bot.pose(), phase=self.truck.phase, sim_time=self.sim_time,
                    camera_frame=int(self.rig.camera.get_current_frame(clone=False)["rendering_frame"]),
                    truck_pose=self.truck.last_pose, truck_center=self.truck.measured_center().tolist(),
                    valid_sectors=int(np.isfinite(ranges).sum()), forward_m=front if math.isfinite(front) else None,
                    depth_valid=float(np.mean(np.isfinite(depth) & (depth > .05))), visibility=hits)
        self.result["views"][name] = view
        print("VIEW", name, self.truck.phase, "front", round(front,2), "hits",
              {k:v["hits"] for k,v in hits.items()}, flush=True)

    def start_video(self):
        from PIL import ImageFont
        self.font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 22, index=2)
        self.video = subprocess.Popen([str(ROOT/".runtime/media/bin/ffmpeg"), "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1440x604", "-framerate", "15", "-i", "-",
            "-an", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-threads", "4", "-movflags", "+faststart", str(self.out/"motion.mp4")], stdin=subprocess.PIPE)
        self.next_frame = self.sim_time + self.dt

    def write_video(self):
        from PIL import ImageDraw
        picture = Image.new("RGB", (1440,604), "#0b1520")
        picture.paste(Image.fromarray(self.cam.get_rgb()), (0,64))
        picture.paste(Image.fromarray(self.rig.get_rgb()).resize((480,360)), (960,144))
        d = ImageDraw.Draw(picture)
        title = "主通道封闭与恢复" if self.detour else "叉车横穿与换位"
        label = {"ready":"等待触发", "crossing":"驶入通道", "blocked":"持续占道",
                 "reversing":"倒车撤离", "returned":"主道恢复", "parked":"已在西侧停靠"}
        d.text((24,16), "P1    /    "+title+"     ·     场景测试，按检查点切换机位", fill="#f4f8fb", font=self.font)
        d.text((978,16), "JetBot  车载视角      /      脚本测试", fill="#62e3c4", font=self.font)
        d.text((980,90), label[self.truck.phase], fill="#ffc364", font=self.font)
        d.text((980,538), f"仿真时间    {self.sim_time:.2f} 秒", fill="#afc3d2", font=self.font)
        self.video.stdin.write(picture.tobytes())
        self.frames += 1

    def stop_video(self):
        if self.video:
            self.video.stdin.close()
            if self.video.wait():
                raise RuntimeError("Video encoding failed")
            self.video = None
            self.result["motion_frames"] = self.frames

    def run(self):
        from sim.demo_camera import move_camera
        self.picture("entrance")
        self.set_pose(self.views["first"])
        self.picture("first")
        if self.detour:
            self.set_pose(self.views["waiting"])
            self.picture("open")
            self.set_pose(self.views["toward_second"])
            self.picture("toward_second")
            move_camera(self.cam, [4.2, 6.1, 7.7], [4.2, 6.8, 0.])
        else:
            self.set_pose([4.25, 4.68, 90])
            move_camera(self.cam, [4.1, 2.95, 5.5], [4.1, 6.2, 0.])
        self.tick(15)
        self.step = 2
        self.has_plan = bool(self.result["geometry"]["routes"]["second"])
        self.start_video()
        self.tick(30)
        self.drive_to_y(self.views["waiting"][1])
        self.tick(20)
        self.picture("encounter")
        for _ in range(round(12 / self.dt)):
            if self.truck.phase in ("parked", "blocked"):
                break
            self.tick()
        self.tick(30)
        if self.detour:
            self.picture("blocked")
            self.tick(90)
            self.result["checks"]["sustained_block"] = self.truck.phase == "blocked"
            self.set_pose([1.48, 5.98, 90])
            self.drive_to_y(self.views["north"][1])
            self.picture("north")
            self.tick(round(4.0 / self.dt))
            self.stop_video()
            self.set_pose(self.views["waiting"])
            self.picture("reopened")
        else:
            self.picture("parked")
            self.stop_video()
            self.set_pose(self.views["changed"])
            self.picture("changed")
        self.set_pose(self.views["second"])
        self.picture("second")
        self.step, self.has_plan = 3, False
        self.set_pose(self.views["return"])
        self.picture("return")
        if self.detour:
            self.set_pose(self.views["last"])
            self.picture("last")
        self.evaluate()

    def evaluate(self):
        views, checks = self.result["views"], self.result["checks"]
        def visible(name, obj):
            return views[name]["visibility"][obj]["hits"] >= 6
        checks["stream_quality"] = all(v["depth_valid"] > .3 and v["valid_sectors"] > 350 for v in views.values())
        checks["truck_tracks_prim"] = all(math.dist(v["truck_pose"][:2], v["truck_center"][:2]) < .025
                                          for v in views.values())
        checks["motion"] = self.truck.passed()
        checks["stack_visible"] = all(visible("second", key) for key in ("stack_top","stack_bottom"))
        if self.detour:
            checks["entrance_targets"] = all(visible("entrance", key) for key in
                                             ("dispatch_left","dispatch_right","carton_1"))
            checks["stack_distractor"] = visible("second","single_bin")
            checks["outbound_line_of_sight"] = all(visible("toward_second", key)
                                                   for key in ("stack_bottom", "stack_top"))
            checks["return_pallet"] = visible("last","dispatch_left")
            checks["blocked_vehicle"] = visible("blocked","forklift")
            a,b,c = [views[k]["forward_m"] for k in ("open","blocked","reopened")]
            checks["laser_block_and_clear"] = None not in (a,b,c) and min(a,c) > b+1 and abs(a-c) < .3
            checks["returned"] = self.truck.phase == "returned"
        else:
            checks["near_cart_only"] = visible("entrance","west_cart") and not visible("entrance","east_cart")
            checks["both_before"] = visible("first","east_cart") and visible("first","forklift")
            checks["both_after"] = visible("changed","west_cart") and visible("changed","forklift")
            checks["return_cart"] = visible("return","east_cart") and not visible("return","forklift")
            checks["single_bin"] = visible("second","west_bin")
            checks["crossing_in_view"] = visible("encounter","forklift")
        self.result["ok"] = bool(all(checks.values()) and self.result["geometry"]["ok"])

    def close(self):
        self.stop_video()
        self.truck.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--map-only", action="store_true")
    args = parser.parse_args()
    tag = args.tag or args.scene+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if Path(tag).name != tag or not tag or tag in (".",".."):
        parser.error("Use a fresh tag without slashes")
    out = ROOT/"outputs/runs/scenes"/tag
    out.mkdir(parents=True)
    manifest = yaml.safe_load((ROOT/"configs/runtime_manifest.yaml").read_text())
    path = ROOT/manifest["assets"]["scenes"][args.scene]["config"]
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    grid_path = ROOT/cfg["scene"]["map"]
    write_static_layout_map(cfg, ROOT/"outputs/maps/wh_map.yaml", grid_path)
    for source in (grid_path, grid_path.with_suffix(".pgm")):
        shutil.copy2(source, out/source.name)
    result = dict(ok=False, scene=args.scene, config=cfg, scope="map_only" if args.map_only else
                  "P1 headless scripted station probes, no autonomous navigation", views={}, checks={})
    sim = app = None
    try:
        result["geometry"] = verify_routes(cfg, out/grid_path.name)
        if not result["geometry"]["ok"]:
            raise ValueError(result["geometry"]["failed"])
        if args.map_only:
            result["ok"] = True
        else:
            from isaacsim.simulation_app import SimulationApp
            from sim.offscreen import simulation_config, suspend_viewport
            print("P1_GEOMETRY", result["geometry"]["metrics"]["lengths_m"], flush=True)
            app = SimulationApp(simulation_config(True))
            suspend_viewport()
            sim = SceneCheck(app, cfg, out, result, manifest)
            sim.run()
    except Exception as exc:
        result["error"] = repr(exc)
        raise
    finally:
        if sim:
            sim.close()
        (out/"result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False))
        print("P1_RESULT", out, result["ok"], result["checks"], flush=True)
        if app:
            app.close()
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
