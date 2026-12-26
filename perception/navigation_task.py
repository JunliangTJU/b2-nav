"""颜色标记及外部 VLM 物体的观察、接近选择和停车复核；无目标真值输入。"""
import uuid
from pathlib import Path

import cv2
import numpy as np

from perception.approach import ApproachMap
from perception.rgbd import backproject, detect_and_localize


class SemanticNavigationTask:
    def __init__(self, color, detector_config, map_path, output_dir, emit=None):
        self.color = color
        self.target_category = None
        self.config = detector_config
        self.map_path = map_path
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.emit = emit or (lambda event: None)
        self.data = {"task_id": uuid.uuid4().hex, "color": color, "state": "OBSERVE", "reason": None,
                     "initial": [], "verification": [], "selected": None,
                     "detector": "controlled_color_marker_baseline"}

    def _state(self, state, reason):
        self.data.update(state=state, reason=reason)
        self.emit({"kind": "semantic_task", "state": state,
                   "reason": reason, "color": self.color, "task_id": self.data["task_id"]})

    def _matches_target(self, detection):
        if self.target_category:
            return (detection["category"] == self.target_category and
                    (self.color is None or detection["attributes"].get("color") == self.color))
        return detection["attributes"]["color"] == self.color

    def observe(self, rgb, depth, intrinsics, transform, robot_pose,
                rendering_frame, sim_time, phase, rendering_time=None, detections_override=None,
                instance_boxes=None):
        if phase not in {"initial", "verification"}:
            raise ValueError("未知观察阶段")
        frames = self.data[phase]
        previous = self.data["initial"] + self.data["verification"]
        if any(item["rendering_frame"] >= rendering_frame for item in previous):
            raise ValueError("需要晚于先前观察的新渲染帧")
        if self.data.get("instance_mode"):
            from perception.instances import match_instances
            if instance_boxes is None or detections_override is not None:
                raise ValueError("实例任务必须使用当前图像的候选框")
            detections_override = match_instances(self, instance_boxes, rgb, depth, intrinsics,
                                                  transform, rendering_frame, phase)
        detections = (detect_and_localize(rgb, depth, intrinsics, transform, self.config)
                      if detections_override is None else detections_override)
        grid = ApproachMap.load(self.map_path, self.config["approach"]["robot_radius_m"])
        vv, uu = np.mgrid[0:depth.shape[0]:4, 0:depth.shape[1]:4]
        z = depth[vv, uu]
        valid = np.isfinite(z) & (z > 0.1) & (z < self.config["max_depth_m"])
        grid.add_observed_obstacles(backproject(np.column_stack((uu[valid], vv[valid])), z[valid], intrinsics, transform))
        annotated = rgb.copy()
        for index, detection in enumerate(detections):
            detection.pop("cloud", None)
            detection["observation_id"] = f"{phase}_{rendering_frame}_{index}"
            detection["approach"] = grid.propose(detection["position"], robot_pose, self.config["approach"]["standoff_m"]) if phase == "initial" else None
            x, y, w, h = detection["bbox_xywh"]
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 255, 255), 2)
            cv2.putText(annotated, str(detection["attributes"].get("color") or detection["category"]), (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        stem = f"{phase}_{len(frames):02d}"
        cv2.imwrite(str(self.output / f"{stem}.png"), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        np.savez_compressed(self.output / f"{stem}.npz", rgb=rgb, depth=depth, intrinsics=intrinsics, map_from_optical=transform)
        frame = {"rendering_frame": int(rendering_frame), "sim_time": float(sim_time),
                 "rendering_time": float(rendering_time) if rendering_time is not None else None,
                 "robot_pose": list(robot_pose), "detections": detections,
                 "matches": [d for d in detections if self._matches_target(d)]}
        frames.append(frame)
        return frame

    def initial_ready(self):
        frames = self.data["initial"][-3:]
        if len(frames) < 3 or any(len(f["matches"]) != 1 for f in frames):
            return False
        observations = [f["matches"][0] for f in frames]
        return (observations[-1]["approach"] is not None and all(
            np.linalg.norm(np.asarray(d["position"])[:2]-np.asarray(observations[-1]["position"])[:2])
            <= self.config.get("initial_association_m", .15) for d in observations))

    def select(self):
        frames = self.data["initial"]
        if len(frames) < 3 or any(len(f["matches"]) != 1 for f in frames[-3:]):
            reason = "TARGET_AMBIGUOUS" if any(len(f["matches"]) > 1 for f in frames) else "TARGET_NOT_FOUND"
            self._state("FAILED", reason)
            return None
        observations = [f["matches"][0] for f in frames[-3:]]
        if any(np.linalg.norm(np.asarray(d["position"])[:2] - np.asarray(observations[-1]["position"])[:2]) > self.config.get("initial_association_m", 0.15) for d in observations):
            self._state("FAILED", "TARGET_UNSTABLE")
            return None
        selected = observations[-1]
        if selected["approach"] is None:
            self._state("FAILED", "NO_REACHABLE_APPROACH")
            return None
        self.data["selected"] = selected
        self._state("NAVIGATE", "VISUAL_APPROACH_SELECTED")
        return selected["approach"]

    def begin_verification(self):
        self._state("VERIFY", "NAVIGATION_SUCCEEDED_STOPPED")

    def verification_checks(self):
        selected = self.data["selected"]
        frames = self.data["verification"]
        checks = []
        for frame in frames[-3:]:
            matches = frame["matches"]
            check = {"rendering_frame": frame["rendering_frame"], "ok": False,
                     "candidate_count": len(matches)}
            if len(matches) == 1 and selected:
                position = np.asarray(matches[0]["position"])[:2]
                association = float(np.linalg.norm(position - np.asarray(selected["position"])[:2]))
                distance = float(np.linalg.norm(position - np.asarray(frame["robot_pose"])[:2]))
                check.update(association_distance_m=association, surface_distance_m=distance,
                             ok=association <= self.config.get("verification_association_m", 0.35) and self.config.get("verification_min_distance_m", 0.4) <= distance <= self.config.get("verification_max_distance_m", 1.0))
            checks.append(check)
        return checks

    def verification_ready(self):
        checks = self.verification_checks()
        return len(checks) == 3 and all(c["ok"] for c in checks)

    def finish(self, navigation_state, stop_check):
        self.data["navigation_state"] = navigation_state
        if self.data["selected"]:
            self.data["selected"]["approach"]["navigation_state"] = navigation_state
        if navigation_state != "SUCCEEDED":
            self._state("FAILED", "NAVIGATION_" + navigation_state)
            return False
        if not stop_check["passed"]:
            self._state("FAILED", "STOP_CHECK_FAILED")
            return False
        checks = self.verification_checks()
        self.data["verification_checks"] = checks
        ok = len(checks) == 3 and all(c["ok"] for c in checks)
        self._state("SUCCEEDED" if ok else "FAILED", "TARGET_CONFIRMED_STOPPED" if ok else "TARGET_VERIFICATION_FAILED")
        return ok
