"""Streaming provenance for recorded language navigation. No simulator dependencies."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np


class DemoTrace:
    """Single writer on the simulation thread. All IDs are zero-based except step."""

    def __init__(self, report_path, video_path, fps):
        report = Path(report_path).resolve()
        self.report = report
        self.directory = report.with_name(report.stem + "_sync")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.files = ExitStack()
        self.counts = dict(frames=0, controls=0, depth=0, plans=0, api=0, events=0)
        self.info = dict(version=1, directory=self.directory.name, fps=int(fps),
                         video=self._relative(video_path), counts=self.counts,
                         report=report.name, controls=report.stem + "_ppo.jsonl",
                         depth_dtype="<f4", depth_shape=None, finalized=False)
        self.seq, self.step, self.phase, self.leg_id = 0, 1, "startup", None
        self.legs = 0
        self.pending = None
        self.idle("startup")
        try:
            self._manifest()
            self.streams = {name: self.files.enter_context(
                (self.directory / (name + ".jsonl")).open("w", encoding="utf-8", buffering=1))
                for name in self.counts if name != "controls"}
            self.binary = self.files.enter_context((self.directory / "depth.f32").open("wb"))
        except BaseException:
            self.files.close()
            raise

    def _relative(self, path):
        return os.path.relpath(Path(path).resolve(), self.directory.parent)

    @staticmethod
    def _replace_json(path, data):
        tmp = path.with_name(path.name + ".tmp")
        try:
            with tmp.open("w", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, indent=1, allow_nan=False)
                stream.write("\n")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    def _manifest(self):
        self._replace_json(self.directory / "manifest.json", self.info)

    def _context(self):
        self.seq += 1
        return dict(seq=self.seq - 1, step=self.step, phase=self.phase, leg_id=self.leg_id)

    def _write(self, stream, **fields):
        row = dict(self._context(), **fields)
        self.streams[stream].write(json.dumps(row, ensure_ascii=False, allow_nan=False,
                                              separators=(",", ":")) + "\n")
        self.counts[stream] += 1

    def event(self, name, sim_time, **fields):
        self._write("events", event=name, sim_time=sim_time, **fields)

    def enter(self, phase, sim_time, *, step=None, goal=None):
        if step is not None:
            self.step = step
        self.phase, self.leg_id = phase, None
        self.idle(phase)
        if goal is not None:
            self.leg_id = self.legs
            self.legs += 1
            self.idle("wait_plan")
        self.event("phase", sim_time, goal=goal)

    def idle(self, reason):
        self.last_control = None
        self.reason = reason

    def plan(self, sim_time, points, goal, requested_at, **header):
        index = self.counts["plans"]
        self._write("plans", plan_id=index, sim_time=sim_time, requested_at=requested_at,
                    points=points, goal=goal, **header)
        return index

    def depth(self, stamp, frame_id, image, valid_fraction):
        data = np.asarray(image, dtype="<f4", order="C")
        shape = list(data.shape)
        if data.ndim != 2 or self.info["depth_shape"] not in (None, shape):
            raise ValueError("Inconsistent policy depth shape")
        self.info["depth_shape"] = shape
        index = self.counts["depth"]
        buf = data.tobytes()
        offset = self.binary.tell()
        self.binary.write(buf)
        self._write("depth", depth_id=index, sim_time=stamp, depth_frame=int(frame_id),
                    valid_fraction=float(valid_fraction), offset=offset, shape=shape,
                    sha256=sha256(buf).hexdigest())
        return index

    def control(self, row):
        if row["control_id"] != self.counts["controls"] or self.leg_id is None:
            raise ValueError("Invalid control index or missing navigation leg")
        row.update(self._context())
        self.last_control = row
        self.reason = None
        self.counts["controls"] += 1

    def frame(self, frame_id, sim_time, physics_frame, camera_frame, kind, pose, command,
              velocity, crossing_id=None, follow_frame=None):
        if frame_id != self.counts["frames"]:
            raise ValueError("Non-contiguous video frame IDs")
        control = self.last_control
        if control and not 0 <= sim_time - control["sim_time"] <= .051:
            self.idle("stale_control")
        ref = self.last_control or {}
        self._write("frames", frame_id=frame_id, sim_time=sim_time,
                    pts_s=frame_id / self.info["fps"], physics_frame=physics_frame,
                    camera_frame=camera_frame, follow_frame=follow_frame,
                    kind=kind, pose=pose, command=command, velocity=velocity,
                    control_id=ref.get("control_id"), plan_id=ref.get("plan_id"),
                    depth_id=ref.get("depth_id"), scan_time=ref.get("scan_time"),
                    idle_reason=self.reason, crossing_id=crossing_id,
                    call_id=self.pending["call_id"] if self.pending else None)

    def api_start(self, stage, payload, before, call):
        if self.pending is not None:
            raise RuntimeError("Overlapping semantic requests")
        request = {k: payload[k] for k in ("prompt", "max_new_tokens") if k in payload}
        image = payload.get("image_path")
        request["image_path"] = self._relative(image) if image else None
        if image:
            request["image_sha256"] = sha256(Path(image).read_bytes()).hexdigest()
        self.pending = dict(call_id=self.counts["api"], call=call, stage=stage,
                            before=before, request=request)
        self.event("api_start", before["sim_time"], call_id=self.counts["api"], stage=stage)

    def api_end(self, after, wall_seconds, answer=None, reason=None):
        # Deliberately omit transport headers, auth parameters and exception text.
        keys = ("text", "input_tokens", "output_tokens", "model", "requested_model",
                "backend", "generation_seconds")
        response = {k: answer[k] for k in keys if k in answer} if answer is not None else None
        self._write("api", **self.pending, after=after, wall_seconds=wall_seconds,
                    response=response, status="failed" if reason else "ok", reason=reason)
        self.pending = None

    def close(self, ok=False, reason=None, *, report=None):
        """Publish the finalized manifest only after replacing the run report."""
        if not self.info["finalized"]:
            self.files.close()
            final = dict(self.info, finalized=True, ok=bool(ok), reason=reason, legs=self.legs)
            if report is not None:
                self._replace_json(self.report, dict(report, capture=final))
            self._replace_json(self.directory / "manifest.json", final)
            self.info.update(final)
        return self.info
