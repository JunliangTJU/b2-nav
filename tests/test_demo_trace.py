from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from navigation.demo_trace import DemoTrace
from scripts.demo import build_sync, check_capture
from scripts import run_nav2_warehouse as runner


class DemoTraceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.report = base / "run.json"
        self.trace = DemoTrace(self.report, base / "video.mp4", 20)
        self.addCleanup(self.trace.close)
        self.directory = self.trace.directory

    def read(self, name):
        return [json.loads(r) for r in (self.directory / (name + ".jsonl")).read_text().splitlines()]

    def frame(self, t):
        i = self.trace.counts["frames"]
        self.trace.frame(i, t, round(t * 60), 100+i, "live", [1, 2, 0], [.2, 0], [.16, 0],
                         follow_frame=200+i)

    def test_real_recorder_through_timeline_and_audit(self):
        t = self.trace
        t.enter("initial", 1.)
        image = self.report.with_name("vlm_initial_32.png")
        image.write_bytes(b"demo")
        before, after = dict(sim_time=1.), dict(sim_time=1.5)
        request = dict(image_path=str(image), prompt="观察", headers="redact")
        response = dict(text="{}", generation_seconds=.1, auth="redact")
        t.api_start("initial", request, before, 0)
        self.frame(1.2)
        t.api_end(after, .8, response)
        t.event("observation", 1.5, call_id=0, camera_frame=32, sampled_at=1., matches=1)
        t.enter("search_move", 1.6, goal=[1, 2, 0])
        plan = t.plan(1.65, [[0, 0], [1, 2]], [1, 2], 1.6, frame_id="map")
        image_tensor = np.arange(12, dtype=np.float32).reshape(4, 3).T / 12.
        depth = t.depth(1.65, 43, image_tensor, .98)
        row = dict(control_id=0, plan_id=plan, depth_id=depth, sim_time=1.65,
                   command=[.2, 0], scan_time=1.6)
        t.control(row)
        self.report.with_name("run_ppo.jsonl").write_text(json.dumps(row)+"\n")
        self.frame(1.67)
        t.idle("terminal_heading")
        self.frame(1.72)
        t.enter("drive", 2., goal=[1, 2, 0])
        self.frame(2.05)
        call = dict(stage="initial", request=request, response=response, before=before,
                    after=after, wall_seconds=.8)
        report = dict(ok=True, semantic_task=dict(vlm_calls=[call]))
        info = t.close(True, report=report)
        self.assertEqual(info["legs"], 2)
        self.assertEqual(self.read("api")[0]["request"]["image_path"], image.name)
        self.assertNotIn("redact", (self.directory / "api.jsonl").read_text())
        buf = (self.directory / "depth.f32").read_bytes()
        self.assertEqual(buf, image_tensor.astype("<f4").tobytes())
        self.assertEqual(self.read("depth")[0]["sha256"], sha256(buf).hexdigest())
        self.assertEqual(self.read("plans")[0]["points"], [[0, 0], [1, 2]])
        frames = self.read("frames")
        self.assertEqual([r["control_id"] for r in frames], [None, 0, None, None])
        self.assertEqual([r["call_id"] for r in frames], [0, None, None, None])
        self.assertEqual([r["leg_id"] for r in frames], [None, 0, 0, 1])
        with patch.object(build_sync, "video_count", return_value=4), \
                patch.object(check_capture, "encoded_pts", return_value=[0., .05, .1, .15]):
            clip = build_sync.build(self.report)["clips"][0]
            self.assertEqual((clip["sampled_at"], clip["completed_at"], clip["camera_frame"]),
                             (1., 1.5, 32))
            stats = check_capture.audit(self.report)
            self.assertEqual((stats["linked_frames"], stats["control_samples_without_video"]), (1, 0))
            frames[1]["command"] = [0, 0]
            (self.directory / "frames.jsonl").write_text("".join(json.dumps(f)+"\n" for f in frames))
            with self.assertRaisesRegex(ValueError, "错误的控制"):
                check_capture.audit(self.report)

    def test_stale_control_does_not_cross_legs_or_steps(self):
        t = self.trace
        t.enter("drive", 1., goal=[0, 1, 0])
        t.control(dict(control_id=0, sim_time=1.01, depth_id=0, plan_id=0))
        self.frame(1.07)
        t.enter("initial", 1.08, step=2)
        self.frame(1.09)
        first, second = self.read("frames")
        self.assertEqual(first["idle_reason"], "stale_control")
        self.assertIsNone(first["depth_id"])
        self.assertIsNone(second["leg_id"])
        self.assertIsNone(second["control_id"])
        with self.assertRaises(ValueError):
            t.control(dict(control_id=1))

    def test_report_error_does_not_publish_success(self):
        t = self.trace
        with self.assertRaises(TypeError):
            t.close(True, report=dict(unserializable=object()))
        self.assertFalse(json.loads((self.directory / "manifest.json").read_text())["finalized"])
        self.assertFalse(self.report.exists())
        t.close(False, "RUNNER_ERROR", report=dict(ok=False))
        self.assertFalse(json.loads(self.report.read_text())["capture"]["ok"])
        self.assertFalse(t.close(True)["ok"])

    def test_failed_call_before_video_and_bad_encoder(self):
        t = self.trace
        t.enter("instruction", 1.)
        t.api_start("instruction", dict(prompt="test"), dict(sim_time=1.), 0)
        t.api_end(dict(sim_time=2.), 1., reason="VLM_REQUEST_FAILED")
        class FailedEncoder:
            stdin = None
            returncode = 1
            def wait(self, timeout):
                return self.returncode
        runner.write_failure_report(dict(path=str(self.report), stage="PLANNING", recorder=t,
                                         encoder=FailedEncoder(), reason="VLM_REQUEST_FAILED"))
        report = json.loads(self.report.read_text())
        self.assertEqual(report["video_error"], "VIDEO_ENCODING_FAILED")
        self.assertFalse(report["capture"]["ok"])
        self.assertEqual(report["capture"]["reason"], "VLM_REQUEST_FAILED")
        self.assertEqual(build_sync.build(self.report)["frames"][-1]["kind"], "failure")
        self.assertFalse(check_capture.audit(self.report)["task_ok"])

    def test_sequence_and_shape_checks(self):
        with self.assertRaises(ValueError):
            self.trace.frame(9, 1, 2, 3, "live", [], [], [])
        self.trace.depth(1, 7, np.zeros((3, 4)), .9)
        with self.assertRaises(ValueError):
            self.trace.depth(2, 8, np.zeros((4, 3)), .9)
