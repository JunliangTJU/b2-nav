"""Synthetic capture logs. No simulator, cloud API, or video encoder required."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.demo import build_sync


class RecordedTimelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.report = root / "runs/navigation/demo.json"
        self.folder = self.report.with_name("demo_sync")
        self.folder.mkdir(parents=True)
        self.video = root / "videos/demo.mp4"
        self.video.parent.mkdir()
        self.video.touch()
        self.image = self.report.with_name("observation.png")
        self.image.write_bytes(b"synthetic RGB")
        self.frames, self.api = [], []
        self.counts = dict(frames=0, api=0, plans=2, controls=5, depth=3, events=0)
        self.capture = dict(directory=self.folder.name, fps=20, counts=self.counts,
                            video="../../videos/demo.mp4")
        self.data = dict(ok=True, capture=self.capture, brain=dict(active_search=True))
        probe = patch.object(build_sync.subprocess, "check_output", side_effect=self.ffprobe)
        self.probe = probe.start()
        self.addCleanup(probe.stop)
        binary = patch.object(build_sync, "FFPROBE", Path(__file__))
        binary.start()
        self.addCleanup(binary.stop)

    def ffprobe(self, args):
        self.assertEqual(self.video, args[-1])
        return json.dumps({"streams": [{"avg_frame_rate": "20/1", "nb_frames": len(self.frames)}]})

    def frame(self, seq, t, step, phase="drive", kind="live", **ids):
        index = len(self.frames)
        row = dict(seq=seq, frame_id=index, pts_s=index / 20, sim_time=t, step=step, phase=phase,
                   kind=kind, camera_frame=index, physics_frame=index * 3, leg_id=None,
                   control_id=None, plan_id=None, depth_id=None, call_id=None, crossing_id=None)
        row.update(ids)
        self.frames.append(row)
        self.counts["frames"] += 1

    def call(self, seq, t, step, stage, failed=False):
        request = dict(prompt="观察目标", image_path=None if stage == "instruction" else self.image.name)
        if request["image_path"]:
            request["image_sha256"] = sha256(self.image.read_bytes()).hexdigest()
        self.api.append(dict(seq=seq, call_id=len(self.api), step=step, stage=stage,
                             call=sum(row["step"] == step for row in self.api),
                             status="failed" if failed else "ok", request=request,
                             before=dict(sim_time=t - .1), after=dict(sim_time=t), wall_seconds=.8,
                             response=None if failed else dict(generation_seconds=.5)))
        self.counts["api"] += 1

    def write(self):
        self.report.write_text(json.dumps(self.data), encoding="utf-8")
        for name, rows in (("frames", self.frames), ("api", self.api)):
            (self.folder / f"{name}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def build(self):
        self.write()
        return build_sync.build(self.report)

    def test_legacy_report_without_sidecars(self):
        steps = []
        for step in (1, 2):
            folder = self.report.with_name("demo_semantic")
            if step == 2:
                folder /= "step_02"
            folder.mkdir()
            calls = []
            start = step * 10.
            task = dict(vlm_calls=calls, initial=[], verification=[])
            stages = (["instruction"] if step == 1 else []) + ["initial"] * 3 + ["verification"] * 3
            for frame_id, stage in enumerate(stages):
                t = start + (1 if stage == "verification" else -1) + frame_id / 10
                image = None
                if stage != "instruction":
                    image = f"vlm_{stage}_{frame_id}.png"
                    (folder / image).write_bytes(b"synthetic RGB")
                    task[stage].append(dict(rendering_frame=frame_id))
                calls.append(dict(stage=stage, before=dict(sim_time=t-.1), after=dict(sim_time=t),
                                  request=dict(image_path=image), response=dict(generation_seconds=.1),
                                  wall_seconds=.2))
            steps.append(dict(index=step, semantic_task=task, execution=dict(started_sim_time=start),
                              trajectory_samples=[[start+.25]]))
        self.report.write_text(json.dumps(dict(brain=dict(steps=steps), sim_seconds=22.)), encoding="utf-8")
        self.frames = [None] * 130  # Three 40-frame holds plus two 5-frame drives.
        result = build_sync.build(self.report)
        self.assertEqual([f["src"] for f in result["frames"] if f["kind"] == "drive"],
                         [*range(40, 45), *range(85, 90)])
        self.assertEqual(result["frames"][-1]["src"], 129)
        self.assertNotIn("call_id", result["frames"][0])

    def test_three_steps_search_multiple_observations_and_same_time(self):
        self.call(0, .5, 1, "instruction")
        self.frame(2, .6, 1, "initial", call_id=1)
        self.call(3, .7, 1, "initial")
        self.frame(4, .7, 1, "search_move", leg_id=0, control_id=0, depth_id=0, plan_id=0)
        self.frame(5, .75, 1, "search_move", leg_id=0)
        self.frame(6, .8, 1, "search_stop")
        self.call(7, 1., 1, "initial")
        self.frame(9, 1., 1, kind="start_hold")
        self.frame(10, 1.05, 1, leg_id=1, control_id=3, depth_id=2, plan_id=1)
        self.call(11, 1.2, 1, "verification")
        self.frame(12, 5., 2, leg_id=2)
        self.call(13, 6., 2, "verification")
        self.call(15, 7., 3, "initial")
        self.frame(17, 7.5, 3, leg_id=3)
        self.frame(18, 7.55, 3, leg_id=4)
        self.frame(19, 8., 3, "summary", "end_hold")
        result = self.build()
        frames, clips = result["frames"], result["clips"]
        self.assertEqual(result["source_frames"], len(self.frames))
        self.probe.assert_called_once()
        self.assertEqual([f["src"] for f in frames if f["kind"] == "drive"], [1, 2, 5, 6, 7, 8])
        self.assertEqual([f["seq"] for f in frames], sorted(f["seq"] for f in frames))
        self.assertEqual([c["leg_id"] for c in clips if c["kind"] == "drive"], [0, 1, 2, 3, 4])
        search = next(f for f in frames if f["phase"] == "search_move")
        self.assertEqual((search["ppo"], search["depth_id"], search["plan_id"]), (0, 0, 0))
        self.assertIsNone(next(f for f in frames if f["src"] == 2)["ppo"])
        self.assertEqual([(c["step"], c["call"], c["call_id"]) for c in clips if c["is_insert"]],
                         [(1, 0, 0), (1, 1, 1), (1, 2, 2), (1, 3, 3), (2, 0, 4), (3, 0, 5)])
        self.assertEqual((frames[-1]["kind"], frames[-1]["step"], frames[-1]["src"]), ("summary", 3, 9))
        self.assertEqual([c["start"] for c in clips], [0] + [c["end"] for c in clips[:-1]])
        self.assertEqual(clips[-1]["end"], len(frames))

    def test_crossing_slow_motion_and_only_past_samples(self):
        self.data["forklift_crossing"] = dict(start_time=10., samples=[[3.9], [4.8], [5.2]])
        self.frame(0, 13.95, 2, crossing_id=0)
        self.frame(1, 14., 2, crossing_id=0)
        self.call(2, 15., 2, "initial")
        self.frame(3, 18.95, 2, crossing_id=2)
        self.frame(4, 19., 2, crossing_id=2)
        result = self.build()
        drive = [f for f in result["frames"] if f["kind"] == "drive"]
        self.assertEqual([f["src"] for f in drive], [0, 1, 1, 2, 2, 3])
        self.assertEqual([f["speed"] for f in drive], [1, .5, .5, .5, .5, 1])
        card = next(f for f in result["frames"] if f["kind"] == "initial")
        self.assertEqual((card["sim"], card["cross"]), (15., 1))
        self.frames[0]["crossing_id"] = 1
        with self.assertRaisesRegex(ValueError, "未来"):
            self.build()

    def test_failed_instruction_without_any_video(self):
        self.data["ok"] = False
        self.call(1, 4., 1, "instruction", failed=True)
        self.video.unlink()
        self.write()
        (self.folder / "frames.jsonl").unlink()
        result = build_sync.build(self.report)
        self.probe.assert_not_called()
        first, final = result["clips"]
        self.assertEqual((first["kind"], first["status"], first["wall_seconds"]), ("instruction", "failed", .8))
        self.assertIsNone(first["generation_seconds"])
        self.assertEqual(final["kind"], "failure")
        self.assertTrue(all(f["src"] is None for f in result["frames"]))

    def test_failed_observation_uses_actual_last_frame(self):
        self.data["ok"] = False
        self.frame(1, 1., 1, "search_move")
        self.frame(2, 2., 1, "initial", call_id=0)
        self.call(3, 2.2, 1, "initial", failed=True)
        result = self.build()
        self.assertEqual([c["kind"] for c in result["clips"]], ["drive", "initial", "failure"])
        self.assertEqual(result["clips"][1]["image"], self.image.name)
        self.assertEqual(result["frames"][-1]["src"], 1)

    def test_missing_video_log_or_image_and_count_mismatch(self):
        self.frame(1, 1., 1)
        self.call(2, 2., 1, "verification")
        self.write()
        for path in (self.video, self.image, self.folder / "frames.jsonl", self.folder / "api.jsonl"):
            with self.subTest(path=path.name):
                contents = path.read_bytes()
                path.unlink()
                with self.assertRaises(ValueError):
                    build_sync.build(self.report)
                path.write_bytes(contents)
        self.counts["frames"] += 1
        with self.assertRaisesRegex(ValueError, "原片帧数"):
            self.build()

    def test_reject_replaced_request_image(self):
        self.frame(1, 1., 1)
        self.call(2, 2., 1, "verification")
        self.image.write_bytes(b"other frame")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.build()

    def test_reject_bad_ids_order_and_timestamps(self):
        self.frame(1, 1., 1)
        self.call(3, 2., 1, "verification")
        self.frame(5, 3., 2)
        for row, key, value in ((self.frames[1], "seq", 3), (self.frames[1], "seq", 0),
                                (self.frames[1], "sim_time", 1.5), (self.frames[1], "pts_s", 0.),
                                (self.frames[1], "frame_id", 3), (self.frames[1], "step", 0),
                                (self.frames[1], "control_id", 5), (self.frames[1], "depth_id", -1),
                                (self.api[0], "call", 1), (self.api[0], "call_id", 1)):
            with self.subTest(key=key, value=value):
                original, row[key] = row[key], value
                with self.assertRaises(ValueError):
                    self.build()
                row[key] = original


if __name__ == "__main__":
    unittest.main()
