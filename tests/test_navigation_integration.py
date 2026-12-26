"""不依赖 GPU/ROS 的边界验证：速度锁止、进程清理和启动失败记录。"""
import json
import io
from contextlib import redirect_stderr
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from scripts import run_nav2_warehouse as runner
from sim.ros2_bridge import Ros2Bridge


class IntegrationTests(unittest.TestCase):
    def test_stop_rejects_late_velocity(self):
        bridge = Ros2Bridge.__new__(Ros2Bridge)
        bridge.bot = Mock()
        bridge.motion_enabled = True
        bridge.counters = {"cmd": 0}
        msg = NS(linear=NS(x=0.2), angular=NS(z=0.1))
        bridge._on_cmd_vel(msg)
        bridge.set_motion_enabled(False)
        bridge._on_cmd_vel(msg)
        self.assertEqual(bridge.bot.drive.call_count, 1)
        self.assertEqual(bridge.last_cmd, (0.0, 0.0))
        bridge.set_motion_enabled(True)
        bridge._on_cmd_vel(msg)
        self.assertEqual(bridge.bot.drive.call_count, 2)

    def test_owned_process_reaped(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                start_new_session=True, stderr=subprocess.DEVNULL)
        runner.stop_process(proc)
        self.assertIsNotNone(proc.poll())

    def test_startup_failure_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            args = ["run_nav2_warehouse.py", "--map", "/missing/map.yaml", "--tag", "startup"]
            with patch.object(runner, "PROJECT_ROOT", directory), patch.object(sys, "argv", args):
                self.assertEqual(runner.main(), 2)
            result = json.loads((Path(directory) / "outputs/runs/navigation/startup.json").read_text())
            self.assertEqual(result["status_name"], "FAILED")
            self.assertEqual(result["stage"], "STARTUP")

    def test_failure_record_exists_before_runtime_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "failure.json"
            seen = []

            def fail(resources, report):
                report.update(path=str(path), stage="STARTUP")
                resources.callback(lambda: seen.append(json.loads(path.read_text())))
                return 1

            with patch.object(runner, "run", fail):
                self.assertEqual(runner.main(), 1)
            self.assertEqual(seen[0]["status_name"], "FAILED")

    def test_empty_instruction_cannot_fall_back_to_default_goal(self):
        for option, text in (("--instruction", ""), ("--instruction", "   "), ("--semantic-color", "")):
            with self.subTest(option=option, text=text), patch.object(sys, "argv", ["runner", option, text]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    runner.main()
                self.assertEqual(raised.exception.code, 2)

    def test_visual_failure_preserves_successful_navigation_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "visual_failure.json"
            execution = Mock()
            execution.snapshot.return_value = {"state": "SUCCEEDED", "nav2_status": 4}
            execution.events, execution.trajectory = [], []
            runner.write_failure_report({"path": str(path), "execution": execution,
                "stage": "SEMANTIC_VERIFY", "error": "VLM failed", "reason": "VLM_REQUEST_FAILED"})
            result = json.loads(path.read_text())
            self.assertEqual(result["status_name"], "SUCCEEDED")
            self.assertEqual(result["status"], 4)
            self.assertEqual(result["task_status"], "FAILED")
            self.assertFalse(result["ok"])

    def test_acceptance_transport_failure_locks_reuse(self):
        from navigation.execution import NavigationExecution
        from concurrent.futures import Future
        future = Future()
        future.set_exception(RuntimeError("connection lost"))
        client = Mock()
        client.send_goal_async.return_value = future
        stop = Mock()
        execution = NavigationExecution(client, lambda *args: args, stop=stop)
        execution.submit(1, 0, "map", 0, (0, 0, 0))
        self.assertEqual(execution.update(1, (0, 0, 0))["reason"], "ACTION_TRANSPORT_ERROR")
        stop.assert_called()
        with self.assertRaises(RuntimeError):
            execution.submit(2, 0, "map", 2, (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
