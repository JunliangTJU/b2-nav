import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import patch

from navigation.execution import NavigationExecution


def ready(value):
    future = Future()
    future.set_result(value)
    return future


class Handle:
    accepted = True

    def __init__(self):
        self.result = Future()
        self.cancels = 0

    def get_result_async(self):
        return self.result

    def cancel_goal_async(self):
        self.cancels += 1
        return ready(NS(goals_canceling=[1]))


class Action:
    def __init__(self):
        self.handle = Handle()
        self.sent = ready(self.handle)

    def send_goal_async(self, goal, feedback_callback):
        self.feedback = feedback_callback
        return self.sent


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.action = Action()
        self.stops = []
        self.nav = NavigationExecution(self.action, lambda *args: args,
                                       stop=lambda: self.stops.append(True))
        self.nav.submit(10, 0, "map", 0, (0, 0, 0), timeout_s=100)

    def test_success_requires_action_result(self):
        self.nav.update(1, (10, 0, 0))
        self.assertEqual(self.nav.snapshot()["state"], "EXECUTING")
        self.action.handle.result.set_result(NS(status=4))
        self.assertEqual(self.nav.update(2, (10, 0, 0))["state"], "SUCCEEDED")
        self.assertTrue(self.stops)

    def test_abort_is_not_blocked(self):
        self.nav.update(1, (0, 0, 0))
        self.action.handle.result.set_result(NS(status=6))
        self.assertEqual(self.nav.update(2, (0, 0, 0))["state"], "FAILED")

    def test_no_progress_and_cancel_result(self):
        self.nav.update(1, (0, 0, 0))
        self.assertEqual(self.nav.update(32, (0.05, 0, 0))["state"], "CANCELING")
        self.action.handle.result.set_result(NS(status=5))
        state = self.nav.update(33, (0.05, 0, 0))
        self.assertEqual(state["state"], "BLOCKED")
        self.assertEqual(state["reason"], "NO_POSITION_PROGRESS")
        self.assertEqual(self.action.handle.cancels, 1)

    def test_detour_counts_as_progress(self):
        self.nav.update(1, (0, 0, 0))
        for t in range(2, 80):
            self.nav.update(t, (0, t * 0.2, 0))
        self.assertEqual(self.nav.snapshot()["state"], "EXECUTING")

    def test_timeout_cancels_and_retains_reason(self):
        self.nav.update(1, (0, 0, 0))
        self.nav.update(101, (1, 0, 0))
        self.action.handle.result.set_result(NS(status=5))
        self.assertEqual(self.nav.update(102, (1, 0, 0))["state"], "TIMEOUT")

    def test_invalid_pose(self):
        self.nav.update(1, (0, 0, 0))
        self.nav.update(2, (float("nan"), 0, 0))
        self.action.handle.result.set_result(NS(status=5))
        self.assertEqual(self.nav.update(3, (0, 0, 0))["state"], "LOCALIZATION_LOST")

    def test_cancel_before_acceptance(self):
        self.action.sent = Future()
        nav = NavigationExecution(self.action, lambda *args: args)
        nav.submit(1, 2, "odom", 0, (0, 0, 0))
        self.assertTrue(nav.cancel())
        self.action.sent.set_result(self.action.handle)
        nav.update(1, (0, 0, 0))
        self.assertEqual(self.action.handle.cancels, 1)
        self.action.handle.result.set_result(NS(status=5))
        self.assertEqual(nav.update(2, (0, 0, 0))["state"], "CANCELED")

    def test_unconfirmed_cancel_prevents_reuse(self):
        self.nav.update(1, (0, 0, 0))
        with patch("navigation.execution.time.monotonic", return_value=0):
            self.nav.cancel()
        with patch("navigation.execution.time.monotonic", return_value=6):
            state = self.nav.update(2, (0, 0, 0))
        self.assertTrue(state["cancel_unconfirmed"])
        with self.assertRaises(RuntimeError):
            self.nav.submit(1, 0, "map", 2, (0, 0, 0))

    def test_rejected(self):
        self.action.handle.accepted = False
        self.assertEqual(self.nav.update(1, (0, 0, 0))["reason"], "GOAL_REJECTED")

    def test_feedback(self):
        self.action.feedback(NS(feedback=NS(distance_remaining=8.5)))
        self.assertEqual(self.nav.snapshot()["distance_remaining_m"], 8.5)


if __name__ == "__main__":
    unittest.main()
