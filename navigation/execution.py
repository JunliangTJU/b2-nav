"""非阻塞 Nav2 执行器；调用者负责 spin、仿真推进和定位有效性检查。"""
import math
import time
import uuid


TERMINAL = {"SUCCEEDED", "BLOCKED", "TIMEOUT", "CANCELED",
            "LOCALIZATION_LOST", "FAILED"}


class NavigationExecution:
    def __init__(self, action_client, goal_factory, emit=None, stop=None,
                 no_progress_s=30.0, movement_m=0.1, cancel_timeout_s=5.0, backend="nav2"):
        if not all(math.isfinite(v) and v > 0 for v in
                   (no_progress_s, movement_m, cancel_timeout_s)):
            raise ValueError("监测阈值必须是有限正数")
        self.client = action_client
        if backend not in {"nav2", "ppo"}:
            raise ValueError("Unknown navigation backend")
        self.backend = backend
        self.goal_factory = goal_factory
        self.emit = emit or (lambda event: None)
        self.stop = stop or (lambda: None)
        self.no_progress_s = no_progress_s
        self.movement_m = movement_m
        self.cancel_timeout_s = cancel_timeout_s
        self.state = {"state": "IDLE"}
        self.events = []
        self.trajectory = []
        self.handle = self.sent = self.result = self.cancel_future = None
        self.pending = None
        self.drained = True
        self._last_event_time = -math.inf

    def _event(self):
        event = dict(self.state)
        self.events.append(event)
        self.emit(event)

    def submit(self, x, y, frame_id, sim_time, pose, timeout_s=180.0, yaw=0.0):
        if self.state["state"] not in TERMINAL | {"IDLE"} or not self.drained:
            raise RuntimeError("旧导航尚未结束，不能提交新目标")
        values = (x, y, yaw, sim_time, timeout_s, *pose)
        if not all(math.isfinite(v) for v in values) or timeout_s <= 0:
            raise ValueError("目标、时间和位姿必须有效，超时必须为正")
        if frame_id not in {"map", "odom"}:
            raise ValueError("目标坐标系必须是 map 或 odom")
        self.state = {"task_id": uuid.uuid4().hex, "state": "SUBMITTING",
                      "backend": self.backend,
                      "reason": None, "goal": [x, y, yaw], "frame_id": frame_id,
                      "started_sim_time": sim_time, "sim_time": sim_time,
                      "elapsed_s": 0.0, "nav2_status": None,
                      "distance_remaining_m": None, "cancel_acknowledged": False}
        self.events, self.trajectory = [], []
        self._last_event_time = -math.inf
        self.anchor = tuple(pose[:2])
        self.progress_time = sim_time
        self.deadline = sim_time + timeout_s
        self.pending = None
        self.handle = self.result = self.cancel_future = None
        self.drained = False
        self.send_wall_time = time.monotonic()
        task_id = self.state["task_id"]

        def feedback(msg):
            if self.state.get("task_id") == task_id and self.state["state"] not in TERMINAL:
                value = float(msg.feedback.distance_remaining)
                if math.isfinite(value):
                    self.state["distance_remaining_m"] = value
        try:
            self.sent = self.client.send_goal_async(
                self.goal_factory(x, y, yaw, frame_id), feedback_callback=feedback)
        except Exception as exc:
            self.state["error"] = str(exc)
            self._finish("FAILED", "GOAL_SUBMISSION_ERROR")
            return task_id
        self._event()
        return task_id

    def snapshot(self):
        return dict(self.state)

    def cancel(self, reason="USER_REQUEST"):
        if self.state["state"] in TERMINAL | {"IDLE"} or self.pending:
            return False
        self._request_end("CANCELED", reason)
        return True

    def _request_end(self, state, reason):
        self.pending = (state, reason)
        self.cancel_wall_time = time.monotonic()
        self.state.update(state="CANCELING", reason=reason)
        self.stop()
        if self.handle is not None:
            try:
                self.cancel_future = self.handle.cancel_goal_async()
            except Exception as exc:
                self.state["cancel_error"] = str(exc)
        self._event()

    def _finish(self, state, reason):
        self.state.update(state=state, reason=reason)
        self.stop()
        self._event()

    def update(self, sim_time, pose, localization_valid=True):
        if self.state["state"] in TERMINAL | {"IDLE"}:
            return self.snapshot()
        self.state.update(sim_time=sim_time,
                          elapsed_s=sim_time - self.state["started_sim_time"])
        valid = localization_valid and len(pose) >= 3 and all(math.isfinite(v) for v in pose)
        if valid:
            self.state["pose"] = list(pose)
            self.trajectory.append([sim_time, *pose])
            self.state["goal_distance_m"] = math.hypot(
                pose[0] - self.state["goal"][0], pose[1] - self.state["goal"][1])
            if math.hypot(pose[0] - self.anchor[0], pose[1] - self.anchor[1]) >= self.movement_m:
                self.anchor = tuple(pose[:2])
                self.progress_time = sim_time
        try:
            if self.handle is None and self.sent.done():
                self.handle = self.sent.result()
                if self.handle is None or not self.handle.accepted:
                    self.drained = True
                    self._finish(*(self.pending or ("FAILED", "GOAL_REJECTED")))
                    return self.snapshot()
                self.result = self.handle.get_result_async()
                if self.pending:
                    self.cancel_future = self.handle.cancel_goal_async()
                else:
                    self.state["state"] = "EXECUTING"
                    self.progress_time = sim_time
                    self._event()
            if self.cancel_future is not None and self.cancel_future.done():
                response = self.cancel_future.result()
                self.state["cancel_acknowledged"] = bool(response.goals_canceling)
            if self.result is not None and self.result.done():
                response = self.result.result()
                status = int(response.status)
                self.state["nav2_status"] = status
                self.drained = True
                if self.pending:
                    self._finish(*self.pending)
                else:
                    prefix = self.backend.upper()
                    state, reason = {4: ("SUCCEEDED", prefix+"_SUCCEEDED"),
                                     5: ("CANCELED", prefix+"_CANCELED")}.get(
                                         status, ("FAILED", prefix+"_ABORTED"))
                    if self.backend == "ppo":
                        self.state["controller_reason"] = response.result.reason
                    self._finish(state, reason)
                return self.snapshot()
            if self.pending:
                self.stop()
                if time.monotonic() - self.cancel_wall_time >= self.cancel_timeout_s:
                    self.state["cancel_unconfirmed"] = True
                    self._finish(*self.pending)
            elif not valid:
                self._request_end("LOCALIZATION_LOST", "POSE_OR_TF_INVALID")
            elif sim_time >= self.deadline:
                self._request_end("TIMEOUT", "EXECUTION_DEADLINE")
            elif self.handle is None and time.monotonic() - self.send_wall_time >= 20:
                self._request_end("TIMEOUT", "GOAL_ACCEPTANCE_TIMEOUT")
            elif self.handle is not None and sim_time - self.progress_time >= self.no_progress_s:
                self.state["no_progress_s"] = sim_time - self.progress_time
                self.state["movement_threshold_m"] = self.movement_m
                self._request_end("BLOCKED", "NO_POSITION_PROGRESS")
        except Exception as exc:
            self.state["error"] = str(exc)
            self._finish("FAILED", "ACTION_TRANSPORT_ERROR")
        if sim_time - self._last_event_time >= 1.0 and self.state["state"] not in TERMINAL:
            self._last_event_time = sim_time
            self._event()
        return self.snapshot()
