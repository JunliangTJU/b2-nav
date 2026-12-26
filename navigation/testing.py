"""导航接口仿真验收用故障；不修改执行器状态或 Action 结果。"""


class NavigationFault:
    def __init__(self, mode=None, after_s=3.0):
        self.mode = mode
        self.after_s = after_s
        self.execution = None
        self.active_since = None
        self.evidence = {"mode": mode, "triggered": False}

    def update(self, sim_time, bridge, pose):
        if not self.mode or self.execution is None or self.evidence["triggered"]:
            return
        state = self.execution.snapshot()
        if state["state"] != "EXECUTING":
            return
        if self.active_since is None:
            self.active_since = sim_time
        if sim_time - self.active_since < self.after_s:
            return
        self.evidence.update(triggered=True, sim_time=sim_time, pose=list(pose),
                             cmd_before=list(bridge.last_cmd),
                             active_elapsed_s=sim_time - self.active_since)
        if self.mode == "immobilize":
            bridge.set_motion_enabled(False)
        elif self.mode == "drop-odom-tf":
            bridge.publish_odom_tf = False
        else:
            raise ValueError(f"未知测试故障：{self.mode}")
        self.execution.state["test_fault"] = dict(self.evidence)
        print(f"[nav] 注入测试故障：{self.evidence}", flush=True)
