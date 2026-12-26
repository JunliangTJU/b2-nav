"""Demo 1 第三站只重访本局首站复核停车位，原地完成两组新观测。"""
import math


class DirectRevisitMixin:
    """置于 IncrementalDrive 前。沿用 NavFn、PPO、视觉任务和既有验收。"""

    def _return_yaw(self):
        x, y = self.vision.memory['position'][:2]
        return math.atan2(y - self.pose[1], x - self.pose[0])

    def viewpoint(self, xy, yaw, reason):
        if self.vision.kind != 'revisit':
            return super().viewpoint(xy, yaw, reason)
        # MissionDrive.verified 已写入第二站记录、advance 并清空旧选择。
        # 只使用首站末个复核帧的停车位，丢弃传入的远景观察位。
        ref = self.vision.memory
        if not ref or ref.get('kind') != 'beside' or ref.get('source_step') != 1:
            return self.end('缺少本局首站复核证据，安全停车')
        parked = ref['observed_poses'][-1]
        xy = list(parked[:2])
        x, y = ref['position'][:2]
        yaw = math.atan2(y - xy[1], x - xy[0])
        self.event('direct_revisit', source_step=1, source_frame=ref['rendering_frames'][-1],
                   parking_pose=parked, target=[x, y], yaw=yaw)
        if self.grid.path_gap([xy]) < 0:
            return self.end('首站停车位当前不安全，停止重访')
        self.revisit_retries = 0
        return super().viewpoint(xy, yaw, '按本局复核记忆直达首站停车位')

    def arrival(self):
        revisit = self.vision.kind == 'revisit' and self.phase == 'search'
        cmd = super().arrival()
        if revisit:
            # 实际停点可与请求点存在容差，按当前位姿重新计算相机朝向。
            self.yaw = self._return_yaw()
            self.reason = '已到首站停车位，转向记忆中的蓝车'
            self.event('revisit_arrived', yaw=self.yaw, reason=self.reason)
        return cmd

    def approach(self):
        if self.vision.kind != 'revisit':
            return super().approach()
        # SearchDrive 仍检查净空和三帧一致性，并调用原 vision.select。
        return dict(position=list(self.pose[:2]))

    def choose(self, phase, candidates, reason):
        if self.vision.kind != 'revisit' or phase != 'approach':
            return super().choose(phase, candidates, reason)
        # 已停在近景，不请求虚假的零长度路径。沿用原 turn -> verify，
        # 此时 locked=True，按最新实测目标校正朝向且等待停稳后再取新帧。
        self.path = self.path_id = None
        self.goal = candidates[0]
        self.candidates = candidates
        self.phase, self.next_phase = 'turn', 'verify'
        self.hold_at = None
        self.samples = 0
        self.counted_view = False
        self.reason = '近景三帧复认首站蓝车，原地转向并用三个新帧复核'
        self.event('revisit_in_place', target=self.target, reason=self.reason)

    def explore(self):
        if self.vision.kind != 'revisit':
            return super().explore()
        # 复认失败绝不改选别的站位或放宽判据。只允许一次原地复看。
        if self.locked or self.revisit_retries:
            return self.end('首站停车位未能复认同一辆蓝车，安全停车')
        self.revisit_retries += 1
        self.vision.reset_selection()
        self.target = None
        return self.look(self._return_yaw(), '保持首站停车位，重新取帧核对同车')

    def no_path(self):
        if self.vision.kind != 'revisit':
            return super().no_path()
        self.event('unreachable')
        return self.end('首站停车位当前不可达，安全停车')
