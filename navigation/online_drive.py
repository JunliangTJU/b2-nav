"""Local SLAM navigation. No world poses, scene data or persistent target cache."""
import json
import math
from navigation.observed_grid import ObservedGrid


class OnlineDrive:
    def __init__(self, planner, policy, folder, stack, *, expire_once=False):
        self.planner, self.policy = planner, policy
        self.grid = self.path = self.path_id = self.goal = self.target = None
        self.paths = stack.enter_context((folder/'paths.jsonl').open('x',buffering=1))
        self.events = stack.enter_context((folder/'events.jsonl').open('x',buffering=1))
        self.phase = 'scan'
        self.reason = '等待本局地图、定位与激光'
        self.candidates = []
        self.count = self.failures = 0
        self.finished_at = self.home = self.hold_at = None
        self.resume_at = 0.
        self.expire_once = expire_once
        self.waiting = False

    def event(self, name, **detail):
        row = dict(sim_time=self.now, event=name, step=getattr(self,"step_index",1), phase=self.phase, map_id=self.grid.version,
                   pose=self.pose, goal=self.goal, path_id=self.path_id, **detail)
        self.events.write(json.dumps(row,allow_nan=False,ensure_ascii=False)+'\n')
        print('[online]',round(self.now,2),self.phase,name,'goal',self.goal,self.reason,flush=True)

    def choose(self, phase, candidates, reason):
        self.phase = phase
        self.reason = reason
        self.candidates = candidates
        self.goal = candidates[0] if candidates else None
        self.path = self.path_id = None
        self.failures = 0
        self.event('choose', candidates=candidates, reason=reason)

    def end(self, reason, passed=False):
        self.phase = 'finish' if passed else 'failed'
        self.reason = reason
        self.finished_at = self.now
        self.event(self.phase, reason=reason)
        return self.policy.stop()

    def decide(self):
        if self.phase == 'scan':
            options = self.grid.short_goals(self.pose)
            if not options:
                if self.now > 12.:
                    return self.end('已知空地不足')
                return self.policy.stop('space')
            self.choose('outbound',options,'按可行距离、净空与转角选取短程目标')
        elif self.phase == 'stop':
            if self.now-self.hold_at < 1.25:
                return self.policy.stop()
            if math.dist(self.pose[:2],self.home)<1.45:
                options = self.grid.short_goals(self.pose)
                if options and math.dist(options[0],self.home) > math.dist(self.pose[:2],self.home)+.35:
                    self.choose('outbound',options,'沿新增连通空地延伸短程目标')
                    return self.policy.stop()
            self.choose('inbound',[self.home],'返回本局首次定位点')
        return None

    def arrival(self):
        if self.phase == 'outbound':
            self.phase = 'stop'
            self.reason = '已到短程目标，停车复测'
            self.hold_at = self.now
            return self.policy.stop()
        return self.end('已返回本局起点',True)

    def invalidate(self, reason):
        self.event('invalidate',reason=reason)
        self.path = self.path_id = None
        self.resume_at = self.now + .48
        return self.policy.stop(reason)

    def no_path(self):
        return self.end('当前地图中无安全路径')

    def tolerance(self):
        return .12

    def plan(self):
        if self.planner.result is not None:
            self.waiting = False
            p, self.planner.result = self.planner.result, None
            gap = self.grid.path_gap([self.pose[:2]]+p) if len(p)>=2 else -1.
            if gap >= 0. and math.dist(self.goal,p[-1]) <= .1:
                self.path_id = self.policy.plan_id = self.count
                self.count += 1
                self.path = p
                self.progress_at = self.now
                self.best = math.inf
                self.paths.write(json.dumps(dict(path_id=self.path_id, sim_time=self.now,
                    step=getattr(self,"step_index",1), requested_at=self.planner.sent, request_map_id=self.request_map,
                    source=getattr(self,'plan_source','NavFn'),map_id=self.grid.version,path=p,goal=self.goal,phase=self.phase,
                    pose=self.pose, gap_lower_bound_m=gap),allow_nan=False)+'\n')
                self.event('accept',gap=gap)
                return self.policy.stop()
            self.failures += 1
            self.event('reject',points=len(p),gap=gap)
            if self.failures >= 3:
                if len(self.candidates)>1:
                    self.candidates = self.candidates[1:]
                    self.goal = self.candidates[0]
                    self.failures = 0
                    self.event('next_candidate')
                else:
                    return self.no_path()
            self.resume_at = self.now+.32
        if self.planner.ready and not self.waiting and self.now>=self.resume_at:
            self.request_map = self.grid.version
            self.planner.plan(self.now,self.pose,self.goal)
            self.waiting = True
        return self.policy.stop('planning')

    def step(self, now, state, raw_grid, meta, vel):
        self.now = now
        self.planner.poll(now)
        self.pose = pose = state['map_pose']
        self.vel = vel
        if self.finished_at is not None:
            return self.policy.stop()
        if pose is None or state['map_age_s'] > 1.5:
            return self.policy.stop('localization')
        if self.policy.scan_time is None or not 0 <= now-self.policy.scan_time <= .35:
            return self.policy.stop('laser')
        if self.grid is None or self.grid.version != meta['map_id']:
            self.grid = ObservedGrid(raw_grid,meta)
            self.policy.set_map(raw_grid,meta)
        if self.home is None:
            self.home = pose[:2]
            self.resume_at = now+.55
        if now<self.resume_at or (self.phase=='scan' and not self.planner.ready):
            return self.policy.stop()
        if self.grid.path_gap([pose[:2]]) < 0:
            return self.policy.stop('footprint')
        cmd = self.decide()
        if cmd is not None:
            return cmd
        if self.path is None:
            return self.plan()
        remaining = math.dist(pose[:2],self.goal)
        if remaining <= self.tolerance():
            self.event('arrival',error_m=remaining)
            return self.arrival()
        # Recheck the swept footprint through all remaining segment interiors,
        # starting from the corrected robot pose. No acceptance based on old cells.
        nearest = min(range(len(self.path)),key=lambda j: math.dist(self.path[j],pose[:2]))
        if self.grid.path_gap([pose[:2]]+self.path[nearest:]) < 0:
            return self.invalidate('path_changed')
        # Test only: revoke the first route while moving. No grid edits or truth.
        if self.expire_once and self.phase=='outbound' and abs(vel[0])>.12 and math.dist(pose[:2],self.home)>.30:
            self.expire_once = False
            return self.invalidate('test_expired')
        if remaining < self.best-.04:
            self.best, self.progress_at = remaining, now
        if now-self.progress_at > 9.:
            return self.no_path()
        return self.policy.follow(now,pose,self.path,None,vel)
