"""Continuous multi-stop unknown-map navigation. No simulator events enter this module."""
import math
import numpy as np
from navigation.mission_traffic import Traffic
from navigation.online_search import SearchDrive, Views, bearing, direction

NAMES = dict(beside='叉车旁的蓝车', single='单独落地的紫色料箱', revisit='首站同一辆蓝车',
             loaded='入口右侧载货托盘', stack='上下叠放的两个紫色料箱', empty='入口左侧空托盘')


class MissionDrive(SearchDrive):
    def __init__(self,*args):
        super().__init__(*args)
        self.step_index = 1
        self.traffic = Traffic()
        self.inspect_yaw = None
        self.recovery = 0
        self.dynamic = '监测激光与深度'
        self.hazard = self.reference = self.brake_at = None
        self.last_scan = self.last_hit = -1.
        self.ingress = None
        self.station_views = 0

    def choose(self,phase,candidates,reason):
        if phase=='approach':
            reason = '三帧一致，接近'+NAMES[self.vision.kind]
        super().choose(phase,candidates,reason)

    def look(self, yaw, reason):
        self.phase,self.next_phase,self.yaw = 'turn','observe',yaw
        self.reason = reason
        self.samples = 0
        self.counted_view = False
        self.event('look',yaw=yaw,reason=reason)
        return self.policy.stop()

    def viewpoint(self, xy, yaw, reason):
        self.ranked = [dict(xy=xy,yaw=yaw,kind=reason)]
        self.choose('search',[xy],reason)
        self.event('viewpoint',ranked=self.ranked)
        return self.policy.stop()

    aisle_clearance = .42
    aisle_look_side = .52

    def aisle_score(self, clearance, depth, lateral, extent, offset):
        return np.minimum(clearance,.8)-abs(depth-extent)*.85-abs(lateral-.26)*.85

    def aisle(self):
        # Seek a deep sightline from the open side opposite the first object.
        # The initial observing pose gives the open side; the entrance defines forward.
        camera = np.array(self.vision.memory['observed_poses'][0][:2])
        forward = direction(self.ingress)
        side = np.array([-forward[1],forward[0]])
        side *= np.sign((camera-np.array(self.vision.memory['position'][:2]))@side)
        margin = self.aisle_clearance
        r,c = np.nonzero(self.grid.component(self.pose) & (self.grid.clearance>margin))
        pts = np.stack((c+.5,r+.5),1)*self.grid.resolution+self.grid.origin[:2]
        depth = (pts-camera)@forward
        lateral = (pts-camera)@side
        # Use the forward extent observed in the forklift view, never a
        # scene coordinate. Stand to the open side of the original sightline.
        extent=max([1.35]+[float((np.asarray(q)-camera)@forward) for q in self.views.hints])
        offset = abs((self.pose[:2]-camera)@side)
        score = self.aisle_score(self.grid.clearance[r,c],depth,lateral,extent,offset)
        for i in np.argsort(-score)[:800]:
            xy=pts[i]
            if math.dist(xy,self.pose[:2])<.8:
                continue
            if self.grid.path_gap([self.pose[:2],xy])>.12:
                return self.viewpoint(xy.tolist(),bearing(forward+self.aisle_look_side*side),'从蓝车外侧寻找通往货架另一侧的开口')
        return self.explore()

    def verified(self):
        self.event('confirmed',kind=self.vision.kind,target=self.target)
        if self.step_index==3:
            return self.end('三站均已停车并通过三个新帧复核',True)
        self.vision.advance()
        self.step_index = self.vision.step
        self.reference = self.grid
        self.path = self.path_id = self.goal = self.target = None
        self.candidates = []
        self.locked = self.counted_view = False
        self.samples = self.station_views = 0
        kind = self.vision.kind
        self.event('advance',kind=kind)
        if kind=='single':
            result=self.aisle()
            self.views=Views()
            return result
        self.views=Views()
        if kind=='stack':
            return self.look(self.ingress,'沿进入方向检查货架尽头的堆叠料箱')
        if kind=='revisit':
            evidence = self.vision.memory
            xy = evidence['observed_poses'][0][:2]
            return self.viewpoint(xy,bearing(np.subtract(evidence['position'][:2],xy)),
                                  '重访首站观察位，按位置和轮饰复认蓝车')
        if self.traffic.obstruction is not None:
            self.phase='recheck'
            self.hold_at=self.now
            self.reason='用新扫描检查先前受阻的主通道'
            return self.policy.stop()
        return self.return_to_entry()

    def return_to_entry(self):
        hint=self.vision.hints.get('empty')
        return self.viewpoint(self.home,bearing(np.subtract(hint,self.home)) if hint else self.ingress+.65,
                              '回到入口，按进入方向核对左侧空托盘')

    def explore(self):
        self.station_views+=1
        if self.vision.kind=='stack' and self.station_views<=2:
            # Look down a long observed opening from the near side. A search
            # action cannot trigger the scene or replace an approach route.
            forward=direction(self.ingress)
            r,c=np.nonzero(self.grid.component(self.pose)&(self.grid.clearance>.42))
            pts=np.column_stack((c+.5,r+.5))*self.grid.resolution+self.grid.origin[:2]
            travel=np.linalg.norm(pts-self.pose[:2],axis=1)
            reach=(pts-self.pose[:2])@forward
            pts=pts[(reach>0)&(reach<1.75)&(travel>.9)&(travel<2.45)]
            if len(pts):
                ahead=pts[:,None]+np.arange(.1,10.,.1)[:,None]*forward
                horizon=np.logical_and.accumulate(self.grid.values(self.grid.clearance,ahead)>.16,axis=1).sum(1)*.1
                prior=np.minimum.reduce([np.linalg.norm(pts-p[:2],axis=1) for p in self.views.visits])
                scores=horizon+.65*np.minimum(self.grid.values(self.grid.clearance,pts),1.2)+.25*np.minimum(prior,1.5)
                proposed=pts[np.argmax(np.where(prior>.65,scores,-100))]
                return self.viewpoint(proposed.tolist(),self.ingress,'沿入口方向换至无遮挡观察位，复查远端叠箱')
        if self.vision.kind=='loaded' and self.station_views==1:
            return self.look(self.ingress-.65,'转向入口右侧检查载货托盘')
        if self.vision.kind=='revisit' and self.station_views==1:
            pose=self.vision.memory['observed_poses'][1]
            return self.viewpoint(pose[:2],pose[2],'切换到首站近景视角重新核对')
        return super().explore()

    def arrival(self):
        if self.phase=='scout':
            self.traffic.alternate.append(self.pose)
            self.phase='survey'
            self.hold_at=self.now
            self.path=self.path_id=None
            self.reason='到达侧道观察位，用新扫描检查连通性'
            return self.policy.stop()
        return super().arrival()

    def approach(self):
        if self.vision.kind!='loaded':
            return super().approach()
        # Keep the long aisle in view for the following instruction. Compare
        # visible rays from stand-off points on the observed side of the load.
        origin=np.asarray(self.pose[:2])
        center=np.asarray(self.target)
        start=bearing(origin-center)
        angles=start+np.linspace(-.72,.72,37)
        pts=center+.90*np.stack([np.cos(angles),np.sin(angles)],axis=1)
        rays=pts[:,None]+np.arange(.15,8.,.1)[:,None]*direction(self.ingress)
        free=np.logical_and.accumulate(self.grid.values(self.grid.clearance,rays)>.22,axis=1)
        scores=free.sum(1)*.04+np.minimum(self.grid.values(self.grid.clearance,pts),.75)
        scores-=.35*np.linalg.norm(pts-origin,axis=1)
        for i in np.argsort(-scores):
            if self.grid.path_gap([origin,pts[i]])>.19:
                return dict(position=pts[i].tolist())
        return super().approach()

    def tolerance(self):
        # Scout stops are solely for acquiring rays. Do not chase centimeter
        # alignment to a free-space sample unrelated to the final target.
        if self.phase=='scout':
            return .52
        if self.vision.kind in ('beside','revisit'):
            return .12
        if self.phase=='approach':
            if self.vision.kind in ('loaded','empty') and math.dist(self.target,self.pose[:2])<1.06:
                return .27
            return .17 if math.dist(self.target,self.pose[:2])<.96 else .115
        return .22

    def no_path(self):
        if self.phase=='scout' and self.traffic.obstruction is not None:
            self.traffic.alternate.append(self.pose)
            return self.traffic.detour(self)
        if self.traffic.obstruction is not None:
            return self.end('当前已知通道不通，停车保留原目标')
        return super().no_path()

    def plan(self):
        self.plan_source='NavFn'
        if self.traffic.obstruction is not None and self.planner.result is not None:
            # Ask NavFn as usual. Reject a route that reenters the unsafe crossing.
            path=self.planner.result
            if (not path or self.grid.path_gap([self.pose[:2]]+path)<.16
                    or min(math.dist(p,self.traffic.anchor) for p in path)<1.3):
                self.planner.result=self.traffic.alternative(self)
                self.plan_source='live_detour_astar'
            # Check the returned path too. The planner may prefer a wide
            # retreat even when a local forward route to the sample exists.
            if self.phase=='scout' and len(self.traffic.alternate)>1 and self.planner.result:
                delta=np.asarray(self.planner.result)-self.pose[:2]
                if (delta@self.traffic.axis).min()<-.55:
                    self.planner.result=[]
        return super().plan()

    def observation_reason(self, entry=False):
        return '当前视野检查'+NAMES[self.vision.kind]

    def decide(self):
        if self.ingress is None:
            self.ingress = self.pose[2]
        if self.phase=='survey':
            if self.now-self.hold_at<.65:
                return self.policy.stop()
            return self.traffic.detour(self)
        stop=self.traffic.monitor(self)
        if stop is not None:
            return stop
        if self.inspect_yaw is not None:
            if abs(math.remainder(self.inspect_yaw-self.pose[2],math.tau))>.07:
                return self.policy.turn(self.now,self.pose,self.inspect_yaw,None,self.vel)
            self.inspect_yaw=None
            return self.invalidate('fresh_scan')
        if self.phase in ('search','approach','scout') and self.path is not None:
            # The learned yielding branch can hold for a long time in front of
            # static geometry. Stop, scan from another heading, and require a
            # new path. Never override a translation or disable learned yielding.
            held=self.now-self.progress_at
            if held>2.1 and abs(self.vel[0])<.01 and abs(self.vel[1])<.08:
                if self.phase=='search' and self.vision.kind=='beside' and math.dist(self.pose[:2],self.goal)<1.3:
                    self.event('observe_early',reason='已到遮挡边缘，停车换向取景')
                    return self.arrival()
                if self.recovery<5 and self.grid.path_gap([self.pose[:2]])>.08:
                    self.recovery+=1
                    self.inspect_yaw=self.pose[2]+(.54 if self.recovery%2 else -1.0)
                    self.reason='持续静止，换向复扫并请求新路径'
                    self.event('inspect',yaw=self.inspect_yaw,reason=self.reason)
                    return self.policy.stop('inspect')
        cmd = super().decide()
        if self.phase=='observe':
            self.reason=self.observation_reason()
        return cmd
