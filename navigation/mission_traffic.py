"""Online route safety, with no scene, obstacle or route input other than live sensors."""
import math

import cv2
import numpy as np

from navigation.detour_planner import DetourPlanner
from navigation.observed_grid import ObservedGrid
from perception.rgbd import optical_to_map
from perception.route_obstacles import observed_clear, observed_obstacles


def current_hits(d, frame):
    pose = d.pose
    tf = optical_to_map(pose,d.vision.mount)
    raw = observed_obstacles(d.reference,pose,d.policy.scan_msg,frame['distance_to_image_plane'],
                             d.vision.intrinsics,tf)
    # Ignore high parallax during rotations. The close-range interlock stays active.
    route = np.asarray(d.path)
    nearest = np.linalg.norm(route-pose[:2],axis=1).argmin()
    path = route[nearest::3]
    groups = {}
    for source, pts in raw.items():
        points = np.asarray(pts).reshape(-1,2)
        delta = np.linalg.norm(points-pose[:2],axis=1)
        gap = d.reference.values(d.reference.clearance,points)
        ahead = (points-pose[:2]) @ [math.cos(pose[2]),math.sin(pose[2])]
        points = points[(ahead>.1)&(delta<4.2)&(gap>(.20 if source=='scan' else .16))]
        if not len(points):
            groups[source] = points
            continue
        # Static overhead structures can have depth returns above an empty laser
        # plane. Limit the intervention to returns on the actual swept corridor.
        dist = np.linalg.norm(points[:,None]-path[None],axis=2).min(1)
        width=.37
        if source=='depth':
            width=.33
        # A crossing vehicle's leading edge can reach the swept path before
        # the next reliable depth scan. Allow an extra reaction margin close
        # to the robot, keeping the original far-field clutter rejection.
        margin=getattr(d,'crossing_margin_m',0.)
        if margin:
            width=width+margin*(np.linalg.norm(points-pose[:2],axis=1)<1.8)
        if getattr(d,'route_limits',False):
            # A wide side margin is for crossing traffic, not a disk behind
            # the robot or past its stopping point. Keep the direct laser and
            # depth interlocks active even outside this longitudinal span.
            first=route[min(nearest+18,len(route)-1)]-np.asarray(pose[:2])
            last=route[-1]-route[max(0,len(route)-19)]
            along=(points-pose[:2])@first/max(1.e-6,np.linalg.norm(first))
            beyond=(points-route[-1])@last/max(1.e-6,np.linalg.norm(last))
            dist[(along<.04)|(beyond>.15)]=np.inf
        local = points[dist<width]
        if len(local):
            # Require spatial support. Isolated rotary scan artifacts must not
            # turn free space into a permanent obstacle.
            labels = np.floor(local/.18).astype(int)
            cells,idx,count = np.unique(labels,axis=0,return_inverse=True,return_counts=True)
            valid = count[idx.reshape(-1)]>=2
            local=local[valid]
        groups[source] = local
    return groups


def evidence(d, frame):
    return observed_clear(d.probes,d.pose,d.policy.scan_msg,frame['distance_to_image_plane'],
                          d.vision.intrinsics,optical_to_map(d.pose,d.vision.mount))


def fuse(grid, points, radius):
    mask = np.zeros_like(grid.safe,np.uint8)
    for xy in points:
        cv2.circle(mask,grid.cell(xy)[::-1],int(math.ceil(radius/grid.resolution)),1,-1)
    raw = np.where(grid.unknown,-1,np.where(grid.occupied|(mask>0),100,0)).astype(np.int8)
    return ObservedGrid(raw,dict(height=raw.shape[0],width=raw.shape[1],map_id=grid.version,
                                origin=grid.origin,resolution=grid.resolution))


def side_view(grid, pose, goal, anchor, axis, visited):
    """Evaluate progress toward the far side of an occluder from the connected side.

    No side is designated. Reward parallel openings, enough room for a turn,
    novelty and forward progress. Candidates must remain in the observed component.
    """
    r,c = np.nonzero(grid.component(pose)&(grid.clearance>.32))
    pts = np.stack((c+.5,r+.5),1)*grid.resolution+grid.origin[:2]
    if not len(pts):
        return []
    lateral = abs((pts-anchor)@np.array([-axis[1],axis[0]]))
    travel = np.linalg.norm(pts-pose[:2],axis=1)
    progress = (pts-pose[:2])@axis
    lost = np.linalg.norm(pts-goal,axis=1)
    novelty = np.minimum.reduce([np.linalg.norm(pts-np.asarray(v)[:2],axis=1) for v in visited])
    eligible = (novelty>.85)&(travel<5.)&(progress>-1.65)&(lateral>1.45)
    if len(visited)>1:
        # Once a branch has been scanned, only probe farther toward the
        # destination. A return through the same junction adds no visibility.
        farthest=max((np.asarray(v[:2])-pose[:2])@axis for v in visited)
        eligible &= (progress>farthest+.45)
        # A point behind a rack may look farther along the aisle while the
        # only way to reach it is to drive back through the previous fork.
        # Test connectivity on the local forward component, allowing space
        # to turn. This applies to observation poses only. The complete
        # route to the retained goal is always tested on the whole map.
        row,col = grid.cell(pose)
        y,x = np.ogrid[:grid.safe.shape[0],:grid.safe.shape[1]]
        ahead = ((x-col)*axis[0]+(y-row)*axis[1])*grid.resolution
        local = (grid.clearance>=.26) & (ahead>=-.55)
        if not local[row,col]:
            return []
        _,components = cv2.connectedComponents(local.astype(np.uint8),connectivity=4)
        eligible &= components[r,c]==components[row,col]
    if not eligible.any():
        return []
    clear = grid.clearance[r,c]
    # Prefer a spot from which the parallel aisle continues into unknown space.
    rays = pts[:,None]+np.arange(.2,4.,.2)[:,None]*axis
    values = grid.values(grid.clearance,rays)
    length = np.logical_and.accumulate(values>.24,axis=1).sum(1)*.2
    depth = np.minimum(length,2.8)+progress
    score = (2.8*np.minimum(clear,.85)+.7*depth+.48*np.minimum(lateral,3.)
             -.23*travel-.23*lost+.28*np.minimum(novelty,2.))
    out=[]
    for i in np.argsort(-score[eligible]):
        xy = pts[eligible][i].tolist()
        if all(math.dist(xy,q)>.45 for q in out):
            out.append(xy)
            if len(out)>=6:
                break
    return out


class Traffic:
    def __init__(self):
        self.obstruction = None
        self.clear_streak = 0
        self.unstable_until = 0.
        self.probes = []
        self.alternate = []
        self.free_since = None
        self.preview = None
        self.last_motion = -math.inf
        self.rechecking = False

    def monitor(self, d):
        if d.reference is None:
            return
        stamp = d.policy.scan_time
        if abs(d.vel[1])>.4:
            self.unstable_until = d.now+.2
        if self.obstruction is not None:
            if stamp!=d.last_scan and d.now>self.unstable_until and d.step_index==3:
                d.last_scan = stamp
                frame = d.rig.camera.get_current_frame(clone=False)
                proof = evidence(d,frame)
                self.clear_streak = self.clear_streak+1 if proof['clear'] else 0
                if self.clear_streak>=4:
                    d.dynamic='已用新射线确认主通道恢复'
                    d.event('reopened',scan_time=stamp,hazard=d.hazard,reason=d.dynamic,
                            camera_frame=int(frame['rendering_frame']),proof=proof,probes=d.probes)
                    self.obstruction=d.hazard=None
                    d.reference=d.grid
                    if d.phase=='recheck':
                        return d.return_to_entry()
            if d.phase=='recheck':
                if d.now-d.hold_at>7:
                    return d.end('缺少主通道恢复的连续射线证据，安全停车')
                return d.policy.stop('check_clear')
            return
        if d.path is None or d.step_index not in getattr(d,'monitored_steps',(2,)) or stamp==d.last_scan or d.now<self.unstable_until:
            return d.policy.stop('brake') if d.brake_at is not None else None
        d.last_scan=stamp
        frame=d.rig.camera.get_current_frame(clone=False)
        if not frame.get('rendering_frame'):
            return d.policy.stop('depth')
        groups=current_hits(d,frame)
        scan,depth=groups['scan'],groups['depth']
        hits=np.vstack((scan,depth))
        if len(scan)>=6 or len(depth)>=10:
            point=np.median(hits,axis=0)
            if d.brake_at is None:
                d.brake_at=d.now
                d.dynamic=d.reason='新障碍进入行驶走廊，停车让行'
                d.event('brake',reason=d.reason,scan_time=stamp,hit_count=len(hits),hazard=point.tolist(),
                        depth_hits=len(depth),camera_frame=int(frame['rendering_frame']))
                self.clear_streak=0
                self.last_motion=d.now
                self.preview=point
                self.rechecking=False
            if np.linalg.norm(point-self.preview)>.16:
                self.preview=point
                self.last_motion=d.now
            d.hazard=point.tolist()
            if hasattr(d,'clear_interval_s') and self.rechecking:
                self.rechecking=False
                d.dynamic=d.reason='通道再次被占用，继续停车让行'
                d.event('recross',reason=d.dynamic,scan_time=stamp,hazard=d.hazard,hit_count=len(hits),
                        depth_hits=len(depth),camera_frame=int(frame['rendering_frame']))
            d.last_hit=d.now
            # Sample on the current returns, not on a fabricated obstacle position.
            ordered=hits[np.argsort(np.linalg.norm(hits-point,axis=1))]
            d.probes=ordered[:min(11,len(ordered))].tolist()
            self.clear_streak=0
            if not getattr(d,'crossing_only',False) and d.now-self.last_motion>2.4 and d.now-d.brake_at>4.2:
                self.obstruction=point
                self.original_goal=d.goal
                self.alternate=[d.pose]
                route=np.asarray(d.path)
                j=int(np.argmin(np.linalg.norm(route-point,axis=1)))
                vec=route[min(j+22,len(route)-1)]-route[max(j-22,0)]
                self.axis=vec/max(1.e-6,np.linalg.norm(vec))
                self.anchor=route[j]
                d.dynamic=d.reason='持续占道，保留原目标和接近点'
                d.event('blocked',reason=d.reason,scan_time=stamp,hit_count=len(hits),hazard=d.hazard,
                        old_path=d.path_id,probes=d.probes,original_goal=self.original_goal)
                d.brake_at=None
                return self.detour(d)
        elif d.brake_at is not None:
            proof=evidence(d,frame)
            self.clear_streak=self.clear_streak+1 if proof['clear'] else 0
            if hasattr(d,'clear_interval_s') and self.clear_streak==1:
                self.rechecking=True
                d.dynamic=d.reason='通道暂时清空，复查是否有折返车辆'
                d.event('clear_candidate',scan_time=stamp,hazard=d.hazard,proof=proof,reason=d.dynamic)
            if self.clear_streak>=3 and d.now-d.last_hit>=getattr(d,'clear_interval_s',.5):
                d.dynamic=d.reason='新扫描确认通道恢复，继续行驶'
                d.event('resume',reason=d.reason,scan_time=stamp,hazard=d.hazard,proof=proof,
                        probes=d.probes,camera_frame=int(frame['rendering_frame']))
                d.brake_at=d.hazard=None
                d.progress_at=d.now
                d.reference=d.grid
        if d.brake_at is not None:
            if d.now-d.brake_at>getattr(d,'crossing_timeout_s',14.):
                return d.end('遮挡未解除，安全停车')
            return d.policy.stop('brake')

    def detour(self,d):
        # Suppress the whole unsafe crossing, including room for projecting forks.
        # This is only a stricter mask over observed free space, never a free-space edit.
        grid=fuse(d.grid,[self.anchor,self.obstruction],1.08)
        planner=DetourPlanner.live(grid,.26)
        path=planner.plan(d.pose[:2],self.original_goal,[])
        d.event('detour',reason='改道至原接近点' if path else '侧道尚未连通，需先观察转角',
                complete=bool(path),original_goal=self.original_goal,anchor=self.anchor.tolist(),
                hazard=d.hazard,axis=self.axis.tolist())
        if path:
            d.choose('approach',[self.original_goal],'绕过占道区域，前往原接近点')
        else:
            options=side_view(grid,d.pose,self.original_goal,self.anchor,self.axis,self.alternate)
            if not options or len(self.alternate)>6:
                return d.end('当前通道及已观测支路均不可达，安全停车')
            d.choose('scout',options,'从本局连通空地探索侧道，保留叠箱接近点')
        return d.policy.stop()

    def alternative(self,d):
        grid=fuse(d.grid,[self.anchor,self.obstruction],1.08)
        for margin in (.28,.22,.17):
            path=DetourPlanner.live(grid,margin).plan(d.pose[:2],d.goal,[])
            if path:
                return path
        return []
