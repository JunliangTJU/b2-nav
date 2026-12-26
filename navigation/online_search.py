"""Frontier search with RGB-D occlusion cues. Only this session's observations."""
import math
import cv2
import numpy as np
from navigation.online_drive import OnlineDrive
from perception.rgbd import backproject, optical_to_map


def direction(angle):
    return np.array([math.cos(angle), math.sin(angle)])


def bearing(delta):
    return math.atan2(delta[1], delta[0])


class Views:
    def __init__(self):
        self.seen = set()    # 15 cm camera-ray cells in the local map, not laser coverage
        self.visits = []
        self.edges = []
        self.rejected = []
        self.hints = []

    def observe(self, pose, depth, k, mount, row):
        self.visits.append(pose)
        # Rays near the horizon measure visibility at cart body height. Foreground
        # discontinuities suggest looking past the near object from the open side.
        y = int(round(k[1,2]+k[1,1]*math.tan(math.radians(mount.get('pitch_deg',0.)))))
        u = np.arange(4,depth.shape[1]-4,4)
        d = np.median(depth[y-3:y+4,u],axis=0)
        valid = np.isfinite(d)&(d>.12)
        u = u[valid]
        tf = optical_to_map(pose,mount)
        pts = backproject(np.column_stack([u,np.full_like(u,y)]),d[valid],k,tf)[:,:2]
        diff = pts-tf[:2,3]
        dist = np.linalg.norm(diff,axis=1)
        rays = diff/dist[:,None]
        for step in np.arange(.1,6.,.10):
            cells = np.floor((tf[:2,3]+step*rays[dist>=step])/.15).astype(int)
            self.seen.update(map(tuple,cells))
        self.edges = []
        for j in np.flatnonzero(abs(np.diff(dist))>1.25):
            near,far = (j,j+1) if dist[j]<dist[j+1] else (j+1,j)
            if not 1.1 < dist[near] < 5.5 or u[j+1]-u[j] > 12:
                continue
            ray = rays[near]
            tangent = np.array([-ray[1],ray[0]])*np.sign(near-far)
            self.edges.append((pts[near],ray,tangent))
        for c in row['candidates']:
            if 'position' in c and c.get('reason') in ('NO_FORKLIFT_EVIDENCE','NOT_BESIDE_FORKLIFT'):
                self.rejected.append(c['position'][:2])
        self.hints = [f['position'][:2] for f in row['forklifts'] if 'position' in f]
        if row['xy']:
            self.hints.append(row['xy'])

    def rank(self, grid, pose, target):
        # Unseen camera directions remain valuable inside the lidar footprint.
        # Frontier cells themselves need not be safe. Stand back on the free side.
        origin = np.asarray(pose[:2])
        border = cv2.dilate(grid.unknown.astype(np.uint8),np.ones((3,3),np.uint8))
        frontier = (border!=0) & ~grid.occupied
        fr,fc = np.nonzero(frontier)
        boundary = np.column_stack((fc+.5,fr+.5))*grid.resolution+grid.origin[:2]
        h,w = grid.occupied.shape
        seen = np.zeros((h,w),np.uint8)
        if self.seen:
            cells = np.floor(((np.array(list(self.seen))+.5)*.15-grid.origin[:2])/grid.resolution).astype(int)
            i,j = cells.T
            ok = (i>=0)&(j>=0)&(i<w)&(j<h)
            seen[j[ok],i[ok]]=1
            seen = cv2.dilate(seen,np.ones((5,5),np.uint8))
        component = grid.component(pose)
        rr,cc = np.nonzero(component & (grid.clearance>=.38))
        pts = np.column_stack((cc+.5,rr+.5))*grid.resolution + grid.origin[:2]
        dist = np.linalg.norm(pts-origin,axis=1)
        pts = pts[(dist>=.85)&(dist<=4.3)]
        if not len(pts):
            return [],len(boundary)
        choices = []
        facing = direction(pose[2])
        def consider(xy, look, kind, bonus):
            travel = np.linalg.norm(xy-origin)
            novelty = min(math.dist(v[:2],xy) for v in self.visits)
            if novelty < .7:
                return
            yaw = bearing(look-xy)
            angles = yaw + np.linspace(-.82,.82,21)
            cone = np.stack([np.cos(angles),np.sin(angles)],1)
            rays = xy + cone[:,None]*np.arange(.2,4.1,.12)[None,:,None]
            free = np.logical_and.accumulate(grid.values(~grid.occupied,rays,0).astype(bool),axis=1)
            gain = float((free & (grid.values(seen,rays)==0)).mean())
            frontier_gain = float(grid.values(grid.unknown,rays,1)[np.arange(len(angles)),free.sum(axis=1).clip(0,free.shape[1]-1)].mean())
            clear = float(grid.values(grid.clearance,xy))
            direct = grid.path_gap([origin,xy])>.08
            alignment = float((xy-origin)@facing)/travel
            score = (bonus + 2.4*gain + 1.3*frontier_gain + .85*alignment + .65*direct
                     + .65*min(clear,1.) + .45*min(novelty,2.8) - .22*travel)
            if self.rejected:
                score -= 1.8*max(0., 2.8-min(math.dist(xy,q) for q in self.rejected))
            choices.append(dict(xy=xy.tolist(),yaw=yaw,kind=kind,score=float(score),
                clearance_m=clear,new_camera=gain,frontier_gain=frontier_gain,direct=bool(direct)))
        # A silhouette edge and a farther return on the adjacent ray mark an
        # occluded wedge. Try a lateral viewpoint, looking into that wedge.
        for edge,ray,side in self.edges:
            if any(math.dist(q,edge)<1.1 for q in self.rejected):
                continue
            for span in (.8,1.35):
                proposed = edge+ray*span+side*.90
                nearest = pts[np.linalg.norm(pts-proposed,axis=1).argmin()]
                if np.linalg.norm(nearest-proposed) < 1.25:
                    consider(nearest,edge+ray*2.1-side*.85,'绕过遮挡边缘观察未见区域',3.2)
        for hint in self.hints+([target] if target else []):
            p = np.asarray(hint)
            near = np.linalg.norm(pts-p,axis=1)
            score = abs(near-2.2)+.25*np.linalg.norm(pts-origin,axis=1)
            for i in np.argsort(score)[:250:25]:
                consider(pts[i],p,'从空地换角度核对候选',4.)
        if len(boundary):
            _,unique = np.unique(np.floor(boundary/.75),axis=0,return_index=True)
            for pt in boundary[unique]:
                dist = np.linalg.norm(pt-origin)
                if not .95<dist<7.:
                    continue
                ray = (pt-origin)/dist
                prop = origin+ray*min(3.85,dist-.65)
                xy = pts[np.linalg.norm(pts-prop,axis=1).argmin()]
                if math.dist(xy,prop)<.85:
                    consider(xy,pt,'从已知空地看向未探索边界',0.)
        ranked = []
        for opt in sorted(choices,key=lambda x:-x['score']):
            if all(math.dist(opt['xy'],q['xy'])>.60 for q in ranked):
                ranked.append(opt)
            if len(ranked)>=7:
                break
        return ranked,len(boundary)


class SearchDrive(OnlineDrive):
    def __init__(self, planner, policy, folder, stack, vision, rig, budget, max_views=0):
        super().__init__(planner,policy,folder,stack)
        self.vision, self.rig, self.budget = vision,rig,budget
        self.views = Views()
        self.max_views, self.view_count = max_views, 0
        self.next_view = 0.
        self.ranked = []
        self.samples = self.errors = 0
        self.counted_view = False
        self.locked = False
        self.next_phase = None

    def explore(self):
        if self.max_views and self.view_count>=self.max_views:
            return self.end('视点预算耗尽，未找到已验证目标')
        if self.vision.call_id>=self.budget:
            return self.end('观察预算耗尽，未找到已验证目标')
        if self.locked:
            self.vision.reset_selection()
            self.locked = False
        self.ranked,n = self.views.rank(self.grid,self.pose,self.target)
        if not self.ranked:
            return self.end('未找到可达的新视点')
        self.choose('search',[q['xy'] for q in self.ranked],self.ranked[0]['kind'])
        self.event('frontiers',frontier_cells=n,laser_known=int((~self.grid.unknown).sum()),
                   camera_seen=len(self.views.seen),ranked=self.ranked)
        return self.policy.stop()

    def no_path(self):
        self.event('unreachable')
        if self.phase=='approach':
            return self.explore()
        return super().no_path()

    def arrival(self):
        self.next_phase = 'verify' if self.phase=='approach' else 'observe'
        if self.phase=='search':
            self.yaw = next(q['yaw'] for q in self.ranked if q['xy']==self.goal)
        self.phase = 'turn'
        self.reason = '转向目标' if self.locked else '转向待观察区域'
        self.hold_at = None
        self.samples = 0
        self.counted_view = False
        return self.policy.stop()

    def verified(self):
        return self.end('相邻蓝车已确认，停车三帧复核通过',True)

    def approach(self):
        return self.grid.propose(self.target,self.pose,.85)

    def observation_reason(self, entry=False):
        return '入口观察，核对蓝车与叉车关系' if entry else '检查新视野中的蓝车与叉车'

    def decide(self):
        if self.phase=='scan':
            self.phase = 'observe'
            self.reason = self.observation_reason(entry=True)
            self.next_view = self.now+.45
        if self.phase=='turn':
            if self.locked:
                self.yaw = bearing(np.asarray(self.target)-self.pose[:2])
            if abs(math.remainder(self.yaw-self.pose[2],math.tau))>.065:
                return self.policy.turn(self.now,self.pose,self.yaw,None,self.vel)
            self.phase = self.next_phase
            self.reason = '停车后用三个新帧复核' if self.locked else self.observation_reason()
            self.next_view = self.now + (1.45 if self.locked else 1.05)
            self.event('stationary')
        if self.phase not in ('observe','verify'):
            return None
        if self.now < self.next_view:
            return self.policy.stop()
        if self.vision.call_id>=self.budget:
            return self.end('观察预算耗尽，未找到已验证目标')
        f = self.rig.camera.get_current_frame(clone=False)
        frame = int(f['rendering_frame'])
        if frame<=self.vision.last_frame or abs(self.vel[0])>.008 or abs(self.vel[1])>.035:
            return self.policy.stop()
        depth = np.asarray(f['distance_to_image_plane']).squeeze()
        row = self.vision.observe(self.now,self.pose,self.rig.get_rgb(),depth,
                                  verify=self.locked,rendering_frame=frame)
        self.event('vision',call_id=row['call_id'],decision=row['decision'],xy=row['xy'])
        self.next_view = self.now+.50
        self.samples += 1
        if row['decision']=='API_ERROR':
            self.errors += 1
            if self.errors>=3:
                return self.end('VLM大脑请求连续失败')
            return self.policy.stop()
        self.errors = 0
        if self.locked:
            if row['verification_ready']:
                return self.verified()
            if self.samples>=6:
                return self.end('近景实例复核未通过')
            return self.policy.stop()
        if not self.counted_view:
            self.view_count += 1
            self.counted_view = True
        self.views.observe(self.pose,depth,self.vision.intrinsics,self.vision.mount,row)
        if row.get('retry_zoom') and self.samples < 6:
            return self.policy.stop()
        if row['xy']:
            self.target = row['xy']
            self.reason = '验证相邻关系与多帧一致性'
            if row['initial_ready']:
                approach = self.approach()
                if approach and self.grid.path_gap([approach['position']])>.06:
                    dest = approach['position']
                    self.vision.select(dest)
                    self.locked = True
                    self.choose('approach',[dest],'相邻关系成立，前往可达接近点')
                    self.event('selected',target=self.target)
                    return self.policy.stop()
            elif self.samples < 6:
                return self.policy.stop()
        if self.samples<2 and not row['candidates'] and len(self.views.visits)<2:
            return self.policy.stop()
        return self.explore()
