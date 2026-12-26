"""Persistent obstructions on an active route, from odometry and fresh sensors only."""
import math

import numpy as np

from navigation.detour_planner import DetourPlanner
from perception.rgbd import optical_to_map
from perception.route_obstacles import observed_clear, observed_obstacles


def corridor(path, pose, points, radius):
    """Filter to the upcoming portion of a metric polyline, keeping observed coordinates."""
    if not path or not points:
        return []
    path = np.asarray(path, dtype=float)[:, :2]
    path = path[np.argmin(np.linalg.norm(path-pose[:2], axis=1)):]
    pts = np.asarray(points, dtype=float)
    pts = pts[np.linalg.norm(pts-pose[:2], axis=1) < 4.8]
    keep = np.zeros(len(pts), dtype=bool)
    for a, b in zip(path, path[1:]):
        if math.dist(a, pose[:2]) > 5.0:
            break
        d = b-a
        frac = np.clip(((pts-a) @ d) / max(1.e-10, d @ d), 0., 1.)
        keep |= np.sum((pts - a - frac[:, None]*d)**2, axis=1) < radius**2
    return pts[keep].tolist()


class RouteMonitor:
    """Braking precedes replanning. Time alone never erases a committed obstruction."""
    def __init__(self, map_path, capture=None):
        self.planner = DetourPlanner(map_path)
        self.capture = capture
        self.data = dict(events=[], plans=[], trajectory=[], observations=[], obstacles=[], legs=[])
        self.memory = []
        self.check_points = []
        self.leg = 0
        self.last_frame = self.last_scan = self.last_sample = -math.inf
        self.clear_streak = 0
        self.hold = None
        self.rerouting = False
        self.goal = None

    def begin(self, goal):
        self.leg += 1
        self.goal = list(goal)
        self.data['legs'].append(dict(leg=self.leg, goal=self.goal))
        self.hold = None
        self.rerouting = self.align = False
        self.turn_stamp = None
        self.clear_streak = 0

    def event(self, name, now, **fields):
        item = dict(event=name, sim_time=now, leg=self.leg, goal=self.goal, **fields)
        self.data['events'].append(item)
        if self.capture:
            self.capture.event('detour_'+name, now, evidence=item)
        print('[detour]', name, f't={now:.2f}', fields, flush=True)

    def plan(self, now, pose, suggested):
        """Accept a safe NavFn path, or solve the same goal on the fused grid."""
        planner = self.planner
        source = 'NavFn'
        points = suggested
        if (len(points) < 2 or math.dist(points[-1], self.goal[:2]) > .10
                or not planner.valid([pose[:2], *points, self.goal[:2]], self.memory)):
            points = planner.plan(pose[:2], self.goal[:2], self.memory)
            source = 'Astar_fused'
        else:
            points = [list(p) for p in points[:-1]] + [self.goal[:2]]
        if not points or not planner.valid(points, self.memory):
            self.event('no_route', now, pose=list(pose))
            return [], source
        plan_id = len(self.data['plans'])
        self.data['plans'].append(dict(id=plan_id, sim_time=now, leg=self.leg, source=source,
                                       points=points, goal=self.goal, active_cells=len(self.memory),
                                       navfn_points=len(suggested)))
        self.event('rerouted' if self.rerouting else 'planned', now, plan_id=plan_id, source=source,
                   length_m=round(sum(math.dist(a,b) for a,b in zip(points, points[1:])), 3))
        self.align = True
        self.rerouting = False
        return points, source

    def sample(self, now, pose, path, scan, scan_time, rig):
        if scan is None or now - scan_time > .45 or scan_time > now + .03:
            return 'wait_sensor'
        if now - self.last_sample > .12 and scan_time > self.last_scan:
            frame = rig.camera.get_current_frame(clone=False)
            fid = int(frame.get('rendering_frame') or 0)
            depth = frame.get('distance_to_image_plane')
            if fid > self.last_frame and depth is not None and depth.size:
                if now-self.last_sample > .45:
                    self.clear_streak = 0
                self.last_frame, self.last_scan, self.last_sample = fid, scan_time, now
                transform = optical_to_map(pose, rig.cfg_camera['camera']['mount'])
                k = rig.get_intrinsics()
                # The ROS bridge stamps the end of a rotation, not its midpoint.
                period = float(getattr(scan, 'scan_time', .1))
                middle = scan_time - .5*period
                history = [r for r in self.data['trajectory'][-14:] if r[4] == self.leg]
                scan_pose = min(history, key=lambda r: abs(r[0]-middle))[1:4] if history else pose
                hits = observed_obstacles(self.planner.grid, pose, scan, depth, k, transform,
                                          scan_pose=scan_pose)
                # During in-place alignment keep the immediate safety zone active. A distant
                # shelf must be assessed with a complete new scan before translating.
                turning = self.turn_stamp is not None and scan_time - period < self.turn_stamp
                clear = (observed_clear(self.check_points, pose, scan, depth, k, transform,
                                        scan_pose=scan_pose) if self.check_points and not turning else {})
                status = self.update(now, pose, path, hits, clear, fid, scan_time, turning=turning)
                self.data['observations'][-1].update(scan_pose=list(scan_pose), aligning=turning)
                return status
        if now - self.last_sample > .45:
            return 'wait_sensor'
        return 'brake' if self.hold is not None else 'drive'

    def update(self, now, pose, path, hits, clear, frame, scan_time, *, turning=False):
        all_xy = hits['depth'] + hits['scan']
        near = corridor(path, pose, all_xy, .48)
        if turning:
            near = [p for p in near if math.dist(p, pose[:2]) <= .80]
        row = dict(sim_time=now, leg=self.leg, camera_frame=frame, scan_time=scan_time,
                   pose=list(pose), depth_cells=len(hits['depth']), scan_cells=len(hits['scan']),
                   on_path=len(near), clearance=clear)
        self.data['observations'].append(row)
        if self.memory:
            # A side view into a shelf, gaps in LaserScan or elapsed time cannot clear the area.
            occupied = self.planner.intersects(self.check_points, all_xy, margin=.15)
            self.clear_streak = self.clear_streak + 1 if clear.get('clear') and not occupied else 0
            if self.clear_streak >= 3:
                self.event('cleared', now, pose=list(pose), observations=self.clear_streak, **clear)
                self.memory, self.check_points = [], []
                self.clear_streak = 0
        if not path:
            return 'drive'
        if len(near) >= 4:
            row['route_hits'] = near
            if self.hold is None:
                self.hold = dict(start=now, last=now, samples=0, pose=list(pose))
                self.event('brake', now, pose=list(pose), plan_id=len(self.data['plans'])-1,
                           hits=len(near), camera_frame=frame, scan_time=scan_time)
            h = self.hold
            if now-h['last'] > .45:
                h.update(start=now, samples=0)
            h.update(last=now, samples=h['samples']+1)
            if now-h['start'] < 2.2 or h['samples'] < 8:
                return 'brake'
            # Retain the full connected object, including its low overhangs.
            center = np.median(near, axis=0)
            body = [p for p in all_xy if math.dist(p, center) < 1.40]
            if not self.planner.intersects(path, body, margin=.33):
                return 'brake'
            self.memory = body
            self.check_points = near
            self.data['obstacles'] = body
            row['depth'] = hits['depth']
            row['scan'] = hits['scan']
            self.event('blocked', now, pose=list(pose), samples=h['samples'], duration_s=now-h['start'],
                       old_plan_id=len(self.data['plans'])-1, cells=len(body), frame=frame,
                       scan_time=scan_time)
            self.hold = None
            self.rerouting = True
            return 'replan'
        if self.hold:
            if now-self.hold['last'] < .4:
                return 'brake'
            self.event('transient', now, pose=list(pose))
            self.hold = None
        return 'drive'
