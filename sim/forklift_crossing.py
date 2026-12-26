"""Single-pass warehouse crossing. The simulator owns the timing and evaluation."""
import math
from pathlib import Path

from sim.dynamic_obstacle import KinematicObstacle


def footprint_gap(robot, pose, length, width, radius=.10):
    """Signed distance from the JetBot disk to the oriented truck envelope, including forks."""
    dx, dy = robot[0] - pose[0], robot[1] - pose[1]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    a = abs(c*dx+s*dy) - length*.5
    b = abs(c*dy-s*dx) - width*.5
    return math.hypot(max(a, 0.), max(b, 0.)) + min(max(a, b), 0.) - radius


class ForkliftCrossing(KinematicObstacle):
    def __init__(self, config, asset_root, floor_z):
        self.source = Path(asset_root) / config['asset'].lstrip('/')
        if not self.source.is_file():
            raise FileNotFoundError(self.source)
        self.start_time = None
        self.step = config['trigger_step']
        self.data = dict(trigger_step=self.step, start_time=None, contact_reports=0,
                         finished_crossing=False, min_clearance_m=None, robot_radius_m=.10,
                         clearance_method='JetBot disk to oriented forklift envelope incl. forks',
                         sample_columns=['elapsed_s','robot_x','robot_y','robot_yaw','truck_x','truck_y',
                                         'clearance_m','command_m_s','command_rad_s'], samples=[])
        super().__init__('/World/DynamicObstacles/CrossingForklift', config['size'],
                         config['waypoints'], config['speed_mps'], floor_z,
                         initial_delay_s=config['initial_delay_s'], loop=False)
        from omni.physx import get_physx_simulation_interface
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._contacts)

    def _make_prim(self, st, path, xy, color):
        from pxr import UsdGeom, UsdPhysics, PhysxSchema, Usd, Gf
        root = UsdGeom.Xform.Define(st, path)
        root.AddTranslateOp()
        root.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
        local = UsdGeom.Xform.Define(st, path+'/Mount')
        asset = UsdGeom.Xform.Define(st, path+'/Mount/Truck').GetPrim()
        asset.GetReferences().AddReference(str(self.source))
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','render']).ComputeWorldBound(asset).ComputeAlignedRange()
        if box.IsEmpty() or min(box.GetSize()) <= 0:
            raise ValueError('Invalid forklift geometry')
        # The USD's forks point toward local -Y. Route yaw follows +X.
        w,l,h = box.GetSize()
        local.AddRotateZOp().Set(90.)
        local.AddScaleOp().Set(Gf.Vec3f(self.size[1]/w, self.size[0]/l, self.size[2]/h))
        local.AddTranslateOp(opSuffix='center').Set(-box.GetMidpoint())
        colliders = [str(p.GetPath()) for p in Usd.PrimRange(asset)
                     if p.HasAPI(UsdPhysics.CollisionAPI) and
                     UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
        if not colliders:
            raise RuntimeError('Missing forklift colliders')
        self.data['collision_shapes'] = colliders
        prim = root.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        return prim

    def _contacts(self, headers, data):
        from pxr import PhysicsSchemaTools
        for header in headers:
            paths = [str(PhysicsSchemaTools.intToSdfPath(i)) for i in (header.actor0,header.actor1)]
            if self.prim_path in paths and any(p.startswith('/World/Robot/') or p == '/World/Robot' for p in paths):
                self.data['contact_reports'] += 1
                self.data.setdefault('first_contact_elapsed_s', self._t_applied)

    def close(self):
        self.subscription = None

    def trigger(self, step, now):
        if step == self.step and self.start_time is None:
            self.start_time = self.data['start_time'] = now
            self.data['end_time'] = now + self.total_T
            print(f'[crossing] Step {step} started at {now:.3f}s. Truck moves after {self.delay:.2f}s', flush=True)

    def advance(self, now):
        if self.start_time is not None:
            self.update(min(now-self.start_time, self.total_T))

    def observe(self, now, robot, command):
        if self.start_time is None:
            return
        elapsed = now-self.start_time
        gap = footprint_gap(robot, self.last_pose, *self.size[:2])
        d = self.data
        d['samples'].append([elapsed, *robot, *self.last_pose[:2], gap, *command])
        if d['min_clearance_m'] is None or gap < d['min_clearance_m']:
            d.update(min_clearance_m=gap, closest_elapsed_s=elapsed)
        if elapsed >= self.total_T and not d['finished_crossing']:
            d['finished_crossing'] = True
            print(f"[crossing] Completed. Minimum envelope gap {d['min_clearance_m']:.3f} m, "
                  f"contact reports {d['contact_reports']}", flush=True)

    def passed(self):
        return (self.data['finished_crossing'] and not self.data['contact_reports']
                and self.data['min_clearance_m'] > 0)
