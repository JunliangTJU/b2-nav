"""Single-body, kinematic warehouse forklift for cloned JetBot environments."""
import math
from pathlib import Path


def _spawn_truck(stage, path, source, size):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    if stage.GetPrimAtPath(path):
        raise ValueError(f'Forklift prim already exists at {path}')
    length, width, height = size
    root = UsdGeom.Xform.Define(stage, path)
    mount = UsdGeom.Xform.Define(stage, path + '/Mount')
    truck = UsdGeom.Xform.Define(stage, path + '/Mount/Truck').GetPrim()
    truck.GetReferences().AddReference(str(source))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(
        truck).ComputeAlignedRange()
    if box.IsEmpty() or min(box.GetSize()) <= 0:
        raise ValueError(f'Invalid forklift geometry in {source}')

    # Match ForkliftCrossing. The untransformed asset faces -Y, with Z up.
    w, l, h = box.GetSize()
    mount.AddRotateZOp().Set(90.)
    mount.AddScaleOp().Set(Gf.Vec3f(width / w, length / l, height / h))
    mount.AddTranslateOp(opSuffix='center').Set(-box.GetMidpoint())

    # Share the heavy meshes and original hulls, including the invisible fork box.
    # The independently movable rigid root stays outside the instance.
    for prim in Usd.PrimRange(truck):
        if (prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.ArticulationRootAPI)
                or prim.IsA(UsdPhysics.Joint)):
            raise ValueError(f'Unexpected physics body or joint at {prim.GetPath()}')
    for name in ('S_ForkliftBody', 'S_ForkliftFork/collision_box'):
        prim = stage.GetPrimAtPath(truck.GetPath().AppendPath(name))
        if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI) or not (
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
            raise ValueError(f'Missing active forklift collider {name}')
    truck.SetInstanceable(True)
    root.AddTranslateOp().Set(Gf.Vec3d(0., 0., height / 2))
    root.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)


def make_training_truck(asset_root, prim_path, size):
    """Create the forklift before scene cloning. Size is (length, width, height) in meters.

    The caller registers the returned RigidObject and writes its centered pose in
    world coordinates. Identity rotation points the forks along +X.
    """
    import omni.usd
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.sim import find_matching_prim_paths

    source = Path(asset_root) / 'Isaac/Props/Forklift/forklift.usd'
    if not source.is_file():
        raise FileNotFoundError(source)
    size = tuple(float(v) for v in size)
    if len(size) != 3 or not all(math.isfinite(v) and v > 0 for v in size):
        raise ValueError(f'Invalid forklift dimensions {size}')
    stage = omni.usd.get_context().get_stage()
    parent, name = prim_path.rsplit('/', 1)
    paths = find_matching_prim_paths(parent, stage=stage)
    if not paths:
        raise ValueError(f'No environment matches {parent}')
    for path in paths:
        _spawn_truck(stage, f'{path}/{name}', source, size)
    # Keep the regex for the tensor view. Only env_0 exists before physics replication.
    return RigidObject(RigidObjectCfg(
        prim_path=prim_path, spawn=None,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., size[2] / 2))))
