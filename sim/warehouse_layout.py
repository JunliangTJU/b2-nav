"""Assemble static, collidable warehouse props from local USD assets.

Scene labels/poses are construction metadata, never perception output.
"""
from copy import deepcopy
import math
from pathlib import Path


_RACK_ASSETS = '/Isaac/Environments/Simple_Warehouse/Props/'
# Measured in the original 4 m bay. The deck (Section1) lies below the beam lips.
_FRAME_WIDTH = .126888215
_SHELF_DEPTH = 1.076775374
_SHELF_HEIGHT = .370299045
_DECK_OFFSET = .344891464


def rack_deck_heights(height, floor_z=0.):
    """World Z of the two load-bearing deck surfaces, excluding the raised side rails."""
    scale = height / 3.
    return floor_z + .95 + _DECK_OFFSET * scale, floor_z + 2.8 * scale


def expand_warehouse_props(config):
    """Return independent prop records for both USD construction and occupancy baking.

    Each rack's length includes the end frames. The local X axis runs along the
    shelves, and the supplied XY center and yaw place the entire assembly.
    """
    props = deepcopy(config.get('warehouse_props', []))
    if not config.get('racks'):
        return props
    used = {item['id'] for item in props}
    floor = config.get('scene', {}).get('floor_z', 0.)
    for rack in config.get('racks', []):
        key = rack['id']
        x, y = rack['center']
        length, width, height = rack['length'], rack['width'], rack['height']
        yaw = rack.get('yaw_deg', 0.)
        if not (all(math.isfinite(v) for v in (x, y, yaw, length, width, height, floor))
                and min(length, width, height) > 0):
            raise ValueError(f'{key}: invalid rack dimensions or pose')
        angle = math.radians(yaw)
        # Frame centers align with the shelf ends, as in warehouse_multiple_shelves.usd.
        span = length * 4. / (4. + _FRAME_WIDTH)
        thickness = _SHELF_HEIGHT * height / 3.
        levels = [z - _DECK_OFFSET * height / 3. for z in rack_deck_heights(height, floor)]
        if levels[1] <= levels[0] + thickness:
            raise ValueError(f'{key}: rack is too short for two shelves')
        parts = []
        for i, offset in enumerate((-span / 2, span / 2)):
            parts.append(dict(id=f'{key}_frame_{i}', category='rack', yaw_deg=yaw,
                              asset=_RACK_ASSETS + 'SM_RackFrame_03.usd',
                              position=[x + offset * math.cos(angle), y + offset * math.sin(angle), floor],
                              size_m=[length - span, width / _SHELF_DEPTH, height]))
        for i, z in enumerate(levels):
            parts.append(dict(id=f'{key}_shelf_{i}', category='rack', yaw_deg=yaw,
                              asset=_RACK_ASSETS + 'SM_RackShelf_01.usd',
                              position=[x, y, z], size_m=[span, width, thickness]))
        for part in parts:
            if part['id'] in used:
                raise ValueError(f"Duplicate warehouse prop ID {part['id']}")
            used.add(part['id'])
            props.append(part)
    return props


def create_warehouse_layout(stage, config, asset_root):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    root = '/World/WarehouseLayout'
    if stage.GetPrimAtPath(root):
        stage.RemovePrim(root)
    UsdGeom.Xform.Define(stage, root)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'], useExtentsHint=False)
    records = []

    def material(path, color):
        from sim.dynamic_obstacle import _srgb_to_linear
        mat = UsdShade.Material.Define(stage, path + '/Material')
        shader = UsdShade.Shader.Define(stage, path + '/Material/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[_srgb_to_linear(c) for c in color]))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.75)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        return mat

    for item in expand_warehouse_props(config):
        path = root + '/' + item['id']
        outer = UsdGeom.Xform.Define(stage, path)
        visual = UsdGeom.Xform.Define(stage, path + '/Visual')
        if 'asset' in item:
            source = Path(asset_root) / item['asset'].lstrip('/')
            if not source.is_file():
                raise FileNotFoundError(source)
            visual.GetPrim().GetReferences().AddReference(str(source))
        else:
            cube = UsdGeom.Cube.Define(stage, path + '/Visual/Body')
            cube.CreateSizeAttr(1)
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material(path, item.get('color', [0.55, 0.37, 0.18])))
        cache.Clear()
        bounds = cache.ComputeWorldBound(visual.GetPrim()).ComputeAlignedRange()
        size = list(bounds.GetSize()); lo = list(bounds.GetMin()); hi = list(bounds.GetMax())
        if bounds.IsEmpty() or min(size) <= 0 or not all(math.isfinite(s) for s in size):
            raise ValueError(f'{item["id"]}: invalid source bounds {size}')
        desired = item['size_m']
        # Explicit normalization handles asset units, origin offsets and original root transforms.
        xf = UsdGeom.Xformable(outer.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*item['position']))
        xf.AddRotateZOp().Set(float(item.get('yaw_deg', 0)))
        xf.AddScaleOp().Set(Gf.Vec3d(*[d/s for d, s in zip(desired, size)]))
        xf.AddTranslateOp(opSuffix='center_asset').Set(Gf.Vec3d(-(lo[0]+hi[0])/2, -(lo[1]+hi[1])/2, -lo[2]))
        if 'wheel_trim_srgb' in item:
            color = item['wheel_trim_srgb']
            if not (isinstance(color, (list, tuple)) and len(color) == 3 and
                    all(type(c) in (int, float) and 0 <= c <= 1 for c in color)):
                raise ValueError(f'{path}: wheel_trim_srgb must have three values in [0, 1]')
            # Bind only to the four swivel brackets, leaving tires and the blue body intact.
            names = {f'FOF_Shelf_Cart_B_Swiveling_Wheel{i}_LOD0' for i in range(1, 5)}
            brackets = [p for p in Usd.PrimRange(visual.GetPrim())
                        if p.IsA(UsdGeom.Mesh) and p.GetName() in names]
            if len(brackets) != 4 or {p.GetName() for p in brackets} != names:
                raise ValueError(f'{path}: expected four dolly wheel brackets, found {len(brackets)}')
            trim = material(path, color)
            for bracket in brackets:
                UsdShade.MaterialBindingAPI.Apply(bracket).Bind(trim)
        mesh_count = 0
        for prim in Usd.PrimRange(visual.GetPrim()):
            if prim.IsA(UsdPhysics.Joint):
                prim.SetActive(False)
                continue
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube):
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                if prim.IsA(UsdGeom.Mesh):
                    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('none')
                mesh_count += 1
        cache.Clear()
        b = cache.ComputeWorldBound(outer.GetPrim()).ComputeAlignedRange()
        records.append({'id': item['id'], 'category': item['category'], 'prim_path': path,
                        'asset': item.get('asset'), 'aabb_min': list(b.GetMin()),
                        'aabb_max': list(b.GetMax()), 'collision_shapes': mesh_count})
        if 'wheel_trim_srgb' in item:
            records[-1]['wheel_trim_count'] = len(brackets)
    # Flat markings carry no collision and cannot become artificial obstacles.
    for index, mark in enumerate(config.get('floor_markings', [])):
        path = root + f'/Markings/line_{index:03d}'
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1)
        xf = UsdGeom.Xformable(cube.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*mark['center']))
        xf.AddScaleOp().Set(Gf.Vec3d(*mark['size']))
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material(path, mark.get('color', [1.0, 0.65, 0.04])))
    return records


def write_static_layout_map(config, base_map_path, output_yaml):
    """Bake conservative, unlabelled footprints from the scene layout (not SLAM)."""
    import numpy as np
    import yaml
    from PIL import Image
    base_map_path, output_yaml = Path(base_map_path), Path(output_yaml)
    base = yaml.safe_load(base_map_path.read_text())
    grid = np.array(Image.open(base_map_path.parent/base['image']).convert('L'))
    # wh_map uses 205 for unobserved cells. Its threshold otherwise lets
    # NavFn and the static ray caster travel outside the measured warehouse.
    if config.get("scene", {}).get("unknown_as_obstacle"):
        if base.get("negate", 0):
            raise ValueError("Expected an unnegated warehouse PGM")
        grid[grid == 205] = 0
    resolution = base['resolution']; ox, oy, yaw = base['origin']
    if yaw != 0:
        raise ValueError('layout map requires origin yaw=0')
    h, w = grid.shape
    for item in expand_warehouse_props(config):
        sx, sy = item['size_m'][:2]; a = math.radians(item.get('yaw_deg', 0))
        hx = (abs(sx*math.cos(a))+abs(sy*math.sin(a)))/2
        hy = (abs(sx*math.sin(a))+abs(sy*math.cos(a)))/2
        x,y = item['position'][:2]
        left=max(0,math.floor((x-hx-ox)/resolution));right=min(w,math.ceil((x+hx-ox)/resolution)+1)
        top=max(0,h-math.ceil((y+hy-oy)/resolution)-1);bottom=min(h,h-math.floor((y-hy-oy)/resolution))
        grid[top:bottom,left:right]=0
    output_yaml.parent.mkdir(parents=True,exist_ok=True)
    image=output_yaml.with_suffix('.pgm');Image.fromarray(grid).save(image)
    base['image']=image.name;output_yaml.write_text(yaml.safe_dump(base,sort_keys=False))
