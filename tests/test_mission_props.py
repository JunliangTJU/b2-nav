"""Rack layout, static map and optional USD tests using CPU only.

PYTHONPATH=.runtime/assets/usd_tools:.runtime/ros/root/usr/lib/python3/dist-packages \
    /usr/bin/python3 -B -m unittest discover -s tests -p test_mission_props.py
"""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import yaml

from sim.warehouse_layout import (create_warehouse_layout, expand_warehouse_props,
                                  rack_deck_heights, write_static_layout_map)


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / '.runtime/assets/Assets/Isaac/4.5'
RACK = dict(id='shelf', center=[4., 5.], length=3.6, width=1.05, height=2.4, yaw_deg=90)
CART = dict(id='cart', category='dolly', asset='/Isaac/Props/Dolly/dolly.usd',
            position=[2., 7., 0.], size_m=[.8, 1.15, .85])
COLOR = [.65, .66, .69]
HAS_NUMPY = find_spec('numpy') is not None


class MissionPropTests(unittest.TestCase):
    def test_expansion_is_independent_and_uses_outer_dimensions(self):
        cfg = dict(warehouse_props=[deepcopy(CART)], racks=[deepcopy(RACK)])
        original = deepcopy(cfg)
        cart, left, right, low, high = expand_warehouse_props(cfg)
        self.assertEqual(cart, CART)
        self.assertEqual([p['id'] for p in (left, right, low, high)],
                         ['shelf_frame_0', 'shelf_frame_1', 'shelf_shelf_0', 'shelf_shelf_1'])
        self.assertAlmostEqual(left['position'][0], 4.)
        self.assertAlmostEqual(left['position'][1] - left['size_m'][0] / 2, 3.2)
        self.assertAlmostEqual(right['position'][1] + right['size_m'][0] / 2, 6.8)
        self.assertAlmostEqual(right['position'][1] - left['position'][1], low['size_m'][0])
        self.assertAlmostEqual(low['size_m'][1], 1.05)
        self.assertAlmostEqual(low['position'][2], .95)
        self.assertLess(low['position'][2] + low['size_m'][2], high['position'][2])
        cart['position'][0] = low['position'][0] = -1
        self.assertEqual(cfg, original)

    def test_horizontal_rack_with_floor_offset(self):
        cfg = dict(scene={'floor_z': -.5}, racks=[dict(RACK, height=3., yaw_deg=0)])
        left, right, low, high = expand_warehouse_props(cfg)
        self.assertEqual(left['position'][1:], [5., -.5])
        self.assertLess(left['position'][0], right['position'][0])
        self.assertAlmostEqual(low['position'][2], .45)
        self.assertAlmostEqual(high['position'][2], 2.8 - .5 - .344891464)
        self.assertAlmostEqual(rack_deck_heights(3., -.5)[1], 2.3)

    def test_bad_racks_do_not_create_duplicate_or_intersecting_parts(self):
        for racks in ([RACK, RACK], [dict(RACK, height=1.)],
                      [dict(RACK, width=0.)], [dict(RACK, yaw_deg=float('nan'))]):
            with self.subTest(racks=racks), self.assertRaises(ValueError):
                expand_warehouse_props(dict(racks=racks))
        with self.assertRaises(ValueError):
            expand_warehouse_props(dict(warehouse_props=[dict(CART, id='shelf_frame_0')], racks=[RACK]))

    @unittest.skipUnless(HAS_NUMPY and find_spec('PIL'), 'Map test requires NumPy and Pillow')
    def test_rack_baked_into_map_matches_explicit_parts(self):
        from PIL import Image

        cfg = dict(racks=[RACK])
        base = ROOT / 'outputs/maps/wh_map.yaml'
        with tempfile.TemporaryDirectory() as folder:
            implicit, explicit = (Path(folder) / f'{name}.yaml' for name in ('implicit', 'explicit'))
            write_static_layout_map(cfg, base, implicit)
            write_static_layout_map({'warehouse_props': expand_warehouse_props(cfg)}, base, explicit)
            self.assertEqual(implicit.with_suffix('.pgm').read_bytes(), explicit.with_suffix('.pgm').read_bytes())
            meta = yaml.safe_load(implicit.read_text())
            x0, y0, _ = meta['origin']
            with Image.open(implicit.parent / meta['image']) as grid:
                def cell(x, y):
                    return grid.getpixel((int((x-x0)/meta['resolution']),
                                          grid.height - 1 - int((y-y0)/meta['resolution'])))

                self.assertEqual([cell(4., y) for y in (3.22, 5., 6.78)], [0, 0, 0])
                self.assertEqual([cell(3., 5.), cell(5., 5.), cell(4., 7.2)], [254, 254, 254])


@unittest.skipUnless(HAS_NUMPY and find_spec('pxr') and ASSETS.is_dir(), 'Requires local USD tools and assets')
class MissionUsdTests(unittest.TestCase):
    def setUp(self):
        from pxr import Usd, UsdGeom

        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.)

    def test_original_meshes_and_load_bearing_faces(self):
        from pxr import Usd, UsdGeom

        records = create_warehouse_layout(self.stage, {'racks': [RACK]}, ASSETS)
        self.assertEqual([r['collision_shapes'] for r in records], [2, 2, 3, 3])
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
        for item, z in zip(records[2:], (1.2259131712, 2.24)):
            mesh = self.stage.GetPrimAtPath(item['prim_path'] + '/Visual/SM_RackShelf_01/Section1')
            actual = cache.ComputeWorldBound(mesh).ComputeAlignedRange().GetMax()[2]
            self.assertAlmostEqual(actual, z, places=5)
            self.assertGreater(item['aabb_max'][2], actual)
        bounds = cache.ComputeWorldBound(self.stage.GetPrimAtPath('/World/WarehouseLayout')).ComputeAlignedRange()
        for actual, expected in zip(bounds.GetSize(), (1.05, 3.6, 2.4)):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_trim_is_local_to_four_brackets_and_preserves_collision(self):
        from pxr import Usd, UsdGeom, UsdShade

        cfg = dict(warehouse_props=[CART, dict(CART, id='other', position=[6., 7., 0.], wheel_trim_srgb=COLOR)])
        original, trimmed = create_warehouse_layout(self.stage, cfg, ASSETS)
        self.assertNotIn('wheel_trim_count', original)
        self.assertEqual(trimmed['wheel_trim_count'], 4)
        self.assertEqual(trimmed['collision_shapes'], original['collision_shapes'])
        for item in (original, trimmed):
            root = self.stage.GetPrimAtPath(item['prim_path'])
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdGeom.Mesh):
                    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                    custom = item is trimmed and 'Swiveling_Wheel' in prim.GetName()
                    self.assertEqual(material.GetPrim().GetName(), 'Material' if custom else 'OmniPBR')
        shader = UsdShade.Shader.Get(self.stage, trimmed['prim_path'] + '/Material/Surface')
        for linear, srgb in zip(shader.GetInput('diffuseColor').Get(), COLOR):
            self.assertAlmostEqual(linear, ((srgb + .055) / 1.055) ** 2.4, places=6)

    def test_bad_trim_or_wrong_model_is_rejected(self):
        for item in (dict(CART, wheel_trim_srgb=[.6, .6, 1.1]),
                     dict(CART, asset='/Isaac/Props/Pallet/pallet.usd', wheel_trim_srgb=COLOR)):
            with self.subTest(item=item), self.assertRaises(ValueError):
                create_warehouse_layout(self.stage, {'warehouse_props': [item]}, ASSETS)


if __name__ == '__main__':
    unittest.main()
