"""显式创建带碰撞的静态语义目标；坐标仅供场景构建与评测。"""


def create_semantic_targets(stage, config):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    from sim.dynamic_obstacle import _srgb_to_linear

    targets = config.get("semantic_targets", [])
    for target in targets:
        path = "/World/SemanticTargets/" + target["entity_id"]
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*target["center"]))
        xf.AddScaleOp().Set(Gf.Vec3d(*target["size"]))
        lin = [_srgb_to_linear(c) for c in target["srgb"]]
        cube.CreateDisplayColorAttr([Gf.Vec3f(*lin)])
        mat = UsdShade.Material.Define(stage, path + "_material")
        shader = UsdShade.Shader.Define(stage, path + "_material/surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[c * 0.15 for c in lin]))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[c * 0.85 for c in lin]))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(mat)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return targets
