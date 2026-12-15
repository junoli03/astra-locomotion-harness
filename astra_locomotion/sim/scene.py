"""Construct a public test room or load a self-contained USD scene."""

import json
import math
from pathlib import Path


def task(path=None):
    if path is None:
        return dict(
            instruction="Find the red box and walk up to it.",
            spawn=[0.0, 0.0, 0.0],
            asset=None,
            eval_center_m=[2.5, 0.0, 0.45],
            eval_half_m=[0.36, 0.36, 0.45],
            eval_axes=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        )
    path = Path(path).expanduser().resolve()
    value = json.loads(path.read_text())
    if not isinstance(value.get("instruction"), str) or not value["instruction"].strip():
        raise ValueError("Expected a nonempty instruction")

    def triple(row):
        if (
            not isinstance(row, list)
            or len(row) != 3
            or not all(type(v) in (float, int) and math.isfinite(v) for v in row)
        ):
            raise ValueError("Expected three finite numbers")

    for name in ("spawn", "eval_center_m", "eval_half_m"):
        triple(value[name])
    if min(value["eval_half_m"]) <= 0:
        raise ValueError("Expected positive target half extents")
    axes = value["eval_axes"]
    if len(axes) != 3:
        raise ValueError("Expected three box axes")
    for i, a in enumerate(axes):
        triple(a)
        for j, b in enumerate(axes[: i + 1]):
            if abs(sum(x * y for x, y in zip(a, b)) - float(i == j)) > 1e-5:
                raise ValueError("Expected orthonormal target axes")
    if axes[2] != [0, 0, 1]:
        raise ValueError("Use upright boxes with a positive Z axis")
    asset = (path.parent / value["asset"]).resolve()
    if not asset.is_file() or asset.suffix.lower() not in {".usd", ".usdc", ".usda"}:
        raise ValueError("Expected a local USD file")
    value["asset"] = str(asset)
    return value


def load_world(asset):
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    base = "/World/HarnessScene"
    root = UsdGeom.Xform.Define(stage, base).GetPrim()
    if asset:
        if not root.GetReferences().AddReference(str(asset), "/World"):
            raise RuntimeError("Failed to load /World from USD")
        for prim in list(stage.Traverse()):
            if str(prim.GetPath()).startswith(base + "/") and prim.IsA(UsdPhysics.Scene):
                prim.SetActive(False)
        if not root.GetChildren():
            raise ValueError("The supplied /World has no children")
        return

    def cube(name, center, dimensions, color):
        obj = UsdGeom.Cube.Define(stage, base + "/" + name)
        obj.CreateSizeAttr(1.0)
        obj.AddTranslateOp().Set(Gf.Vec3d(*center))
        obj.AddScaleOp().Set(Gf.Vec3f(*dimensions))
        obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim())

    cube("Floor", (0, 0, -0.08), (9, 7, 0.16), (0.35, 0.32, 0.28))
    for i, sign in enumerate((-1, 1)):
        cube(f"End{i}", (sign * 4.45, 0, 1.5), (0.1, 7, 3), (0.87, 0.82, 0.72))
        cube(f"Side{i}", (0, sign * 3.45, 1.5), (9, 0.1, 3), (0.56, 0.65, 0.68))
    cube("RedBox", (2.5, 0, 0.45), (0.72, 0.72, 0.90), (0.81, 0.018, 0.012))
    cube("BlueBox", (-2, 1, 0.38), (0.92, 0.84, 0.76), (0.02, 0.15, 0.70))
    cube("Shelf", (1, -2.6, 0.66), (1.45, 0.46, 1.32), (0.55, 0.29, 0.12))
    lamp = UsdLux.DomeLight.Define(stage, base + "/Sky")
    lamp.CreateIntensityAttr(500.0)
    light = UsdLux.SphereLight.Define(stage, base + "/Lamp")
    light.CreateRadiusAttr(0.3)
    light.CreateIntensityAttr(2400.0)
    light.AddTranslateOp().Set(Gf.Vec3d(0, 0, 2.9))
