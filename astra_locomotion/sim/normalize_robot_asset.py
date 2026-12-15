from __future__ import annotations

import hashlib
import json

from astra_locomotion.sim.runtime import G1_USD, ROOT


def main():
    # Use a separate environment with usd-core for a headless USD conversion.
    from pxr import Usd, UsdPhysics

    source = ROOT / "assets/g1/configuration/g1_physics.usd"
    if G1_USD.exists():
        raise SystemExit(f"Already exists: {G1_USD}")
    stage = Usd.Stage.Open(str(source))
    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    while True:
        instances = [prim for prim in stage.Traverse() if prim.IsInstanceable()]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)
    flattened = Usd.Stage.Open(stage.Flatten())
    root = flattened.GetPrimAtPath("/g1_12dof")
    flattened.SetDefaultPrim(root)
    bodies = {}
    for prim in root.GetChildren():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        colliders = [
            str(child.GetPath())
            for child in Usd.PrimRange(prim)
            if child.HasAPI(UsdPhysics.CollisionAPI)
        ]
        bodies[prim.GetName()] = {
            "mass_kg": UsdPhysics.MassAPI(prim).GetMassAttr().Get(),
            "colliders": colliders,
        }
    if not any(body["colliders"] for body in bodies.values()):
        raise RuntimeError("No collision geometry in imported physics layer")
    G1_USD.parent.mkdir(parents=True, exist_ok=True)
    flattened.Export(str(G1_USD))
    manifest = {
        "source_physics_layer": str(source),
        "normalized_usd": str(G1_USD),
        "normalization": "flatten complete physics layer and expand instances; preserve imported inertial properties",
        "sha256": hashlib.sha256(G1_USD.read_bytes()).hexdigest(),
        "total_mass_kg": sum(body["mass_kg"] for body in bodies.values()),
        "bodies": bodies,
    }
    (G1_USD.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "total_mass_kg": manifest["total_mass_kg"],
                "bodies": len(bodies),
                "collision_shapes": sum(len(body["colliders"]) for body in bodies.values()),
            }
        )
    )


if __name__ == "__main__":
    main()
