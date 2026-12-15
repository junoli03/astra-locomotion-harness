from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET

from astra_locomotion.sim.runtime import G1_SOURCE, ROOT, boot

G1_USD = ROOT / "assets/g1/g1.usd"


def main():
    if G1_USD.exists():
        raise SystemExit(f"Robot already exists: {G1_USD}")
    G1_USD.parent.mkdir(parents=True, exist_ok=True)
    from .runtime import configure_runtime

    configure_runtime()
    tree = ET.parse(G1_SOURCE)
    for mesh in tree.iter("mesh"):
        filename = mesh.get("filename")
        if filename.startswith("package://"):
            filename = filename.split("/", 3)[-1]
        mesh.set("filename", str((G1_SOURCE.parent / filename).resolve()))
    converted = G1_USD.parent / "g1.urdf"
    tree.write(converted, encoding="unicode", xml_declaration=True)
    print("Starting OmniGibson import", flush=True)
    og = boot()
    print("Launching OmniGibson", flush=True)
    og.launch()
    print("OmniGibson ready for URDF conversion", flush=True)
    import omnigibson.lazy as lazy
    from omnigibson.utils.asset_conversion_utils import _create_urdf_import_config

    try:
        config = _create_urdf_import_config(merge_fixed_joints=True, import_inertia_tensor=True)
        config.set_create_physics_scene(False)
        result = lazy.omni.kit.commands.execute(
            "URDFParseAndImportFile",
            urdf_path=str(converted),
            import_config=config,
            dest_path=str(G1_USD),
        )
        if not G1_USD.is_file():
            raise RuntimeError(f"URDF conversion failed: {result}")
        stage = lazy.pxr.Usd.Stage.Open(str(G1_USD))
        records = []
        for prim in stage.Traverse():
            if prim.IsA(lazy.pxr.UsdPhysics.RevoluteJoint):
                records.append({"path": str(prim.GetPath()), "type": prim.GetTypeName()})
        manifest = {
            "source_urdf": str(G1_SOURCE),
            "source_sha256": hashlib.sha256(G1_SOURCE.read_bytes()).hexdigest(),
            "generated_usd": str(G1_USD),
            "import": str(result),
            "joints": records,
            "merge_fixed_joints": True,
            "fix_base": False,
            "import_inertia_tensor": True,
            "drive": "none; explicit PD torque",
            "self_collision": False,
        }
        (ROOT / "assets/robot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest), flush=True)
    finally:
        og.shutdown()


if __name__ == "__main__":
    main()
