"""Optional native simulator dependencies and paths."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("ASTRA_ASSET_ROOT", Path.cwd())).expanduser().resolve()
UNITREE = Path(os.environ.get("UNITREE_RL_GYM", ROOT / "unitree_rl_gym")).expanduser().resolve()
G1_SOURCE = UNITREE / "resources/robots/g1_description/g1_12dof.urdf"
G1_USD = ROOT / "assets/g1_native/g1.usd"


def check_assets():
    files = [
        G1_USD,
        G1_USD.parent / "manifest.json",
        G1_SOURCE,
        UNITREE / "deploy/pre_train/g1/motion.pt",
        UNITREE / "deploy/deploy_mujoco/configs/g1.yaml",
        UNITREE / "deploy/deploy_mujoco/deploy_mujoco.py",
    ]
    missing = [str(x) for x in files if not x.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing simulator inputs. See docs/simulator.md\n" + "\n".join(missing)
        )


def configure_runtime():
    os.environ.setdefault("OMNIGIBSON_HEADLESS", "true")
    os.environ.setdefault("OMNIGIBSON_GPU_ID", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import warp

    if not hasattr(warp.types, "array"):
        warp.types.array = warp.array


def boot():
    configure_runtime()
    import omnigibson as og
    from omnigibson.macros import gm

    gm.USE_GPU_DYNAMICS = True
    gm.ENABLE_OBJECT_STATES = False
    gm.ENABLE_TRANSITION_RULES = False
    return og
