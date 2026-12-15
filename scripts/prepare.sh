#!/usr/bin/env bash
# Prepare local G1 inputs. Run with the OmniGibson environment activated.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-python}"
export ASTRA_ASSET_ROOT="${ASTRA_ASSET_ROOT:-$PWD}"
export UNITREE_RL_GYM="${UNITREE_RL_GYM:-$ASTRA_ASSET_ROOT/unitree_rl_gym}"
export OMNIGIBSON_GPU_ID="${OMNIGIBSON_GPU_ID:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1
rev=276801e46c5d433564f24658bac64f254b7d2d4b
command -v ffmpeg >/dev/null || { echo "Install FFmpeg with libx264 first." >&2; exit 1; }
ffmpeg -hide_banner -encoders 2>/dev/null | grep ' libx264 ' >/dev/null || {
    echo "The installed FFmpeg lacks libx264." >&2; exit 1;
}
"$py" - <<'PY'
import importlib.util
import sys
if sys.version_info[:2] != (3, 11):
    raise SystemExit("Activate the Python 3.11 Isaac Sim 5.1 environment.")
missing = [name for name in ("numpy", "PIL", "yaml", "torch", "warp", "isaacsim", "omnigibson")
           if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit("Missing dependencies: " + ", ".join(missing) + ". See docs/simulator.md")
PY

if [[ ! -e "$UNITREE_RL_GYM" ]]; then
    mkdir -p "$(dirname "$UNITREE_RL_GYM")"
    git clone --no-checkout https://github.com/unitreerobotics/unitree_rl_gym.git "$UNITREE_RL_GYM"
    git -C "$UNITREE_RL_GYM" checkout --detach "$rev"
fi
if [[ "$(git -C "$UNITREE_RL_GYM" rev-parse HEAD)" != "$rev" ]]; then
    echo "Expected the Unitree RL Gym revision $rev. Choose a new UNITREE_RL_GYM directory." >&2
    exit 1
fi
git -C "$UNITREE_RL_GYM" diff --quiet HEAD -- deploy resources/robots/g1_description || {
    echo "Modified Unitree files. Point UNITREE_RL_GYM to a clean checkout." >&2; exit 1;
}
if [[ ! -f "$ASTRA_ASSET_ROOT/assets/g1_native/g1.usd" ]]; then
    if [[ ! -f "$ASTRA_ASSET_ROOT/assets/g1/configuration/g1_physics.usd" ]]; then
        "$py" -B -u -m astra_locomotion.sim.prepare_robot
    fi
    usd="${USD_PYTHON:-}"
    if [[ -z "$usd" ]]; then
        envdir="$ASTRA_ASSET_ROOT/.venv-usd"
        "$py" -m venv "$envdir"
        usd="$envdir/bin/python"
        "$usd" -m pip install 'usd-core==25.5.1'
    fi
    "$usd" -B -m astra_locomotion.sim.normalize_robot_asset
fi
"$py" -B -c 'from astra_locomotion.sim.runtime import check_assets; check_assets()'
echo "G1 assets ready."
