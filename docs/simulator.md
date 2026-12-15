# Simulator setup

Use Linux with an NVIDIA RTX GPU and driver supported by [Isaac Sim 5.1](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html). The commands below assume Bash, Git, Conda and a working `nvidia-smi`. Install FFmpeg with the libx264 encoder, for example with `sudo apt-get install ffmpeg` on Ubuntu.

## First installation

If you already run OmniGibson with Isaac Sim 5.1, activate that environment and go to [Quick start](../README.md#quick-start). Otherwise install the simulator outside the harness repository. The following commands use the [upstream installer](https://github.com/StanfordVL/BEHAVIOR-1K/blob/v3.9.4/setup.sh). Review the software and dataset terms during installation. The dataset step can be large.

```bash
git clone --branch v3.9.4 https://github.com/StanfordVL/BEHAVIOR-1K.git
cd BEHAVIOR-1K
./setup.sh --new-env --omnigibson --bddl --dataset
conda activate behavior
export OMNIGIBSON_DATA_PATH="$PWD/datasets"
cd ..
python --version
python -m pip show isaacsim omnigibson torch
```

If your installation asks for license confirmation before launching Kit, follow the [NVIDIA installation instructions](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html). After accepting the terms, set `export OMNI_KIT_ACCEPT_EULA=YES` in the simulation shell if needed. Keep the environment active when you return to [step 1](../README.md#1-clone-and-prepare-g1). The procedural test room does not require a download of a scanned apartment.

### Reference environment

The reference installation used Python 3.11, Isaac Sim 5.1.0.0, [OmniGibson source fe66cc7](https://github.com/StanfordVL/BEHAVIOR-1K/tree/fe66cc74538f7eba3c57255da0ee88e8ce113c87), Torch 2.7.0+cu128, Warp 1.12.0, NumPy 1.26.0, Pillow 11.3.0 and PyYAML 6.0.2. The adapter uses version-sensitive simulator interfaces including contact sensors and articulated-body tensors.

## Robot preparation

`bash scripts/prepare.sh` uses the current Python interpreter by default. Use `export PYTHON=/absolute/path/to/python` for a separate simulator environment.

1. It checks for the simulator packages and the video encoder.
2. It checks out [Unitree RL Gym at 276801e](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b). The controller reads the G1 URDF, mesh files, the deployment configuration, PD and orientation helpers, and `deploy/pre_train/g1/motion.pt` from this checkout. Use trusted files only.
3. It starts OmniGibson to import the G1 robot. It flattens the USD physics layer with `usd-core==25.5.1` in a separate virtual environment. The resulting files are `assets/g1_native/g1.usd` and `assets/g1_native/manifest.json`.

To reuse local assets, set the following variables in the same shell before running the preparation script. Omit any optional variables you do not use.

| Environment variable | Meaning |
| --- | --- |
| `UNITREE_RL_GYM` | Absolute path to a clean checkout at the pinned revision. Default is `$ASTRA_ASSET_ROOT/unitree_rl_gym`. |
| `ASTRA_ASSET_ROOT` | Directory containing `assets/`. Defaults to the repository root for the shell scripts. |
| `USD_PYTHON` | Optional Python interpreter with `pxr.Usd` and `pxr.UsdPhysics` installed. |
| `OMNIGIBSON_GPU_ID` | GPU for robot conversion. Pass the same ID as `--gpu` in the search command. |
| `ASTRA_API_ENV` | Optional path to a private file of `NAME=value` settings. Exported environment variables take priority. |
| `ASTRA_SKILL_CALIBRATION` | Optional local JSON with an `actor_summary` mapping skill names to measured motion summaries. Relevant entries are sent to the model. Omit it to use the configured skill limits without recorded calibration. |

## Live search options

Run `bash scripts/run.sh --help` from the checkout. The script sets the default model ID to `gpt-6.3-astra`. The server must return that identifier for both policy and review requests. The default protocol is Responses. Set `ASTRA_API_STYLE=chat_completions` for a compatible chat service. Use a base URL without credentials, query strings or the operation suffix. Only use credentials supplied for your own endpoint.

```bash
bash scripts/run.sh --gpu 0 --out runs/short --max-actions 5 --wall-seconds 480
```

The short budget exercises the same model and simulator. It can expire before arrival. Use `--review single` for current-image-only review, `--review route` to include earlier views, or the default `--review route_final` for route review plus the eligible final-move check.

## Troubleshooting

- **Missing packages** — check the active Python with `python -c 'import sys; print(sys.executable)'`. The pip requirements install the harness dependencies. The simulator has its own installer.
- **Missing robot files** — check the asset roots and repeat `bash scripts/prepare.sh`. If conversion was interrupted, choose a new empty `ASTRA_ASSET_ROOT` to preserve the previous files.
- **Model unavailable** — check the API base URL, model access, multi-image support and JSON-schema support. The harness rejects incomplete replies and model substitutions.
- **Slow first start** — shader compilation and hardware checks happen before the search. Inspect `runs/first/search/events.jsonl` for progress after the room loads.
- **Result interpretation** — `COMPLETE` means the process finished. Inspect `score.json` to determine whether G1 reached the correct target. `python scripts/usage.py runs/first` sums reported tokens and counts missing receipts. Cached input is already part of input tokens.
