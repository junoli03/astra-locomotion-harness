# Astra Locomotion Harness

[简体中文](README.zh-CN.md) · [Simulator setup](docs/simulator.md) · [Custom scenes](docs/scenes.md)

Give a simulated Unitree G1 a task such as **“Find the red box and walk up to it.”** G1 takes a full look around, then Astra chooses each navigation skill from first-person observations. An independent review checks the current view and, when needed, earlier views of the route.

## Quick start

Run one **live search** in Isaac Sim. The default room is generated on startup and contains a red box, a blue box and a shelf. The run uses a real model endpoint and can incur API charges.

You need Linux, an NVIDIA RTX GPU, FFmpeg with libx264, a Python 3.11 environment with **Isaac Sim 5.1 and OmniGibson**, and access to a multimodal `gpt-6.3-astra` endpoint. Model access is separate. If you need the simulation environment, follow [the installation steps](docs/simulator.md) first.

### 1. Clone and prepare G1

Activate your simulator environment, then run these commands from a terminal. The preparation script checks the environment, fetches a pinned [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym) checkout and converts its G1 URDF to USD. It reuses existing generated assets on subsequent runs.

```bash
git clone https://github.com/junoli03/astra-locomotion-harness.git
cd astra-locomotion-harness
python -m pip install -r requirements.txt
export OMNIGIBSON_GPU_ID=0
bash scripts/prepare.sh
```

Wait for `G1 assets ready.` If you have several GPUs, choose the index before preparing the robot and use the same index below.

### 2. Connect Astra

In the same Bash session, enter your provider's API base URL, including the version prefix such as `/v1`. The client appends `/responses`. The key is read without echoing it or putting it in your command history.

```bash
read -r -p 'Astra API base URL > ' ASTRA_BASE_URL
read -r -s -p 'Astra API key > ' ASTRA_API_KEY
printf '\n'
export ASTRA_BASE_URL ASTRA_API_KEY
```

The endpoint must accept multiple images and strict JSON schemas and return the configured model identifier. A standard account with a different model cannot substitute for Astra access.

### 3. Start the robot

```bash
bash scripts/run.sh --gpu "$OMNIGIBSON_GPU_ID" --out runs/first
```

The first launch can take several minutes. Wait for the chest camera calibration, the eight-view sweep and the first decision. G1 starts with a 32-decision budget and a 1,350-second episode deadline. To run again, choose a fresh output directory.

### 4. Inspect the result

```bash
cat runs/first/score.json
python scripts/usage.py runs/first
ffplay runs/first/videos/ego.mp4
```

| File under `runs/first/` | What to inspect |
| --- | --- |
| `videos/ego.mp4` | Chest camera, 640 × 480 at 20 fps |
| `videos/observer.mp4` | External view of the robot |
| `search/events.jsonl` | Decisions, motion feedback, reference frames and final verdict |
| `search/result.json` | Actual timing, path length, contacts and model calls |
| `score.json` | Terminal reason, measured gap and independent pass flag |

Use a local player for the MP4 files if the simulation server is headless. A completed process can still report `passed: false`. The evaluator checks the reviewed box against visible target pixels, box IoU ≥ 0.30 and a horizontal gap ≤ 1 m. Follow [the scene guide](docs/scenes.md) to supply a different USD environment and instruction.

## How the search works

The default policy uses `route_final`. After the fixed sweep, Astra builds a local layout, selects actions and receives execution feedback. The harness tracks repeated contacts and checks proposed motion. The G1 walking policy outputs 12 joint targets at 50 Hz. PD control and PhysX step at 500 Hz.

The final reviewer receives the current RGB frame and up to four sweep frames and eight travel frames. Only the current view can establish identity and proximity. Earlier views can resolve references such as which room the robot entered. A completed final move can trigger one extra stationary review when the action budget runs out. Depth is used for bounded approach checks. The external camera and evaluation geometry stay outside the model inputs.

| Component | Source |
| --- | --- |
| Entry point and policy defaults | [harness.py](astra_locomotion/harness.py) |
| Survey, place memory, motion checks and review | [spatial](astra_locomotion/spatial/) |
| Actuation, feedback and recovery | [shared skills](justastra/v02/) |
| Simulator, cameras and evaluator | [sim](astra_locomotion/sim/) |

## Privacy and license

Live runs send first-person images, the instruction and selected history to your configured endpoint. Run folders can contain images, response bodies and local metadata. Keep them private. This repository contains source, prompts, tests and a procedural room. Private scans, recordings, service credentials, third-party assets and model weights are excluded.

The project code is available under the [MIT License](LICENSE). External software, assets and services retain their own terms. This release targets simulation only.
