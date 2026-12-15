# Search in your own room

Start with the generated room in the [Quick start](../README.md#quick-start). Then prepare a local USD scene with a `/World` prim, metres as units, a positive Z up axis, a collision floor at z = 0, collision geometry and lighting. Use a fixed object for evaluation. Leave doors in the desired starting state. The robot has locomotion skills and cannot open doors.

Keep the scene and task file outside version control. The example below assumes `room.usdc` and `box.json` sit next to each other. Replace the example spawn, description and target box with the values for **your** scene.

```json
{
  "asset": "room.usdc",
  "instruction": "Find the red box next to the shelf and walk up to it.",
  "spawn": [0.0, 0.0, 0.0],
  "eval_center_m": [2.5, 0.0, 0.45],
  "eval_half_m": [0.36, 0.36, 0.45],
  "eval_axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
}
```

- `spawn` contains x and y in metres and yaw in degrees. Zero yaw faces +X. Place the robot on a clear floor with space for a full turn.
- `eval_center_m` is the target centre in world coordinates. `eval_half_m` contains **half** its length, width and height.
- Each row of `eval_axes` is a target-local unit axis expressed in world coordinates. The third row is [0, 0, 1]. Use the identity matrix for an axis-aligned box.

With the same API environment as the first run, execute the following from the repository root.

```bash
bash scripts/run.sh --gpu 0 --task /absolute/path/to/box.json --out runs/custom
cat runs/custom/score.json
python scripts/usage.py runs/custom
```

The actor receives the instruction, first-person observations, derived guides and motion feedback. World coordinates and third-person recordings are kept out of the prompts. For scoring, a depth sample from the review frame is projected into the annotated box. A loose box can include background surfaces and affect the score. Use tight boxes. The built-in evaluator assumes stationary targets.
