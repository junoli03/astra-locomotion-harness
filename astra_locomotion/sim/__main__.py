"""Isaac Sim entry point. Explicitly select a sensor test or an API-backed task."""

import argparse
import json
import os
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

from .runtime import G1_USD, UNITREE, boot, check_assets, configure_runtime
from .scene import task


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--preflight",
        action="store_true",
        help="Stand, record the opening sweep and exit without calling a model",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Send ego images to the configured model and perform a search",
    )
    p.add_argument(
        "--task",
        type=Path,
        help="Optional local scene and task JSON. Defaults to a procedural room.",
    )
    p.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-actions", type=int, default=32)
    p.add_argument("--wall-seconds", type=int, default=1350)
    p.add_argument(
        "--review",
        choices=["single", "route", "route_final"],
        default=os.environ.get("ASTRA_FINISH_REVIEW", "route_final"),
    )
    return p


def run(og, spec, api, cfg, out):
    from astra_locomotion.harness import build
    from astra_locomotion.spatial.self_depth import CalibratedCamera
    from justastra.harness.record import Recorder, file_hash, save

    from .scoring import Offline
    from .world import IO, ScanWorld, Sensor

    world = ScanWorld(og, spec["spawn"], spec["asset"], out)
    setup = world.reset(spec["spawn"])
    if not setup["stable"] or setup["contacts"]:
        raise RuntimeError(f"Check initial pose and floor before starting. {setup}")
    snapshot = world.snapshot()
    with ExitStack() as resources:

        def record(name):
            r = Recorder(out / name)
            resources.callback(r.close)
            return r

        rec, external = record("search"), record("external")
        native = IO(world, snapshot, rec, external)
        io = Sensor(native, cfg)
        resources.callback(io.log.close)
        resources.callback(io.zero)
        save(
            out / "setup.json",
            dict(
                physics=world.physics,
                standing=setup,
                camera=native.camera,
                asset_sha256=file_hash(Path(spec["asset"])) if spec["asset"] else None,
                robot_sha256=file_hash(G1_USD),
                motion_sha256=file_hash(UNITREE / "deploy/pre_train/g1/motion.pt"),
            ),
        )
        rec.event(
            "configuration",
            0,
            version=cfg["version"],
            model=None if api is None else api.model,
            review_at_action_limit=cfg.get("review_at_action_limit", False),
            observer_input=False,
        )
        if api is None:
            from astra_locomotion.spatial.sweep import sweep

            result = sweep(io, cfg, time.monotonic() + 240)
            save(
                out / "probe.json",
                dict(sweep=result, counts=native.native_counts(), tilt=io.peak_tilt),
            )
            if result["status"] != "complete":
                raise RuntimeError("Incomplete camera sweep: " + result["status"])
            print(
                "Preflight complete.", len(result["frames"]), "sectors. No model calls.", flush=True
            )
        else:
            io.confirmation_camera = CalibratedCamera(world.cameras, cfg)
            evaluator = Offline(world, spec, out)
            episode = build(api, io, evaluator, spec["instruction"], cfg)
            (out / "policy_prompt.txt").write_text(episode.prompt)
            episode.run()
            result = json.loads((out / "search/result.json").read_text())
            save(
                out / "score.json",
                dict(
                    terminal=result["terminal"],
                    passed=result["task_success"],
                    target_checks=evaluator.detail,
                    final_gap_m=result["terminal_gap_m"],
                ),
            )
            save(out / "locomotion.json", native.native_counts())
            print("Task result", result["terminal"], "passed", result["task_success"], flush=True)
    (out / "videos").mkdir()
    for sub, tag in [("search", "ego"), ("external", "observer")]:
        shutil.move(out / sub / "ego.mp4", out / "videos" / (tag + ".mp4"))


def main():
    args = parser().parse_args()
    if args.gpu < 0:
        raise SystemExit("Use a nonnegative GPU index")
    os.umask(0o077)
    os.environ["OMNIGIBSON_GPU_ID"] = str(args.gpu)
    spec = task(args.task)
    out = args.out.expanduser().resolve()
    if out.exists():
        raise SystemExit("Choose a new output directory")
    from astra_locomotion.harness import configuration, live_api
    from justastra.harness.record import save

    api = live_api() if args.live else None
    cfg = configuration(
        review=args.review, max_actions=args.max_actions, wall_seconds=args.wall_seconds
    )
    check_assets()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("Install FFmpeg with libx264")
    configure_runtime()
    out.mkdir(parents=True)
    save(out / "config.json", cfg)
    save(out / "task.json", spec)
    og = None
    try:
        og = boot()
        run(og, spec, api, cfg, out)
        (out / "COMPLETE").write_text("ok\n")
    except BaseException as exc:
        (out / "ERROR").write_text(type(exc).__name__)
        raise
    finally:
        if getattr(og, "sim", None) is not None:
            og.shutdown()


if __name__ == "__main__":
    main()
