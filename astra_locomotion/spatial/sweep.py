"""One continuous in-place sweep. No simulator pose and no policy requests during capture."""

import math
import time

from justastra.harness.executor import unstable
from justastra.harness.record import save
from justastra.locomotion.skills import angle_delta
from justastra.v02.recovery import pose


def sweep(io, cfg, deadline):
    start = io.frame
    last_yaw = io.sample.yaw
    coverage = 0.0
    count = cfg["sweep_sectors"]
    samples = []
    stops = touches = 0
    io.phase = "opening_sweep"
    rec = io.rec
    rec.event("sweep_start", start, pose_estimate=pose(io.sample))
    status = "incomplete"
    try:
        while True:
            if unstable(io.sample, cfg):
                status = "unstable"
                break
            if time.monotonic() >= deadline:
                status = "wall_time_limit"
                break
            if (io.frame - start) * io.tick_s >= cfg["sweep_seconds"]:
                break
            if len(samples) < count and coverage >= len(samples) * 360 / count:
                item = dict(
                    sector=len(samples),
                    frame=io.frame,
                    yaw_left_deg=round(coverage, 2),
                    image=io.store_rgb(io.frame, io.rgb),
                )
                samples.append(item)
                rec.event("scan_frame", io.frame, sample=item)
            if coverage >= cfg["sweep_degrees"]:
                status = "complete"
                break
            touches = touches + 1 if io.sample.contact else 0
            if touches >= cfg["contact_frames"]:
                io.zero()
                rec.event("sweep_contact", io.frame, side=io.contact_side)
                stops += 1
                if stops > cfg["scan_contact_retries"]:
                    status = "contact"
                    break
                for _ in range(round(cfg["settle_seconds"] / io.tick_s)):
                    if unstable(io.sample, cfg) or time.monotonic() >= deadline:
                        break
                    io.tick((0.0, 0.0, 0.0))
                if io.sample.contact:
                    status = "contact"
                    break
                touches = 0
            else:
                speed = min(cfg["sweep_speed_rps"], cfg["yaw_rps"])
                if stops:
                    speed *= 0.72
                rate = min(speed, max(0.14, math.radians(cfg["sweep_degrees"] - coverage) * 2.5))
                io.tick((0.0, 0.0, rate))
            coverage += math.degrees(angle_delta(io.sample.yaw, last_yaw))
            last_yaw = io.sample.yaw
    finally:
        io.zero()
    for _ in range(round(cfg["settle_seconds"] / io.tick_s)):
        if unstable(io.sample, cfg) or time.monotonic() >= deadline:
            break
        io.tick((0.0, 0.0, 0.0))
        coverage += math.degrees(angle_delta(io.sample.yaw, last_yaw))
        last_yaw = io.sample.yaw
    if status == "complete" and (coverage < 360 or len(samples) != count):
        status = "incomplete"
    result = dict(
        start=start,
        end=io.frame,
        status=status,
        frames=samples,
        yaw_left_deg=round(coverage, 3),
        contact_pauses=stops,
    )
    rec.event("sweep_end", io.frame, sweep=result)
    save(rec.directory / "sweep.json", result)
    return result


def angle_relative(bearing, yaw_deg):
    return round(math.remainder(bearing - yaw_deg, 360.0), 1)


def refs(folder, result):
    return [
        dict(
            role=f"initial_sector_{s['sector']}_left_{s['yaw_left_deg']}_deg",
            source_image=s["image"],
            jpeg=(folder / s["image"]).read_bytes(),
        )
        for s in result["frames"]
    ]
