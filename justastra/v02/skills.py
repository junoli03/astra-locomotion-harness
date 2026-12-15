"""Closed-loop bounded motion with separate drive and stopping measurements."""

import math
import time

from justastra.harness.executor import unstable
from justastra.locomotion.skills import Motion, angle_delta

DIRECTIONS = {
    "forward_left": (1, 1),
    "forward_right": (1, -1),
    "backward_left": (-1, 1),
    "backward_right": (-1, -1),
}
LATERAL = ("move_left", "move_right", "move_diagonal")


def target(action, p):
    d = p.get("distance_m") or 0.0
    a = p.get("angle_deg") or 0.0
    vec = {
        "move_forward": (1, 0),
        "move_backward": (-1, 0),
        "move_left": (0, 1),
        "move_right": (0, -1),
        "move_arc": (1, 0),
    }
    x, y = DIRECTIONS[p["direction"]] if action == "move_diagonal" else vec.get(action, (0, 0))
    length = math.hypot(x, y) or 1
    return (d * x / length, d * y / length, -a if action == "turn_right" else a)


def execute(io, action, p, cfg, deadline):
    x, y, a = target(action, p)
    d = math.hypot(x, y)
    ux, uy = (x / d, y / d) if d else (0.0, 0.0)
    m = Motion(io.sample)
    start = io.sim_s
    window = start
    last = (0.0, 0.0)
    status, reason = "completed", "requested motion reached"
    still = action in ("stand", "observe")
    touch_frames = 0
    initial = io.sample.contact
    limit = cfg["lateral_mps"] if y else cfg["backward_mps"] if x < 0 else cfg["forward_mps"]
    while True:
        elapsed = io.sim_s - start
        if unstable(io.sample, cfg):
            status, reason = "unstable", "posture outside stable envelope"
            break
        if time.monotonic() >= deadline:
            status, reason = "interrupted", "wall budget"
            break
        if elapsed >= cfg["max_skill_seconds"]:
            status, reason = "timeout", "skill time limit"
            break
        progress = ux * m.forward + uy * m.left
        rem = max(0.0, d - progress) if d - progress > cfg["distance_tolerance_m"] else 0.0
        ang = math.copysign(max(0.0, abs(a) - math.copysign(1, a) * m.angle), a) if a else 0.0
        if abs(ang) <= cfg["angle_tolerance_deg"]:
            ang = 0.0
        if still:
            if elapsed + 1e-8 >= cfg["stand_seconds" if action == "stand" else "observe_seconds"]:
                break
        elif io.sample.contact:
            touch_frames += 1
            if (not initial and touch_frames >= cfg["contact_frames"]) or (
                initial and touch_frames * io.tick_s >= cfg["blocked_seconds"]
            ):
                status, reason = "collision" if not initial else "blocked", "sustained body contact"
                break
        else:
            initial = False
            touch_frames = 0
        if not still and not rem and not ang:
            break
        if not still and io.sim_s - window >= cfg["progress_seconds"]:
            if not (
                (rem and progress - last[0] >= cfg["min_window_progress_m"])
                or (ang and abs(m.angle - last[1]) >= cfg["min_window_yaw_deg"])
            ):
                status, reason = "no_progress", "insufficient measured motion"
                break
            window = io.sim_s
            last = (progress, m.angle)
        v = min(limit, max(0.08, rem * 1.7)) if rem else 0.0
        w = (
            math.copysign(min(cfg["yaw_rps"], max(0.18, abs(math.radians(ang)) * 2.2)), ang)
            if ang
            else 0.0
        )
        if action == "move_arc" and rem and ang:
            duration = max(rem / v, abs(math.radians(ang) / w))
            v, w = rem / duration, math.radians(ang) / duration
        if d and not a:
            w = max(
                -cfg["hold_yaw_rps"],
                min(
                    cfg["hold_yaw_rps"],
                    -cfg["hold_yaw_gain"] * angle_delta(io.sample.yaw, m.first.yaw),
                ),
            )
        io.tick((ux * v, uy * v, w))
        m.update(io.sample)
    drive = (m.forward, m.left, m.angle)
    brake = io.frame
    io.zero()
    for _ in range(round(cfg["settle_seconds"] / io.tick_s)):
        if unstable(io.sample, cfg) or time.monotonic() >= deadline:
            break
        io.tick((0.0, 0.0, 0.0))
        m.update(io.sample)
    if unstable(io.sample, cfg):
        status, reason = "unstable", "posture outside stable envelope"
    return dict(
        action=action,
        parameters=p,
        status=status,
        reason=reason,
        requested_forward_m=x,
        requested_left_m=y,
        requested_yaw_deg=a,
        actual_forward_m=m.forward,
        actual_left_m=m.left,
        actual_yaw_deg=m.angle,
        drive_displacement_m=list(drive[:2]),
        drive_yaw_deg=drive[2],
        brake_frame=brake,
        stopping_displacement_m=[m.forward - drive[0], m.left - drive[1]],
        stopping_rotation_deg=m.angle - drive[2],
        path_m=m.path,
        simulation_s=io.sim_s - start,
    )
