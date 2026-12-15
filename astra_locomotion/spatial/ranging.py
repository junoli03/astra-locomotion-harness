"""Low-confidence object-center cues from two associated RGB views. Never a success metric."""

import math

from .clearance import body_to_local, ray


def cross(p, q):
    return p[0] * q[1] - p[1] * q[0]


def sighting(box, frame, step, pose, camera, posture):
    u, v, u1, v1 = box
    origin, direction = ray(((u + u1) / 2, (v + v1) / 2), camera, posture)
    a = pose[2] + math.atan2(direction[1], direction[0])
    return dict(
        frame=frame,
        step=step,
        origin=body_to_local(origin, pose),
        bearing=(math.cos(a), math.sin(a)),
        width=u1 - u,
        height=v1 - v,
        box=box,
    )


def estimate(first, last, cfg):
    if not first or not last or last["step"] - first["step"] > cfg["reference_age"]:
        return None
    if any(min(obj["box"][:2]) < 0.014 or max(obj["box"][2:]) > 0.986 for obj in (first, last)):
        return None
    p, q = first["bearing"], last["bearing"]
    dx, dy = [b - a for a, b in zip(first["origin"], last["origin"])]
    baseline = math.hypot(dx, dy)
    if baseline < cfg["bearing_baseline_m"]:
        return None
    growth = last["width"] / first["width"]
    vertical = last["height"] / first["height"]
    if not 0.67 < growth / vertical < 1.5:
        return None
    det = cross(p, q)
    if abs(det) > math.sin(math.radians(4)):
        dist = cross((dx, dy), p) / det
        if cross((dx, dy), q) / det <= 0.1:
            return None
        method = "bearing change"
    else:
        advance = p[0] * dx + p[1] * dy
        if advance < 0.85 * baseline or min(growth, vertical) < 1.1:
            return None
        dist = advance / (math.sqrt(growth * vertical) - 1)
        method = "apparent size change"
    if not 0.25 < dist < 6:
        return None
    return dict(
        prior_frame=first["frame"],
        current_frame=last["frame"],
        method=method,
        estimated_center_range_m=round(dist, 2),
        baseline_m=round(baseline, 2),
        caution="Noisy object center cue, not distance to its edge, a clearance or a stop test.",
    )
