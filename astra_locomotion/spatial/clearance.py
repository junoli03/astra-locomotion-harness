"""Ego RGB ground rays plus leg odometry. No simulator geometry or scene labels."""

import math
from collections import deque
from dataclasses import replace

import numpy as np

from justastra.v02.geometry import rpy
from justastra.v02.recovery import route_points
from justastra.v02.skills import target


def rotate(v, a):
    c, s = math.cos(a), math.sin(a)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def body_to_local(point, here):
    dx, dy = rotate(point, here[2])
    return (here[0] + dx, here[1] + dy)


def local_to_body(point, here):
    return rotate((point[0] - here[0], point[1] - here[1]), -here[2])


def ray(uv, camera, posture):
    # Body axes forward, left, up. Normalized RGB image origin is at the upper left.
    u, v = uv
    w, h = camera["resolution"]
    f = w / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2))
    a = math.radians(camera["pitch_deg"])
    by, bz = (0.5 - u) * w / f, (0.5 - v) * h / f
    direction = [math.cos(a) - math.sin(a) * bz, by, math.sin(a) + math.cos(a) * bz]
    rotation = rpy(posture[0], posture[1], 0.0)
    mount = rotation @ np.asarray(camera["position_relative_to_pelvis_m"])
    return mount + np.array([0, 0, posture[2]]), rotation @ np.array(direction)


def ground_hit(uv, camera, posture, max_range):
    if not all(0 <= v <= 1 for v in uv):
        return None
    origin, direction = ray(uv, camera, posture)
    if direction[2] >= -0.12 or origin[2] <= 0:
        return None
    pt = origin - direction * origin[2] / direction[2]
    if pt[0] < 0.10 or np.linalg.norm(pt[:2]) > max_range:
        return None
    return [float(pt[0]), float(pt[1])]


def trace_margin(point, offset, yaw, bounds, extra, lateral=None):
    """Positive outside an expanded oriented rectangle. Negative inside."""
    x, y = rotate((point[0] - offset[0], point[1] - offset[1]), -yaw)
    (back, right), (front, left) = bounds
    side = extra if lateral is None else lateral
    return max(max(back - x, x - front) - extra, max(right - y, y - left) - side)


def allowed_fraction(points, bounds, command, extra, lateral=None):
    # Check translation, rotation and combinations, permitting escape from a prior overlap.
    path, _ = route_points((0.0, 0.0, 0.0), command)
    gap = 1.0
    for pt in points:
        initial = trace_margin(pt, (0.0, 0.0), 0.0, bounds, extra, lateral)
        for i, p in enumerate(path[1:], 1):
            a = math.radians(command[2]) * i / (len(path) - 1)
            value = trace_margin(pt, p, a, bounds, extra, lateral)
            if value <= 0 and (initial > 0 or value < initial - 0.004):
                gap = min(gap, (i - 1) / (len(path) - 1))
                break
    return gap


class Clearance:
    def __init__(self, cfg, bounds, camera):
        self.cfg, self.bounds, self.camera = cfg, bounds, camera
        self.cloud = deque(maxlen=cfg["max_scene_points"])
        self.last_contact = None

    def update(self, step, frame, pose, posture, feet):
        for uv in feet[:4]:
            xy = ground_hit(uv, self.camera, posture, self.cfg["guard_horizon_m"])
            if xy is not None:
                self.cloud.append((step, frame, body_to_local(xy, pose)))

    def nearby(self, pose, step):
        return [
            local_to_body(pt, pose)
            for tick, _, pt in self.cloud
            if step - tick <= self.cfg["point_age"]
            and math.dist(pt, pose[:2]) < self.cfg["guard_horizon_m"]
        ]

    def contact(self, side, step, at):
        self.last_contact = (step, side, at)

    def warning(self, step, here):
        if self.last_contact:
            tick, side, at = self.last_contact
            if step - tick <= 3 and math.dist(here[:2], at[:2]) < self.cfg["recovery_exit_m"]:
                return dict(
                    side_at_contact=side,
                    steps_ago=step - tick,
                    travel_since_m=round(math.dist(here[:2], at[:2]), 2),
                    turned_since_deg=round(
                        math.degrees(math.remainder(here[2] - at[2], math.tau)), 1
                    ),
                    caution="Create lateral or backward clearance before turning into that side.",
                )
        return None

    def guard(self, decision, here, step, risk, revision):
        c = self.cfg
        x, y, yaw = target(decision.action, decision.parameters)
        d = math.hypot(x, y)
        if d == yaw == 0:
            return decision, None
        points = self.nearby(here, step)
        speed = (
            c["lateral_mps"]
            if y
            else c["backward_mps"]
            if x < 0
            else c["forward_mps"]
            if d
            else 0.0
        )
        extra = c["body_margin_m"] + c["stop_margin_m"] + speed * c["guard_reaction_s"]
        # Longitudinal braking distance stays intact. Only a straight forward
        # request with visible clearance can opt into a smaller side buffer.
        lateral = extra
        cap = c.get("forward_side_margin_m")
        if cap is not None and x > 0 and y == yaw == 0 and risk in ("open", "narrow"):
            if not math.isfinite(cap) or cap < c["body_margin_m"]:
                raise ValueError("forward_side_margin_m must cover the body margin")
            lateral = min(extra, cap)
        portion = allowed_fraction(points, self.bounds, (x, y, yaw), extra, lateral)
        reasons = ["estimated body sweep intersects observed floor contact"] if portion < 1 else []
        if d:
            if risk == "blocked":
                portion = 0.0
                reasons.append("visible obstruction in requested translation")
            if risk in ("narrow", "unknown"):
                limit = c["narrow_step_m"] if risk == "narrow" else c["uncertain_step_m"]
                if d > limit:
                    portion = min(portion, limit / d)
                    reasons.append("shorten for " + risk + " clearance")
        elif risk == "blocked" and abs(yaw) > 24:
            portion = min(portion, 24 / abs(yaw))
            reasons.append("constrain turn near obstruction")
        warning = self.warning(step, here) if revision >= 126 else None
        if warning and abs(warning["turned_since_deg"]) < 32:
            s = {"left": 1, "right": -1}.get(warning["side_at_contact"], 0)
            if s and (s * y > 0.03 or s * yaw > 6) and warning["steps_ago"] <= 1:
                portion = 0.0
                reasons.append("motion toward recently touched side before changing position")
            elif d > c["recent_contact_step_m"] and x > 0:
                portion = min(portion, c["recent_contact_step_m"] / d)
                reasons.append("approach cautiously after contact")
        if portion >= 1:
            return decision, None
        change = dict(
            proposal=decision.parameters,
            reason=", ".join(reasons),
            samples=len(points),
            padding_m=round(extra, 3),
        )
        if cap is not None:
            change["side_padding_m"] = round(lateral, 3)
        if (
            portion <= 0
            or (d and d * portion < c["min_distance_m"])
            or (yaw and abs(yaw * portion) < c["min_angle_deg"])
        ):
            return None, dict(change, applied=None)
        p = dict(decision.parameters)
        for key in ("distance_m", "angle_deg"):
            if p[key] is not None:
                p[key] = round(p[key] * portion, 5)
        return replace(decision, parameters=p), dict(change, applied=p)
