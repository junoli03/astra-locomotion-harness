"""Report the existing skill validator's limits. Never change a requested motion."""

import math

from justastra.v02.skills import LATERAL


def bounds(cfg):
    forward = [cfg["min_distance_m"], cfg["max_distance_m"]]
    backward = [cfg["min_distance_m"], cfg["max_backward_m"]]
    lateral = [cfg["min_distance_m"], cfg["max_lateral_m"]]
    turn = [cfg["min_angle_deg"], cfg["max_angle_deg"]]
    arc = [cfg["min_angle_deg"], cfg["max_arc_angle_deg"]]
    limits = {
        "move_forward": {"distance_m": forward},
        "move_backward": {"distance_m": backward},
        "move_arc": {"distance_m": forward, "abs_angle_deg": arc},
        "turn_left": {"angle_deg": turn},
        "turn_right": {"angle_deg": turn},
    }
    if cfg["arm"] in ("C", "D"):
        limits.update({key: {"distance_m": lateral} for key in LATERAL})
    return limits


def violation(obj, cfg):
    if not isinstance(obj, dict) or not isinstance(obj.get("parameters"), dict):
        return None
    action = obj.get("action")
    if not isinstance(action, str):
        return None
    for field, (lo, hi) in bounds(cfg).get(action, {}).items():
        key = field.removeprefix("abs_")
        value = obj["parameters"].get(key)
        if type(value) not in (float, int) or not math.isfinite(value):
            continue
        magnitude = abs(value) if field != key else value
        if not lo <= magnitude <= hi:
            return dict(
                rejected_skill=action,
                attempted={key: value},
                allowed={field: [lo, hi]},
                reason=f"{action} was not executed. {field} must be in [{lo}, {hi}]. "
                "Choose a valid motion from the new view.",
            )
    return None
