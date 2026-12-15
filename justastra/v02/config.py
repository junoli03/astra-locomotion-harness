import json
import math
from pathlib import Path

from justastra.v02 import VERSION

DEFAULT = Path(__file__).resolve().parents[1] / "configs/v0.2.json"


def body_enabled(cfg):
    value = cfg.get("body_awareness")
    return cfg["arm"] == "D" if value is None else value


def load(path, arm=None, body_awareness=None):
    cfg = json.loads(path.read_text())
    ref = json.loads(DEFAULT.read_text())
    cfg.setdefault("body_awareness", None)
    if cfg.keys() != ref.keys() or cfg["version"] != VERSION:
        raise ValueError("Incomplete v0.2 configuration")
    for k, v in ref.items():
        if k in ("version", "arm", "body_awareness"):
            continue
        if type(v) is int and type(cfg[k]) is not int:
            raise ValueError(k)
        if (
            type(cfg[k]) not in (int, float)
            or not math.isfinite(cfg[k])
            or (k != "pitch_deg" and cfg[k] <= 0)
        ):
            raise ValueError(k)
    cfg["arm"] = arm or cfg["arm"]
    if cfg["arm"] not in ("B", "C", "D"):
        raise ValueError("Expected B, C or D")
    if body_awareness is not None:
        cfg["body_awareness"] = body_awareness
    if cfg["body_awareness"] is not None and type(cfg["body_awareness"]) is not bool:
        raise ValueError("body_awareness must be null or boolean")
    if not (
        0
        < cfg["min_distance_m"]
        <= min(cfg["max_distance_m"], cfg["max_backward_m"], cfg["max_lateral_m"])
        and 0 < cfg["min_angle_deg"] <= min(cfg["max_angle_deg"], cfg["max_arc_angle_deg"])
        and max(
            cfg[k]
            for k in ("forward_mps", "lateral_mps", "backward_mps", "yaw_rps", "hold_yaw_rps")
        )
        <= 1
        and -90 <= cfg["pitch_deg"] <= 90
        and cfg["undertravel_ratio"] <= 1
        and cfg["changed_view_fraction"] <= 1
    ):
        raise ValueError("Inconsistent skill or evidence limits")
    return cfg
