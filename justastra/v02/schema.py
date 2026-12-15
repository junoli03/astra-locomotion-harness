from copy import deepcopy

from justastra.astra.action_schema import ACTIONS, SCHEMA, Decision, validate
from justastra.v02.skills import DIRECTIONS, LATERAL


def skills(cfg):
    return list(ACTIONS) + (list(LATERAL) if cfg["arm"] in ("C", "D") else [])


def action_schema(cfg):
    schema = deepcopy(SCHEMA)
    schema["properties"]["action"]["enum"] = skills(cfg)
    ps = schema["properties"]["parameters"]
    ps["properties"]["direction"] = {
        "anyOf": [{"type": "string", "enum": list(DIRECTIONS)}, {"type": "null"}]
    }
    ps["required"].append("direction")
    return schema


def parse(raw, cfg):
    if not isinstance(raw, dict) or raw.get("action") not in skills(cfg):
        raise ValueError("Unavailable skill")
    action = raw["action"]
    p = raw.get("parameters")
    if not isinstance(p, dict) or set(p) != {"distance_m", "angle_deg", "direction"}:
        raise ValueError("Invalid parameters")
    if action == "move_diagonal":
        if p["direction"] not in DIRECTIONS:
            raise ValueError("Unknown diagonal")
    elif p["direction"] is not None:
        raise ValueError("direction is used only for a diagonal")
    standard = {
        **raw,
        "action": "move_forward" if action in LATERAL else action,
        "parameters": {k: p[k] for k in ("distance_m", "angle_deg")},
    }
    validate(
        standard, {**cfg, "max_distance_m": cfg["max_lateral_m"]} if action in LATERAL else cfg
    )
    return Decision(**raw)
