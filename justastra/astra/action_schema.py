"""The action interface and its independent runtime validation."""

import math
from dataclasses import dataclass

ACTIONS = (
    "move_forward",
    "move_backward",
    "turn_left",
    "turn_right",
    "move_arc",
    "stand",
    "observe",
    "finish",
)
STATES = ("not_seen", "candidate", "uncertain", "confirmed")


def obj(fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def enum(values):
    return {"type": "string", "enum": list(values)}


TEXT = {"type": "string"}
NUMBER = {"anyOf": [{"type": "number"}, {"type": "null"}]}
SCHEMA = obj(
    {
        "observation": TEXT,
        "current_goal": TEXT,
        "action": enum(ACTIONS),
        "parameters": obj({"distance_m": NUMBER, "angle_deg": NUMBER}),
        "expected_result": TEXT,
        "target_status": enum(STATES),
        "memory_update": {
            "type": "array",
            "items": obj(
                {
                    "kind": enum(("spatial", "object")),
                    "key": TEXT,
                    "fact": TEXT,
                    "status": enum(("landmark", "not_seen", "candidate", "uncertain", "confirmed")),
                    "connection": {
                        "anyOf": [obj({"from_anchor": TEXT, "to_anchor": TEXT}), {"type": "null"}]
                    },
                }
            ),
        },
    }
)


@dataclass(frozen=True)
class Decision:
    observation: str
    current_goal: str
    action: str
    parameters: dict
    expected_result: str
    target_status: str
    memory_update: list


def validate(raw, cfg):
    if not isinstance(raw, dict) or set(raw) != set(SCHEMA["required"]):
        raise ValueError("Return exactly one complete structured action")
    action = raw["action"]
    if action not in ACTIONS or raw["target_status"] not in STATES:
        raise ValueError("Unknown skill or target status")
    for field in ("observation", "current_goal", "expected_result"):
        if not isinstance(raw[field], str) or not 1 <= len(raw[field].strip()) <= 600:
            raise ValueError("Use a concise nonempty " + field)
    params = raw["parameters"]
    if not isinstance(params, dict) or set(params) != {"distance_m", "angle_deg"}:
        raise ValueError("Provide both parameter keys, with null for unused axes")
    for axis in params:
        v = params[axis]
        used = (
            action in ("move_forward", "move_backward", "move_arc")
            if axis == "distance_m"
            else action in ("turn_left", "turn_right", "move_arc")
        )
        if not used:
            if v is not None:
                raise ValueError("Unused parameter must be null: " + axis)
            continue
        if type(v) not in (float, int) or not math.isfinite(v):
            raise ValueError("Parameter must be a finite number: " + axis)
        if axis == "distance_m":
            lo, hi = (
                cfg["min_distance_m"],
                cfg["max_backward_m"] if action == "move_backward" else cfg["max_distance_m"],
            )
        else:
            lo, hi = (
                cfg["min_angle_deg"],
                cfg["max_arc_angle_deg"] if action == "move_arc" else cfg["max_angle_deg"],
            )
            if action == "move_arc":
                v = abs(v)
        if not lo <= v <= hi:
            raise ValueError(f"{axis} outside [{lo}, {hi}]")
    if action == "finish" and raw["target_status"] != "confirmed":
        raise ValueError("finish requires a confirmed target in the current view")
    updates = raw["memory_update"]
    if not isinstance(updates, list) or len(updates) > 8:
        raise ValueError("At most eight memory observations")
    for m in updates:
        if (
            not isinstance(m, dict)
            or set(m) != {"kind", "key", "fact", "status", "connection"}
            or m["kind"] not in ("spatial", "object")
        ):
            raise ValueError("Invalid memory entry")
        if m["status"] not in (*STATES, "landmark") or any(
            not isinstance(m[k], str) or not 0 < len(m[k].strip()) <= n
            for k, n in [("key", 100), ("fact", 400)]
        ):
            raise ValueError("Invalid memory observation or status")
        link = m["connection"]
        if link is not None and (
            m["kind"] != "spatial"
            or not isinstance(link, dict)
            or set(link) != {"from_anchor", "to_anchor"}
            or any(not isinstance(v, str) or not 0 < len(v.strip()) <= 100 for v in link.values())
            or link["from_anchor"].strip().casefold() == link["to_anchor"].strip().casefold()
        ):
            raise ValueError("A connection needs two distinct observed spatial anchors")
    return Decision(**raw)
