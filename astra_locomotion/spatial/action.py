"""Per-version RGB observations accompany the original validated motor action."""

import math

from astra_locomotion.transport import AstraError
from justastra.astra.action_schema import TEXT, enum, obj

from ..clients import Actor

NUMBER = {"type": "number", "minimum": 0, "maximum": 1}
PAIR = {"type": "array", "items": NUMBER, "minItems": 2, "maxItems": 2}
BOX = {"type": "array", "items": NUMBER, "minItems": 4, "maxItems": 4}


def fields(rev):
    extra = {}
    if rev >= 122:
        extra["route_note"] = obj(dict(place=TEXT, anchor=TEXT, next_landmark=TEXT))
    if rev >= 124:
        extra["clearance"] = enum(("open", "narrow", "unknown", "blocked"))
        extra["floor_contacts"] = {"type": "array", "items": PAIR, "maxItems": 4}
    if rev >= 127:
        extra["target_box"] = {"anyOf": [BOX, {"type": "null"}]}
        extra["same_instance"] = {"type": "boolean"}
    return extra


def validate(value):
    for k in ("floor_contacts", "target_box"):
        if k not in value or value[k] is None:
            continue
        rows = value[k] if k == "floor_contacts" else [value[k]]
        if len(rows) > 4 or any(len(v) != (4 if k == "target_box" else 2) for v in rows):
            raise ValueError("dimensions")
        for v in rows:
            if not all(type(n) in (int, float) and math.isfinite(n) and 0 <= n <= 1 for n in v):
                raise ValueError("normalization")
            if k == "target_box" and (v[0] >= v[2] or v[1] >= v[3]):
                raise ValueError("empty box")
    if value.get("clearance", "open") not in ("open", "narrow", "unknown", "blocked"):
        raise ValueError("clearance")
    if "route_note" in value:
        x = value["route_note"]
        if set(x) != {"place", "anchor", "next_landmark"} or not all(
            isinstance(v, str) and v.strip() for v in x.values()
        ):
            raise ValueError("route note")
    if type(value.get("same_instance", False)) is not bool:
        raise ValueError("same_instance")


class SpatialActor(Actor):
    max_references = 10

    def __init__(self, api, ctx, images, cfg, prompt):
        super().__init__(api, ctx, images, cfg, prompt)
        self.additional = fields(cfg["spatial_revision"])
        self.schema["properties"].update(self.additional)
        self.schema["required"].extend(self.additional)
        self.observed = {}

    def response_object(self, raw):
        obj = super().response_object(raw)
        try:
            self.observed = {k: obj.pop(k) for k in self.additional}
            validate(self.observed)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise AstraError("Invalid spatial observation") from exc
        return obj


def instructions(rev):
    hints = []
    if rev >= 122:
        hints.append(
            "Use place_memory to update your route. Give route_note.place as a short place hypothesis, anchor as one currently visible fact, next_landmark as one reachable landmark. Compare observed change with the previous expected result. Use consistent labels. Reevaluate hypotheses after passing a threshold. Prefer free openings to familiar dead ends. Keep all text brief, with zero to two memory updates."
        )
    if rev >= 123:
        hints.append(
            "The extra body-geometry view is the same current RGB. Blue is center, amber is the nominal corridor, pink is motion projection. The inset illustrates body size only. No line certifies free space. Keep clearance for both shoulders and feet. Avoid turning beside a doorpost or a close obstacle. Translate fully clear of the edge first if space permits."
        )
    if rev >= 124:
        hints.append(
            "Classify clearance for your proposed motion including the sides and swept volume. Open needs positive visible support. For floor_contacts give up to four precise [u,v] image points on visible obstacle/floor junctions near the travel path, e.g. feet of furniture or base of wall, including sides. Normalize both axes to 0..1 from top left of raw PRIMARY. Never use screen edges, occlusions, rugs, floor markings, free-space samples, imaginary contacts or the body inset. Use [] when none is clear."
        )
    if rev >= 125:
        hints.append(
            "Recent obstacle points are uncertain body-relative [forward,left] meters from past RGB. A safety stop or shortened step is not a completed route. Account for the latest executed distance. If blocked choose a different observed free direction rather than repeating the same move."
        )
    if rev >= 126:
        hints.append(
            "After contact first clear the touched side by changing stance using visible or recently traversed space. Avoid a turn into the pressed side. If a way is too narrow, consider approaching the opening from a different point or using another opening."
        )
    if rev >= 127:
        hints.append(
            "For the final object only, give its tight normalized [left,top,right,bottom] target_box in raw PRIMARY or null if not clearly localized. Set same_instance only with visual correspondence to the prior_target view. Object-center range hints are noisy. An object can loom large yet be far across a support. Before finishing check for a last safe short approach on visible floor. If at the side of a support and still far, try to face the accessible front without walking into it."
        )
    if rev >= 128:
        hints.append(
            "An independent last-step assessment can return feedback before a finish. Act on the new view. Never advance blindly to satisfy a distance estimate. When a near step is indicated, prefer one small movement with space for the entire body."
        )
    if rev >= 129:
        hints.append(
            "If an updated route assessment exists, use its new testable alternative. Discard assumptions contradicted by the current view or contact feedback. Do not force movement through an occupied area. Keep the original task fixed."
        )
    return "\n".join(hints)
