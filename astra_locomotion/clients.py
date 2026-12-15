"""Action selection and independent reviews use the exact same pinned model."""

from dataclasses import dataclass
from pathlib import Path

from astra_locomotion.transport import AstraError
from astra_locomotion.verifier import ReferenceImageClient, TargetVerification
from justastra.astra.action_schema import TEXT, enum, obj
from justastra.astra.agent import FinishVerifier
from justastra.v02.actor import RecoveryActor

from . import MODEL
from .bounds import violation
from .mission import Arrival
from .spatial.route_history import RouteHistory, odometry


class Pinned:
    def parse_response(self, raw):
        if raw.get("model") != MODEL or raw.get("status", "completed") != "completed":
            raise AstraError("Unexpected model or incomplete response")
        return super().parse_response(raw)


class Actor(Pinned, RecoveryActor):
    def parse_response(self, raw):
        try:
            return super().parse_response(raw)
        except AstraError as exc:
            if (
                self.cfg.get("per_skill_limits")
                and raw.get("model") == MODEL
                and raw.get("status", "completed") == "completed"
            ):
                try:
                    exc.bounds_feedback = violation(self.response_object(raw), self.cfg)
                except AstraError:
                    pass
            raise


class ObjectReview(Pinned, FinishVerifier):
    pass


@dataclass(frozen=True)
class RouteVerification(TargetVerification):
    local_identity: str
    context_status: str
    support_frames: list
    context_evidence: str


class RouteObjectReview(ObjectReview):
    """One independent call. The parent still validates identity, bbox and proximity."""

    max_references = RouteHistory.MAX_REFS
    prompt = (Path(__file__).parent / "spatial/route_finish.txt").read_text()
    extra = dict(
        local_identity=enum(("confirmed", "uncertain", "rejected")),
        context_status=enum(("primary", "history", "contradicted", "uncertain")),
        support_frames={"type": "array", "items": {"type": "integer"}, "maxItems": max_references},
        context_evidence=TEXT,
    )
    schema = obj({**ObjectReview.schema["properties"], **extra})

    def __init__(self, api, frame, here, references):
        super().__init__(api, "stop", references)
        self.ids = [r["frame"] for r in self.references]
        if self.ids != sorted(set(self.ids)) or any(f < 0 or f >= frame for f in self.ids):
            raise ValueError("Finish history must consist of distinct, earlier frames")
        self.travel = {
            r["frame"] for r in self.references if r["role"].startswith("earlier_travel_")
        }
        self.state = dict(
            primary_frame=frame,
            primary_odometry=odometry(here),
            odometry_units="relative forward m, left m, yaw left degrees from start; "
            "approximate, sweep at origin; omitted frames between views",
            earlier=[dict(frame=r["frame"], odometry=r["odometry"]) for r in self.references],
        )

    def primary_context(self, target, instruction):
        return {**super().primary_context(target, instruction), **self.state}

    def request_metadata(self):
        return {**super().request_metadata(), "finish_policy": "route", "context": self.state}

    def response_object(self, raw):
        value = super().response_object(raw)
        if not isinstance(value, dict) or set(value) != set(self.schema["required"]):
            raise AstraError("Missing or unexpected route review fields")
        self.findings = {key: value.pop(key) for key in self.extra}
        return value

    def parse_response(self, raw):
        base = super().parse_response(raw)
        findings = self.findings
        for key in ("local_identity", "context_status"):
            if findings[key] not in self.extra[key]["enum"]:
                raise AstraError("Invalid review status")
        cited = findings["support_frames"]
        evidence = findings["context_evidence"]
        if (
            not isinstance(evidence, str)
            or not evidence.strip()
            or not isinstance(cited, list)
            or any(type(f) is not int or f not in self.ids for f in cited)
            or len(set(cited)) != len(cited)
        ):
            raise AstraError("Invalid review evidence or frame citation")
        context = findings["context_status"]
        history_ok = len(cited) >= 2 and bool(self.travel.intersection(cited))
        supported = (context == "primary" and not cited) or (context == "history" and history_ok)
        if base.confirmed() and (findings["local_identity"] != "confirmed" or not supported):
            # Fail closed before depth can authorize an adjustment or a box can reach scoring.
            return RouteVerification(
                "uncertain",
                None,
                base.distinctive_features,
                base.alternative,
                "Incomplete current or route evidence. " + evidence,
                "uncertain",
                **findings,
            )
        return RouteVerification(**vars(base), **findings)


class CheckpointClient(ReferenceImageClient):
    max_references = 3
    prompt = Path(__file__).with_name("course_review.txt").read_text()
    schema = obj({"status": enum(("reached", "not_reached", "uncertain")), "evidence": TEXT})

    def __init__(self, config, goal, refs):
        super().__init__(config, refs)
        self.goal = goal

    def primary_context(self, target, instruction):
        return {"checkpoint": self.goal, "primary": "current first-person RGB"}

    def request_metadata(self):
        return {**super().request_metadata(), "checkpoint": self.goal, "role": "course_review"}

    def parse_response(self, raw):
        try:
            return Arrival.parse(self.response_object(raw))
        except (TypeError, ValueError) as exc:
            raise AstraError("Invalid course review") from exc


class CourseReview(Pinned, CheckpointClient):
    pass
