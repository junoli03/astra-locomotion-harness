"""Independent, bounded RGB assessments; neither can certify a task success."""

from dataclasses import dataclass

from astra_locomotion.transport import AstraError
from astra_locomotion.verifier import ReferenceImageClient
from justastra.astra.action_schema import TEXT, enum, obj

from ..clients import Pinned


@dataclass(frozen=True)
class Assessment:
    status: str
    evidence: str
    suggestion: str


class ReviewClient(ReferenceImageClient):
    max_references = 4

    def __init__(self, api, stage, state, refs):
        super().__init__(api, refs)
        self.stage = stage
        self.state = state
        if stage == "approach":
            self.choices = ("safe_short_advance", "at_accessible_edge", "uncertain")
            self.prompt = (
                "Assess only remaining approach space for the original requested object. "
                "PRIMARY is current raw first-person RGB. The body outline illustrates scale, not free floor. "
                "Earlier views are history only. Identify the target, its support and the closest obstacle separately. "
                "A large screen or surface does not prove proximity. If there is clear evidence of a full-body-width "
                "floor strip to bring the robot meaningfully closer with one safe 0.10-0.22 m step or small side "
                "adjustment, choose safe_short_advance and describe the free side. If the accessible edge is already "
                "immediately in front with no beneficial advance, choose at_accessible_edge. If hidden floor, "
                "obstructions, identity or scale prevent judging, choose uncertain. Do not claim unseen space free. "
                "Report a short visible fact and possible next observation, no success label or reasoning transcript."
            )
        elif stage == "reroute":
            self.choices = ("different_opening", "change_stance", "inspect_landmark")
            self.prompt = (
                "Reassess the stalled approach using the initial hypotheses and recent observations. PRIMARY is current. "
                "Other views are earlier RGB. Identify a contradicted or uncertain assumption and choose one alternative "
                "that avoids the blocked body path. Name its visible landmark and what to check next. Distinguish "
                "a real floor passage from a view above a divider. Give a short visible fact and one suggestion."
            )
        else:
            raise ValueError(stage)
        self.schema = obj(dict(status=enum(self.choices), evidence=TEXT, suggestion=TEXT))

    def primary_context(self, target, instruction):
        return self.state

    def request_metadata(self):
        return {**super().request_metadata(), "role": self.stage, "context": self.state}

    def parse_response(self, raw):
        value = self.response_object(raw)
        if (
            not isinstance(value, dict)
            or set(value) != set(Assessment.__annotations__)
            or value.get("status") not in self.choices
            or not all(isinstance(t, str) and t.strip() for t in value.values())
        ):
            raise AstraError("Invalid assessment")
        return Assessment(**value)


class Review(Pinned, ReviewClient):
    pass
