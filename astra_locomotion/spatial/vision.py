"""Structured, stateless RGB-only requests via the project transport."""

from dataclasses import dataclass
from pathlib import Path

from astra_locomotion.transport import AstraError
from astra_locomotion.verifier import ReferenceImageClient
from justastra.astra.action_schema import TEXT, obj

from ..clients import Pinned

HERE = Path(__file__).resolve().parent
SECTOR = {"type": "integer", "minimum": 0, "maximum": 7}
SITES = {
    "type": "array",
    "items": obj(
        {
            "sector": SECTOR,
            "landmark": TEXT,
            "evidence": TEXT,
            "possible_connection": TEXT,
            "barrier_or_unknown": TEXT,
        }
    ),
}


@dataclass(frozen=True)
class Survey:
    observed_layout: str
    sites: list
    likely_area: str
    alternate: str
    selected_sector: int
    next_landmark: str
    visible_basis: str

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict) or set(value) != set(cls.__annotations__):
            raise ValueError("survey fields")

        def valid_sector(x):
            return type(x) is int and 0 <= x < 8

        if not valid_sector(value["selected_sector"]) or not isinstance(value["sites"], list):
            raise ValueError("sector")
        if len(value["sites"]) > 6:
            raise ValueError("sites")
        for item in value["sites"]:
            if (
                not isinstance(item, dict)
                or set(item) != set(SITES["items"]["required"])
                or not valid_sector(item["sector"])
            ):
                raise ValueError("site")
            if any(not isinstance(s, str) for k, s in item.items() if k != "sector"):
                raise ValueError("site description")
        if any(
            not isinstance(s, str) or not s.strip()
            for k, s in value.items()
            if k not in ("selected_sector", "sites")
        ):
            raise ValueError("layout evidence")
        return cls(**value)


class SurveyClient(ReferenceImageClient):
    max_references = 8
    schema = obj(
        dict(
            observed_layout=TEXT,
            sites=SITES,
            likely_area=TEXT,
            alternate=TEXT,
            selected_sector=SECTOR,
            next_landmark=TEXT,
            visible_basis=TEXT,
        )
    )
    prompt = (HERE / "survey.txt").read_text()

    def __init__(self, api, state, references):
        super().__init__(api, references)
        self.state = state

    def primary_context(self, target, instruction):
        return self.state

    def request_metadata(self):
        return {**super().request_metadata(), "context": self.state, "role": "layout"}

    def parse_response(self, raw):
        try:
            return Survey.parse(self.response_object(raw))
        except (ValueError, TypeError) as exc:
            raise AstraError("Invalid layout") from exc


class Layout(Pinned, SurveyClient):
    pass
