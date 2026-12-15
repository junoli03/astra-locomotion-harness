"""Stateless public RGB requests through the existing project Astra transport."""

from pathlib import Path

from astra_locomotion.transport import AstraError
from astra_locomotion.verifier import ReferenceImageClient, TargetVerifier
from justastra.astra.action_schema import SCHEMA, validate

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


class Actor(ReferenceImageClient):
    schema = SCHEMA

    def __init__(self, config, context, references, cfg, prompt):
        super().__init__(config, references)
        self.context, self.cfg, self.prompt = context, cfg, prompt

    def primary_context(self, target, instruction):
        return self.context

    def request_metadata(self):
        return {
            **super().request_metadata(),
            "context": self.context,
            "role": "direct_locomotion_decision",
        }

    def make_payload(self, jpeg, target, instruction):
        endpoint, payload = super().make_payload(jpeg, target, instruction)
        fmt = (
            payload["text"]["format"]
            if self.config.api_style == "responses"
            else payload["response_format"]["json_schema"]
        )
        fmt["name"] = "direct_locomotion_action"
        return endpoint, payload

    def parse_response(self, raw):
        try:
            return validate(self.response_object(raw), self.cfg)
        except (TypeError, ValueError) as e:
            raise AstraError("Invalid locomotion decision: " + str(e)) from e


class FinishVerifier(TargetVerifier):
    prompt = (PROMPTS / "finish_prompt.txt").read_text()
