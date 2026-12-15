from __future__ import annotations

import base64
import hashlib
import json
import math
from dataclasses import dataclass

from astra_locomotion.transport import AstraClient, AstraError

SCHEMA = {
    "type": "object",
    "properties": {
        "identity": {"type": "string", "enum": ["confirmed", "rejected", "uncertain"]},
        "bbox": {
            "anyOf": [
                {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                {"type": "null"},
            ]
        },
        "distinctive_features": {"type": "string"},
        "alternative": {"type": "string"},
        "evidence": {"type": "string"},
        "proximity": {"type": "string", "enum": ["close_enough", "not_close", "uncertain"]},
    },
    "required": [
        "identity",
        "bbox",
        "distinctive_features",
        "alternative",
        "evidence",
        "proximity",
    ],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class TargetVerification:
    identity: str
    bbox: list | None
    distinctive_features: str
    alternative: str
    evidence: str
    proximity: str

    def confirmed(self):
        return self.identity == "confirmed"

    def stop_confirmed(self):
        return self.confirmed() and self.proximity == "close_enough"


class ReferenceImageClient(AstraClient):
    max_references = 2

    def __init__(self, config, references=()):
        super().__init__(config)
        self.references = list(references)
        if len(self.references) > self.max_references:
            raise ValueError(f"At most {self.max_references} reference images are allowed")

    def make_payload(self, jpeg, target, instruction):
        endpoint, payload = super().make_payload(jpeg, target, instruction)
        response_style = self.config.api_style == "responses"
        content = (
            payload["input"][0]["content"] if response_style else payload["messages"][1]["content"]
        )
        content[0]["text"] = json.dumps(
            self.primary_context(target, instruction), ensure_ascii=False
        )
        for index, reference in enumerate(self.references):
            content.append(
                {
                    "type": "input_text" if response_style else "text",
                    "text": json.dumps({"reference_index": index, "role": reference["role"]}),
                }
            )
            url = "data:image/jpeg;base64," + base64.b64encode(reference["jpeg"]).decode("ascii")
            content.append(
                {"type": "input_image", "image_url": url, "detail": "high"}
                if response_style
                else {"type": "image_url", "image_url": {"url": url, "detail": "high"}}
            )
        return endpoint, payload

    def request_metadata(self):
        return {
            "references": [
                {
                    "role": entry["role"],
                    "image": f"reference_{index:02d}.jpg",
                    "sha256": hashlib.sha256(entry["jpeg"]).hexdigest(),
                    "source_image": entry["source_image"],
                }
                for index, entry in enumerate(self.references)
            ]
        }

    def verify(self, rgb, target, instruction, output, deadline):
        try:
            return super().judge(rgb, target, instruction, output, deadline=deadline)
        finally:
            if output.exists():
                for index, entry in enumerate(self.references):
                    (output / f"reference_{index:02d}.jpg").write_bytes(entry["jpeg"])

    def response_object(self, raw):
        try:
            if self.config.api_style == "responses":
                if raw.get("status") != "completed":
                    raise ValueError("Incomplete response")
                text = "".join(
                    part["text"]
                    for item in raw.get("output", [])
                    if item.get("type") == "message"
                    for part in item.get("content", [])
                    if part.get("type") == "output_text"
                )
            else:
                choice = raw["choices"][0]
                if choice.get("finish_reason") != "stop" or choice["message"].get("refusal"):
                    raise ValueError("Incomplete response")
                text = choice["message"]["content"]
            return json.loads(text)
        except (KeyError, ValueError, TypeError, IndexError) as error:
            raise AstraError("Invalid structured image response") from error


class TargetVerifier(ReferenceImageClient):
    schema = SCHEMA

    def __init__(self, config, phase, references=()):
        super().__init__(config, references)
        if phase not in ("candidate", "navigation", "stop"):
            raise ValueError("Invalid verification phase")
        self.phase = phase

    def primary_context(self, target, instruction):
        return {
            "target_object": target,
            "navigation_task": instruction,
            "phase": self.phase,
            "primary_image": "current_view",
        }

    def request_metadata(self):
        return {"verification_phase": self.phase, **super().request_metadata()}

    def parse_response(self, raw):
        try:
            data = self.response_object(raw)
            if set(data) != set(SCHEMA["required"]):
                raise ValueError("Unexpected verification fields")
            if data["identity"] not in ("confirmed", "rejected", "uncertain") or data[
                "proximity"
            ] not in ("close_enough", "not_close", "uncertain"):
                raise ValueError("Invalid verification state")
            if (
                any(
                    not isinstance(data[key], str)
                    for key in ("distinctive_features", "alternative", "evidence")
                )
                or not data["evidence"].strip()
            ):
                raise ValueError("Missing observable evidence")
            bbox = data["bbox"]
            if data["identity"] == "confirmed":
                if (
                    not isinstance(bbox, list)
                    or len(bbox) != 4
                    or not all(
                        type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
                        for value in bbox
                    )
                ):
                    raise ValueError("Confirmed identity requires a normalized bbox")
                if (
                    bbox[0] >= bbox[2]
                    or bbox[1] >= bbox[3]
                    or not data["distinctive_features"].strip()
                ):
                    raise ValueError("Invalid bbox or missing distinguishing features")
            elif bbox is not None:
                raise ValueError("Unconfirmed identity must have null bbox")
            if data["proximity"] == "close_enough" and data["identity"] != "confirmed":
                raise ValueError("Cannot confirm proximity of an unidentified target")
            return TargetVerification(**data)
        except (KeyError, ValueError, TypeError, IndexError) as error:
            raise AstraError("Invalid target verification response: " + str(error)) from error
