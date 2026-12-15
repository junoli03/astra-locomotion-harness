from __future__ import annotations

import base64
import fcntl
import hashlib
import io
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from PIL import Image


class AstraError(RuntimeError):
    pass


@dataclass(frozen=True)
class AstraConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    api_style: str = "responses"
    timeout_s: float = 120.0
    max_output_tokens: int = 1024

    @classmethod
    def load(cls, env_file: Path | None = None):
        settings = {}
        if env_file is not None and env_file.exists():
            for number, line in enumerate(env_file.read_text().splitlines(), 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    raise AstraError(f"Invalid API configuration line {number}")
                name, value = line.removeprefix("export ").split("=", 1)
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                settings[name.strip()] = value
        settings.update(
            {name: value for name, value in os.environ.items() if name.startswith("ASTRA_")}
        )
        required = ("ASTRA_BASE_URL", "ASTRA_MODEL", "ASTRA_API_KEY")
        missing = [name for name in required if not settings.get(name, "").strip()]
        if missing:
            raise AstraError("Missing standalone API configuration: " + ", ".join(missing))
        config = cls(
            base_url=settings["ASTRA_BASE_URL"].rstrip("/"),
            model=settings["ASTRA_MODEL"],
            api_key=settings["ASTRA_API_KEY"],
            api_style=settings.get("ASTRA_API_STYLE", "responses"),
            timeout_s=float(settings.get("ASTRA_TIMEOUT_S", "120")),
            max_output_tokens=int(settings.get("ASTRA_MAX_OUTPUT_TOKENS", "1024")),
        )
        parsed = urllib.parse.urlsplit(config.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise AstraError(
                "ASTRA_BASE_URL must be an HTTP(S) API base URL, normally ending in /v1"
            )
        if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise AstraError("Use HTTPS for a remote inference endpoint")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise AstraError("Keep credentials in ASTRA_API_KEY, not in the API URL")
        if config.api_style not in ("responses", "chat_completions"):
            raise AstraError("ASTRA_API_STYLE must be responses or chat_completions")
        if (
            not math.isfinite(config.timeout_s)
            or config.timeout_s <= 0
            or config.max_output_tokens < 1
        ):
            raise AstraError("API timeout and output token limit must be positive")
        return config

    def public(self):
        return {
            "model": self.model,
            "api_style": self.api_style,
            "timeout_s": self.timeout_s,
            "max_output_tokens": self.max_output_tokens,
            "credentials_source": "standalone ASTRA_API_KEY",
            "stateless": True,
            "requests_serialized": True,
            "max_http_attempts": 4,
        }


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AstraError("Model endpoint redirected. Set the final API base URL.")


class AstraClient:
    def __init__(self, config):
        self.config = config

    def request_metadata(self):
        return {}

    def make_payload(self, jpeg, target, instruction):
        image_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        description = json.dumps(
            {"target_object": target, "navigation_task": instruction}, ensure_ascii=False
        )
        structured = {"name": "target_visibility", "schema": self.schema, "strict": True}
        if self.config.api_style == "responses":
            return "/responses", {
                "model": self.config.model,
                "store": False,
                "instructions": self.prompt,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": description},
                            {"type": "input_image", "image_url": image_url, "detail": "high"},
                        ],
                    }
                ],
                "text": {"format": {"type": "json_schema", **structured}},
                "max_output_tokens": self.config.max_output_tokens,
            }
        return "/chat/completions", {
            "model": self.config.model,
            "store": False,
            "messages": [
                {"role": "system", "content": self.prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": description},
                        {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}},
                    ],
                },
            ],
            "response_format": {"type": "json_schema", "json_schema": structured},
            "max_completion_tokens": self.config.max_output_tokens,
        }

    def judge(self, rgb, target, instruction, output, deadline=None):
        output.mkdir(parents=True, exist_ok=False)
        image = Image.fromarray(rgb)
        image.save(output / "input.png")
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG", quality=90)
        jpeg = encoded.getvalue()
        (output / "input.jpg").write_bytes(jpeg)
        endpoint, payload = self.make_payload(jpeg, target, instruction)
        body = json.dumps(payload).encode("utf-8")
        metadata = {
            **self.config.public(),
            "endpoint": endpoint,
            "prompt": self.prompt,
            "target": target,
            "instruction": instruction,
            "schema": self.schema,
            "image_jpeg_sha256": hashlib.sha256(jpeg).hexdigest(),
            "request_body_sha256": hashlib.sha256(body).hexdigest(),
            **self.request_metadata(),
        }
        (output / "request.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
        )
        request = urllib.request.Request(
            self.config.base_url + endpoint,
            data=body,
            headers={
                "Authorization": "Bearer " + self.config.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        started = time.perf_counter()
        attempts = []
        http_latency_s = 0.0
        retry_wait_s = 0.0
        lock_wait_s = 0.0
        lock_path = (
            Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
            / "astra-locomotion/requests.lock"
        )
        lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            with lock_path.open("a") as lock:
                if deadline is None:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                else:
                    while True:
                        if time.monotonic() >= deadline:
                            lock_wait_s = time.perf_counter() - started
                            raise AstraError("Episode deadline while waiting for Astra lock")
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
                lock_wait_s = time.perf_counter() - started
                for attempt in range(1, 5):
                    remaining = (
                        deadline - time.monotonic()
                        if deadline is not None
                        else self.config.timeout_s
                    )
                    if remaining <= 0:
                        raise AstraError("Episode deadline before visibility request")
                    attempt_started = time.perf_counter()
                    try:
                        with urllib.request.build_opener(NoRedirect).open(
                            request, timeout=min(self.config.timeout_s, remaining)
                        ) as response:
                            raw = json.loads(response.read().decode("utf-8"))
                    except urllib.error.HTTPError as error:
                        elapsed_s = time.perf_counter() - attempt_started
                        http_latency_s += elapsed_s
                        retry_after = error.headers.get("Retry-After") if error.headers else None
                        attempts.append(
                            {
                                "attempt": attempt,
                                "http_status": error.code,
                                "latency_s": elapsed_s,
                                "retry_after": retry_after,
                            }
                        )
                        (output / "attempts.json").write_text(
                            json.dumps(attempts, ensure_ascii=False, indent=2) + "\n"
                        )
                        if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                            raise
                        delay_s = min(60.0, 30.0 * 2 ** (attempt - 1))
                        if retry_after:
                            try:
                                delay_s = max(delay_s, float(retry_after))
                            except ValueError:
                                try:
                                    delay_s = max(
                                        delay_s,
                                        (
                                            parsedate_to_datetime(retry_after)
                                            - datetime.now(timezone.utc)
                                        ).total_seconds(),
                                    )
                                except (TypeError, ValueError):
                                    pass
                        if not math.isfinite(delay_s) or delay_s > 300:
                            raise
                        if deadline is not None and time.monotonic() + delay_s >= deadline:
                            raise AstraError(
                                "Episode deadline prevents visibility retry"
                            ) from error
                        attempts[-1]["retry_delay_s"] = delay_s
                        (output / "attempts.json").write_text(
                            json.dumps(attempts, ensure_ascii=False, indent=2) + "\n"
                        )
                        print(
                            json.dumps(
                                {
                                    "phase": "astra_api_retry",
                                    "attempt": attempt,
                                    "http_status": error.code,
                                    "wait_s": delay_s,
                                }
                            ),
                            flush=True,
                        )
                        remaining_s = delay_s
                        while remaining_s > 0:
                            interval_s = min(30.0, remaining_s)
                            time.sleep(interval_s)
                            remaining_s -= interval_s
                        retry_wait_s += delay_s
                        continue
                    elapsed_s = time.perf_counter() - attempt_started
                    http_latency_s += elapsed_s
                    attempts.append(
                        {"attempt": attempt, "http_status": 200, "latency_s": elapsed_s}
                    )
                    (output / "attempts.json").write_text(json.dumps(attempts, indent=2) + "\n")
                    break
            (output / "response.json").write_text(
                json.dumps(raw, ensure_ascii=False, indent=2) + "\n"
            )
            visibility = self.parse_response(raw)
        except Exception as error:
            message = (
                f"Astra HTTP {error.code}"
                if isinstance(error, urllib.error.HTTPError)
                else (
                    str(error)
                    if isinstance(error, AstraError)
                    else f"Astra request failed ({type(error).__name__})"
                )
            )
            (output / "error.json").write_text(
                json.dumps(
                    {
                        "error": message,
                        "latency_s": http_latency_s,
                        "total_elapsed_s": time.perf_counter() - started,
                        "lock_wait_s": lock_wait_s,
                        "retry_wait_s": retry_wait_s,
                    }
                )
                + "\n"
            )
            raise AstraError(message) from None
        result = {
            **asdict(visibility),
            "latency_s": http_latency_s,
            "total_elapsed_s": time.perf_counter() - started,
            "lock_wait_s": lock_wait_s,
            "retry_wait_s": retry_wait_s,
            "http_attempts": len(attempts),
        }
        (output / "decision.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        return visibility
