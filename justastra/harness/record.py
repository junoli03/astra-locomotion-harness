"""Durable, per-run evidence. Model inputs have their own (credential-free) receipts."""

import hashlib
import json
import subprocess
import time
from pathlib import Path


def read(path):
    return Path(path).read_text(encoding="utf-8")


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Recorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.start = time.monotonic()
        self.events = (self.directory / "events.jsonl").open("x", buffering=1)
        self.trajectory = (self.directory / "trajectory.jsonl").open("x", buffering=1)
        self.video = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "640x480",
                "-framerate",
                "20",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-crf",
                "20",
                "-g",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.directory / "ego.mp4"),
            ],
            stdin=subprocess.PIPE,
        )

    def event(self, kind, frame, **fields):
        record = dict(
            event=kind,
            frame=frame,
            simulation_s=round(frame / 20, 3),
            wall_s=round(time.monotonic() - self.start, 3),
            **fields,
        )
        self.events.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        if kind in (
            "episode_started",
            "action_ended",
            "episode_ended",
            "invalid_decision",
            "finish_review",
        ):
            print(json.dumps(record, ensure_ascii=False), flush=True)

    def capture(self, frame, rgb, row):
        self.video.stdin.write(rgb.tobytes())
        self.trajectory.write(json.dumps(dict(frame=frame, **row), allow_nan=False) + "\n")

    def close(self):
        self.events.close()
        self.trajectory.close()
        self.video.stdin.close()
        if self.video.wait(timeout=60):
            raise RuntimeError("First-person video encoder failed")
