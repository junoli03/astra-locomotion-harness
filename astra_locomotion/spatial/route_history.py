"""Bounded first-person evidence for one episode. No labels or evaluator access."""

import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


def odometry(pose):
    x, y, yaw = pose
    return [round(x, 2), round(y, 2), round(math.degrees(math.remainder(yaw, math.tau)), 1)]


@dataclass(frozen=True)
class View:
    frame: int
    pose: tuple
    path: Path

    def separation(self, other):
        turn = abs(math.remainder(self.pose[2] - other.pose[2], math.tau))
        # Roughly a footstep or a change in viewpoint. This is sampling, not a place ID.
        return max(math.dist(self.pose[:2], other.pose[:2]) / 0.24, turn / math.radians(22))


class RouteHistory:
    SECTORS = 4
    TRAIL = 8
    MAX_REFS = SECTORS + TRAIL

    def __init__(self):
        self.views = []  # one path and encoder pose per valid action, bounded by the episode budget

    def observe(self, frame, pose, path):
        if self.views and frame <= self.views[-1].frame:
            return
        if all(math.isfinite(x) for x in pose):
            self.views.append(View(frame, tuple(pose), Path(path)))

    def trail(self, frame, here):
        current = View(frame, tuple(here), Path())
        candidates = [
            v
            for v in self.views
            if v.frame < frame and v.path.is_file() and v.separation(current) >= 1
        ]
        chosen = []
        if candidates:
            chosen.append(candidates.pop(0))
        # Keep earlier doorways even if there have been many small adjustments at the end.
        while candidates and len(chosen) < self.TRAIL:

            def novelty(v):
                return min(v.separation(p) for p in chosen + [current])

            view = max(candidates, key=novelty)
            if novelty(view) < 1:
                break
            chosen.append(view)
            candidates.remove(view)
        return sorted(chosen, key=lambda v: v.frame)

    def references(self, directory, survey, frame, here):
        directory = Path(directory).resolve()
        result, seen = [], set()

        def add(kind, f, path, pose):
            path = path.resolve()
            if f >= frame or not path.is_relative_to(directory):
                return
            source = path.relative_to(directory)
            if not (
                (kind == "survey" and source.parts[0] == "feedback_frames")
                or (
                    kind == "travel"
                    and len(source.parts) == 3
                    and source.parts[0] == "requests"
                    and source.parts[1].endswith("_action")
                    and path.name == "input.jpg"
                )
            ):
                return
            try:
                jpeg = path.read_bytes()
            except OSError:
                return
            digest = sha256(jpeg).digest()
            if not jpeg or digest in seen or any(r["frame"] == f for r in result):
                return
            seen.add(digest)
            result.append(
                dict(
                    frame=f,
                    role=f"earlier_{kind}_frame_{f}",
                    jpeg=jpeg,
                    source_image=str(source),
                    odometry=odometry(pose),
                )
            )

        if survey and survey.get("status") == "complete" and survey["end"] <= frame:
            shots = survey["frames"]
            for k in range(min(len(shots), self.SECTORS)):
                shot = shots[k * len(shots) // self.SECTORS]
                add(
                    "survey",
                    shot["frame"],
                    directory / shot["image"],
                    (0.0, 0.0, math.radians(shot["yaw_left_deg"])),
                )
        for shot in self.trail(frame, here):
            add("travel", shot.frame, shot.path, shot.pose)
        return sorted(result, key=lambda r: r["frame"])
