"""Astra's place map and evidence are private to one episode."""

import math
import time
from dataclasses import asdict

from justastra.harness.executor import unstable
from justastra.harness.record import save
from justastra.v02.recovery import pose

from ..episode import DirectEpisode
from .route_history import RouteHistory
from .sweep import angle_relative, refs, sweep


class SpatialEpisode(DirectEpisode):
    def __init__(self, *args, api):
        super().__init__(*args)
        self.api = api
        self.rev = self.cfg["spatial_revision"]
        self.layout = None
        self.survey = None
        self.finish_history = RouteHistory() if self.cfg.get("finish_review") == "route" else None
        self.limit_checked = False

    def request(self, pool, role, client):
        # Sample before the API wait. Never use the native simulator pose for review.
        remember = self.finish_history is not None and role == "action"
        if remember:
            start = pose(self.io.sample)
        answer, source, stale = super().request(pool, role, client)
        if remember and not stale:
            self.finish_history.observe(source, start, self.frames[source])
        return answer, source, stale

    def object_reviewer(self, frame):
        if self.finish_history is None:
            return super().object_reviewer(frame)
        from ..clients import RouteObjectReview

        here = pose(self.io.sample)
        images = self.finish_history.references(self.rec.directory, self.survey, frame, here)
        self.rec.event(
            "finish_evidence",
            frame,
            policy="route",
            source_frame=frame,
            history_frames=[r["frame"] for r in images],
            primary_only=not images,
        )
        if not images:
            return super().object_reviewer(frame)
        return RouteObjectReview(self.api, frame, here, images)

    def survey_layout(self, pool):
        from astra_locomotion.transport import AstraError

        from .vision import Layout

        state = dict(
            **self.mission.context(),
            primary="current RGB after the sweep",
            survey_order="counterclockwise, episode-local angles",
            yaw_left_deg=self.survey["yaw_left_deg"],
        )
        for _ in range(2):
            if time.monotonic() >= self.deadline:
                return False
            try:
                client = Layout(self.api, state, refs(self.rec.directory, self.survey))
                answer, used, moved = self.request(pool, "layout", client)
                if moved:
                    continue
                self.layout = asdict(answer)
                self.rec.event("layout", self.io.frame, source_frame=used, layout=self.layout)
                save(self.rec.directory / "layout.json", self.layout)
                return True
            except AstraError:
                self.invalid += 1
                self.rec.event("invalid_decision", self.io.frame, count=self.invalid, role="layout")
                if self.invalid >= self.cfg["max_invalid_decisions"]:
                    break
        return False

    def loop(self, pool):
        if self.finish_history is not None:
            self.rec.event(
                "finish_review_policy",
                self.io.frame,
                version=self.cfg["version"],
                policy="route",
                max_refs=RouteHistory.MAX_REFS,
                review_at_action_limit=self.cfg.get("review_at_action_limit", False),
            )
        self.survey = sweep(self.io, self.cfg, self.deadline)
        self.flush_touches()
        if self.survey["status"] != "complete":
            return "scan_" + self.survey["status"]
        if self.rev >= 121 and not self.survey_layout(pool):
            return "layout_unavailable"
        terminal = super().loop(pool)
        if terminal == "action_budget_exhausted" and self.cfg.get("review_at_action_limit"):
            return self.review_last_motion(pool) or terminal
        return terminal

    def review_last_motion(self, pool):
        """At most one post-move assessment, within the original deadline. No new action."""
        last = self.feedback or {}
        if (
            self.limit_checked
            or self.actions != self.cfg["max_actions"]
            or not self.cfg.get("review_at_action_limit")
            or self.finish_history is None
            or self.mission.mode != "object"
            or self.mission.on_route
            or last.get("phase") != "OBJECT"
            or last.get("action") in (None, "finish")
            or last.get("end_frame") != self.io.frame
            or last.get("status") != "completed"
            or last.get("target_status") != "confirmed"
            or self.io.sample.contact
            or unstable(self.io.sample, self.cfg)
            or time.monotonic() >= self.deadline
        ):
            return None
        from astra_locomotion.transport import AstraError

        self.limit_checked = True
        self.rec.event(
            "limit_review",
            self.io.frame,
            prior_action=last["action"],
            prior_source=last["source_frame"],
            actions=self.actions,
        )
        try:
            return self.review(pool, dict(trigger="action_limit"))
        except AstraError:
            self.io.zero()
            self.invalid += 1
            self.rec.event("limit_review_result", self.io.frame, status="request_error")
            return None

    def context(self):
        state = super().context()
        if self.layout:
            here = pose(self.io.sample)
            sector = self.survey["frames"][self.layout["selected_sector"]]
            state["initial_rgb_map"] = self.layout
            state["initial_landmark_direction"] = dict(
                original_ray_left_deg=angle_relative(sector["yaw_left_deg"], math.degrees(here[2])),
                displacement_from_origin_m=round(math.hypot(*here[:2]), 2),
                warning="Rotation of an old ray, not a current bearing after translation. Re-identify visually.",
            )
        return state

    def references(self, memory):
        past = super().references(memory)
        if not self.layout:
            return refs(self.rec.directory, self.survey) + past if self.actions == 0 else past
        if self.actions < 3:
            anchor = refs(self.rec.directory, self.survey)[self.layout["selected_sector"]]
            return [anchor] + past
        return past


def make_episode(api, io, scorer, mission, cfg, prompt):
    from ..clients import CourseReview, ObjectReview
    from .action import SpatialActor, instructions
    from .policy import GuidedEpisode

    prompt += (
        "\nYou completed an initial 360 degree physical survey. The selected sector and "
        "map describe the starting point. Angles are measured LEFT, negative means right. "
        "Use the map to select an opening and a room to inspect. Treat likely locations as "
        "hypotheses, prefer new evidence, and plan to go around solid barriers. First observe "
        "the chosen exit frontally or move toward visible free space that leads to it. "
        "Do not repeat the opening scan. Do not go through furniture to a visible target."
    )
    prompt += "\n" + instructions(cfg["spatial_revision"])
    cls = GuidedEpisode if cfg["spatial_revision"] >= 122 else SpatialEpisode
    if cfg.get("confirmation_depth"):
        from .depth_episode import DepthEpisode

        cls = DepthEpisode
    return cls(
        io,
        scorer,
        mission,
        cfg,
        lambda state, images: SpatialActor(api, state, images, cfg, prompt),
        lambda: ObjectReview(api, "stop"),
        lambda goal, images: CourseReview(api, goal, images),
        prompt,
        api=api,
    )
