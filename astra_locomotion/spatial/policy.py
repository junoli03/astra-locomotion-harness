"""Online place updates, independent last-step checks, and bounded local braking."""

import time
from dataclasses import asdict

from justastra.harness.record import save
from justastra.v02.recovery import pose
from justastra.v02.schema import parse

from .clearance import Clearance
from .episode import SpatialEpisode
from .map import PlaceMemory
from .ranging import estimate, sighting


def recheck_needed(answer, used, maximum):
    return used < maximum and answer.status in ("safe_short_advance", "uncertain")


class GuidedEpisode(SpatialEpisode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.places = PlaceMemory(self.cfg)
        self.guard = Clearance(self.cfg, self.io.bounds, self.io.camera)
        self.seen_contact = 0
        self.clearance = "unknown"
        self.candidate = None
        self.range_cue = None
        self.probes = 0
        self.approach_note = None

    def context(self):
        state = super().context()
        here = pose(self.io.sample)
        state["place_memory"] = self.places.summary()
        if self.rev >= 124:
            state["obstacle_points_body_m"] = [
                [round(x, 2), round(y, 2)] for x, y in self.guard.nearby(here, self.actions + 1)
            ]
        if self.rev >= 126:
            if self.recovery.failures:
                for item in reversed(self.recovery.failures):
                    if item["id"] <= self.seen_contact:
                        break
                    if item["reason"] == "contact":
                        self.guard.contact(
                            item["collision_side"], item["step"], item["estimated_relative_pose"]
                        )
                        self.seen_contact = item["id"]
                        break
            state["recent_side_contact"] = self.guard.warning(self.actions + 1, here)
        if self.rev >= 127:
            if (
                self.candidate
                and self.actions + 1 - self.candidate["step"] > self.cfg["reference_age"]
            ):
                self.candidate = self.range_cue = None
            state["target_history"] = dict(
                prior_box=self.candidate["box"] if self.candidate else None,
                scale_or_parallax=self.range_cue,
            )
        if self.rev >= 128:
            state["last_approach_check"] = self.approach_note
        return state

    def image(self, frame, role):
        path = self.frames[frame]
        return dict(
            role=role,
            source_image=str(path.relative_to(self.rec.directory)),
            jpeg=path.read_bytes(),
        )

    def references(self, memory):
        images = super().references(memory)
        if self.candidate:
            images.append(self.image(self.candidate["frame"], "prior_target_view"))
        return images

    def request(self, pool, role, client):
        here = pose(self.io.sample)
        od = self.io.odom
        posture = (od.roll, od.pitch, od.height)
        answer, source, moved = super().request(pool, role, client)
        if role != "action" or moved:
            return answer, source, moved
        extra = client.observed
        step = self.actions + 1
        self.places.observe(step, source, here, extra["route_note"])
        if self.rev >= 124:
            self.clearance = extra["clearance"]
            self.guard.update(step, source, here, posture, extra["floor_contacts"])
        if self.rev >= 127 and not self.mission.on_route:
            box = extra["target_box"]
            if box and answer.target_status in ("confirmed", "candidate", "uncertain"):
                cur = sighting(box, source, step, here, self.io.camera, posture)
                self.range_cue = (
                    estimate(self.candidate, cur, self.cfg) if extra["same_instance"] else None
                )
                self.candidate = cur
            else:
                self.range_cue = None
        self.rec.event(
            "visual_update",
            self.io.frame,
            source_frame=source,
            observed=extra,
            approximate_range=self.range_cue,
            local_points=self.guard.nearby(here, step),
        )
        return answer, source, moved

    def perform(self, d, info):
        if self.rev >= 125:
            act, change = self.guard.guard(
                d, pose(self.io.sample), self.actions, self.clearance, self.rev
            )
            if change:
                self.rec.event("clearance_guard", self.io.frame, skill=d.action, **change)
                info = dict(info, body_check=change)
                if act is None:
                    self.io.zero()
                    self.record_feedback(
                        dict(
                            info,
                            status="interrupted",
                            reason=change["reason"],
                            end_frame=self.io.frame,
                        )
                    )
                    return
                d = parse(asdict(act), self.cfg)
                info["parameters"] = d.parameters
        super().perform(d, info)

    def record_feedback(self, fb):
        self.places.feedback(fb)
        super().record_feedback(fb)
        save(self.rec.directory / "place_memory.json", self.places.summary())

    def reassess(self, pool, stage, state, images):
        from .reviews import Review

        client = Review(self.api, stage, state, images)
        result, used, moved = self.request(pool, stage, client)
        self.rec.event(
            stage + "_assessment",
            self.io.frame,
            source_frame=used,
            status=result.status,
            assessment=asdict(result),
            stale=moved,
        )
        return None if moved else result

    def step(self, pool):
        if self.rev >= 129 and self.places.stalled(self.actions):
            self.places.last_replan = self.actions
            self.places.counter += 1
            here = pose(self.io.sample)
            images = [
                self.image(f, f"prior_ego_frame_{f}")
                for f in self.places.recent_views(here, self.frames)
            ]
            state = dict(
                **self.mission.context(),
                starting_map=self.layout,
                recent=self.places.summary(),
                previous_execution=self.feedback,
            )
            review = self.reassess(pool, "reroute", state, images)
            if review:
                self.places.revisions.append(dict(frame=self.io.frame, **asdict(review)))
            if time.monotonic() >= self.deadline:
                return "wall_time_limit"
        return super().step(pool)

    def review(self, pool, info):
        if self.rev >= 128 and not self.mission.on_route and self.probes < self.cfg["max_rechecks"]:
            self.probes += 1
            images = [
                v
                for v in super().references({"reference_frames": []})
                if v["role"].startswith("current_ego_body")
            ]
            frames = self.places.recent_views(pose(self.io.sample), self.frames, count=2)
            images.extend(self.image(f, f"prior_ego_frame_{f}") for f in frames)
            state = dict(
                task=self.task,
                primary="current unmodified RGB",
                body_bounds_m=self.io.bounds,
                center_cue=self.range_cue,
            )
            review = self.reassess(pool, "approach", state, images)
            if time.monotonic() >= self.deadline:
                return "wall_time_limit"
            if review is None or recheck_needed(review, self.probes - 1, self.cfg["max_rechecks"]):
                self.approach_note = dict(step=self.actions, **asdict(review)) if review else None
                reason = (
                    review.evidence + " " + review.suggestion if review else "standing view moved"
                )
                self.record_feedback(dict(info, status="interrupted", reason=reason))
                return None
        return super().review(pool, info)
