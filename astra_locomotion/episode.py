"""One decision per skill. Success labels are never inputs to the next action."""

import time
from dataclasses import asdict

from justastra.harness.executor import unstable
from justastra.harness.record import save
from justastra.v02.episode import RecoveryEpisode

from .bounds import bounds


class DirectEpisode(RecoveryEpisode):
    def __init__(self, io, evaluator, mission, cfg, maker, finish_maker, course_maker, prompt):
        super().__init__(io, evaluator, mission.instruction, cfg, maker, finish_maker, prompt)
        self.mission = mission
        self.course_maker = course_maker

    def context(self):
        ctx = {**super().context(), **self.mission.context()}
        if self.cfg.get("per_skill_limits"):
            ctx["skill_bounds"] = bounds(self.cfg)
            ctx["action_limits"]["max_diagonal_m"] = self.cfg["max_lateral_m"]
        return ctx

    def course_refs(self):
        # Include an earlier approach view, not three near-identical standing frames.
        past = sorted(f for f in self.frames if f < self.io.frame)
        refs = []
        if not past:
            return refs
        for index in sorted({max(0, len(past) - n) for n in (6, 3, 1)}):
            f = past[index]
            path = self.frames[f]
            refs.append(
                dict(
                    role=f"earlier_frame_{f}",
                    jpeg=path.read_bytes(),
                    source_image=str(path.relative_to(self.rec.directory)),
                )
            )
        return refs

    def defer_object_finish(self, verdict, frame, info):
        return False

    def object_reviewer(self, frame):
        return self.finish_maker()

    def review_feedback(self, info, status, reason):
        if info.get("trigger") == "action_limit":
            # This is a sensor check, not an action selected by the navigator.
            self.rec.event("limit_review_result", self.io.frame, status=status, reason=reason)
        else:
            self.record_feedback({**info, "status": status, "reason": reason})

    def review(self, pool, info):
        self.finish_requests += 1
        frame = self.io.frame
        self.io.zero()
        route = self.mission.on_route
        if route:
            client = self.course_maker(self.mission.goal, self.course_refs())
        else:
            client = self.object_reviewer(frame)
            frozen = self.evaluator.snapshot(frame)
        role = "course_review" if route else "finish"
        verdict, used, moved = self.request(pool, role, client)
        if used != frame:
            raise RuntimeError("Review and camera ticks differ")
        self.rec.event(
            "course_review" if route else "finish_review",
            self.io.frame,
            source_frame=frame,
            verification=asdict(verdict),
            stale=moved,
        )
        if time.monotonic() >= self.deadline:
            return "wall_time_limit"
        confirmed = verdict.status == "reached" if route else verdict.stop_confirmed()
        if not route and not moved and self.defer_object_finish(verdict, frame, info):
            return None
        if moved or not confirmed:
            reason = "view changed while standing" if moved else verdict.evidence
            self.review_feedback(info, "interrupted", reason)
            return None
        if route:
            done = self.mission.accept_course(verdict, frame)
            self.rec.event("checkpoint_confirmed", self.io.frame, **self.mission.context())
            save(self.rec.directory / "checkpoints.json", self.mission.accepted)
            self.record_feedback({**info, "status": "completed", "reason": verdict.evidence})
            if not done:
                return None
            self.finish_frame = frame
            return "course_visual_confirmed"
        self.finish_frame = frame
        self.review_feedback(info, "completed", verdict.evidence)
        self.success, self.instances = self.evaluator.score_finish(frozen, verdict.bbox)
        return "finish_visual_confirmed"

    def step(self, pool):
        state = self.context()
        actor = self.maker(state, self.references(state["memory"]))
        d, source, stale = self.request(pool, "action", actor)
        self.actions += 1
        self.rec.event(
            "decision",
            self.io.frame,
            phase=state["active_phase"],
            source_frame=source,
            decision=asdict(d),
            stale=stale,
        )
        if time.monotonic() >= self.deadline:
            return "wall_time_limit"
        info = dict(
            action=d.action,
            parameters=d.parameters,
            source_frame=source,
            start_frame=self.io.frame,
            observation=d.observation,
            expected_result=d.expected_result,
            current_goal=d.current_goal,
            target_status=d.target_status,
            phase=state["active_phase"],
        )
        if unstable(self.io.sample, self.cfg):
            repeated = self.feedback and self.feedback["status"] == "unstable"
            self.io.zero()
            self.record_feedback({**info, "status": "unstable", "reason": "unsafe posture"})
            return "unstable" if repeated else None
        if stale:
            self.io.zero()
            self.record_feedback({**info, "status": "interrupted", "reason": "stale view"})
            return None
        self.memory.observe(d.memory_update, source)
        self.rec.event("memory_update", self.io.frame, source_frame=source, entries=d.memory_update)
        if d.action == "finish":
            return self.review(pool, info)
        self.perform(d, info)

    def loop(self, pool):
        from astra_locomotion.transport import AstraError

        self.rec.event("mission", self.io.frame, **self.mission.context())
        while self.actions < self.cfg["max_actions"]:
            if time.monotonic() >= self.deadline:
                return "wall_time_limit"
            try:
                terminal = self.step(pool)
                if terminal:
                    return terminal
            except AstraError as exc:
                self.io.zero()
                self.invalid += 1
                self.feedback = dict(
                    action="decision_validation",
                    status="interrupted",
                    reason="Model request failed or returned an invalid response",
                )
                detail = getattr(exc, "bounds_feedback", None)
                if detail and self.cfg.get("per_skill_limits"):
                    self.feedback.update(detail)
                self.rec.event(
                    "invalid_decision",
                    self.io.frame,
                    count=self.invalid,
                    error_type=type(exc).__name__,
                    feedback=self.feedback,
                )
                if self.invalid >= self.cfg["max_invalid_decisions"]:
                    return "decision_error_budget"
        return "action_budget_exhausted"
