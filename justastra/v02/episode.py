import json
import os
from pathlib import Path

from justastra.harness.episode import Episode
from justastra.harness.record import save
from justastra.v02.body import overlay
from justastra.v02.config import body_enabled
from justastra.v02.recovery import Recovery, pose, relative, signature
from justastra.v02.schema import skills
from justastra.v02.skills import DIRECTIONS, execute, target


class RecoveryEpisode(Episode):
    def __init__(self, *args):
        super().__init__(*args)
        self.recovery = Recovery(self.cfg)
        self.start_pose = pose(self.io.sample)
        self.motion_request = (0.0, 0.0, 0.0)
        self.source_rgb = self.io.store_rgb(self.io.frame, self.io.rgb)
        self.source_signature = signature(self.io.rgb)
        calibration = os.getenv("ASTRA_SKILL_CALIBRATION")
        self.calibration = (
            json.loads(Path(calibration).expanduser().read_text()) if calibration else {}
        )
        save(self.rec.directory / "skill-calibration.json", self.calibration)
        self.rec.event(
            "v02_configuration",
            self.io.frame,
            version=self.cfg["version"],
            arm=self.cfg["arm"],
            config=self.cfg,
            body_overlay=body_enabled(self.cfg),
            lateral=self.cfg["arm"] in ("C", "D"),
        )

    def context(self):
        self.flush_touches()
        state = super().context()
        here = pose(self.io.sample)
        state.update(
            recovery=self.recovery.context(here, self.actions),
            available_skills=skills(self.cfg),
            calibrated_skills={
                key: value
                for key, value in self.calibration.get("actor_summary", {}).items()
                if key in skills(self.cfg) or (key in DIRECTIONS and self.cfg["arm"] in ("C", "D"))
            },
            body_guide=body_enabled(self.cfg),
        )
        if body_enabled(self.cfg):
            state["body_bounds_m"] = self.io.bounds
        if self.cfg["arm"] in ("C", "D"):
            state["action_limits"]["max_lateral_m"] = self.cfg["max_lateral_m"]
        return state

    def references(self, memory):
        refs = super().references(memory)
        if self.recovery.failures:
            last = self.recovery.failures[-1]
            for key in ("previous_rgb", "current_rgb"):
                path = self.rec.directory / last[key]
                refs.append(
                    dict(role="failure_" + key, source_image=last[key], jpeg=path.read_bytes())
                )
        if body_enabled(self.cfg):
            data = overlay(self.io.rgb, self.io.camera, self.io.odom, self.io.bounds, self.cfg)
            refs.append(
                dict(
                    role="current_ego_body_geometry_same_frame",
                    source_image=f"derived-from-current-{self.io.frame}",
                    jpeg=data,
                )
            )
        return refs

    def flush_touches(self):
        for x in self.io.new_touches:
            driving = x["phase"].startswith("executing_")
            start = self.start_pose if driving else x["pose"]
            req = self.motion_request if driving else (0.0, 0.0, 0.0)
            self.add_failure(
                x["phase"].removeprefix("executing_"),
                req,
                relative(start, x["pose"]),
                start,
                x["pose"],
                x["previous_rgb"],
                x["current_rgb"],
                x["frame"],
                x["side"],
                "contact",
                self.source_signature if driving else None,
            )
        self.io.new_touches.clear()

    def add_failure(self, action, req, actual, start, at, before, after, frame, side, reason, sig):
        item = self.recovery.record_failure(
            self.actions,
            action,
            req,
            actual,
            start,
            at,
            before,
            after,
            dict(frame=frame, simulation_s=round(frame * self.io.tick_s, 3)),
            side,
            reason,
            sig,
        )
        self.rec.event("collision_memory", frame, failure=item)
        return item

    def perform(self, decision, info):
        self.flush_touches()
        io = self.io
        self.start_pose = pose(io.sample)
        self.source_signature = signature(io.rgb)
        self.motion_request = target(decision.action, decision.parameters)
        self.source_rgb = io.store_rgb(io.frame, io.rgb)
        blocked = self.recovery.guard(
            self.actions, self.start_pose, self.motion_request, self.source_signature
        )
        if blocked is not None:
            io.zero()
            self.rec.event(
                "repeated_failed_action",
                io.frame,
                failed_route_id=blocked,
                action=decision.action,
                estimated_pose=self.start_pose,
                request=self.motion_request,
            )
            self.record_feedback(
                {
                    **info,
                    "status": "repeated_failed_action",
                    "reason": "similar failed approach with unchanged RGB",
                    "failed_route_id": blocked,
                    "end_frame": io.frame,
                }
            )
            return
        io.phase = "executing_" + decision.action
        self.locomotion_actions += 1
        self.rec.event(
            "action_started", io.frame, skill=decision.action, parameters=decision.parameters
        )
        fb = execute(io, decision.action, decision.parameters, self.cfg, self.deadline)
        physical_touch = any(x["phase"] == io.phase for x in io.new_touches)
        self.flush_touches()
        if (
            fb["status"] in ("blocked", "collision", "no_progress", "timeout")
            and not physical_touch
        ):
            at = pose(io.sample)
            self.add_failure(
                decision.action,
                self.motion_request,
                relative(self.start_pose, at),
                self.start_pose,
                at,
                self.source_rgb,
                io.store_rgb(io.frame, io.rgb),
                io.frame,
                io.contact_side,
                fb["status"],
                self.source_signature,
            )
        self.record_feedback({**info, **fb, "end_frame": io.frame})
        if fb["status"] == "unstable":
            io.zero()

    def record_feedback(self, fb):
        end = pose(self.io.sample)
        drove = (
            fb.get("start_frame") is not None
            and fb["action"] != "finish"
            and fb["status"] not in ("interrupted", "unstable")
        )
        start = self.start_pose if drove else end
        req = target(fb["action"], fb.get("parameters", {})) if drove else (0.0, 0.0, 0.0)
        transition = self.recovery.finish_step(
            self.actions, fb["action"], fb["status"], start, end, req, self.io.frame
        )
        if transition:
            self.rec.event(transition["event"], self.io.frame, transition=transition)
        super().record_feedback(fb)
        save(
            self.rec.directory / "collision-memory.json",
            dict(
                failures=list(self.recovery.failures),
                transitions=self.recovery.events,
                active=self.recovery.active,
            ),
        )

    def run(self):
        try:
            return super().run()
        finally:
            self.flush_touches()
            if self.recovery.active:
                event = dict(
                    event="recovery_end",
                    outcome="episode_ended",
                    step=self.actions,
                    frame=self.io.frame,
                    pose=pose(self.io.sample),
                    used=self.recovery.active["used"],
                )
                self.recovery.events.append(event)
                self.rec.event("recovery_end", self.io.frame, transition=event)
            save(
                self.rec.directory / "collision-memory.json",
                dict(
                    failures=list(self.recovery.failures),
                    transitions=self.recovery.events,
                    active=None,
                ),
            )
