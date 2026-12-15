"""Use RGB-D only inside a bounded OBJECT finish exchange. Astra still selects every skill."""

from dataclasses import asdict, replace

import numpy as np

from ..episode import DirectEpisode
from .depth import assess
from .policy import GuidedEpisode


class DepthEpisode(GuidedEpisode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.offers = 0
        self.pending = None
        self.sample_pair = None

    def read_pair(self, phase):
        io = self.io
        try:
            pair = io.confirmation_camera.capture(io)
        except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.rec.event("confirmation_sensor_error", io.frame, error_type=type(exc).__name__)
            pair = None
        if pair is not None and pair.frame != io.frame:
            pair = None
        name = None
        if pair is not None:
            folder = self.rec.directory / "confirmation_depth"
            folder.mkdir(exist_ok=True)
            path = folder / f"{io.frame:07d}-{phase}.npz"
            name = str(path.relative_to(self.rec.directory))
            np.savez_compressed(
                path,
                frame=pair.frame,
                aligned=pair.aligned,
                down=pair.down,
                **{
                    k + "_" + key: v
                    for k, lens in (("ego", pair.ego), ("near", pair.near))
                    for key, v in asdict(lens).items()
                },
            )
        self.rec.event("confirmation_sample", io.frame, phase=phase, file=name)
        return pair

    def review(self, pool, info):
        self.pending = self.approach_note = None
        # Course review and all navigation before a finish request retain the RGB path.
        if self.mission.on_route:
            return super().review(pool, info)
        self.io.zero()
        self.sample_pair = self.read_pair("verify")
        try:
            # First verify identity independently, using the original unmarked full RGB.
            return DirectEpisode.review(self, pool, info)
        finally:
            self.sample_pair = None

    def defer_object_finish(self, verdict, frame, info):
        if verdict.identity != "confirmed" or verdict.bbox is None:
            self.rec.event(
                "confirmation_skip",
                self.io.frame,
                source_frame=frame,
                reason="unconfirmed_identity",
            )
            return False
        cue = assess(self.sample_pair, frame, verdict.bbox, self.io.bounds, self.cfg)
        offer = (
            cue["step_m"] > 0
            and self.offers < self.cfg["depth_max_checks"]
            and self.actions + 1 < self.cfg["max_actions"]
            and not self.io.sample.contact
        )
        self.rec.event(
            "confirmation_range",
            self.io.frame,
            source_frame=frame,
            measurement=cue,
            offer=offer,
            prior_offers=self.offers,
        )
        if not offer:
            # Neither a depth estimate nor a failed measurement can grant visual success.
            return False
        self.offers += 1
        self.pending = (cue, verdict.bbox)
        self.approach_note = dict(
            status="measured_short_step",
            source_frame=frame,
            observed_surface_m=cue["target_surface_m"],
            max_forward_m=cue["step_m"],
            instruction="The independent RGB review recognized the object. A separate downward sensor "
            "measured floor clearance across the body width, including stopping margin. The target "
            "surface is still beyond comfortable reach. Prefer one move_forward of exactly "
            f"{cue['step_m']:.2f} m, then request finish to remeasure. The base can be below the RGB "
            "frame. Do not back away just to expose it. If the object is lost or a new obstacle "
            "contradicts this, stand or request finish. No other travel is authorized by this check.",
        )
        self.record_feedback(
            dict(info, status="interrupted", reason=self.approach_note["instruction"])
        )
        return True

    def perform(self, d, info):
        pending = self.pending
        self.pending = self.approach_note = None
        if pending is None or d.action in ("observe", "stand"):
            return super().perform(d, info)
        old, box = pending
        # Never execute on a depth frame taken before the model's response.
        now = self.io.frame
        pair = self.read_pair("pre_step")
        fresh = assess(pair, now, box, self.io.bounds, self.cfg)
        cap = min(old["step_m"], fresh["step_m"])
        if d.action != "move_forward" or self.io.sample.contact or self.clearance == "blocked":
            cap = 0.0
        applied = min(d.parameters["distance_m"] or 0.0, cap)
        if applied < self.cfg["min_distance_m"]:
            applied = 0.0
        self.rec.event(
            "confirmation_step",
            now,
            proposed=d.action,
            requested=d.parameters,
            prior_frame=old["frame"],
            measurement=fresh,
            limited_m=applied,
        )
        if not applied:
            self.io.zero()
            self.record_feedback(
                dict(
                    info,
                    status="interrupted",
                    reason="No fresh measured forward step. Stay still and verify again.",
                    end_frame=now,
                )
            )
            return
        d = replace(d, parameters=dict(d.parameters, distance_m=applied))
        self.approach_note = dict(
            status="remeasure",
            instruction="Request finish again on the current "
            "RGB to check the remaining distance before another approach.",
        )
        return super().perform(d, dict(info, parameters=d.parameters))
