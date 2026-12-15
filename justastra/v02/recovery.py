"""Episode-local failure memory and a bounded, non-planning recovery state machine."""

import math
from collections import deque

import numpy as np
from PIL import Image


def pose(sample):
    return [float(sample.x), float(sample.y), float(sample.yaw)]


def signature(rgb):
    pic = (
        np.asarray(Image.fromarray(rgb).resize((16, 12), Image.Resampling.BILINEAR), dtype=float)
        / 255
    )
    return pic - np.median(pic, axis=(0, 1))


def turn_difference(a, b):
    return abs(math.degrees(math.remainder(a - b, math.tau)))


def relative(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    c, s = math.cos(a[2]), math.sin(a[2])
    return [
        round(c * dx + s * dy, 3),
        round(-s * dx + c * dy, 3),
        round(math.degrees(math.remainder(b[2] - a[2], math.tau)), 2),
    ]


def route_points(start, request):
    x, y, yaw = request
    length = math.hypot(x, y)
    points = []
    for t in np.linspace(0.0, 1.0, 15):
        a = math.radians(yaw) * t
        if abs(a) > 1e-6:
            dx = t * (x * math.sin(a) - y * (1 - math.cos(a))) / a
            dy = t * (x * (1 - math.cos(a)) + y * math.sin(a)) / a
        else:
            dx, dy = x * t, y * t
        c, s = math.cos(start[2]), math.sin(start[2])
        points.append((start[0] + c * dx - s * dy, start[1] + s * dx + c * dy))
    return points, length


class Recovery:
    def __init__(self, cfg):
        self.c = cfg
        self.history = deque(maxlen=cfg["collision_memory_capacity"])
        self.failures = deque(maxlen=cfg["collision_memory_capacity"])
        self.traces = {}
        self.active = None
        self.events = []
        self.cooldown_until = 0
        self.last_outcome = None
        self.sequence = 0

    def record_failure(
        self, step, action, request, actual, start, at, before, after, stamp, side, why, sig
    ):
        near = [
            f
            for f in self.failures
            if step - f["step"] <= self.c["max_failure_age"]
            and math.dist(f["estimated_relative_pose"][:2], at[:2]) <= self.c["contact_radius_m"]
        ]
        self.sequence += 1
        rec = dict(
            id=self.sequence,
            step=step,
            action=action,
            requested_motion=list(request),
            actual_motion=list(actual),
            start_pose=list(start),
            estimated_relative_pose=list(at),
            heading_deg=round(math.degrees(at[2]), 2),
            timestamp=stamp,
            collision_side=side,
            previous_rgb=before,
            current_rgb=after,
            repeated_collision_count=sum(x["reason"] == "contact" for x in near)
            if why == "contact"
            else 0,
            reason=why,
        )
        if len(self.failures) == self.failures.maxlen:
            self.traces.pop(self.failures[0]["id"], None)
        self.failures.append(rec)
        self.traces[rec["id"]] = sig
        return rec

    def guard(self, step, here, request, sig):
        if not any(request):
            return None
        c = self.c
        path, length = route_points(here, request)
        for f in reversed(self.failures):
            old = f["requested_motion"]
            start = f["start_pose"]
            if step - f["step"] > c["max_failure_age"] or not any(old):
                continue
            if (
                math.dist(here[:2], start[:2]) > c["blocking_start_radius_m"]
                or turn_difference(here[2], start[2]) > c["similar_heading_deg"]
            ):
                continue
            past = self.traces[f["id"]]
            if (
                sig is not None
                and past is not None
                and np.mean(np.max(np.abs(sig - past), axis=2) > c["changed_view_delta"])
                >= c["changed_view_fraction"]
            ):
                continue
            old_len = math.hypot(*old[:2])
            if length and old_len:
                if (
                    turn_difference(
                        here[2] + math.atan2(request[1], request[0]),
                        start[2] + math.atan2(old[1], old[0]),
                    )
                    > c["similar_trajectory_deg"]
                ):
                    continue
                if abs(request[2] - old[2]) > c["similar_trajectory_deg"]:
                    continue
                hit = f["estimated_relative_pose"][:2]
                if length + c["route_length_slack_m"] < math.dist(here[:2], hit):
                    continue
                if min(math.dist(pt, hit) for pt in path) > c["blocking_start_radius_m"]:
                    continue
            elif (
                length
                or old_len
                or request[2] * old[2] <= 0
                or abs(request[2]) + c["similar_heading_deg"] < abs(f["actual_motion"][2])
            ):
                continue
            return f["id"]
        return None

    def _trigger(self, step):
        c = self.c
        hist = list(self.history)
        if not hist:
            return None
        last = hist[-1]
        if last["status"] == "repeated_failed_action":
            return "repeated_failed_action"
        hits = [
            f
            for f in self.failures
            if f["reason"] == "contact" and step - f["step"] <= c["max_failure_age"]
        ]
        n = c["repeat_region_count"]
        if (
            len(hits) >= n
            and hits[-1]["step"] == step
            and all(
                math.dist(x["estimated_relative_pose"][:2], hits[-1]["estimated_relative_pose"][:2])
                <= c["contact_radius_m"]
                for x in hits[-n:]
            )
        ):
            return "repeated_local_contact"
        tail = hist[-c["no_progress_count"] :]
        if len(tail) == c["no_progress_count"] and all(
            math.dist(x["end"][:2], tail[0]["start"][:2]) < c["no_progress_radius_m"] for x in tail
        ):
            return "no_translation_progress"
        translations = [h for h in hist[-c["combo_window"] :] if math.hypot(*h["request"][:2])]
        n = c["undertravel_count"]
        if len(translations) >= n and all(h["undertravel"] for h in translations[-n:]):
            return "repeated_undertravel"
        turns = []
        for first, second in zip(hist[-c["combo_window"] :], hist[-c["combo_window"] :][1:]):
            if first["action"].startswith("turn_") and math.hypot(*second["request"][:2]):
                turns.append((first, second))
        if len(turns) >= c["combo_count"] and last is turns[-1][1]:
            base, end = turns[-1]
            same = [
                (a, b)
                for a, b in turns
                if a["action"] == base["action"]
                and b["action"] == end["action"]
                and math.dist(b["start"][:2], end["start"][:2]) <= c["contact_radius_m"]
                and turn_difference(b["start"][2], end["start"][2]) <= c["similar_heading_deg"]
            ]
            if len(same) >= c["combo_count"]:
                return "repeated_turn_translation"
        return None

    def finish_step(self, step, action, status, start, end, request, frame):
        c = self.c
        delta = relative(start, end)
        d = math.hypot(*request[:2])
        projected = (delta[0] * request[0] + delta[1] * request[1]) / d if d else 0.0
        item = dict(
            step=step,
            action=action,
            status=status,
            start=start,
            end=end,
            request=list(request),
            actual=delta,
            undertravel=bool(d and projected < c["undertravel_ratio"] * d),
            frame=frame,
        )
        self.history.append(item)
        transition = None
        if self.active:
            self.active["used"] += 1
            progressed = bool(
                status == "completed"
                and d
                and projected >= c["recovery_min_translation_m"]
                and math.dist(end[:2], self.active["origin"][:2]) >= c["recovery_exit_m"]
            )
            if progressed or self.active["used"] >= c["recovery_budget"]:
                transition = dict(
                    event="recovery_end",
                    outcome="changed_position" if progressed else "budget_exhausted",
                    step=step,
                    frame=frame,
                    pose=end,
                    used=self.active["used"],
                )
                self.last_outcome = transition
                self.active = None
                self.cooldown_until = step + c["recovery_cooldown"]
        elif step >= self.cooldown_until:
            trigger = self._trigger(step)
            if trigger:
                self.active = dict(trigger=trigger, origin=end, started=step, used=0)
                transition = dict(
                    event="recovery_start", step=step, frame=frame, pose=end, reason=trigger
                )
        if transition:
            self.events.append(transition)
        return transition

    def context(self, here, step):
        recent = list(self.history)[-self.c["recent_actions"] :]
        failures = list(self.failures)[-self.c["recent_actions"] :]
        return dict(
            state="Recovery" if self.active else "Search",
            estimated_episode_pose=here,
            pose_units="episode-local metres, metres, radians; heading zero at start",
            active=self.active,
            last_outcome=self.last_outcome,
            remaining_budget=self.c["recovery_budget"] - self.active["used"]
            if self.active
            else None,
            recent_successes=[h for h in self.history if h["status"] == "completed"][-3:],
            recent_failures=[h for h in self.history if h["status"] != "completed"][-3:],
            trajectory=recent,
            collision_memory=failures,
            change_since_last_failed_route=relative(failures[-1]["start_pose"], here)
            if failures
            else None,
        )
