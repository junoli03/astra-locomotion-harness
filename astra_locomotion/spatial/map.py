"""Episode map of visual hypotheses. The map cannot assert a place or target is reached."""

import math
from collections import deque


class PlaceMemory:
    def __init__(self, cfg):
        self.cfg = cfg
        self.views = deque(maxlen=16)
        self.edges = deque(maxlen=12)
        self.near_misses = deque(maxlen=6)
        self.revisions = []
        self.last_replan = 0
        self.counter = 0

    def observe(self, step, frame, here, update):
        item = dict(step=step, frame=frame, pose=here, **update)
        if self.views:
            last = self.views[-1]
            if (
                update["place"].casefold() != last["place"].casefold()
                and math.dist(last["pose"][:2], here[:2]) > 0.12
            ):
                self.edges.append(
                    dict(
                        from_view=last["frame"],
                        to_view=frame,
                        via=last["next_landmark"],
                        from_place=last["place"],
                        to_place=update["place"],
                        basis=update["anchor"],
                        status="hypothesis",
                    )
                )
        self.views.append(item)

    def feedback(self, item):
        if not self.views:
            return
        current = self.views[-1]
        current.update(action=item["action"], status=item["status"])
        if item["status"] != "completed":
            self.near_misses.append(
                dict(
                    frame=current["frame"],
                    landmark=current["next_landmark"],
                    attempt=item["action"],
                    status=item["status"],
                    reason=item.get("reason", "")[:140],
                )
            )

    def stalled(self, step):
        n = self.cfg["stall_window"]
        if (
            step < self.last_replan + n
            or len(self.views) < n
            or self.counter >= self.cfg["max_replans"]
        ):
            return False
        recent = list(self.views)[-n:]
        failed = sum(v.get("status", "completed") != "completed" for v in recent)
        turns = sum(v.get("action", "").startswith("turn_") for v in recent)
        progress = math.dist(recent[-1]["pose"][:2], recent[0]["pose"][:2])
        return (
            (failed >= 2 or turns >= n - 1) and progress < self.cfg["stall_distance_m"]
        ) or failed >= n - 1

    def recent_views(self, here, frames, count=3):
        kept = []
        poses = [here]
        for v in reversed(self.views):
            if v["frame"] not in frames:
                continue
            p = v["pose"]
            if any(
                math.dist(q[:2], p[:2]) < 0.16
                and abs(math.degrees(math.remainder(q[2] - p[2], math.tau))) < 17
                for q in poses
            ):
                continue
            poses.append(p)
            kept.append(v["frame"])
            if len(kept) == count:
                break
        return kept[::-1]

    def summary(self):
        return dict(
            recent_views=list(self.views)[-4:],
            possible_links=list(self.edges)[-4:],
            unsuccessful_routes=list(self.near_misses)[-3:],
            last_revision=self.revisions[-1] if self.revisions else None,
        )
