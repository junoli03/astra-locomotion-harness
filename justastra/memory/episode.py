"""Bounded episode memory. All keys and facts are grounded by the actor in its own RGB."""

import re
from collections import deque


def words(text):
    return set(re.findall(r"\w{3,}", text.casefold()))


class EpisodeMemory:
    def __init__(self, cfg):
        self.cfg = cfg
        self.facts = {"spatial": {}, "object": {}}
        self.connections = {}
        self.actions = deque(maxlen=cfg["memory_capacity"])
        self.rollup = {"completed": 0, "abnormal": 0}

    def observe(self, updates, frame):
        for item in updates:
            group = self.facts[item["kind"]]
            key = item["key"].casefold().strip()
            previous = group.pop(key, None)
            group[key] = {
                **item,
                "frame": frame,
                "first_frame": (previous or {}).get("first_frame", frame),
                "observations": 1 + (previous or {}).get("observations", 0),
            }
            if len(group) > self.cfg["memory_capacity"]:
                del group[next(iter(group))]
            link = item.get("connection")
            if link:
                pair = tuple(v.strip().casefold() for v in (link["from_anchor"], link["to_anchor"]))
                self.connections.pop(pair, None)
                self.connections[pair] = {**link, "fact": item["fact"], "frame": frame}
                if len(self.connections) > self.cfg["memory_capacity"]:
                    del self.connections[next(iter(self.connections))]

    def executed(self, feedback):
        self.actions.append(dict(feedback))
        self.rollup["completed" if feedback["status"] == "completed" else "abnormal"] += 1

    def retrieve(self, instruction):
        tokens = words(
            instruction
            + " "
            + (" ".join(str(x.get("observation", "")) for x in list(self.actions)[-2:]))
        )
        n = self.cfg["retrieve_items"]
        groups = {}

        def score(v):
            return len(tokens & words(v["key"] + " " + v["fact"])), v["frame"]

        for kind, items in self.facts.items():
            groups[kind] = sorted(items.values(), key=score, reverse=True)[:n]
        recent = list(self.actions)[-self.cfg["recent_actions"] :]
        failures = [v for v in self.actions if v["status"] != "completed" and v not in recent][-2:]
        frames = []
        for obj in groups["object"] + groups["spatial"]:
            if obj["frame"] not in frames:
                frames.append(obj["frame"])
        links = sorted(
            self.connections.values(),
            key=lambda e: (
                len(tokens & words(" ".join([e["from_anchor"], e["to_anchor"], e["fact"]]))),
                e["frame"],
            ),
            reverse=True,
        )[:n]
        return {
            **groups,
            "connections": links,
            "recent_actions": recent,
            "prior_failed_actions": failures,
            "counts": self.rollup.copy(),
            "reference_frames": frames[: self.cfg["memory_images"]],
        }

    def snapshot(self):
        return {
            "spatial": list(self.facts["spatial"].values()),
            "object": list(self.facts["object"].values()),
            "connections": list(self.connections.values()),
            "actions": list(self.actions),
            "counts": self.rollup.copy(),
        }
