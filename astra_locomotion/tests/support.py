"""Synthetic action and verdict fixtures."""

from dataclasses import dataclass


def proposal(action="observe", d=None, a=None):
    return dict(
        observation="Visible floor and a dark object",
        current_goal="Inspect the near side",
        action=action,
        parameters=dict(distance_m=d, angle_deg=a),
        expected_result="A clearer view",
        target_status="uncertain",
        memory_update=[],
    )


@dataclass
class Review:
    identity: str
    proximity: str
    bbox: list
    evidence: str = "visible features"

    def stop_confirmed(self):
        return self.identity == "confirmed" and self.proximity == "close_enough"


def load_pair(path):
    import numpy as np

    from astra_locomotion.spatial.depth import Lens, Sample

    with np.load(path, allow_pickle=False) as data:

        def lens(key):
            return Lens(**{k: data[key + "_" + k] for k in ("intrinsic", "mount", "rotation")})

        return Sample(int(data["frame"]), data["aligned"], data["down"], lens("ego"), lens("near"))
