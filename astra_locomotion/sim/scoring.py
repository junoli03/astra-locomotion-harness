"""Read geometry only to grade the target after the model requested a check."""

import numpy as np
from PIL import Image

from astra_locomotion.spatial.depth import Lens
from justastra.experiments.evaluate import evaluate
from justastra.harness.record import save

from .sensors import pose, vector


class Offline:
    def __init__(self, w, t, out):
        self.w, self.out = w, out
        self.name = "reference"
        self.case = {"target_object": self.name}
        self.centre = np.array(t["eval_center_m"], float)
        self.axes = np.array(t["eval_axes"], float)
        self.half = np.array(t["eval_half_m"], float)
        self.detail = None

    def box(self):
        return self.centre, self.axes, self.half

    def endpoint_gap(self):
        pt = pose(self.w.robot)[0]
        c, a, h = self.box()
        return float(np.linalg.norm(np.maximum(0, np.abs(a[:2, :2] @ (pt[:2] - c[:2])) - h[:2])))

    def snapshot(self, frame):
        from omnigibson.utils.transform_utils import quat2mat

        cams = self.w.cameras
        origin, rot = cams.ego.get_position_orientation()
        k = cams.pinhole_intrinsics(cams.ego).copy()
        k[:2, 2] -= 0.5
        saved = self.out / "search" / "evaluation" / str(frame)
        saved.mkdir(exist_ok=True, parents=True)
        lens = Lens(k, vector(origin).copy(), vector(quat2mat(rot)).copy())
        depth = vector(cams.last_obs["depth_linear"]).squeeze().copy()
        xyz = lens.cloud(depth)
        c, a, h = self.box()
        mask = (np.abs((xyz - c) @ a.T) <= h + 0.045).all(-1)
        mask &= xyz[:, :, 2] > 0.055
        Image.fromarray(np.uint8(mask) * 255).save(saved / "mask.png")
        gap = self.endpoint_gap()
        save(
            saved / "geometry.json",
            dict(
                center=c.tolist(),
                axes=a.tolist(),
                half=h.tolist(),
                gap=gap,
                origin=lens.mount.tolist(),
                rotation=lens.rotation.tolist(),
                intrinsic=k.tolist(),
                valid_pixels=int(mask.sum()),
            ),
        )
        return mask.astype("int32"), {"1": self.name}, {self.name: gap}

    def score_finish(self, frozen, bbox):
        if bbox is None:
            return False, {}
        ok, detail = evaluate(*frozen, bbox)
        self.detail = detail
        return bool(ok), detail
