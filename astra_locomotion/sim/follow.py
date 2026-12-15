"""External recorder only. Nothing from this rig is sent to the policy."""

import math

import numpy as np
import torch

from astra_locomotion.sim.sensors import pose, vector


class Follow:
    def __init__(self):
        self.pos = None
        self.angle = None
        self.radius = 1.61
        self.last = None

    def choose(self, cam):
        from omnigibson.utils.sampling_utils import raytest

        here, _, yaw, _ = pose(cam.robot)
        if self.angle is None:
            self.angle = yaw + 2.3
            cam.observer.focal_length = float(cam.observer.horizontal_aperture) * 0.565
        if self.pos is None:
            self.pos = here.copy()
        self.pos = 0.70 * self.pos + 0.30 * here
        center = self.pos.copy()
        center[2] = 1.76

        def eye(a, r):
            return center + np.array([r * math.cos(a), r * math.sin(a), 0])

        old = eye(self.angle, self.radius)
        if self.last is not None and np.linalg.norm(self.pos[:2] - self.last) < 0.056:
            return old
        self.last = self.pos[:2].copy()
        goals = np.array([[*here[:2], z] for z in [0.18, 0.75, 1.27]])
        own = [link.prim_path for link in cam.robot.links.values()]

        def clear(e):
            return not any(raytest(e.tolist(), p.tolist(), ignore_bodies=own)["hit"] for p in goals)

        if clear(old) and self.radius >= 1.08:
            return old
        for r in [1.61, 1.28, 1.04, 0.81, 0.6, 0.40]:
            for k in [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8]:
                a = self.angle + math.pi * k / 8
                e = eye(a, r)
                if clear(e):
                    self.angle, self.radius = a, r
                    return e
        return eye(self.angle, 0.42)

    def capture(self, cam):
        from omnigibson.utils.transform_utils import mat2quat

        pos = pose(cam.robot)[0]
        cam.observer_eye = self.choose(cam)
        back = cam.observer_eye - pos
        back /= np.linalg.norm(back)
        right = np.cross([0, 0, 1], back)
        right /= np.linalg.norm(right)
        up = np.cross(back, right)
        rot = mat2quat(torch.tensor(np.column_stack([right, up, back]), dtype=torch.float32))
        cam.observer.set_position_orientation(
            torch.tensor(cam.observer_eye, dtype=torch.float32), rot
        )
        for _ in range(16 if not cam.captures else 2):
            cam.og.sim.render()
        if np.linalg.norm(pose(cam.robot)[0] - pos) > 1e-4:
            raise RuntimeError("unexpected motion during render")
        cam.last_obs, cam.last_info = cam.ego.get_obs()
        cam.last_observer_obs, cam.last_observer_info = cam.observer.get_obs()
        rgb = np.ascontiguousarray(vector(cam.last_obs["rgb"])[..., :3], dtype=np.uint8)
        assert rgb.shape == (480, 640, 3)
        cam.captures += 1
        return dict(ego=rgb)
