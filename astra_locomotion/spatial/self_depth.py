"""r131. Calibrated pixel centres and ray tests against only the robot's own URDF."""

import struct
from dataclasses import replace
from functools import lru_cache

import numpy as np

from justastra.v02.geometry import origin

from .depth import ConfirmationCamera


def pixel_centres(lens):
    # Lens indexes the image from zero. USD's principal point is in pixel-edge coordinates.
    k = lens.intrinsic.copy()
    k[:2, 2] -= 0.5
    return replace(lens, intrinsic=k)


@lru_cache(maxsize=64)
def stl(path):
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * n:
        return None
    return np.ndarray((n, 3, 3), "<f4", data, offset=96, strides=(50, 12, 4))


def ray_depth(triangles, eye, direction):
    """First positive axial depth on a ray, with no back-face culling."""
    a, b, c = triangles.transpose(1, 0, 2)
    e = b - a
    f = c - a
    p = np.cross(direction, f)
    det = (p * e).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = ((eye - a) * p).sum(1) / det
        q = np.cross(eye - a, e)
        v = (q * direction).sum(1) / det
        t = (q * f).sum(1) / det
    ok = (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return np.min(t[ok], initial=np.inf)


def self_hits(depth, optical, level, model, joints, front, tol):
    """Classify only measured returns that agree with an actual robot surface.

    The AABB cheaply rejects unrelated rays. It never suffices to classify a return.
    Do not clear the intervening space or fill in any part of the hidden floor.
    """
    predicted = np.full(depth.shape, np.inf)
    p = level.cloud(depth)
    v, u = np.nonzero(
        (p[:, :, 0] > front)
        & (np.abs(p[:, :, 1]) < 0.6)
        & (p[:, :, 2] > 0.07)
        & (p[:, :, 2] < 1.41)
    )
    if not len(u):
        return predicted
    body = optical.cloud(depth)[v, u]
    transforms = model.transforms(joints)
    for name, link in model.links.items():
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            path = model.path.parent / mesh.get("filename")
            if path.suffix.lower() != ".stl" or not path.is_file():
                continue
            points = stl(path)
            if points is None:
                continue
            transform = transforms[name] @ origin(visual.find("origin"))
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            relative = (body - transform[:3, 3]) @ transform[:3, :3]
            lo = points.min((0, 1)) * scale - tol * 2
            hi = points.max((0, 1)) * scale + tol * 2
            candidates = np.flatnonzero(np.all((relative >= lo) & (relative <= hi), axis=1))
            if not len(candidates):
                continue
            eye = (optical.mount - transform[:3, 3]) @ transform[:3, :3]
            triangles = points * scale
            for i in candidates:
                y, x = v[i], u[i]
                direction = (relative[i] - eye) / depth[y, x]
                z = ray_depth(triangles, eye, direction)
                predicted[y, x] = min(predicted[y, x], z)
    return predicted


def reject_self(depth, predicted, tol):
    mask = np.isfinite(depth) & np.isfinite(predicted) & (depth > 0)
    mask[mask] = np.abs(depth[mask] - predicted[mask]) <= tol
    return np.where(mask, np.nan, depth), mask


class CalibratedCamera(ConfirmationCamera):
    def __init__(self, cameras, cfg):
        super().__init__(cameras)
        self.tolerance = cfg["depth_self_tolerance_m"]

    def capture(self, io):
        pair = super().capture(io)
        if pair is None:
            return None
        local = pixel_centres(self.lenses[1])
        near = pixel_centres(pair.near)
        q, _ = io.ctrl.joint_state()
        predicted = self_hits(pair.down, local, near, io.model, q, io.bounds[1][0], self.tolerance)
        down, mask = reject_self(pair.down, predicted, self.tolerance)
        folder = io.rec.directory / "confirmation_depth"
        folder.mkdir(exist_ok=True)
        path = folder / f"{pair.frame:07d}-self.npz"
        np.savez_compressed(
            path,
            down=pair.down,
            predicted=predicted,
            mask=mask,
            joints=q,
            mount=local.mount,
            rotation=local.rotation,
            intrinsic=local.intrinsic,
        )
        io.rec.event(
            "confirmation_self",
            pair.frame,
            excluded=int(mask.sum()),
            file=str(path.relative_to(io.rec.directory)),
            tolerance_m=self.tolerance,
        )
        return replace(pair, ego=pixel_centres(pair.ego), near=near, down=down)
