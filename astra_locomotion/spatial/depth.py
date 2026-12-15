"""Confirmation-only axial depth. Inputs are camera measurements and robot calibration."""

import math
from dataclasses import dataclass

import numpy as np

from justastra.v02.geometry import rpy


@dataclass(frozen=True)
class Lens:
    intrinsic: np.ndarray
    mount: np.ndarray
    rotation: np.ndarray

    def level(self, posture):
        roll, pitch, height = posture
        lev = rpy(roll, pitch, 0.0)
        return Lens(self.intrinsic, lev @ self.mount + [0.0, 0.0, height], lev @ self.rotation)

    def project(self, xyz):
        q = (xyz - self.mount) @ self.rotation
        k = self.intrinsic
        z = -q[..., 2]
        return (
            np.rint(k[0, 0] * q[..., 0] / z + k[0, 2]).astype(int),
            np.rint(k[1, 2] - k[1, 1] * q[..., 1] / z).astype(int),
            z,
        )

    def cloud(self, depth):
        k = self.intrinsic
        v, u = np.indices(depth.shape)
        good = np.isfinite(depth) & (depth > 0.025) & (depth < 6.0)
        z = np.where(good, depth, 0.0)
        optical = np.stack(((u - k[0, 2]) * z / k[0, 0], (k[1, 2] - v) * z / k[1, 1], -z), axis=-1)
        xyz = optical @ self.rotation.T + self.mount
        xyz[~good] = np.nan
        return xyz


@dataclass(frozen=True)
class Sample:
    frame: int
    aligned: np.ndarray
    down: np.ndarray
    ego: Lens
    near: Lens


class ConfirmationCamera:
    def __init__(self, cameras):
        # Keep the render product attached to the robot. Disable the legacy every-frame
        # collector, which transforms depth using world poses. Read body-relative lenses only.
        self.near = cameras.local_depth
        cameras.local_depth = None
        self.cameras = cameras
        self.lenses = None

    def capture(self, io):
        from omnigibson.utils.transform_utils import quat2mat

        from astra_locomotion.sim.sensors import vector

        cams = self.cameras

        def lens(sensor):
            position, orientation = sensor.get_position_orientation(frame="parent")
            return Lens(
                cams.pinhole_intrinsics(sensor).copy(),
                vector(position).copy(),
                vector(quat2mat(orientation)).copy(),
            )

        frame = io.frame
        if self.near is None or cams.captures != frame + 1:
            return None
        if self.lenses is None:
            self.lenses = (lens(cams.ego), lens(self.near))
        obs, _ = self.near.get_obs()
        raw = (cams.last_obs.get("depth_linear"), obs.get("depth_linear"))
        if any(x is None for x in raw):
            return None
        z, ground = [np.array(vector(x).squeeze(), dtype=np.float32, copy=True) for x in raw]
        if z.shape != (480, 640) or ground.shape != (240, 320) or io.frame != frame:
            return None
        posture = (io.odom.roll, io.odom.pitch, io.odom.height)
        return Sample(frame, z, ground, *(lens.level(posture) for lens in self.lenses))


def target_surface(xyz, bbox, cfg):
    if bbox is None or len(bbox) != 4 or not all(math.isfinite(x) and 0 <= x <= 1 for x in bbox):
        return None
    h, w = xyz.shape[:2]
    x, y, u, v = bbox
    if (u - x) * w < 6 or (v - y) * h < 6:
        return None
    a, b = (u - x) * 0.22, (v - y) * 0.22
    region = xyz[int((y + b) * h) : int((v - b) * h), int((x + a) * w) : int((u - a) * w)]
    flat = region.reshape(-1, 3)
    pts = flat[np.isfinite(flat).all(1) & (flat[:, 0] > 0.05)]
    if len(pts) < max(10, cfg["depth_min_fraction"] * len(flat)):
        return None
    radius = np.linalg.norm(pts[:, :2], axis=1)
    q20, q50, q80 = np.percentile(radius, [20, 50, 80])
    if q80 - q20 > max(0.22, 0.19 * q50):
        return None
    bearing = math.degrees(math.atan2(*np.median(pts[:, :2], axis=0)[::-1]))
    return float(q20), bearing


def clearance(sample, bounds, cfg):
    front = float(bounds[1][0])
    side = max(cfg["depth_half_width_m"], abs(bounds[0][1]) + 0.05, bounds[1][1] + 0.05)
    padding = cfg["depth_standoff_m"] + cfg["forward_mps"] * cfg["guard_reaction_s"]
    # Directly test near-floor visibility over every cross-section of the proposed step.
    # A hole, nearer return, or drop in the floor can only reduce how far we can step.
    xs = np.arange(front + 0.02, front + cfg["depth_step_m"] + padding + 0.04, 0.02)
    ys = np.linspace(-side, side, 17)
    x, y = np.meshgrid(xs, ys, indexing="ij")
    u, v, z = sample.near.project(np.stack([x, y, x * 0.0], axis=-1))
    h, w = sample.down.shape
    inside = (z > 0.05) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    seen = sample.down[v.clip(0, h - 1), u.clip(0, w - 1)]
    known = inside & np.isfinite(seen) & (np.abs(seen - z) < cfg["depth_ground_tolerance_m"])
    unknown = xs[~known.all(axis=1)]
    extent = float(unknown[0] if len(unknown) else xs[-1])
    nearest = None
    # Include the vertical face of the target or its support and any intervening objects.
    for cloud in (sample.ego.cloud(sample.aligned), sample.near.cloud(sample.down)):
        p = cloud.reshape(-1, 3)
        valid = (p[:, 0] > front) & (np.abs(p[:, 1]) < side) & (p[:, 2] > 0.07) & (p[:, 2] < 1.41)
        if np.any(valid):
            x0 = float(np.min(p[valid, 0]))
            nearest = x0 if nearest is None else min(nearest, x0)
    raw = min(extent, nearest if nearest is not None else extent) - front - padding
    return dict(
        available_m=round(max(0.0, raw), 4),
        floor_seen_to_m=round(extent, 3),
        obstruction_m=round(nearest, 3) if nearest is not None else None,
        half_width_m=round(side, 3),
        body_front_m=round(front, 3),
        padding_m=round(padding, 3),
    )


def assess(sample, frame, bbox, bounds, cfg):
    result = dict(frame=frame, step_m=0.0, target_surface_m=None)
    if sample is None or sample.frame != frame:
        return dict(result, status="missing_or_stale")
    cue = target_surface(sample.ego.cloud(sample.aligned), bbox, cfg)
    if cue is None:
        return dict(result, status="ambiguous_surface")
    distance, bearing = cue
    result.update(target_surface_m=round(distance, 4), bearing_left_deg=round(bearing, 1))
    path = clearance(sample, bounds, cfg)
    result.update(path)
    if distance <= cfg["depth_trigger_m"]:
        return dict(result, status="already_near")
    if abs(bearing) > cfg["depth_bearing_deg"]:
        return dict(result, status="off_axis")
    limit = min(cfg["depth_step_m"], path["available_m"], distance - cfg["depth_goal_m"])
    limit = math.floor(100 * limit + 1e-8) / 100.0
    if limit < cfg["min_distance_m"]:
        return dict(result, status="insufficient_clearance")
    return dict(result, step_m=limit, status="short_step_possible")
