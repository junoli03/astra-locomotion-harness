"""Robot-only geometry from the deployed G1 URDF. No scene geometry is used."""

import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def origin(node):
    t = np.eye(4)
    if node is not None:
        t[:3, 3] = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
        t[:3, :3] = rpy(*np.fromstring(node.get("rpy", "0 0 0"), sep=" "))
    return t


class BodyModel:
    def __init__(self, urdf, joint_names):
        self.path = Path(urdf)
        robot = ET.parse(self.path).getroot()
        self.joints = []
        self.feet = []
        self.links = {link.get("name"): link for link in robot.findall("link")}
        for j in robot.findall("joint"):
            axis = j.find("axis")
            index = joint_names.index(j.get("name")) if j.get("name") in joint_names else None
            self.joints.append(
                (
                    j.find("parent").get("link"),
                    j.find("child").get("link"),
                    origin(j.find("origin")),
                    int(np.argmax(np.abs(np.fromstring(axis.get("xyz"), sep=" "))))
                    if index is not None
                    else None,
                    index,
                )
            )
        for side in ("left", "right"):
            name = side + "_ankle_roll_link"
            self.feet.append(
                (
                    name,
                    np.array(
                        [
                            origin(c.find("origin"))[:3, 3]
                            - [0, 0, float(c.find("geometry/sphere").get("radius"))]
                            for c in self.links[name].findall("collision")
                        ]
                    ),
                )
            )
        self.legs = [j for j in self.joints if j[-1] is not None]

    def transforms(self, q, legs=False):
        ts = {"pelvis": np.eye(4)}
        for parent, child, base, axis, i in self.legs if legs else self.joints:
            t = ts[parent] @ base
            if i is not None:
                angles = [0.0, 0.0, 0.0]
                angles[axis] = float(q[i])
                t[:3, :3] = t[:3, :3] @ rpy(*angles)
            ts[child] = t
        return ts

    def soles(self, q):
        ts = self.transforms(q, legs=True)
        return np.array([pts @ ts[name][:3, :3].T + ts[name][:3, 3] for name, pts in self.feet])

    def footprint(self, q):
        """Bounds of the robot's collision shapes at the nominal standing joint angles."""
        ts = self.transforms(q)
        pieces = []
        for name, link in self.links.items():
            for c in link.findall("collision"):
                g = c.find("geometry")[0]
                if g.tag == "mesh":
                    data = (self.path.parent / g.get("filename")).read_bytes()
                    n = struct.unpack_from("<I", data, 80)[0]
                    if len(data) == 84 + 50 * n:
                        tris = np.ndarray((n, 3, 3), "<f4", data, offset=96, strides=(50, 12, 4))
                        pts = tris.reshape(-1, 3)
                    else:
                        pts = np.array(
                            [
                                [float(x) for x in line.strip().split()[1:]]
                                for line in data.decode().splitlines()
                                if line.strip().startswith("vertex ")
                            ]
                        )
                else:
                    radius = float(g.get("radius"))
                    half = float(g.get("length", 2 * radius)) / 2
                    pts = np.array(
                        [
                            [x, y, z]
                            for x in (-radius, radius)
                            for y in (-radius, radius)
                            for z in (-half, half)
                        ]
                    )
                t = ts[name] @ origin(c.find("origin"))
                pts = pts @ t[:3, :3].T + t[:3, 3]
                pieces.extend([pts.min(axis=0), pts.max(axis=0)])
        points = np.asarray(pieces)
        return [points.min(axis=0)[:2].tolist(), points.max(axis=0)[:2].tolist()]


class LegOdometry:
    """Stance-foot kinematics with encoder positions, IMU gravity/gyro and sole switches."""

    def __init__(self, model):
        self.model = model
        self.xy = np.zeros(2)
        self.yaw = 0.0
        self.previous = None
        self.last_touch = None
        self.roll = self.pitch = 0.0
        self.height = 0.0
        self.support = False

    def update(self, q, gravity, gyro, feet, dt):
        g = np.asarray(gravity, dtype=float)
        self.roll = math.atan2(-g[1], -g[2])
        self.pitch = math.asin(float(np.clip(g[0], -1, 1)))
        self.yaw += (
            dt
            * (math.sin(self.roll) * gyro[1] + math.cos(self.roll) * gyro[2])
            / max(0.3, math.cos(self.pitch))
        )
        tips = self.model.soles(q) @ rpy(self.roll, self.pitch, self.yaw).T
        self.height = -float(tips[:, :, 2].min())
        self.support = bool(any(feet))
        if self.previous is not None:
            shifts = []
            for i in range(2):
                if feet[i] and self.last_touch[i]:
                    # Use the same physical sole point at both times, even as the foot rolls.
                    k = int(np.argmin(tips[i, :, 2] + self.previous[i, :, 2]))
                    shifts.append(self.previous[i, k, :2] - tips[i, k, :2])
            if shifts:
                self.xy += np.mean(shifts, axis=0)
        self.previous = tips
        self.last_touch = tuple(feet)
