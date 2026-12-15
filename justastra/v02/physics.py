"""Separate actor-visible proprioception from sealed physics evaluation."""

import json
import math

import numpy as np

from justastra.harness.record import save
from justastra.locomotion.skills import MotionSample
from justastra.v02.geometry import BodyModel, LegOdometry


def set_twist(controller, command):
    if len(command) == 2:
        vx, w = command
        command = (vx, 0.0, w)
    values = np.asarray(command, dtype=np.float32)
    if values.shape != (3,) or not np.isfinite(values).all() or np.any(np.abs(values) > 1):
        raise ValueError("Invalid body twist")
    controller.command[:] = values


class SensorIO:
    tick_s = 0.05

    def __init__(self, native, cfg):
        from omnigibson.utils.usd_utils import RigidContactAPI

        from astra_locomotion.sim.runtime import G1_SOURCE

        self.native = native
        self.rec = native.rec
        self.cfg = cfg
        self.ctrl = native.world.controller
        self.ctrl.set_command = lambda *cmd: set_twist(self.ctrl, cmd)
        self.model = BodyModel(G1_SOURCE, self.ctrl.joint_names)
        self.odom = LegOdometry(self.model)
        self.bounds = self.model.footprint(self.ctrl.defaults)
        self.camera = native.camera
        self.contacts_api = RigidContactAPI
        robot = native.world.robot
        self.groups = []
        names = list(robot.links)
        for group in ("left", "right", "center", "left_sole", "right_sole"):
            if group.endswith("_sole"):
                links = [robot.links[group.split("_")[0] + "_ankle_roll_link"]]
            else:
                links = [
                    robot.links[n]
                    for n in names
                    if not n.endswith("ankle_roll_link")
                    and (
                        "left"
                        if n.startswith("left_")
                        else "right"
                        if n.startswith("right_")
                        else "center"
                    )
                    == group
                ]
            self.groups.append(links)
        self.scene_idx = native.world.env.scene.idx
        self.robot = robot
        self.contact_side = None
        self.new_touches = []
        self.last_touch = False
        self.sample = None
        self.log = (self.rec.directory / "odometry.jsonl").open("x", buffering=1)
        self._sample(0.0, native.rgb)
        save(
            self.rec.directory / "sensors.json",
            dict(
                odometry="stance-foot joint encoders + gravity, body gyro, sole switches; episode-local origin",
                tactile="binary touch on own non-sole links, ignoring self contact; sole slip may be missed",
                footprint_xy_m=self.bounds,
                command_axes=["vx", "vy", "yaw_rate"],
                cmd_scale=self.ctrl.config["cmd_scale"],
                projection="standing collision geometry and proprioceptive ground estimate",
                camera=self.camera,
            ),
        )

    @property
    def frame(self):
        return self.native.frame

    @property
    def sim_s(self):
        return self.native.sim_s

    @property
    def rgb(self):
        return self.native.rgb

    @property
    def phase(self):
        return self.native.phase

    @phase.setter
    def phase(self, v):
        self.native.phase = v

    def __getattr__(self, key):
        if key in ("steps", "contact_frames", "contact_count", "peak_tilt", "path_m"):
            return getattr(self.native, key)
        raise AttributeError(key)

    def _sample(self, dt, previous_rgb):
        c = self.ctrl
        # Read only robot-local switches. No object names or contact points are exposed.
        touch = [
            bool(group)
            and self.contacts_api.is_in_contact(
                scene_idx=self.scene_idx,
                query_set=group,
                with_set=None,
                ignore_set=[self.robot],
                current_only=True,
            )
            for group in self.groups
        ]
        q, _ = c.joint_state()
        gravity = np.asarray(c.obs[3:6])
        gyro = c.obs[:3] / c.config["ang_vel_scale"]
        if np.linalg.norm(gravity) < 0.5:
            gravity = np.array([0.0, 0.0, -1.0])
        self.odom.update(q, gravity, gyro, touch[3:], dt)
        o = self.odom
        hit = any(touch[:3])
        self.contact_side = (
            next((s for s, on in zip(("left", "right", "center"), touch) if on), None)
            if sum(touch[:3]) == 1
            else None
        )
        self.sample = MotionSample(
            float(o.xy[0]),
            float(o.xy[1]),
            o.yaw,
            o.height,
            math.degrees(math.acos(float(np.clip(-gravity[2], -1, 1)))),
            hit,
        )
        if hit and not self.last_touch:
            before = self.store_rgb(max(0, self.frame - 1), previous_rgb)
            after = self.store_rgb(self.frame, self.rgb)
            self.new_touches.append(
                dict(
                    frame=self.frame,
                    pose=[*o.xy, o.yaw],
                    side=self.contact_side,
                    previous_rgb=before,
                    current_rgb=after,
                    phase=self.phase,
                )
            )
        self.last_touch = hit
        self.log.write(
            json.dumps(
                dict(
                    frame=self.frame,
                    x=float(o.xy[0]),
                    y=float(o.xy[1]),
                    yaw=o.yaw,
                    height=o.height,
                    sole=touch[3:],
                    body=touch[:3],
                )
            )
            + "\n"
        )

    def tick(self, command):
        previous = self.rgb
        self.native.tick(command)
        self._sample(self.tick_s, previous)

    def store_rgb(self, frame, rgb):
        from PIL import Image

        p = self.rec.directory / "feedback_frames" / f"{frame:07d}.jpg"
        if not p.exists():
            p.parent.mkdir(exist_ok=True)
            Image.fromarray(rgb).save(p, quality=91)
        return str(p.relative_to(self.rec.directory))

    def zero(self):
        set_twist(self.ctrl, (0.0, 0.0, 0.0))
