from __future__ import annotations

import copy
import json
import math

import numpy as np
import torch
from PIL import Image

from astra_locomotion.sim.locomotion import UnitreeLocomotion
from astra_locomotion.sim.sensors import Cameras, configure_scene, pose, vector
from justastra.harness.physics import PhysicsIO

from .runtime import G1_USD
from .scene import load_world
from .stance import QuietSensorIO


class NativeWorld:
    def step(self, command=(0, 0)):
        self.controller.set_command(*command)
        self.controller.apply_torque()
        self.og.sim.step_physics()
        self.controller.after_physics()

    def reset(self, spawn):
        self.og.sim.load_state(copy.deepcopy(self.initial_state), serialized=False)
        self.controller = UnitreeLocomotion(self.robot)
        angle = math.radians(spawn[2])
        self.robot.set_joint_positions(torch.zeros(12))
        self.robot.set_joint_velocities(torch.zeros(12))
        self.robot.set_position_orientation(
            torch.tensor([*spawn[:2], 0.793]),
            torch.tensor([0, 0, math.sin(angle / 2), math.cos(angle / 2)]),
        )
        self.robot.set_linear_velocity(torch.zeros(3))
        self.robot.set_angular_velocity(torch.zeros(3))
        for _ in range(1000):
            self.step()
        position, _, yaw, tilt = pose(self.robot)
        self.cameras.captures = 0
        self.cameras.observer_eye = np.array([position[0] + 1.3, position[1] - 1.3, 2.1])
        return {
            "pose": [*position.tolist(), yaw],
            "tilt_deg": tilt,
            "drift_m": float(np.linalg.norm(position[:2] - spawn[:2])),
            "stable": bool(
                0.65 <= position[2] <= 0.95
                and tilt < 20
                and np.linalg.norm(position[:2] - spawn[:2]) < 0.25
            ),
            "contacts": self.contacts(),
        }

    def snapshot(self):
        controller_state = {
            name: copy.deepcopy(getattr(self.controller, name))
            for name in ("command", "actions", "targets", "obs", "counter", "last_torques")
        }
        return copy.deepcopy(self.og.sim.dump_state(serialized=False)), controller_state

    def restore(self, snapshot):
        state, controller_state = snapshot
        self.og.sim.load_state(copy.deepcopy(state), serialized=False)
        for name, value in controller_state.items():
            setattr(self.controller, name, copy.deepcopy(value))
        self.controller.latencies = []
        self.cameras.captures = 0


class ContactSwitch:
    # A stage reference is not an OG registered object. Use net impulses on own links.
    # No self collisions, no query for object names, locations, or contact points.
    def __init__(self, w):
        from omnigibson.utils.usd_utils import RigidContactAPI

        self.view = RigidContactAPI._CONTACT_VIEW[w.env.scene.idx]
        self.paths = list(self.view.sensor_paths)
        self.index = {p: i for i, p in enumerate(self.paths)}
        self.nonsole = [p for p in self.paths if not p.endswith("ankle_roll_link")]
        self.frame = None
        self.w = w

    def read(self):
        key = self.w.controller.counter
        if key != self.frame:
            self.hit = (
                self.view.get_net_contact_forces(dt=0.002)
                .norm(dim=-1)
                .detach()
                .cpu()
                .numpy()
                .reshape(-1)
                > 0.02
            )
            self.frame = key
        return self.hit

    def is_in_contact(self, query_set, **_):
        hit = self.read()
        return any(
            bool(hit[self.index[x.prim_path]]) for x in query_set if x.prim_path in self.index
        )

    def body(self):
        hit = self.read()
        return [p.split("/")[-1] for p in self.nonsole if hit[self.index[p]]]


class ScanWorld(NativeWorld):
    def __init__(self, og, spawn, asset, out):
        self.og = og
        self.env, self.robot = configure_scene(og, spawn)
        og.sim.stop()
        with og.sim.editing_usd():
            load_world(asset)
        og.sim.play()
        self.cameras = Cameras(og, self.env, self.robot)
        self.controller = UnitreeLocomotion(self.robot)
        self.switch = ContactSwitch(self)
        self.initial_state = og.sim.dump_state(serialized=False)
        mass = float(self.robot._articulation_view.get_body_masses().sum())
        if (
            abs(mass - json.loads((G1_USD.parent / "manifest.json").read_text())["total_mass_kg"])
            >= 0.01
        ):
            raise RuntimeError("Unexpected robot mass. Check the normalized USD and manifest.")
        self.physics = dict(
            mass_kg=mass, physics_hz=500, policy_hz=50, joints=self.controller.joint_names
        )
        self.folder = out

    def contacts(self):
        return self.switch.body()


class IO(PhysicsIO):
    def __init__(self, w, snapshot, rec, ext):
        self.ext = ext
        super().__init__(w, snapshot, -15, rec)

    def _record(self, command):
        super()._record(command)
        cam = self.world.cameras
        raw = np.ascontiguousarray(vector(cam.last_observer_obs["rgb"])[..., :3], dtype=np.uint8)
        self.ext.capture(self.frame, raw, dict(eye=cam.observer_eye.tolist(), actor_input=False))
        if self.frame == 0:
            Image.fromarray(raw).save(self.world.folder / "observer.png")


class Sensor(QuietSensorIO):
    def _sample(self, dt, previous_rgb):
        self.contacts_api = self.native.world.switch
        return super()._sample(dt, previous_rgb)
