from __future__ import annotations

import math

import numpy as np
import torch

from astra_locomotion.sim.locomotion import physics_pose
from astra_locomotion.sim.runtime import G1_USD


def vector(value):
    return value.detach().cpu().numpy()


def pose(robot):
    position, quaternion = physics_pose(robot)
    quat = vector(quaternion)
    qx, qy, qz, qw = quat
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    tilt = math.degrees(math.acos(float(np.clip(1 - 2 * (qx * qx + qy * qy), -1, 1))))
    return vector(position), quat, yaw, tilt


def configure_scene(og, spawn):
    yaw = math.radians(spawn[2])
    config = {
        "env": {
            "action_frequency": 20,
            "rendering_frequency": 20,
            "physics_frequency": 500,
            "automatic_reset": False,
        },
        "render": {"viewer_width": 640, "viewer_height": 480},
        "scene": {"type": "Scene", "use_floor_plane": False, "use_skybox": False},
        "robots": [],
        "task": {"type": "DummyTask"},
        "objects": [
            {
                "type": "USDObject",
                "name": "unitree_g1",
                "usd_path": str(G1_USD),
                "fixed_base": False,
                "visual_only": False,
                "self_collisions": False,
                "include_default_states": False,
                "position": [spawn[0], spawn[1], 0.793],
                "orientation": [0, 0, math.sin(yaw / 2), math.cos(yaw / 2)],
            }
        ],
    }
    env = og.Environment(configs=config)
    robot = env.scene.object_registry("name", "unitree_g1")
    from omnigibson.controllers.controller_base import ControlType

    for joint in robot.joints.values():
        joint.set_control_type(ControlType.EFFORT)
    robot.set_joint_positions(torch.zeros(12))
    robot.set_joint_velocities(torch.zeros(12))
    robot.set_position_orientation(
        torch.tensor([spawn[0], spawn[1], 0.793]),
        torch.tensor([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)]),
    )
    robot.set_linear_velocity(torch.zeros(3))
    robot.set_angular_velocity(torch.zeros(3))
    return env, robot


class Cameras:
    def __init__(self, og, env, robot):
        self.og, self.robot = og, robot
        self.segmentation_backend = "off"
        modalities = ["rgb", "depth_linear"]
        from omnigibson.sensors import VisionSensor
        from omnigibson.utils.transform_utils import mat2quat

        pitch = math.radians(-47.6)
        rotation = torch.tensor(
            np.column_stack(
                (
                    [0, -1, 0],
                    [-math.sin(pitch), 0, math.cos(pitch)],
                    [-math.cos(pitch), 0, -math.sin(pitch)],
                )
            ),
            dtype=torch.float32,
        )
        og.sim.stop()
        import omnigibson.lazy as lazy

        with og.sim.editing_usd():
            source = lazy.pxr.Usd.Stage.Open(str(G1_USD))
            for name, link in robot.links.items():
                original = source.GetDefaultPrim().GetChild(name)
                for attribute in (
                    "physics:mass",
                    "physics:centerOfMass",
                    "physics:diagonalInertia",
                    "physics:principalAxes",
                ):
                    source_attr = original.GetAttribute(attribute)
                    if source_attr and source_attr.HasAuthoredValue():
                        link.prim.GetAttribute(attribute).Set(source_attr.Get())
            for joint in robot.joints.values():
                api = lazy.pxr.PhysxSchema.PhysxJointAPI.Apply(joint.prim)
                api.CreateArmatureAttr(0.01)
        self.ego = VisionSensor(
            relative_prim_path=robot.root_link.relative_prim_path + "/g1_ego",
            name="g1_ego",
            modalities=modalities,
            image_width=640,
            image_height=480,
            focal_length=17,
            horizontal_aperture=2 * 17 * math.tan(math.radians(69 / 2)),
        )
        self.ego.load(env.scene)
        self.ego.initialize()
        self.ego.set_position_orientation(
            torch.tensor([0.05366, 0.01753, 0.47387]), mat2quat(rotation), frame="parent"
        )
        self.local_depth = None
        self.local_sample = None
        self.local_intrinsics = None
        self.ego_intrinsics = None
        self.forward_sample = None
        # Separate simulated near-field optic. The navigation RGB lens and mount stay fixed.
        self.local_depth = VisionSensor(
            relative_prim_path=robot.root_link.relative_prim_path + "/g1_near_depth",
            name="g1_near_depth",
            modalities=["depth_linear"],
            image_width=320,
            image_height=240,
            focal_length=8.0,
            horizontal_aperture=16.0 * math.tan(math.radians(75.0)),
        )
        self.local_depth.load(env.scene)
        self.local_depth.initialize()
        tilt = math.radians(-79.0)
        forward_mount = torch.tensor(
            np.column_stack(
                (
                    [0.0, -1.0, 0.0],
                    [-math.sin(tilt), 0.0, math.cos(tilt)],
                    [-math.cos(tilt), 0.0, -math.sin(tilt)],
                )
            ),
            dtype=torch.float32,
        )
        self.local_depth.set_position_orientation(
            torch.tensor([0.45, 0.0, 0.84]), mat2quat(forward_mount), frame="parent"
        )
        self.observer = VisionSensor(
            relative_prim_path="/g1_observer",
            name="g1_observer",
            modalities=modalities,
            image_width=640,
            image_height=480,
        )
        self.observer.load(env.scene)
        self.observer.initialize()
        og.sim.play()
        self.captures = 0
        from .follow import Follow

        self.rig = Follow()

    def capture(self):
        return self.rig.capture(self)

    @staticmethod
    def pinhole_intrinsics(sensor):
        # Both configured optics use centered apertures and square pixels. Reading lens
        # parameters avoids a transient all-zero render-product matrix on first capture.
        w, h = sensor.image_width, sensor.image_height
        focal = w * sensor.focal_length / sensor.horizontal_aperture
        if not np.isfinite(focal) or focal <= 0:
            raise ValueError("Invalid depth camera focal length")
        return np.array([[focal, 0.0, w / 2], [0.0, focal, h / 2], [0.0, 0.0, 1.0]])
