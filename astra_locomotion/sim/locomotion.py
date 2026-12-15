from __future__ import annotations

import ast
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch
import yaml

from astra_locomotion.sim.runtime import G1_SOURCE, UNITREE


def physics_pose(robot):
    positions, quaternions_wxyz = robot._articulation_view.get_world_poses()
    return positions[0], quaternions_wxyz[0, [1, 2, 3, 0]]


class UnitreeLocomotion:
    def __init__(self, robot):
        self.robot = robot
        self.config = yaml.safe_load((UNITREE / "deploy/deploy_mujoco/configs/g1.yaml").read_text())
        policy_path = UNITREE / "deploy/pre_train/g1/motion.pt"
        self.policy = torch.jit.load(str(policy_path), map_location="cpu").eval()
        source_path = UNITREE / "deploy/deploy_mujoco/deploy_mujoco.py"
        tree = ast.parse(source_path.read_text())
        functions = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in ("get_gravity_orientation", "pd_control")
        ]
        namespace = {"np": np}
        exec(
            compile(ast.Module(body=functions, type_ignores=[]), str(source_path), "exec"),
            namespace,
        )
        self.gravity_orientation = namespace["get_gravity_orientation"]
        self.pd_control = namespace["pd_control"]
        joints = [
            joint
            for joint in ET.parse(G1_SOURCE).getroot().findall("joint")
            if joint.get("type") != "fixed"
        ]
        self.joint_names = [joint.get("name") for joint in joints]
        self.effort_limits = np.array(
            [float(joint.find("limit").get("effort")) for joint in joints]
        )
        self.indices = torch.tensor(
            [int(robot.joints[name].dof_indices[0]) for name in self.joint_names], dtype=torch.long
        )
        assert len(joints) == 12 and len(set(self.indices.tolist())) == 12 and robot.n_dof == 12
        self.defaults = np.asarray(self.config["default_angles"], np.float32)
        self.kps = np.asarray(self.config["kps"], np.float32)
        self.kds = np.asarray(self.config["kds"], np.float32)
        self.command = np.zeros(3, np.float32)
        self.actions = np.zeros(12, np.float32)
        self.targets = self.defaults.copy()
        self.obs = np.zeros(47, np.float32)
        self.counter = 0
        self.latencies = []
        self.last_torques = np.zeros(12)

    def set_command(self, forward, yaw):
        values = np.array([forward, 0, yaw], dtype=np.float32)
        if not np.all(np.isfinite(values)) or np.any(np.abs(values) > 1):
            raise ValueError(f"Command outside Unitree training range: {values}")
        self.command[:] = values

    def joint_state(self):
        positions = self.robot.get_joint_positions()[self.indices].detach().cpu().numpy()
        velocities = self.robot.get_joint_velocities()[self.indices].detach().cpu().numpy()
        return positions, velocities

    def apply_torque(self):
        positions, velocities = self.joint_state()
        torque = self.pd_control(
            self.targets, positions, self.kps, np.zeros(12), velocities, self.kds
        )
        if not np.all(np.isfinite(torque)):
            raise RuntimeError("Invalid joint torque")
        self.last_torques = np.clip(torque, -self.effort_limits, self.effort_limits)
        self.robot.set_joint_efforts(
            torch.tensor(self.last_torques, dtype=torch.float32), indices=self.indices
        )

    def after_physics(self):
        self.counter += 1
        if self.counter % self.config["control_decimation"]:
            return
        from omnigibson.utils.transform_utils import quat2mat

        _, quaternion = physics_pose(self.robot)
        rotation = quat2mat(quaternion)
        omega_body = rotation.T @ self.robot.get_angular_velocity()
        positions, velocities = self.joint_state()
        self.obs[:3] = omega_body.detach().cpu().numpy() * self.config["ang_vel_scale"]
        quat_xyzw = quaternion.detach().cpu().numpy()
        self.obs[3:6] = self.gravity_orientation(quat_xyzw[[3, 0, 1, 2]])
        self.obs[6:9] = self.command * np.asarray(self.config["cmd_scale"])
        self.obs[9:21] = (positions - self.defaults) * self.config["dof_pos_scale"]
        self.obs[21:33] = velocities * self.config["dof_vel_scale"]
        self.obs[33:45] = self.actions
        phase = (self.counter * self.config["simulation_dt"]) % 0.8 / 0.8
        self.obs[45:] = [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]
        started = time.perf_counter()
        with torch.inference_mode():
            self.actions = self.policy(torch.from_numpy(self.obs).unsqueeze(0)).numpy().squeeze()
        self.latencies.append((time.perf_counter() - started) * 1000)
        if self.actions.shape != (12,) or not np.all(np.isfinite(self.actions)):
            raise RuntimeError("Invalid G1 policy output")
        self.targets = self.actions * self.config["action_scale"] + self.defaults
