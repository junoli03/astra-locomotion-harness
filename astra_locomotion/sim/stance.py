"""Simulation-only G1 stance during model waits. No pause, position writes or world inputs."""

import math

import numpy as np

from justastra.v02.physics import SensorIO


class WaitBlend:
    """Fade applied targets and gains at policy frequency, leaving the recurrent policy live."""

    q = np.array([-0.16, 0.0, 0.0, 0.30, -0.14, 0.0] * 2, np.float32)
    kp = np.array([300.0, 300.0, 150.0, 400.0, 350.0, 110.0] * 2, np.float32)
    kd = np.array([9.0, 7.0, 3.0, 10.0, 6.0, 2.0] * 2, np.float32)
    enter_s = 0.25
    exit_s = 0.16
    max_tilt_deg = 7.0

    def __init__(self, kp, kd, dt):
        self.walk_kp = np.array(kp, copy=True)
        self.walk_kd = np.array(kd, copy=True)
        self.dt = dt
        self.weight = 0.0
        self.inhibited = False
        if self.walk_kp.shape != (12,) or self.walk_kd.shape != (12,) or not 0 < dt <= 0.05:
            raise ValueError("G1 leg control and a positive policy timestep required")

    @classmethod
    def config(cls):
        return dict(
            q_rad=cls.q.tolist(),
            kp=cls.kp.tolist(),
            kd=cls.kd.tolist(),
            enter_s=cls.enter_s,
            exit_s=cls.exit_s,
            max_tilt_deg=cls.max_tilt_deg,
            mode="stand",
            simulation_only=True,
        )

    def apply(self, phase, command, gravity, policy_target):
        hold = phase.startswith("standing_for_") and not any(command)
        if not hold:
            self.inhibited = False
        elif not np.isfinite(gravity).all() or -gravity[2] < math.cos(
            math.radians(self.max_tilt_deg)
        ):
            # Keep the original balance policy in charge for the rest of an unsteady wait.
            self.inhibited = True
        if hold and not self.inhibited:
            self.weight = min(1.0, self.weight + self.dt / self.enter_s)
        else:
            self.weight = max(0.0, self.weight - self.dt / self.exit_s)
        a = self.weight
        if a == 0.0:
            return policy_target, self.walk_kp, self.walk_kd
        return (
            (1 - a) * policy_target + a * self.q,
            (1 - a) * self.walk_kp + a * self.kp,
            (1 - a) * self.walk_kd + a * self.kd,
        )


class QuietSensorIO(SensorIO):
    """One adapter per new simulated episode, after snapshot restore, before the first tick."""

    def __init__(self, native, cfg):
        super().__init__(native, cfg)
        c = self.ctrl
        dt = c.config["simulation_dt"] * c.config["control_decimation"]
        self.wait_blend = WaitBlend(c.kps, c.kds, dt)
        self.rec.event("wait_configuration", self.frame, **self.wait_blend.config())
        original = c.after_physics

        def update():
            original()
            if c.counter % c.config["control_decimation"]:
                return
            before = self.wait_blend.weight
            was_blocked = self.wait_blend.inhibited
            c.targets, c.kps, c.kds = self.wait_blend.apply(
                self.phase, c.command, c.obs[3:6], c.targets
            )
            a = self.wait_blend.weight
            if (before != a and (before in (0.0, 1.0) or a in (0.0, 1.0))) or (
                self.wait_blend.inhibited != was_blocked
            ):
                self.rec.event(
                    "wait_blend",
                    self.frame,
                    counter=c.counter,
                    phase=self.phase,
                    weight=a,
                    inhibited=self.wait_blend.inhibited,
                )

        c.after_physics = update
