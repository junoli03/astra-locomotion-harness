"""Main-thread PhysX/PD stepping. Only camera RGB and relative execution feedback reach Astra."""

import math

from justastra.locomotion.skills import MotionSample


class PhysicsIO:
    tick_s = 0.05

    def __init__(self, world, snapshot, pitch, recorder):
        import numpy as np

        from astra_locomotion.sim.optics import set_pitch

        self.world, self.rec = world, recorder
        world.restore(snapshot)
        self.initial_policy_counter = world.controller.counter
        images, self.camera = set_pitch(world, pitch)
        self.frame = 0
        self.path_m = 0.0
        self.contact_count = 0
        self.contact_frames = 0
        self.peak_tilt = 0.0
        self.steps = 0
        self.phase = "initial"
        self.sample = None
        self.initial = None
        self.rgb = np.ascontiguousarray(images["ego"])
        self._record((0.0, 0.0))

    @property
    def sim_s(self):
        return self.frame * self.tick_s

    def _record(self, command):
        from astra_locomotion.sim.sensors import pose

        pos, _, yaw, tilt = pose(self.world.robot)
        contact = bool(self.world.contacts())
        new = MotionSample(
            float(pos[0]), float(pos[1]), float(yaw), float(pos[2]), float(tilt), contact
        )
        if self.sample is None:
            self.initial = new
        else:
            self.path_m += math.hypot(new.x - self.sample.x, new.y - self.sample.y)
        if contact and (self.sample is None or not self.sample.contact):
            self.contact_count += 1
        self.contact_frames += int(contact)
        self.peak_tilt = max(self.peak_tilt, new.tilt)
        self.sample = new
        self.rec.capture(
            self.frame,
            self.rgb,
            dict(
                phase=self.phase,
                **{("command_vx_vy_wz" if len(command) == 3 else "command_vx_wz"): list(command)},
                position=[new.x, new.y, new.height],
                yaw_rad=new.yaw,
                nonfloor_contact=contact,
                tilt_deg=new.tilt,
            ),
        )

    def zero(self):
        self.world.controller.set_command(0.0, 0.0)

    def native_counts(self):
        import numpy as np

        ctrl = self.world.controller
        decimation = ctrl.config["control_decimation"]
        return dict(
            physics_steps=self.steps,
            pd_updates=self.steps,
            controller_counter_delta=ctrl.counter - self.initial_policy_counter,
            motion_calls=len(ctrl.latencies),
            expected_motion_calls=ctrl.counter // decimation
            - self.initial_policy_counter // decimation,
            observation_size=int(ctrl.obs.size),
            target_count=int(ctrl.targets.size),
            torque_count=int(ctrl.last_torques.size),
            final_torque_norm_nm=float(np.linalg.norm(ctrl.last_torques)),
        )

    def tick(self, command):
        for _ in range(25):
            self.world.step(command)
        self.steps += 25
        self.frame += 1
        self.rgb = self.world.cameras.capture()["ego"]
        self._record(command)
