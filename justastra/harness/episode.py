"""One RGB decision per bounded action. The independent scorer cannot steer the episode."""

import hashlib
import math
import time
from concurrent.futures import ThreadPoolExecutor

from justastra.harness.executor import unstable
from justastra.harness.record import save
from justastra.locomotion.skills import angle_delta
from justastra.memory.episode import EpisodeMemory


class Episode:
    def __init__(self, io, evaluator, task, cfg, maker, finish_maker, prompt):
        self.io, self.evaluator, self.rec = io, evaluator, io.rec
        self.task, self.cfg = task, cfg
        self.maker, self.finish_maker, self.prompt = maker, finish_maker, prompt
        self.memory = EpisodeMemory(cfg)
        self.frames = {}
        self.feedback = None
        self.calls = self.actions = self.invalid = self.http_attempts = 0
        self.locomotion_actions = self.finish_requests = 0
        self.wait_s = self.http_s = 0.0
        self.finish_frame = None
        self.instances = {}
        self.success = False if evaluator.case is not None else None
        self.deadline = self.rec.start + cfg["wall_seconds"]

    def references(self, context):
        refs = []
        for frame in context["reference_frames"]:
            if frame == self.io.frame or frame not in self.frames:
                continue
            p = self.frames[frame]
            refs.append(
                dict(
                    role=f"prior_ego_frame_{frame}",
                    source_image=str(p.relative_to(self.rec.directory)),
                    jpeg=p.read_bytes(),
                )
            )
        return refs

    def request(self, pool, role, client):
        import json

        io = self.io
        self.calls += 1
        directory = self.rec.directory / "requests" / f"{self.calls:03d}_{role}"
        frame, start_pose = io.frame, io.sample
        self.rec.event(
            "astra_request",
            frame,
            call=self.calls,
            role=role,
            request=str(directory.relative_to(self.rec.directory)),
            rgb_sha256=hashlib.sha256(io.rgb.tobytes()).hexdigest(),
        )
        io.zero()
        io.phase = "standing_for_" + role
        start = time.monotonic()
        future = pool.submit(
            client.verify, io.rgb.copy(), self.task, self.task, directory, self.deadline
        )
        unsafe = False
        try:
            # Only this thread touches Isaac. The worker receives a frozen RGB array.
            while not future.done():
                io.tick((0.0, 0.0))
                unsafe |= unstable(io.sample, self.cfg)
            value = future.result()
        finally:
            elapsed = time.monotonic() - start
            self.wait_s += elapsed
            retries = directory / "attempts.json"
            attempts = json.loads(retries.read_text()) if retries.exists() else []
            self.http_s += sum(x["latency_s"] for x in attempts)
            self.http_attempts += len(attempts)
            self.rec.event(
                "astra_return",
                io.frame,
                call=self.calls,
                role=role,
                source_frame=frame,
                elapsed_s=round(elapsed, 3),
            )
        drift = math.hypot(io.sample.x - start_pose.x, io.sample.y - start_pose.y)
        yaw = abs(math.degrees(angle_delta(io.sample.yaw, start_pose.yaw)))
        stale = unsafe or drift > self.cfg["stale_position_m"] or yaw > self.cfg["stale_yaw_deg"]
        self.frames[frame] = directory / "input.jpg"
        return value, frame, stale

    def context(self):
        c = self.cfg
        return dict(
            original_instruction=self.task,
            current_frame=self.io.frame,
            memory=self.memory.retrieve(self.task),
            previous_execution=self.feedback,
            action_limits={
                k: c[k]
                for k in (
                    "min_distance_m",
                    "max_distance_m",
                    "max_backward_m",
                    "min_angle_deg",
                    "max_angle_deg",
                    "max_arc_angle_deg",
                )
            },
            remaining_actions=c["max_actions"] - self.actions,
        )

    def record_feedback(self, feedback):
        self.feedback = feedback
        self.memory.executed(feedback)
        self.rec.event("action_ended", self.io.frame, feedback=feedback)
        save(self.rec.directory / "memory.json", self.memory.snapshot())

    def loop(self, pool):
        raise NotImplementedError(
            "Instantiate a direct episode with astra_locomotion.harness.build"
        )

    def run(self):
        self.rec.event(
            "episode_started", self.io.frame, version=self.cfg["version"], instruction=self.task
        )
        reason = "error"
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                reason = self.loop(pool)
            return reason
        finally:
            self.io.zero()
            result = dict(
                version=self.cfg["version"],
                instruction=self.task,
                terminal=reason,
                task_success=self.success,
                finish_frame=self.finish_frame,
                finish_instances=self.instances,
                terminal_gap_m=self.evaluator.endpoint_gap(),
                path_length_m=self.io.path_m,
                collision_count=self.io.contact_count,
                contact_frames=self.io.contact_frames,
                number_of_actions=self.actions,
                number_of_locomotion_actions=self.locomotion_actions,
                finish_requests=self.finish_requests,
                number_of_astra_calls=self.calls,
                http_attempts=self.http_attempts,
                total_inference_time_s=self.wait_s,
                http_time_s=self.http_s,
                total_simulation_time_s=self.io.sim_s,
                total_wall_clock_time_s=time.monotonic() - self.rec.start,
                video_frames=self.io.frame + 1,
                physics_steps=self.io.steps,
                peak_tilt_deg=self.io.peak_tilt,
                invalid_decisions=self.invalid,
            )
            save(self.rec.directory / "result.json", result)
            self.rec.event("episode_ended", self.io.frame, result=result)
