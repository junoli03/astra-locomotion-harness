"""Independent version gates; no server calls or privileged sensors in these tests."""

import json
import math
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Ns
from unittest.mock import Mock

import numpy as np

from astra_locomotion.mission import Mission
from astra_locomotion.spatial import configure
from astra_locomotion.spatial.clearance import Clearance, allowed_fraction, ground_hit
from astra_locomotion.spatial.map import PlaceMemory
from astra_locomotion.spatial.policy import GuidedEpisode, recheck_needed
from astra_locomotion.spatial.ranging import estimate
from astra_locomotion.spatial.sweep import angle_relative, sweep
from astra_locomotion.tests.support import proposal
from justastra.locomotion.skills import MotionSample
from justastra.v02.body import overlay
from justastra.v02.config import DEFAULT, load
from justastra.v02.schema import parse

CAMERA = dict(
    resolution=[640, 480],
    pitch_deg=-15,
    hfov_deg=69,
    position_relative_to_pelvis_m=[0.054, 0.018, 0.474],
)
POSTURE = (0.0, 0.0, 0.78)
BOUNDS = [[-0.12, -0.19], [0.23, 0.19]]
POSE = [0.0, 0.0, 0.0]


def config(n=129):
    return configure({**load(DEFAULT, "C", False), "per_skill_limits": True}, n)


def motor(action, distance=None, angle=None):
    r = proposal(action, distance, angle)
    r["parameters"]["direction"] = None
    return parse(r, config())


def fake_io(root):
    rec = Ns(directory=root, event=Mock(), start=time.monotonic())
    io = Ns(
        rec=rec,
        new_touches=[],
        frame=0,
        tick_s=0.05,
        sample=MotionSample(0, 0, 0, 0.78, 0, False),
        camera=CAMERA,
        rgb=np.zeros((480, 640, 3), np.uint8),
        bounds=BOUNDS,
        zero=Mock(),
        odom=Ns(roll=0.0, pitch=0.0, height=0.78),
        store_rgb=lambda f, img: f"{f}.jpg",
    )

    def tick(cmd):
        io.frame += 1
        io.sample = MotionSample(
            0, 0, math.remainder(io.sample.yaw + cmd[-1] * io.tick_s, math.tau), 0.78, 0.0, False
        )

    io.tick = tick
    return io


class Stages(unittest.TestCase):
    def test_120_complete_sweep_and_safety(self):
        with TemporaryDirectory() as t:
            io = fake_io(Path(t))
            s = sweep(io, config(120), time.monotonic() + 10)
            self.assertEqual(s["status"], "complete")
            self.assertGreaterEqual(s["yaw_left_deg"], 360)
            self.assertEqual([x["sector"] for x in s["frames"]], list(range(8)))
            self.assertLess(max(abs(x["yaw_left_deg"] - 45 * x["sector"]) for x in s["frames"]), 3)
            self.assertEqual(angle_relative(315, 360), -45)
            self.assertEqual(
                sweep(io, config(120), time.monotonic() - 1)["status"], "wall_time_limit"
            )
            self.assertTrue(io.zero.called)

    def test_121_layout_is_not_a_stop_and_cannot_leak(self):
        with TemporaryDirectory() as t:
            ep = GuidedEpisode(
                fake_io(Path(t)),
                Ns(case={"target_object": "private_instance"}),
                Mission("object", "Find the lamp", ()),
                config(),
                Mock(),
                Mock(),
                Mock(),
                "",
                api=None,
            )
            ep.layout = dict(selected_sector=2, likely_area="desk")
            ep.survey = dict(frames=[dict(yaw_left_deg=i * 45) for i in range(8)])
            ctx = ep.context()
            self.assertEqual(ctx["initial_landmark_direction"]["original_ray_left_deg"], 90.0)
            self.assertNotIn("private_instance", json.dumps(ctx))
            self.assertEqual(ep.finish_requests, 0)
            self.assertFalse(ep.success)

    def test_122_place_links_and_reset(self):
        mem = PlaceMemory(config(122))
        for i in range(2):
            mem.observe(
                i,
                i,
                [0.5 * i, 0, 0],
                dict(place=["study", "hall"][i], anchor="sill", next_landmark="opening"),
            )
        self.assertEqual(mem.summary()["possible_links"][0]["via"], "opening")
        self.assertFalse(PlaceMemory(config(122)).views)

    def test_123_projection_does_not_overwrite_raw(self):
        a = np.zeros((480, 640, 3), np.uint8)
        self.assertFalse(config(122)["body_awareness"])
        self.assertTrue(config(123)["body_awareness"])
        self.assertGreater(
            len(overlay(a, CAMERA, Ns(roll=0, pitch=0, height=0.78), BOUNDS, config(123))), 800
        )
        self.assertFalse(a.any())

    def test_124_floor_ray_and_expiry(self):
        self.assertIsNone(ground_hit([0.5, 0.02], CAMERA, POSTURE, 3))
        g = Clearance(config(124), BOUNDS, CAMERA)
        g.update(1, 3, POSE, POSTURE, [[0.3, 0.95]])
        x, y = g.nearby(POSE, 1)[0]
        self.assertGreater(y, 0)
        self.assertGreater(x, 0.9)
        self.assertAlmostEqual(g.nearby([0.4, 0, 0], 2)[0][0], x - 0.4)
        self.assertFalse(g.nearby(POSE, 8))

    def test_125_guard_checks_turn_and_body_width(self):
        g = Clearance(config(125), BOUNDS, CAMERA)
        f = motor("move_forward", 0.8)
        self.assertEqual(g.guard(f, POSE, 1, "open", 125), (f, None))
        g.cloud.append((0, 0, (0.85, 0.23)))
        shortened, info = g.guard(f, POSE, 1, "open", 125)
        self.assertLess(shortened.parameters["distance_m"], 0.8)
        self.assertIsNone(g.guard(f, POSE, 1, "blocked", 125)[0])
        self.assertLess(allowed_fraction([(0.14, 0.27)], BOUNDS, (0, 0, 75), 0.03), 1)
        self.assertAlmostEqual(
            g.guard(f, POSE, 9, "unknown", 125)[0].parameters["distance_m"], 0.24
        )
        self.assertEqual(g.guard(f, POSE, 9, "open", 125), (f, None))

    def test_126_contact_allows_retreat(self):
        g = Clearance(config(126), BOUNDS, CAMERA)
        g.contact("left", 4, POSE)
        self.assertIsNone(g.guard(motor("move_left", 0.20), POSE, 5, "open", 126)[0])
        self.assertIsNotNone(g.guard(motor("move_right", 0.20), POSE, 5, "open", 126)[0])
        self.assertIsNone(g.warning(5, [0.6, 0, 0]))
        self.assertIsNone(g.warning(9, POSE))

    def test_127_scale_is_not_truth(self):
        a = dict(
            origin=[0, 0],
            step=1,
            frame=1,
            box=[0.3, 0.3, 0.7, 0.7],
            width=0.4,
            height=0.4,
            bearing=[1.0, 0.0],
        )
        b = dict(a, origin=[0.3, 0], step=2, frame=2, width=0.5, height=0.5)
        self.assertAlmostEqual(estimate(a, b, config())["estimated_center_range_m"], 1.2)
        self.assertIsNone(estimate(a, dict(b, origin=[0, 0]), config()))
        self.assertIsNone(estimate(None, b, config()))
        self.assertIsNone(estimate(a, dict(b, box=[0.0, 0.2, 0.3, 0.4]), config()))

    def test_128_bounded_approach_check(self):
        for state in ("safe_short_advance", "uncertain"):
            self.assertTrue(recheck_needed(Ns(status=state), 0, 2))
            self.assertFalse(recheck_needed(Ns(status=state), 2, 2))
        self.assertFalse(recheck_needed(Ns(status="at_accessible_edge"), 0, 2))

    def test_129_replan_cooldown_and_limits(self):
        mem = PlaceMemory(config())
        for i in range(5):
            mem.observe(i, i, POSE, dict(place="hall", anchor="post", next_landmark="sill"))
            mem.feedback(dict(action="turn_left", status="completed"))
        self.assertTrue(mem.stalled(5))
        mem.last_replan = 5
        self.assertFalse(mem.stalled(6))
        mem.counter = 2
        self.assertFalse(mem.stalled(15))


class Wire(unittest.TestCase):
    def test_all_ten_request_versions(self):
        from astra_locomotion import MODEL
        from astra_locomotion.spatial.action import SpatialActor
        from astra_locomotion.spatial.vision import Survey
        from astra_locomotion.tests.test_clients import message

        api = Ns(
            api_style="responses",
            model=MODEL,
            max_output_tokens=1024,
            base_url="https://unused.invalid",
        )
        for n in range(120, 130):
            actor = SpatialActor(api, {}, [], config(n), "test")
            value = proposal("move_forward", 0.2)
            value["parameters"]["direction"] = None
            if n >= 122:
                value.update(route_note=dict(place="study", anchor="door", next_landmark="shelf"))
            if n >= 124:
                value.update(clearance="open", floor_contacts=[[0.5, 0.92]])
            if n >= 127:
                value.update(target_box=[0.3, 0.3, 0.7, 0.7], same_instance=False)
            schema = actor.make_payload(b"image", "task", "task")[1]["text"]["format"]["schema"]
            self.assertEqual(set(value), set(schema["required"]))
            self.assertEqual(actor.parse_response(message(value)).action, "move_forward")
        with self.assertRaises(ValueError):
            Survey.parse(dict(selected_sector=9))
