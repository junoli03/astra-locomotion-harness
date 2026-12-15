"""Deterministic tests of the decision boundary. No network, GPU or Isaac required."""

import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from astra_locomotion.episode import DirectEpisode
from astra_locomotion.mission import Arrival, Mission
from astra_locomotion.tests.support import Review, proposal
from justastra.locomotion.skills import MotionSample
from justastra.v02.config import DEFAULT, load
from justastra.v02.schema import parse


class Boundary(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.cfg = load(DEFAULT, "C", False)
        rec = SimpleNamespace(directory=self.path, start=time.monotonic(), event=Mock())
        self.io = SimpleNamespace(
            rec=rec,
            frame=25,
            rgb=np.zeros((48, 64, 3), np.uint8),
            new_touches=[],
            zero=Mock(),
            tick=Mock(),
            store_rgb=Mock(),
            sample=MotionSample(0.0, 0.0, 0, 0.78, 0.0, False),
        )
        self.eval = Mock(case={"target_object": "private_id"})
        self.eval.score_finish.return_value = True, {}
        self.task = "Walk through the hall and find a blue notebook"
        self.ep = DirectEpisode(
            self.io,
            self.eval,
            Mission("object", self.task, ("Reach the hall",)),
            self.cfg,
            Mock(),
            Mock(),
            Mock(),
            "",
        )
        raw = proposal("finish")
        raw["target_status"] = "confirmed"
        raw["parameters"]["direction"] = None
        self.finish = parse(raw, self.cfg)
        self.ok = Arrival("reached", "Both doorposts behind, open area around feet.")

    def submit(self, verdict, stale=False):
        self.ep.request = Mock(side_effect=[(self.finish, 22, False), (verdict, 25, stale)])
        return self.ep.step(None)

    def test_object_requires_two_distinct_reviews(self):
        self.assertIsNone(self.submit(Arrival("uncertain", "The view stops at the sill.")))
        self.assertIsNone(self.submit(self.ok, stale=True))
        self.assertEqual(self.ep.context()["active_phase"], "COURSE")
        self.assertIsNone(self.submit(self.ok))
        self.eval.snapshot.assert_not_called()
        ctx = self.ep.context()
        self.assertEqual(ctx["active_phase"], "OBJECT")
        self.assertEqual(ctx["original_instruction"], self.task)
        self.assertNotIn("private_id", json.dumps(ctx))
        self.assertFalse(ctx["body_guide"])
        self.assertIn("move_left", ctx["available_skills"])
        self.assertIsNone(self.submit(Review("confirmed", "not_close", [0, 0, 1, 1])))
        self.assertIsNone(self.submit(Review("uncertain", "uncertain", None)))
        self.eval.score_finish.assert_not_called()
        self.assertEqual(
            self.submit(Review("confirmed", "close_enough", [0, 0, 1, 1])),
            "finish_visual_confirmed",
        )
        self.eval.score_finish.assert_called_once()
        self.assertEqual(self.ep.finish_frame, 25)
        self.assertEqual(len(self.ep.mission.accepted), 1)

    def test_course_order_and_no_bbox(self):
        self.ep.mission = Mission("course", "Go to the studio", ("Exit", "Enter studio"))
        self.assertIsNone(self.submit(Arrival("not_reached", "Door is ahead.")))
        self.assertEqual(self.ep.mission.goal, "Exit")
        self.assertIsNone(self.submit(self.ok))
        self.assertEqual(self.ep.mission.goal, "Enter studio")
        self.assertEqual(self.submit(self.ok), "course_visual_confirmed")
        self.eval.snapshot.assert_not_called()
        self.ep.finish_maker.assert_not_called()
        self.assertEqual(self.ep.finish_frame, 25)

    def test_stale_action_does_not_move_or_finish(self):
        self.ep.request = Mock(return_value=(self.finish, 2, True))
        self.ep.step(None)
        self.io.tick.assert_not_called()
        self.io.zero.assert_called_once()
        self.assertEqual(self.ep.finish_requests, 0)
        self.assertEqual(self.ep.feedback["status"], "interrupted")

    def test_fresh_motion_is_dispatched_directly(self):
        raw = proposal("move_diagonal", 0.2)
        from justastra.v02.skills import DIRECTIONS

        raw["parameters"]["direction"] = next(iter(DIRECTIONS))
        choice = parse(raw, self.cfg)
        self.ep.request = Mock(return_value=(choice, 25, False))
        with patch.object(self.ep, "perform") as motor:
            self.ep.step(None)
            self.assertIs(motor.call_args.args[0], choice)
            self.assertEqual(motor.call_args.args[1]["phase"], "COURSE")

    def test_retries_and_action_limits(self):
        with patch.dict(
            "sys.modules", {"astra_locomotion.transport": SimpleNamespace(AstraError=ValueError)}
        ):
            self.ep.request = Mock(side_effect=ValueError("mock"))
            self.assertEqual(self.ep.loop(None), "decision_error_budget")
            self.assertEqual(self.ep.invalid, self.cfg["max_invalid_decisions"])
            self.ep.actions = self.cfg["max_actions"]
            self.assertEqual(self.ep.loop(None), "action_budget_exhausted")
        self.io.tick.assert_not_called()
