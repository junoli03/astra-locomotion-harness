"""Offline tests for route-aware final review. Real endpoint checks are a separate replay."""

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Ns
from unittest.mock import Mock, patch

from astra_locomotion.episode import DirectEpisode
from astra_locomotion.mission import Mission
from astra_locomotion.spatial import configure
from astra_locomotion.spatial.depth_episode import DepthEpisode
from astra_locomotion.spatial.episode import SpatialEpisode
from astra_locomotion.spatial.route_history import RouteHistory
from astra_locomotion.tests.test_clients import message
from astra_locomotion.tests.test_spatial import config, fake_io


class HistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.history = RouteHistory()
        self.origin = (0.0, 0.0, 0.0)

    def image(self, frame, content=None):
        path = self.root / "requests" / f"{frame:03d}_action" / "input.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content or str(frame).encode())
        return path

    def test_opt_in_and_explicit_rollback(self):
        with patch.dict(os.environ, ASTRA_FINISH_REVIEW="route"):
            cfg = configure({}, 131)
            self.assertEqual(cfg["finish_review"], "route")
            self.assertIn("147", cfg["version"])
            self.assertEqual(
                configure(cfg, 131, finish_review="single"),
                configure({}, 131, finish_review="single"),
            )
        with self.assertRaises(ValueError):
            configure({}, 131, finish_review="misspelled")

    def test_bound_and_coverage(self):
        for i in range(1, 33):
            self.history.observe(i, (0.4 * i, 0.0, 0.0), self.image(i))
        refs = self.history.references(self.root, None, 35, (13.5, 0.0, 0.0))
        self.assertEqual(len(refs), RouteHistory.TRAIL)
        self.assertEqual(refs[0]["frame"], 1)
        self.assertGreaterEqual(refs[-1]["frame"], 27)
        self.assertEqual([r["frame"] for r in refs], sorted(r["frame"] for r in refs))
        self.assertEqual(RouteHistory().references(self.root, None, 54, self.origin), [])

    def test_limit_requires_depth_and_is_disabled_on_rollback(self):
        with self.assertRaises(ValueError):
            configure({}, 129, finish_review="route_final")
        cfg = configure({}, 131, finish_review="route_final")
        self.assertTrue(cfg["review_at_action_limit"])
        self.assertIn("147b", cfg["version"])
        for previous in ("route", "single"):
            configure(cfg, 131, finish_review=previous)
            self.assertNotIn("review_at_action_limit", cfg)
            self.assertNotIn("review_at_action_limit", cfg["features"])

    def test_no_future_current_repeated_or_unavailable_frame(self):
        self.history.observe(1, (0.0, 1.0, 0.0), self.image(1))
        self.history.observe(2, (0.0, 1.01, 0.03), self.image(2))
        self.history.observe(3, (2.0, 1.0, 0.0), self.image(3, b"1"))
        self.history.observe(4, (3.0, 1.0, 0.0), self.root / "missing")
        self.history.observe(5, self.origin, self.image(5))
        self.history.observe(6, (4.0, 1.0, 0.0), self.image(6))
        self.history.observe(7, (5.0, 1.0, 0.0), self.image(7))
        refs = self.history.references(self.root, None, 6, self.origin)
        self.assertEqual([r["frame"] for r in refs], [1])

    def test_no_observer_mask_or_other_episode(self):
        for i, name in enumerate(
            ["external/frame.jpg", "evaluation/mask.png", "requests/003_finish/input.jpg"]
        ):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"never")
            self.history.observe(i, (2.0, 2.0, 0.0), path)
            self.assertEqual(self.history.references(self.root, None, 7, self.origin), [])
        with TemporaryDirectory() as other:
            h = RouteHistory()
            h.observe(2, (2.0, 2.0, 0.0), self.image(2))
            self.assertEqual(h.references(other, None, 7, self.origin), [])

    def test_completed_survey_only(self):
        shots = []
        (self.root / "feedback_frames").mkdir()
        for k in range(8):
            name = f"feedback_frames/{k}.jpg"
            (self.root / name).write_bytes(bytes([k]))
            shots.append(dict(frame=k, image=name, yaw_left_deg=45 * k))
        survey = dict(frames=shots, status="complete", end=10)
        self.assertEqual(self.history.references(self.root, survey, 9, self.origin), [])
        refs = self.history.references(self.root, survey, 11, self.origin)
        self.assertEqual([r["frame"] for r in refs], [0, 2, 4, 6])
        survey["status"] = "incomplete"
        self.assertEqual(self.history.references(self.root, survey, 11, self.origin), [])


class RouteReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from astra_locomotion import clients

        cls.c = clients

    def setUp(self):
        self.api = Ns(
            api_style="responses",
            model="gpt-6.3-astra",
            max_output_tokens=2048,
            base_url="https://unused.invalid",
        )
        self.refs = [
            dict(
                role=f"earlier_{role}_frame_{f}",
                frame=f,
                jpeg=str(f).encode(),
                source_image="private_path",
                odometry=[0.0, 0.0, 0.0],
            )
            for f, role in [(0, "survey"), (4, "survey"), (19, "travel")]
        ]
        self.review = self.c.RouteObjectReview(self.api, 40, (2.0, 1.0, 0.0), self.refs)
        self.value = dict(
            local_identity="confirmed",
            identity="confirmed",
            proximity="close_enough",
            bbox=[0.2, 0.2, 0.55, 0.67],
            distinctive_features="Binding and cover",
            alternative="box",
            evidence="Book on the nearest shelf.",
            context_status="history",
            context_evidence="Arched opening next to the painting, matching trim.",
            support_frames=[4, 19],
        )

    def parse(self, **changes):
        return self.review.parse_response(message(dict(self.value, **changes)))

    def test_primary_first_and_transport_does_not_expose_labels(self):
        instruction = "Find a book in the room next to the painting"
        _, body = self.review.make_payload(b"current", instruction, instruction)
        parts = body["input"][0]["content"]
        images = [v for v in parts if v["type"] == "input_image"]
        self.assertEqual(len(images), 4)
        self.assertTrue(images[0]["image_url"].endswith("Y3VycmVudA=="))
        self.assertEqual(json.loads(parts[0]["text"])["primary_frame"], 40)
        for key in ("private_path", "answer", "successful", "score.json", "room_label"):
            self.assertNotIn(key, json.dumps(body))
        self.assertNotIn("support_frames", self.c.ObjectReview.schema["properties"])
        self.assertTrue(self.parse().stop_confirmed())

    def test_context_never_supplies_missing_primary_or_proximity(self):
        for change in [
            dict(local_identity="uncertain"),
            dict(local_identity="rejected"),
            dict(context_status="contradicted"),
            dict(context_status="uncertain"),
            dict(support_frames=[4]),
            dict(support_frames=[0, 4]),
            dict(context_status="primary", support_frames=[19]),
        ]:
            v = self.parse(**change)
            self.assertFalse(v.stop_confirmed())
            self.assertIsNone(v.bbox)
        self.assertFalse(self.parse(proximity="not_close").stop_confirmed())
        self.assertTrue(self.parse(context_status="primary", support_frames=[]).stop_confirmed())

    def test_untrusted_frame_id_and_malformed_box(self):
        for change in [
            dict(support_frames=[2, 19]),
            dict(support_frames=[19, 19]),
            dict(support_frames=[4, 40]),
            dict(support_frames=[False, 19]),
            dict(bbox=[-1, 0.1, 0.3, 0.4]),
            dict(context_evidence=" "),
        ]:
            with self.assertRaises(self.c.AstraError):
                self.parse(**change)
        with self.assertRaises(self.c.AstraError):
            self.review.parse_response(message(self.value, model="unapproved"))
        with self.assertRaises(ValueError):
            self.c.RouteObjectReview(self.api, 19, (0.0, 0.0, 0.0), self.refs)

    def test_online_hook_reuses_only_valid_action_views(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            ctx = fake_io(path)
            cfg = configure(config(131), 131, finish_review="route")
            legacy = Mock()
            scorer = Mock(case={})
            ep = SpatialEpisode(
                ctx,
                scorer,
                Mission("object", "Find the book", ()),
                cfg,
                Mock(),
                legacy,
                Mock(),
                "",
                api=self.api,
            )
            self.assertIs(ep.object_reviewer(0), legacy.return_value)
            for f in (1, 2, 3):
                pic = path / "requests" / f"{f:03d}_action" / "input.jpg"
                pic.parent.mkdir(parents=True)
                pic.write_bytes(str(f).encode())
                ep.frames[f] = pic
            with patch.object(
                DirectEpisode,
                "request",
                side_effect=[(None, 1, True), (None, 2, False), (None, 3, False)],
            ):
                ep.request(None, "action", None)
                ep.request(None, "finish", None)
                ep.request(None, "action", None)
            ctx.sample = Ns(x=1.0, y=0.0, yaw=0.0)
            client = ep.object_reviewer(4)
            self.assertEqual(client.ids, [3])
            self.assertFalse(scorer.snapshot.called)

    def test_stale_or_unverified_never_scores_and_evaluator_can_disagree(self):
        with TemporaryDirectory() as tmp:
            ctx = fake_io(Path(tmp))
            ctx.frame = 40
            scorer = Mock(case={})
            scorer.score_finish.return_value = False, {}
            ep = SpatialEpisode(
                ctx,
                scorer,
                Mission("object", "Find the book", ()),
                config(131),
                Mock(),
                Mock(),
                Mock(),
                "",
                api=self.api,
            )
            ep.request = Mock(
                side_effect=[
                    (self.parse(), 40, True),
                    (self.parse(local_identity="uncertain"), 40, False),
                    (self.parse(), 40, False),
                ]
            )
            ep.record_feedback = Mock()
            self.assertIsNone(ep.review(None, {}))
            self.assertIsNone(ep.review(None, {}))
            self.assertFalse(scorer.score_finish.called)
            self.assertEqual(ep.review(None, {}), "finish_visual_confirmed")
            self.assertFalse(ep.success)
            scorer.score_finish.assert_called_once()

    def limit_episode(self, mode="route_final"):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = fake_io(Path(tmp.name))
        ctx.frame = 40
        ctx.confirmation_camera = Ns(capture=Mock(return_value=None))
        scorer = Mock(case={})
        scorer.score_finish.return_value = True, {}
        cfg = configure(config(131), 131, finish_review=mode)
        ep = DepthEpisode(
            ctx,
            scorer,
            Mission("object", "Find the book", ()),
            cfg,
            Mock(),
            Mock(),
            Mock(),
            "",
            api=self.api,
        )
        ep.actions = cfg["max_actions"]
        ep.feedback = dict(
            phase="OBJECT",
            action="move_forward",
            source_frame=34,
            end_frame=40,
            target_status="confirmed",
            status="completed",
        )
        ep.request = Mock(return_value=(self.parse(), 40, False))
        return ep

    def loop_at_limit(self, ep):
        with (
            patch(
                "astra_locomotion.spatial.episode.sweep",
                return_value={"status": "complete", "end": 10, "frames": []},
            ),
            patch.object(ep, "survey_layout", return_value=True),
        ):
            return ep.loop(None)

    def test_final_motion_gets_one_review_without_an_extra_action(self):
        ep = self.limit_episode()
        previous = ep.feedback.copy()
        with patch("astra_locomotion.spatial.depth_episode.assess", return_value={"step_m": 0.2}):
            self.assertEqual(self.loop_at_limit(ep), "finish_visual_confirmed")
        self.assertTrue(ep.success)
        self.assertEqual(ep.finish_frame, 40)
        self.assertIsNone(ep.pending)
        self.assertEqual(ep.offers, 0)
        self.assertEqual(ep.actions, ep.cfg["max_actions"])
        self.assertEqual(ep.feedback, previous)
        self.assertIsNone(ep.review_last_motion(None))
        self.assertEqual(ep.request.call_args.args[1], "finish")
        ep.request.assert_called_once()
        ep.maker.assert_not_called()
        ep.evaluator.score_finish.assert_called_once()

    def test_ineligible_final_states_keep_original_end(self):
        for change in (
            dict(status="collision"),
            dict(status="interrupted"),
            dict(phase="COURSE"),
            dict(end_frame=39),
            dict(action="finish"),
            dict(target_status="not_seen"),
            dict(target_status="uncertain"),
        ):
            with self.subTest(change=change):
                ep = self.limit_episode()
                ep.feedback.update(change)
                self.assertEqual(self.loop_at_limit(ep), "action_budget_exhausted")
                ep.request.assert_not_called()
        for key in ("single", "route", "timeout", "contact", "course", "unfinished", "remaining"):
            with self.subTest(key=key):
                ep = self.limit_episode(key if key in ("route", "single") else "route_final")
                if key == "timeout":
                    ep.deadline = 0.0
                if key == "contact":
                    ep.io.sample = replace(ep.io.sample, contact=True)
                if key == "course":
                    ep.mission = Mission("course", "Find the door", ("door",))
                if key == "unfinished":
                    ep.mission = Mission("object", "Find the book", ("door",))
                if key == "remaining":
                    ep.actions -= 1
                self.assertIsNone(ep.review_last_motion(None))
                ep.request.assert_not_called()

    def test_uncertain_stale_far_and_failed_review_cannot_award_success(self):
        for kind in ("uncertain", "stale", "far", "api_error"):
            with self.subTest(kind=kind):
                ep = self.limit_episode()
                if kind == "api_error":
                    ep.request.side_effect = self.c.AstraError("bad review")
                else:
                    v = self.parse(
                        local_identity="uncertain" if kind == "uncertain" else "confirmed",
                        proximity="not_close" if kind == "far" else "close_enough",
                    )
                    ep.request.return_value = (v, 40, kind == "stale")
                self.assertEqual(self.loop_at_limit(ep), "action_budget_exhausted")
                self.assertIsNone(ep.review_last_motion(None))
                ep.request.assert_called_once()
                self.assertFalse(ep.success)
                ep.evaluator.score_finish.assert_not_called()

    def test_sensor_failure_is_logged_and_cannot_grant_success(self):
        from justastra.harness.record import Recorder

        ep = self.limit_episode()
        # Use the real event signature to catch reserved keyword collisions.
        ep.rec.event = Mock(spec=Recorder.event, side_effect=lambda kind, frame, **fields: None)
        ep.io.confirmation_camera.capture.side_effect = RuntimeError("missing sensor")
        ep.request.return_value = (self.parse(proximity="not_close"), 40, False)
        self.assertEqual(self.loop_at_limit(ep), "action_budget_exhausted")
        self.assertTrue(
            any(c.args[0] == "confirmation_sensor_error" for c in ep.rec.event.call_args_list)
        )
        ep.evaluator.score_finish.assert_not_called()
