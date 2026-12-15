"""Analytic depth images and fake Astra decisions. No real model or simulator."""

import math
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest import TestCase, mock

import numpy as np

from astra_locomotion.episode import DirectEpisode
from astra_locomotion.mission import Mission
from astra_locomotion.spatial.depth import Lens, Sample, assess
from astra_locomotion.spatial.depth_episode import DepthEpisode
from astra_locomotion.spatial.policy import GuidedEpisode
from astra_locomotion.tests.support import Review
from astra_locomotion.tests.test_spatial import config, fake_io, motor


def lens(w, h, pitch, angle, mount):
    p = math.radians(pitch)
    rot = np.column_stack(
        ([0, -1, 0], [-math.sin(p), 0, math.cos(p)], [-math.cos(p), 0, -math.sin(p)])
    )
    f = w / (2 * math.tan(math.radians(angle / 2)))
    return Lens(np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), np.array(mount), rot)


def synthetic(distance=1.34):
    eye = lens(640, 480, -15, 69, [0.054, 0.018, 1.254])
    near = lens(320, 240, -79, 150, [0.45, 0, 1.62])
    z = eye.cloud(np.ones((480, 640)))[:, :, 0] - eye.mount[0]
    aligned = (distance - eye.mount[0]) / z
    hits = near.cloud(np.ones((240, 320)))[:, :, 2] - near.mount[2]
    ground = -near.mount[2] / hits
    return Sample(100, aligned, ground, eye, near)


BOX = [0.36, 0.25, 0.69, 0.7]
BODY = [[-0.081, -0.182], [0.37, 0.182]]


def result(pair):
    return assess(pair, 100, BOX, BODY, config(130))


class Range(TestCase):
    def test_off_by_default(self):
        for n in range(120, 130):
            self.assertFalse(config(n).get("confirmation_depth", False))
        self.assertTrue(config(130)["confirmation_depth"])

    def test_reprojection_and_forward_cap(self):
        obs = synthetic()
        cue = result(obs)
        self.assertAlmostEqual(cue["target_surface_m"], 1.34, places=2)
        self.assertEqual(cue["step_m"], 0.22)
        self.assertEqual(cue["status"], "short_step_possible")
        self.assertAlmostEqual(result(synthetic(1.0))["step_m"], 0.15, delta=0.01)

    def test_near_should_not_back_up(self):
        self.assertEqual(result(synthetic(0.83))["status"], "already_near")
        self.assertEqual(result(synthetic(0.83))["step_m"], 0.0)

    def test_ground_hole_or_obstruction_denies_motion(self):
        for value in (float("nan"), 0.0, float("inf"), 1.1, 3.0):
            obs = synthetic()
            u, v, _ = obs.near.project(np.array([[0.53, 0.18, 0]]))
            obs.down[v, u] = value
            self.assertEqual(result(obs)["step_m"], 0.0)

    def test_raised_obstruction_not_in_target(self):
        obs = synthetic()
        obs.aligned[405:435, 300:325] = 0.49
        self.assertEqual(result(obs)["step_m"], 0.0)

    def test_missing_and_old_frames_do_not_move(self):
        self.assertEqual(result(None)["step_m"], 0.0)
        obs = synthetic()
        self.assertEqual(result(replace(obs, frame=99))["step_m"], 0.0)
        obs.aligned[110:400, :] = np.nan
        self.assertEqual(result(obs)["status"], "ambiguous_surface")

    def test_uncertain_patch_and_off_axis(self):
        obs = synthetic()
        obs.aligned[:, 325:] = 2.45
        self.assertEqual(result(obs)["step_m"], 0.0)
        self.assertEqual(
            assess(synthetic(), 100, [0.01, 0.25, 0.11, 0.75], BODY, config(130))["step_m"], 0.0
        )


class Decision(TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        io = fake_io(Path(context.name))
        io.frame = 100
        io.bounds = BODY
        io.confirmation_camera = mock.Mock()
        io.confirmation_camera.capture.return_value = synthetic()
        self.io = io
        mission = Mission("object", "Find a picture.", ())
        self.ep = DepthEpisode(
            io, Obj(case=None), mission, config(130), None, None, None, "", api=None
        )
        self.ep.record_feedback = mock.Mock()
        self.ep.sample_pair = synthetic()
        self.verdict = Obj(identity="confirmed", bbox=BOX)

    def test_no_samples_on_course_or_normal_navigation(self):
        self.ep.context()
        self.ep.mission.checkpoints = ("Enter another room.",)
        with mock.patch.object(DirectEpisode, "review") as review:
            self.ep.review(None, {})
            review.assert_called_once()
        self.io.confirmation_camera.capture.assert_not_called()

    def test_unknown_identity_cannot_authorize_step(self):
        v = Obj(identity="uncertain", bbox=None)
        self.assertFalse(self.ep.defer_object_finish(v, 100, {}))
        self.assertIsNone(self.ep.pending)

    def test_old_frame_rejected_after_inference(self):
        self.assertTrue(self.ep.defer_object_finish(self.verdict, 100, {}))
        self.io.frame += 1
        with mock.patch.object(GuidedEpisode, "perform") as perform:
            self.ep.perform(motor("move_forward", 0.3), {})
            perform.assert_not_called()
        self.assertIsNone(self.ep.pending)

    def test_fresh_measurement_clamps_step(self):
        self.assertTrue(self.ep.defer_object_finish(self.verdict, 100, {}))
        self.io.frame += 1
        self.io.confirmation_camera.capture.return_value = replace(synthetic(1.0), frame=101)
        with mock.patch.object(GuidedEpisode, "perform") as perform:
            self.ep.perform(motor("move_forward", 0.9), {})
            self.assertAlmostEqual(
                perform.call_args.args[0].parameters["distance_m"], 0.15, delta=0.01
            )

    def test_proposal_budget(self):
        self.ep.offers = self.ep.cfg["depth_max_checks"]
        self.assertFalse(self.ep.defer_object_finish(self.verdict, 100, {}))
        self.ep.offers = 0
        self.ep.actions = self.ep.cfg["max_actions"] - 1
        self.assertFalse(self.ep.defer_object_finish(self.verdict, 100, {}))

    def review(self, proximity="close_enough", stale=False):
        self.ep.finish_maker = mock.Mock()
        self.ep.request = mock.Mock(
            return_value=(Review("confirmed", proximity, BOX), self.io.frame, stale)
        )
        return self.ep.review(None, dict(action="finish"))

    def test_never_scores_first_rgb_when_extra_step_is_offered(self):
        self.ep.evaluator = mock.Mock()
        self.ep.evaluator.score_finish.return_value = (False, {})
        self.assertIsNone(self.review())
        self.ep.evaluator.score_finish.assert_not_called()
        self.assertEqual(self.ep.context()["last_approach_check"]["max_forward_m"], 0.22)
        self.io.frame = 102
        self.io.confirmation_camera.capture.return_value = replace(synthetic(0.9), frame=102)
        self.assertEqual(self.review(), "finish_visual_confirmed")
        self.assertEqual(self.ep.finish_frame, 102)
        self.ep.evaluator.score_finish.assert_called_once_with(
            self.ep.evaluator.snapshot.return_value, BOX
        )
        self.assertFalse(
            self.ep.success
        )  # close sensor readings cannot turn a failed audit into success

    def test_no_step_or_success_on_stale_rgb(self):
        self.ep.evaluator = mock.Mock()
        self.assertIsNone(self.review(stale=True))
        self.assertIsNone(self.ep.pending)
        self.assertEqual(self.ep.offers, 0)
        self.ep.evaluator.score_finish.assert_not_called()

    def test_depth_close_but_rgb_reviewer_disagrees(self):
        self.ep.evaluator = mock.Mock()
        self.io.confirmation_camera.capture.return_value = synthetic(0.8)
        self.assertIsNone(self.review("not_close"))
        self.ep.evaluator.score_finish.assert_not_called()
        self.assertIsNone(self.ep.pending)

    def test_sensor_error_falls_back_without_adding_a_step(self):
        self.ep.evaluator = mock.Mock()
        self.ep.evaluator.score_finish.return_value = (True, {})
        self.io.confirmation_camera.capture.side_effect = RuntimeError("sensor unavailable")
        self.assertEqual(self.review(), "finish_visual_confirmed")
        self.ep.evaluator.score_finish.assert_called_once()
        self.assertIsNone(self.ep.pending)
        self.assertEqual(self.ep.offers, 0)

    def test_rgb_block_or_different_motion_cancels_proposal(self):
        for action, clearance in (("move_forward", "blocked"), ("move_backward", "open")):
            self.assertTrue(self.ep.defer_object_finish(self.verdict, 100, {}))
            self.ep.clearance = clearance
            with mock.patch.object(GuidedEpisode, "perform") as perform:
                self.ep.perform(motor(action, 0.18), {})
                perform.assert_not_called()
            self.assertIsNone(self.ep.pending)

    def test_measurement_replays_from_saved_calibration(self):
        from astra_locomotion.tests.support import load_pair

        expected = self.ep.read_pair("verify")
        actual = load_pair(self.io.rec.directory / "confirmation_depth/0000100-verify.npz")
        self.assertEqual(result(actual), result(expected))
