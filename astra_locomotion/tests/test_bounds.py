import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from astra_locomotion.bounds import bounds, violation
from astra_locomotion.episode import DirectEpisode
from astra_locomotion.tests.support import proposal
from justastra.v02.config import DEFAULT, load
from justastra.v02.schema import parse


class Limits(unittest.TestCase):
    def setUp(self):
        self.cfg = load(DEFAULT, "C", False)

    def test_rejection_does_not_clip_or_reissue(self):
        item = proposal("move_diagonal", 0.55)
        item["parameters"]["direction"] = "forward_right"
        detail = violation(item, self.cfg)
        self.assertEqual(detail["allowed"], {"distance_m": [0.10, 0.45]})
        self.assertEqual(detail["attempted"], {"distance_m": 0.55})
        with self.assertRaises(ValueError):
            parse(item, self.cfg)
        item["parameters"]["distance_m"] = 0.45
        self.assertIsNone(violation(item, self.cfg))
        parse(item, self.cfg)

    def test_config_and_signed_arc(self):
        self.cfg["max_lateral_m"] = 0.32
        self.assertEqual(bounds(self.cfg)["move_diagonal"]["distance_m"][1], 0.32)
        self.assertEqual(bounds(self.cfg)["move_forward"]["distance_m"][1], 1.0)
        self.assertIsNone(violation(proposal("move_arc", 0.5, -75), self.cfg))
        self.assertEqual(
            violation(proposal("move_arc", 0.5, -85), self.cfg)["allowed"],
            {"abs_angle_deg": [8, 75]},
        )

    def test_next_request_gets_only_safe_details_when_enabled(self):
        for enabled in (False, True):
            ep = object.__new__(DirectEpisode)
            ep.cfg = dict(self.cfg, per_skill_limits=enabled)
            ep.rec = SimpleNamespace(event=Mock())
            ep.io = SimpleNamespace(zero=Mock(), frame=15)
            ep.mission = SimpleNamespace(context=lambda: {})
            ep.actions = ep.invalid = 0
            ep.deadline = time.monotonic() + 10
            error = ValueError("do not forward transport diagnostics")
            error.bounds_feedback = violation(proposal("move_diagonal", 0.6), self.cfg)
            ep.step = Mock(side_effect=[error, "finished"])
            with patch.dict(
                "sys.modules",
                {"astra_locomotion.transport": SimpleNamespace(AstraError=ValueError)},
            ):
                self.assertEqual(ep.loop(None), "finished")
            self.assertEqual(ep.invalid, 1)
            self.assertEqual("allowed" in ep.feedback, enabled)
            self.assertNotIn("diagnostics", str(ep.feedback))
            ep.io.zero.assert_called_once()
