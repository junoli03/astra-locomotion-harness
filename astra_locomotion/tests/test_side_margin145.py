"""Regression checks for the opt-in straight-line side cap. No API or physics."""

import math
import unittest
from dataclasses import replace

from astra_locomotion.spatial.clearance import Clearance, allowed_fraction
from astra_locomotion.tests.test_spatial import config, motor

B = ((-0.081, -0.18157), (0.36909, 0.18158))
POSE = (0.0, 0.0, 0.0)


class SideMarginTests(unittest.TestCase):
    def go(self, points, cap=0.08, risk="narrow", action=None, touch=False):
        cfg = config(131)
        if cap is not None:
            cfg["forward_side_margin_m"] = cap
        guard = Clearance(cfg, B, {})
        guard.cloud.extend((1, 1, p) for p in points)
        if touch:
            guard.contact("left", 1, POSE)
        act = action or motor("move_forward", 0.3)
        return guard.guard(act, POSE, 2, risk, 131)

    def test_baseline_and_symmetric_edges(self):
        for sign in (-1, 1):
            side = [(0.60, sign * 0.31)]
            self.assertIsNone(self.go(side, None)[0])
            self.assertIsNotNone(self.go(side)[0])
            self.assertIsNone(self.go([(0.60, sign * 0.26)])[0])

    def test_no_discount_on_front_braking_or_unknown(self):
        for y in (-0.23, 0.0, 0.23):
            self.assertIsNone(self.go([(0.61, y)])[0])
        for risk in ("blocked", "unknown"):
            self.assertIsNone(self.go([(0.59, 0.31)], risk=risk)[0])
        self.assertIsNone(self.go([], risk="blocked")[0])

    def test_narrow_step_and_contact_still_apply(self):
        action = motor("move_forward", 0.85)
        d, data = self.go([(0.65, 0.33)], action=action)
        self.assertEqual(d.parameters["distance_m"], 0.32)
        self.assertEqual((data["padding_m"], data["side_padding_m"]), (0.163, 0.08))
        d, _ = self.go([], action=action, touch=True)
        self.assertEqual(d.parameters["distance_m"], 0.25)

    def test_other_skills_unchanged(self):
        diag = motor("move_forward", 0.24)
        diag = replace(
            diag, action="move_diagonal", parameters=dict(diag.parameters, direction="forward_left")
        )
        for act in (
            motor("move_left", 0.25),
            motor("move_backward", 0.25),
            motor("turn_left", None, 45),
            diag,
        ):
            for p in ((0.4, 0.31), (-0.2, 0.0), (0.6, 0.28), (0.0, 0.38)):
                self.assertEqual(self.go([p], action=act)[0], self.go([p], None, action=act)[0])

    def test_cap_cannot_reduce_body_or_increase_legacy_padding(self):
        for cap in (0.0, 0.034, -1.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                self.go([], cap)
        self.assertIsNone(self.go([(0.58, 0.31)], 0.2)[0])
        self.assertIsNotNone(self.go([(0.58, 0.36)], 0.2)[0])

    def test_legacy_fraction_numerics(self):
        for cmd in ((0.3, 0.0, 0.0), (0.0, 0.3, 0.0), (0.2, 0.05, 45.0)):
            self.assertEqual(
                allowed_fraction([(0.65, 0.31)], B, cmd, 0.163),
                allowed_fraction([(0.65, 0.31)], B, cmd, 0.163, 0.163),
            )
