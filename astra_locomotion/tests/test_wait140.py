import unittest

import numpy as np

from astra_locomotion.sim.stance import WaitBlend


class WaitBlendTests(unittest.TestCase):
    def setUp(self):
        self.kp = np.array([100, 100, 100, 150, 40, 40] * 2, np.float32)
        self.kd = np.array([2, 2, 2, 4, 2, 2] * 2, np.float32)
        self.gate = WaitBlend(self.kp, self.kd, 0.02)
        self.target = np.arange(12, dtype=np.float32) * 0.03

    def tick(self, phase="standing_for_action", cmd=(0, 0, 0), gravity=(0, 0, -1)):
        return self.gate.apply(phase, cmd, gravity, self.target)

    def test_native_walk_and_scans_unchanged(self):
        for p in ("opening_sweep", "executing_turn_left", "brake", "executing_move_forward"):
            q, k, d = self.tick(p)
            self.assertIs(q, self.target)
            np.testing.assert_array_equal(k, self.kp)
            np.testing.assert_array_equal(d, self.kd)
        for cmd in [(0, 0, 0.01), (0, -0.05, 0), (0.01, 0, 0)]:
            self.assertIs(self.tick(cmd=cmd)[0], self.target)

    def test_stance_ramps_for_any_request_then_resumes(self):
        old = self.target.copy()
        for _ in range(12):
            self.tick("standing_for_layout")
        self.assertTrue(0 < self.gate.weight < 1)
        q, k, d = self.tick("standing_for_reroute")
        np.testing.assert_array_equal(q, self.gate.q)
        np.testing.assert_array_equal(k, self.gate.kp)
        np.testing.assert_array_equal(d, self.gate.kd)
        self.tick("standing_for_finish")
        self.assertEqual(self.gate.weight, 1)
        for _ in range(8):
            q, k, d = self.tick("executing_move_forward", (0.2, 0.0, 0.0))
        np.testing.assert_array_equal(q, old)
        np.testing.assert_array_equal(k, self.kp)
        np.testing.assert_array_equal(d, self.kd)
        np.testing.assert_array_equal(self.target, old)

    def test_unsteady_wait_releases_and_latches(self):
        for _ in range(15):
            self.tick()
        self.tick(gravity=(0, 0.2, -0.98))
        for _ in range(20):
            self.tick()
        self.assertEqual(self.gate.weight, 0)
        self.assertTrue(self.gate.inhibited)
        self.tick("executing_turn_right")
        self.tick()
        self.assertGreater(self.gate.weight, 0.0)
        self.tick(gravity=(0.0, 0.0, float("nan")))
        self.assertTrue(self.gate.inhibited)

    def test_short_wait_and_invalid_controller(self):
        self.tick()
        self.assertLess(self.gate.weight, 0.1)
        self.tick("executing_move_left")
        self.assertEqual(self.gate.weight, 0)
        with self.assertRaises(ValueError):
            WaitBlend(self.kp[:3], self.kd, 0.02)
        with self.assertRaises(ValueError):
            WaitBlend(self.kp, self.kd, 0.0)
