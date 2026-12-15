import math
import unittest

import numpy as np

from astra_locomotion.sim import optics as wide
from astra_locomotion.spatial.clearance import ground_hit, ray
from astra_locomotion.spatial.depth import Lens


class ChestLensTests(unittest.TestCase):
    def test_diagonal_angle_and_horizontal_are_distinct(self):
        m = wide.optics()
        f = m["focal_px"]
        self.assertAlmostEqual(2 * math.degrees(math.atan2(400, f)), 120.0)
        self.assertAlmostEqual(m["hfov_deg"], 108.364948711, places=6)
        self.assertAlmostEqual(m["vfov_deg"], 92.204227504, places=6)
        self.assertEqual(m["resolution"], [640, 480])
        for args in ((0, 480), (640, 480, 0), (640, 480, 180)):
            with self.assertRaises(ValueError):
                wide.optics(*args)

    def test_native_rgb_rays_and_confirmation_agree(self):
        metadata = dict(wide.optics(), pitch_deg=-15)
        f = metadata["focal_px"]
        k = np.array([[f, 0, 320.0], [0, f, 240.0], [0.0, 0.0, 1.0]])
        theta = math.radians(-15)
        rotation = np.column_stack(
            (
                [0, -1, 0],
                [-math.sin(theta), 0, math.cos(theta)],
                [-math.cos(theta), 0, -math.sin(theta)],
            )
        )
        posture = (0.04, -0.035, 0.776)
        lens = Lens(k, np.asarray(wide.CHEST), rotation).level(posture)
        for u, v in [(320, 240), (115, 412), (628, 52), (0, 0)]:
            position, direction = ray((u / 640, v / 480), metadata, posture)
            np.testing.assert_allclose(position, lens.mount)
            x, y, z = lens.project(position + direction * 2.3)
            self.assertEqual((x, y), (u, v))
            self.assertAlmostEqual(z, 2.3)

    def test_wide_fov_reveals_nearer_floor(self):
        before = dict(
            hfov_deg=69,
            resolution=(640, 480),
            pitch_deg=-15,
            position_relative_to_pelvis_m=(0.05366, 0.01753, 0.47387),
        )
        after = dict(wide.optics(), pitch_deg=-15)
        a, b = [ground_hit((0.5, 1.0), camera, (0, 0, 0.776), 6)[0] for camera in (before, after)]
        self.assertTrue(0.6 < b < 0.8 and a > 1.2)
