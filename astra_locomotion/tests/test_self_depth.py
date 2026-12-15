"""r131 calibration and self-filter regressions. No simulator or external API."""

import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest import TestCase

import numpy as np

from astra_locomotion.spatial.depth import Lens
from astra_locomotion.spatial.self_depth import pixel_centres, ray_depth, reject_self, self_hits
from astra_locomotion.tests.test_confirmation_depth import result, synthetic
from astra_locomotion.tests.test_spatial import config


class SelfFilter(TestCase):
    def test_only_131(self):
        self.assertFalse(config(130).get("depth_self_filter"))
        self.assertTrue(config(131)["depth_self_filter"])
        self.assertEqual(config(131)["depth_step_m"], config(130)["depth_step_m"])

    def test_half_pixel_with_no_inplace_change(self):
        camera = synthetic().near
        centered = pixel_centres(camera)
        self.assertEqual(centered.intrinsic[0, 2], 159.5)
        self.assertEqual(camera.intrinsic[0, 2], 160)
        depth = np.ones((240, 320))
        p = centered.cloud(depth)[133, 152]
        u, v, z = centered.project(p)
        self.assertEqual((u, v), (152, 133))
        self.assertAlmostEqual(z, 1.0)
        self.assertGreater(np.linalg.norm(p - camera.cloud(depth)[133, 152]), 0.01)

    def test_nearest_positive_hit(self):
        tri = np.array([[[-1, -1, 1], [0, 1, 1], [1, -1, 1]]], dtype=float)
        tris = np.concatenate((-tri, tri * 2, tri))
        self.assertEqual(ray_depth(tris, np.zeros(3), np.array([0.0, 0.0, 1.0])), 1.0)
        self.assertTrue(np.isinf(ray_depth(tris, np.array([1.5, 0, 0]), np.array([0.0, 0.0, 1.0]))))

    def test_nearby_foreign_returns_are_preserved(self):
        scene = np.array([[0.700, 0.701, 0.709, np.nan, 0.705, 0.706]])
        model = np.array([[0.7001, 0.707, 0.698, 0.7, np.inf, 0.7061]])
        cleaned, mask = reject_self(scene, model, 0.001)
        np.testing.assert_array_equal(mask, [[True, False, False, False, False, True]])
        np.testing.assert_allclose(
            cleaned, [[np.nan, 0.701, 0.709, np.nan, 0.705, np.nan]], equal_nan=True
        )
        self.assertEqual(scene[0, 0], 0.7)

    def test_urdf_ray_full_check(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            # Simple tilted body panel, spanning x from .39 to .41 m.
            vertices = (0.39, -0.1, -0.1, 0.39, 0.1, -0.1, 0.41, 0, 0.1)
            (p / "body.stl").write_bytes(
                bytes(80) + struct.pack("<I12fH", 1, 0.0, 0.0, 0.0, *vertices, 0)
            )
            link = ET.fromstring(
                '<link><visual><geometry><mesh filename="body.stl"/></geometry></visual></link>'
            )
            model = Obj(
                path=p / "robot.urdf",
                links={"panel": link},
                transforms=lambda q: {"panel": np.eye(4)},
            )
            K = np.array([[80.0, 0.0, 0.0], [0.0, 80.0, 0.0], [0.0, 0.0, 1.0]])
            rot = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            lens = Lens(K, np.zeros(3), rot)
            level = Lens(K, np.array([0.0, 0.0, 0.8]), rot)
            image = np.array([[0.4, 0.398, 0.403]])
            rendered = self_hits(image, lens, level, model, [], 0.37, 0.001)
            _, mask = reject_self(image, rendered, 0.001)
            np.testing.assert_array_equal(mask, [[True, False, False]])

    def test_hidden_floor_stays_unknown(self):
        pair = synthetic()
        u, v, _ = pair.near.project(np.array([[0.55, 0.18, 0.0]]))
        expected = np.full_like(pair.down, np.inf)
        expected[v, u] = pair.down[v, u]
        pair.down[:] = reject_self(pair.down, expected, 0.001)[0]
        self.assertEqual(result(pair)["step_m"], 0.0)
