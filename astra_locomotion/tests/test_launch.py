"""Checks for the live entry point and the usage report. No model requests."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from astra_locomotion import MODEL, VERSION
from astra_locomotion.harness import configuration, live_api
from astra_locomotion.sim.__main__ import parser
from astra_locomotion.sim.scene import task
from astra_locomotion.transport import AstraError
from scripts.usage import summarize


class LaunchTests(unittest.TestCase):
    def test_defaults_and_budgets(self):
        with patch.dict(os.environ, {}, clear=True):
            args = parser().parse_args(["--live", "--out", "runs/first"])
        self.assertEqual(args.review, "route_final")
        cfg = configuration(
            review=args.review, max_actions=args.max_actions, wall_seconds=args.wall_seconds
        )
        self.assertIn(VERSION, cfg["version"])
        self.assertTrue(cfg["review_at_action_limit"])
        self.assertEqual(cfg["finish_review"], "route")
        self.assertEqual((cfg["max_actions"], cfg["wall_seconds"]), (32, 1350))
        self.assertEqual(cfg["forward_side_margin_m"], 0.08)
        self.assertEqual(cfg["sweep_sectors"], 8)
        self.assertNotIn("review_at_action_limit", configuration(review="route"))
        self.assertNotIn("finish_review", configuration(review="single"))
        for kw in ({"max_actions": 0}, {"wall_seconds": -1}, {"review": "invalid"}):
            with self.assertRaises(ValueError):
                configuration(**kw)

    def test_api_from_file_and_model_guard(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
            settings = Path(folder) / "settings"
            settings.write_text(
                f"ASTRA_MODEL={MODEL}\nASTRA_BASE_URL=https://unused.invalid/v1\n"
                "ASTRA_API_KEY=test-only\n"
            )
            os.environ["ASTRA_API_ENV"] = str(settings)
            api = live_api()
            self.assertEqual(api.model, MODEL)
            self.assertNotIn(api.api_key, repr(api))
            self.assertNotIn(api.api_key, json.dumps(api.public()))
            os.environ["ASTRA_MODEL"] = "unintended-model"
            with self.assertRaises(AstraError):
                live_api()

    def test_custom_scene_paths_and_axes(self):
        spec = task()
        self.assertIsNone(spec["asset"])
        self.assertIn("red box", spec["instruction"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            asset, source = root / "room.usda", root / "task.json"
            asset.touch()
            spec["asset"] = asset.name
            source.write_text(json.dumps(spec))
            self.assertEqual(task(source)["asset"], str(asset.resolve()))
            spec["eval_axes"][0] = [0, 1, 0]
            source.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "orthonormal"):
                task(source)

    def test_usage_supports_both_apis_and_missing_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "search"
            for index, data in enumerate(
                (
                    {
                        "input_tokens": 200,
                        "output_tokens": 20,
                        "input_tokens_details": {"cached_tokens": 30},
                    },
                    {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
                    None,
                )
            ):
                path = root / "requests" / str(index)
                path.mkdir(parents=True)
                (path / "response.json").write_text(json.dumps({"usage": data}))
            (root / "result.json").write_text(json.dumps({"number_of_astra_calls": 4}))
            counts = summarize(folder)
            self.assertEqual(counts["total_tokens"], 325)
            self.assertEqual(counts["cached_input_tokens"], 30)
            self.assertEqual(counts["usage_receipts"], 2)
            self.assertEqual(counts["missing_usage"], 2)
