"""Exercise the project's real response parser with synthetic messages, no network."""

import json
import unittest
from types import SimpleNamespace


def message(value, model="gpt-6.3-astra", status="completed"):
    return {
        "model": model,
        "status": status,
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(value)}]}
        ],
    }


class Transport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from astra_locomotion import clients

        cls.clients = clients
        cls.config = SimpleNamespace(
            api_style="responses",
            model="gpt-6.3-astra",
            max_output_tokens=2048,
            base_url="https://unused.invalid",
        )

    def test_checkpoint_has_no_object_or_guesses(self):
        c = self.clients.CourseReview(
            self.config,
            "Cross the door",
            [dict(role="earlier_frame_1", jpeg=b"first", source_image="old.jpg")],
        )
        _, body = c.make_payload(b"new", "private", "Walk up to the spoon")
        encoded = json.dumps(body)
        self.assertIn("Cross the door", encoded)
        self.assertNotIn("spoon", encoded)
        self.assertNotIn("private", encoded)
        self.assertEqual(sum(p["type"] == "input_image" for p in body["input"][0]["content"]), 2)
        self.assertEqual(
            c.parse_response(message(dict(status="reached", evidence="Interior"))).status, "reached"
        )

    def test_never_accept_a_fallback_model_or_incomplete_verdict(self):
        c = self.clients.CourseReview(self.config, "Reach hall", [])
        payload = dict(status="reached", evidence="Both edges behind")
        for msg in [
            message(payload, model="gpt-6-astra"),
            message(payload, status="incomplete"),
            message({"status": "reached"}),
            message({"status": "reached", "evidence": ""}),
        ]:
            with self.assertRaises(self.clients.AstraError):
                c.parse_response(msg)

    def test_current_object_review_has_no_history(self):
        reviewer = self.clients.ObjectReview(self.config, "stop")
        _, body = reviewer.make_payload(b"new", "Find the black book", "Find the black book")
        self.assertEqual(sum(p["type"] == "input_image" for p in body["input"][0]["content"]), 1)
        proposal = dict(
            identity="confirmed",
            bbox=[0.1, 0.1, 0.5, 0.5],
            proximity="not_close",
            alternative="picture",
            distinctive_features="spine",
            evidence="Open floor",
        )
        self.assertFalse(reviewer.parse_response(message(proposal)).stop_confirmed())
        proposal.update(proximity="close_enough")
        self.assertTrue(reviewer.parse_response(message(proposal)).stop_confirmed())
        with self.assertRaises(self.clients.AstraError):
            reviewer.parse_response(message(proposal, model="another"))
