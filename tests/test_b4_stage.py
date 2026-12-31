"""Bounded pilot and export decisions use identical, explicit tie-breaking."""

import unittest
from unittest.mock import patch

from looplab import b4_stage as stage


def point(joins=30, bos=.01, kl=.006):
    return dict(strict=joins, bos=bos, kl=kl, checkpoint="test")


class DecisionTests(unittest.TestCase):
    def test_guardrail(self):
        self.assertFalse(stage.guardrail(point()))
        self.assertTrue(stage.guardrail(point(29)))
        self.assertTrue(stage.guardrail(point(40, .0100001)))
        self.assertEqual(stage.select({"so421": point()})["family"], "so")
        with self.assertRaisesRegex(ValueError, "Bounded"):
            stage.select({"so421": point(29)})
        with self.assertRaisesRegex(ValueError, "Bounded"):
            stage.select({"so421": point(), "low421": point(40)})

    def test_bos_then_joins_then_drift(self):
        def choose(a, b):
            return stage.select({"so421": a, "low421": b})["family"]

        self.assertEqual(choose(point(35, .02), point(29)), "low")
        self.assertEqual(choose(point(12), point(10, -.01)), "so")
        self.assertEqual(choose(point(12), point(12, -.01)), "low")
        self.assertEqual(choose(point(12), point(12)), "so")
        self.assertEqual(choose(point(12), point(12, kl=.005)), "low")
        with self.assertRaisesRegex(ValueError, "comparison"):
            choose(point(12), dict(point(), ptc=90))

    def test_export_from_selected_family(self):
        with patch.object(stage, "verify_selection", return_value=dict(family="low")), patch.object(
            stage, "candidate", side_effect=lambda name: point(30 if name == "low421" else 35)
        ) as candidate:
            self.assertEqual(stage.export_choice(), "low422")
            self.assertEqual([c.args[0] for c in candidate.call_args_list], ["low421", "low422", "low423"])
