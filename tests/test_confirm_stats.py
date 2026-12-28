"""Synthetic paired trials for the fixed A3 panel. No model or VM required."""

import json
import unittest
from copy import deepcopy

from looplab.ptc import confirm_stats as stats
from looplab.ptc.hateoas import LIMIT


def turn(passed=True, **overrides):
    return {
        "bucket": "pass" if passed else "schema_or_grounding",
        "score": {
            "minefields": [],
            "milestones": {"done": passed, "answer": passed},
        },
        "calls": 3,
        "commits": int(passed),
        "illegal": 0,
        "blocked": 0,
        "why": 0,
        "stop": "eos",
        "emitted": 40,
        "n_in": 100,
        **overrides,
    }


def panel():
    return [
        {
            "seed": 50000 + 20 * j + i,
            "family": family,
            "goal": f"Goal {i % 4 if family == 'planner' else i}",
            "arm": arm,
            "turns": [turn()],
            **({"stage": stats.STAGES[i % 3]} if family == "partial" else {}),
        }
        for j, family in enumerate(stats.FAMILIES)
        for i in range(20)
        for arm in stats.ARMS
    ]


class ConfirmStatsTest(unittest.TestCase):
    def test_denominators_costs_and_stops(self):
        rows = panel()
        cap = turn(
            False, calls=0, stop="cap", emitted=LIMIT, bucket="runtime_or_budget"
        )
        rows[0]["turns"] = [cap, turn(n_in=250)]
        rows[3]["turns"] = [turn(False, illegal=2), cap]
        rows[-1]["turns"] = [turn(False, blocked=1, why=1), turn(why=1)]
        result = stats.summarize(rows)
        self.assertEqual(stats.summarize(reversed(rows)), result)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        total = result["counts"]["all"]["flat"]
        self.assertEqual(
            (total["first"], total["pass"], total["recovered"]), (58, 59, 1)
        )
        self.assertEqual(
            (total["turns"], total["first_caps"], total["caps"]), (62, 1, 2)
        )
        self.assertEqual((total["first_in"], total["n_in"]), (6000, 6350))
        self.assertEqual(total["tokens"], 6350 + 60 * 40 + 2 * LIMIT)
        self.assertEqual(total["illegal"], 2)
        indexed = result["counts"]["partial"]["page_with_index"]
        self.assertEqual(
            (indexed["blocked"], indexed["why"], indexed["forced_blocked"]), (1, 2, 20)
        )
        report = stats.tables(result)
        self.assertIn("58/60 (96.7%)", report)
        self.assertIn("1/2 (50.0%)", report)
        self.assertIn("2/62 (3.2%)", report)
        self.assertIn("—", report)

    def test_paired_seed_and_group_signs(self):
        rows = panel()
        # Twenty gains share only four goals. A single pipeline loss is
        # recovered by turn two, so fewer families disagree by the end.
        for row in rows:
            if row["family"] == "planner" and row["arm"] == "flat":
                row["turns"] = [turn(False), turn(False)]
        rows[61]["turns"] = [turn(False), turn()]
        result = stats.summarize(rows)
        pair = result["paired"]["all"][0]
        self.assertEqual((pair["left"], pair["right"]), ("flat", "page_no_hints"))
        self.assertEqual(pair["first"], [60, 20, 1, 44 / 2**21])
        self.assertEqual(pair["pass"], [60, 20, 0, 2 / 2**20])
        clusters = result["clusters"]
        self.assertEqual(clusters["Planner by goal"][0]["pass"], [4, 4, 0, 0.125])
        self.assertEqual(clusters["Partial by stage"][0]["pass"], [3, 0, 0, 1])
        self.assertEqual(clusters["All by family"][0]["first"], [3, 1, 1, 1])
        self.assertEqual(clusters["All by family"][0]["pass"], [3, 1, 0, 1])

    def test_missing_duplicate_or_unmatched(self):
        rows = panel()
        for changed in (
            rows[1:],
            rows[3:],
            rows + rows[:1],
            [*rows[:-1], {**rows[-1], "stage": "other"}],
            [*rows[:-1], {**rows[-1], "goal": "other"}],
            [*rows[:-1], {**rows[-1], "seed": 100000}],
            [*rows[:-1], {**rows[-1], "arm": "page"}],
        ):
            with self.assertRaises(ValueError):
                stats.summarize(changed)

    def test_invalid_turns(self):
        rows = panel()
        for turns in (
            [turn(False)],
            [turn(), turn()],
            [turn(stop="cap")],
            [turn(stop="unknown")],
            [
                turn(False, stop="cap", bucket="runtime_or_budget", emitted=LIMIT),
                turn(),
            ],
            [turn(why=1)],
            [turn(n_in=-1)],
            [turn(calls=0, illegal=2)],
            [turn(emitted=LIMIT + 1)],
        ):
            bad = deepcopy(rows)
            bad[1]["turns"] = turns
            with self.assertRaises(ValueError):
                stats.summarize(bad)
