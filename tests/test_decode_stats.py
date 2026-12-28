"""Offline checks for paired whole-script decoding estimates."""

import json
import unittest

from looplab.ptc import decode_stats as stats


def draw(passed=False, **overrides):
    return {"passed": passed, "stop": "eos", "closed": True, "emitted": 10, **overrides}


def panel():
    return [
        {
            "id": f"{family}-{i}",
            "cluster": f"{family}-{i // 5}",
            "family": family,
            "greedy": draw(),
            "thinking": draw(),
            "samples": [draw() for _ in range(4)],
        }
        for family in stats.FAMILIES
        for i in range(10)
    ]


class DecodeStatsTest(unittest.TestCase):
    def test_whole_task_and_cost(self):
        rows = panel()
        # Separate draws solve opposite halves. Neither passes the task.
        rows[10]["samples"][:2] = [
            draw(worlds=[True, False]),
            draw(worlds=[False, True]),
        ]
        rows[11]["samples"][-1] = draw(True, emitted=20)
        rows[12]["samples"] = [draw(True) for _ in range(4)]
        rows[13]["samples"][0] = draw(stop="cap", emitted=40)
        rows[14]["thinking"] = draw(stop="cap", closed=False)
        rows[15]["thinking"] = draw(stop="cap")
        rows[16]["thinking"] = draw(closed=False)
        result = stats.summarize(rows)
        self.assertEqual(stats.summarize(reversed(rows)), result)
        self.assertEqual(json.loads(json.dumps(result)), result)
        group = result["counterfactual"]["counts"]
        self.assertEqual(group["sample1"]["passed"], 1)
        self.assertEqual(group["pass@4"]["passed"], 2)
        self.assertEqual(group["pass@4"]["emitted"], 440)
        self.assertEqual(group["pass@4"]["caps"], 1)
        self.assertEqual(group["thinking"]["closed"], 8)
        self.assertEqual(group["thinking"]["caps"], 2)
        self.assertEqual(result["all"]["counts"]["pass@4"]["draws"], 160)
        text = stats.tables(result)
        self.assertIn("1/40 (2.5%)", text)
        self.assertIn("2/10 (20.0%) | 8/10 (80.0%)", text)
        self.assertIn("440 | 44.0", text)

    def test_signs_and_cluster_cancellation(self):
        rows = panel()
        for row in rows[:6]:
            row["thinking"] = draw(True)
        rows[6]["greedy"] = draw(True)
        rows[10]["greedy"] = draw(True)
        result = stats.summarize(rows)
        store = result["store"]["paired"]["thinking"]
        self.assertEqual(store["item"], [10, 6, 1, 0.125])
        self.assertEqual(store["cluster"], [2, 1, 0, 1])
        self.assertEqual(result["all"]["paired"]["thinking"]["cluster"], [8, 1, 1, 1])
        self.assertEqual(result["all"]["paired"]["sample1"]["item"], [40, 0, 2, 0.5])

    def test_unpaired(self):
        rows = panel()
        for group in (
            rows[:-1],
            [rows[0], *rows[:-1]],
            [{**rows[0], "family": "logic"}, *rows[1:]],
            [{**rows[0], "samples": [draw()] * 3}, *rows[1:]],
            [{**rows[0], "cluster": ""}, *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                stats.summarize(group)

    def test_malformed_draw(self):
        for arm, bad in (
            ("thinking", draw(True, closed=False)),
            ("greedy", draw(closed=False)),
            ("greedy", draw(emitted=True)),
            ("thinking", draw(emitted=0)),
            ("thinking", draw(stop="unknown")),
            ("samples", [draw(True, stop="cap")] * 4),
            ("samples", [{}] * 4),
        ):
            rows = panel()
            rows[0][arm] = bad
            with self.assertRaises(ValueError):
                stats.summarize(rows)
