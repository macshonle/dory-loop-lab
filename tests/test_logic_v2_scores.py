"""Offline A2 scoring checks with discordant orderings and paired budgets."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from looplab.ptc import logic_v2_scores as scores


def evaluator(case, arm, generation, *, reverse=False):
    i = case["id"]
    if generation["stop"] == "cap":
        return "runtime_or_budget", {}
    choices = {
        scores.SHORT: set(),
        scores.COT: {3, 4, 5},
        scores.PROGRAM: {0, 1, 2, 3, 5 if reverse else 4},
    }
    passed = i in choices[arm]
    return ("pass" if passed else "wrong_answer"), {"events": [], "value": passed}


class GraphScores(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.data = [
            {
                "id": i,
                "family": "reach" if i < 4 else "join",
                "hop": 3 + i % 2,
                "question": f"Q{i}",
            }
            for i in range(8)
        ]
        self.plan, self.results = [], {}
        for serial, (arm, cap) in enumerate(scores.CAPS.items()):
            prompts = [arm + case["question"] for case in self.data]
            self.plan.append((arm, 4, cap, prompts))
            for i, text in enumerate(prompts):
                capped = i == 7 and arm == scores.PROGRAM
                self.results[4, cap, text] = {
                    "serial": serial,
                    "batch": len(prompts),
                    "n_in": 200,
                    "emitted": cap if capped else 2,
                    "stop": "cap" if capped else "eos",
                    "prefill_s": 1,
                    "peak_bytes": 120,
                    "wall_s": 2,
                }

    def grade(self):
        return scores.grade(self.data, self.plan, self.results, self.root)

    @patch.object(scores, "evaluate", side_effect=evaluator)
    def test_one_generation_two_orders(self, run):
        summary = self.grade()
        self.assertEqual(run.call_count, 32)
        for case in self.data:
            calls = [
                c for c in run.call_args_list if c.args[:2] == (case, scores.PROGRAM)
            ]
            self.assertEqual([c.kwargs["reverse"] for c in calls], [False, True])
            self.assertIs(calls[0].args[2], calls[1].args[2])
        all_cases = summary["cells"][-1]
        self.assertEqual(all_cases["n"], 8)
        self.assertEqual(
            all_cases["correct"],
            {
                "normal": 5,
                "reversed": 5,
                "both": 4,
                scores.SHORT: 0,
                scores.COT: 3,
            },
        )
        self.assertEqual(all_cases["order"], [8, 1, 1, 1])
        self.assertEqual(all_cases["paired"]["both"][scores.SHORT], [8, 4, 0, 0.125])
        self.assertEqual(all_cases["paired"]["both"][scores.COT], [8, 3, 2, 1])
        self.assertEqual(
            summary["clustered"]["Family"]["both"][scores.COT], [2, 1, 1, 1]
        )
        self.assertEqual(
            summary["clustered"]["Family by depth"]["both"][scores.COT], [4, 2, 2, 1]
        )
        self.assertEqual(summary["buckets"]["normal"]["runtime_or_budget"], 1)
        self.assertEqual(summary["buckets"]["reversed"]["runtime_or_budget"], 1)
        self.assertEqual(len(summary["costs"]), 3)
        cost = next(c for c in summary["costs"] if c["group"] == scores.PROGRAM)
        self.assertEqual(
            (cost["caps"], cost["output"], cost["ms_per_script"]), (1, 206, 250)
        )
        self.assertEqual(json.loads((self.root / "summary.json").read_text()), summary)
        tables = (self.root / "tables.md").read_text()
        self.assertIn("| Reach | 3 | 2 |", tables)
        self.assertIn("| 1/8 | 12.50% |", tables)

    def test_corrupt_inputs(self):
        with self.assertRaisesRegex(ValueError, "pairing"):
            scores.grade(self.data[::-1], self.plan, self.results, self.root)
        with self.assertRaisesRegex(ValueError, "arms"):
            scores.grade(self.data, self.plan[:-1], self.results, self.root)
        self.results.popitem()
        with self.assertRaisesRegex(ValueError, "completion"):
            self.grade()
        self.assertFalse((self.root / "trials.jsonl").exists())

    @patch.object(scores, "evaluate", side_effect=evaluator)
    def test_replay_ignores_timing_and_protects_original(self, run):
        summary = self.grade()
        path = self.root / "trials.jsonl"
        original = path.read_bytes()
        for gen in self.results.values():
            gen["wall_s"] += 1
        self.assertEqual(summary["trials"], self.grade()["trials"])
        run.side_effect = lambda *a, **k: ("wrong_answer", {})
        with self.assertRaisesRegex(ValueError, "replay"):
            self.grade()
        self.assertEqual(path.read_bytes(), original)
