"""Synthetic paired panels exercise report arithmetic without model or local data."""

import unittest
from unittest.mock import patch

from looplab.ptc import aim_thinking_report as report


def fixture():
    rows = []
    trials = []
    for family in report.decode_panel.FAMILIES:
        for i in range(10):
            join = family == "logic"
            case = {
                "id": f"{family}-{i}",
                "family": family,
                "cluster": "logic/join" if join else family,
            }
            new = (join and i in (0, 1, 2, 3, 4, 5, 9)) or (family == "store" and i < 2)
            template = (
                "catalog" if family in ("store", "counterfactual") else case["cluster"]
            )
            gen = {"emitted": 11, "closed": True, "stop": "eos"}
            rows.append(
                {
                    **case,
                    **gen,
                    "template": template,
                    "sampled": new,
                    "k4_thinking": join and i < 9,
                    "k4_pass4": False,
                    "qwen_greedy_thinking": False,
                    "wall_s": 2.0,
                    "peak_bytes": 9 * 2**30,
                    "n_in": 10,
                }
            )
            attempts = [("pass" if new else "wrong_answer", {})] * (
                2 if join or family == "counterfactual" else 1
            )
            trials.append(
                {**case, "sampled": {**gen, "attempts": attempts, "passed": new}}
            )
    return rows, trials


class ReportTests(unittest.TestCase):
    def test_one_reason_across_two_worlds(self):
        rows, trials = fixture()
        r, t = rows[10], trials[10]
        draw = t["sampled"]
        draw["attempts"] = [("pass", {}), ("wrong_answer", {})]
        self.assertEqual(report.outcome(r, t), "wrong_answer")
        draw["attempts"][0] = ("schema_or_grounding", {})
        self.assertEqual(report.outcome(r, t), "mixed")
        r["closed"] = draw["closed"] = False
        self.assertEqual(report.outcome(r, t), "unclosed")
        r["stop"] = draw["stop"] = "cap"
        self.assertEqual(report.outcome(r, t), "cap")
        with self.assertRaises(ValueError):
            report.outcome(r, trials[11])

    def test_paired_report_and_cost(self):
        rows, trials = fixture()
        with patch.object(report, "archived_cost", return_value=(rows, 80.0)):
            text = "\n".join(report.sections(rows, trials))
        self.assertIn(
            "| All | K4 greedy thinking | 3/3, 1 | 3 | 1/1, 1 | 4 | 1/1, 1 |", text
        )
        self.assertIn(
            "| K4 sampled thinking | 40 | 0/40 (0.0%) | 40/40 (100.0%) | 400 | 440 | 840 | 80.00 |",
            text,
        )
        self.assertIn("| All | 0 | 0 | 0 | 0 | 0 | 0 | 31 | 0 | 9 |", text)

    def test_all_feasible_overlaps_and_flag_refinement(self):
        rows, _ = fixture()
        lines = list(report.model_card(rows))
        self.assertEqual(len([l for l in lines if l.startswith("| 8,192 |")]), 5)
        self.assertIn("| 8,192 | 4 | 5 | 0 | 0.0625 |", lines)
        self.assertIn("| 32,768 | 6 | 3 | 0 | 0.25 |", lines)
        self.assertIn(
            "| 8,192 | 9 | 4 | 5–8 | 0–3 | 0.0625–0.2265625 | 3 | 2/0, 0.5 | 4 | 2/0, 0.5 |",
            lines,
        )
        flags = {
            "8192": [i < 4 for i in range(10)],
            "32768": [i < 5 or i == 9 for i in range(10)],
        }
        lines = list(report.model_card(rows, flags))
        self.assertEqual(len([l for l in lines if l.startswith("| 8,192 |")]), 2)
        flags["8192"][0] = False
        flags["8192"][6] = True
        with self.assertRaises(ValueError):
            list(report.model_card(rows, flags))

    def test_two_aggregate_losses_resolve_the_pairing(self):
        rows, _ = fixture()
        exact = list(report.model_card(rows, qwen_only=[1, 2]))
        self.assertIn("| 8,192 | 3 | 6 | 1 | 0.125 |", exact)
        self.assertEqual(len([s for s in exact if s.startswith("| 32,768 |")]), 2)
        for invalid in ([0, 2], [1, 0], [5, 5], [-1, 0]):
            with self.assertRaises(ValueError):
                list(report.model_card(rows, qwen_only=invalid))
        # When sampled Dory also missed the lone greedy miss, that loss is new at 32k.
        rows[-1]["sampled"] = False
        with self.assertRaises(ValueError):
            list(report.model_card(rows, qwen_only=[1, 1]))
