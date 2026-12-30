"""Synthetic paired panels. No archives or accelerator required."""

import unittest

from looplab.ptc import lifted_depth as depth


def program(passed=False, cap=False):
    return {
        "stop": "cap" if cap else "eos",
        "bucket": "pass" if passed else "runtime_or_budget" if cap else "wrong_answer",
    }


def evidence(m):
    for i in range(64):
        for world in ["original", "edited"] if i < 20 else ["original"]:
            subject = {
                "qid": f"hidden-{i}",
                "pid": str(i % 10),
                "split": "counterfactual"
                if i < 20
                else "popqa_tail"
                if i < 40
                else "post_cutoff",
                "world": world,
            }
            if m in depth.NATIVE:
                yield {
                    **subject,
                    "panel": "supplied",
                    "forced": True,
                    "supplied_freeform": True,
                    "supplied_freeform_trial": {},
                    "supplied_program": world == "original",
                    "supplied_program_trial": {},
                }
            yield {
                **subject,
                **program(passed=m == "K4" and 1 <= i <= 3, cap=i == 0),
                "panel": "autonomous",
                "script_sha256": str(i),
                "family": "store",
                "shot": 1,
            }
    for family, n in (("knowledge", 7), ("workflow", 4)):
        for template in range(n):
            for seed in range(4):
                for renamed in (False, True):
                    yield {
                        "family": family,
                        "split": "train" if template < (n + 1) // 2 else "heldout",
                        "template": str(template),
                        "seed": seed,
                        "renamed": renamed,
                        "world": "original",
                        "panel": "autonomous",
                        "script_sha256": "hidden",
                        "shot": 1,
                        **program(),
                    }


def graphs(m):
    for i in range(80):
        n = {"K4": 6, "K2-as-K4-tail": 3}.get(m, 0)
        row = {
            "id": f"hidden-{i}",
            "family": "reach" if i < 40 else "join",
            "hop": 3 + i % 4,
            "normal": program(i < n or i == 79),
            "reversed": program(i < n),
        }
        if m in depth.NATIVE:
            row[depth.SHORT] = program()
            row[depth.COT] = program(cap=i >= 40)
        yield row


class DepthTables(unittest.TestCase):
    def setUp(self):
        self.a1 = {m: list(evidence(m)) for m in depth.MODELS}
        self.a2 = {m: list(graphs(m)) for m in depth.MODELS}

    def test_report_rejoins_ids_and_hides_individual_trials(self):
        report = depth.tables(self.a1, self.a2)
        self.a1["K4"].reverse()
        self.a2["K2"].reverse()
        self.assertEqual(report, depth.tables(self.a1, self.a2))
        self.assertNotIn("hidden-", report)
        self.assertIn("| K4 | 84 / 20 | 84 / 20 | 64 / 0 | 6 / 3 |", report)
        self.assertIn("| 2/172 (1.2%) | 1/136 (0.7%) |", report)
        self.assertIn("| K4 | 0 | 0 | 7 | 6 | 6 | 0/1, 1 |", report)
        self.assertIn("| K4 | 0 / 0 | 6 / 0 | 0 / 40 | 0 / 0 |", report)
        self.assertEqual(report.count("| K2 → K4 | +6 | 6/0, 0.03125 | 1/0, 1 |"), 2)
        self.assertIn("| K2-as-K4-tail | +3 | 50.0% | 3/6 (50.0%) |", report)

    def test_overlap_and_net_gain_are_different(self):
        rows = depth._graphs(self.a2)
        for row in rows:
            row["K4@2"] = not row["K4"]
            row["K2"] = row["K4"]
        text = "\n".join(depth._contrasts(rows, "Synthetic"))
        self.assertIn("| K4@2 | +68 | — | — |", text)
        rows[0]["K2"] = False
        text = "\n".join(depth._contrasts(rows, "Synthetic"))
        self.assertIn("| K2-as-K4-tail | -2 | -200.0% | 1/1 (100.0%) |", text)

    def test_rejects_changed_or_missing_worlds(self):
        self.a1["Qwen"][0]["world"] = "changed"
        with self.assertRaisesRegex(ValueError, "snapshots differ"):
            depth.a1_tables(self.a1)
        self.a2["K4"][0]["id"] = self.a2["K4"][1]["id"]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            depth.a2_tables(self.a2)
        del self.a2["K4"]
        with self.assertRaisesRegex(ValueError, "model set"):
            depth.a2_tables(self.a2)

    def test_shared_prompt_must_share_a_generation(self):
        self.a1["K4@2"][0]["script_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "one-shot generation"):
            depth.a1_tables(self.a1)

    def test_no_truncation_credit_or_reversed_resampling(self):
        row = self.a2["K4"][0]
        row["normal"]["stop"] = "cap"
        with self.assertRaisesRegex(ValueError, "replay"):
            depth.a2_tables(self.a2)
        row["reversed"]["stop"] = "cap"
        with self.assertRaisesRegex(ValueError, "Capped"):
            depth.a2_tables(self.a2)
