"""Synthetic depth pairs and receipt integrity checks. No model or archive required."""

import unittest
from itertools import product

from looplab.ptc import depth_archive as audit


def sample():
    rows = []
    for seed, renamed, k, shot in product((420, 421), (False, True), (2, 4), (0, 1)):
        hit = k == 4
        rows.append(
            {
                "family": "workflow",
                "template": "demo",
                "seed": seed,
                "split": "train",
                "world": "original",
                "k": k,
                "shot": shot,
                "renamed": renamed,
                "script_sha256": str((renamed, k, shot)),
                "stop": "eos",
                "bucket": "pass" if hit else "wrong_answer",
                "grounded": True,
                "answer_correct": hit,
                "trial": {"ok": True},
                "latency_s": 0.3,
            }
        )
    return rows


class TestDepthArchive(unittest.TestCase):
    def test_grouping_and_direction(self):
        rows = list(audit.pairs(reversed(sample()), 1))
        self.assertEqual(len(audit.distinct(rows)), 2)
        self.assertEqual(audit.compare(rows), [4, 4, 0, 0.125])
        self.assertEqual(audit.compare(rows, group="task"), [1, 1, 0, 1])
        self.assertEqual(audit.compare(rows, "valid"), [4, 0, 0, 1])
        self.assertEqual(audit.compare(rows, "complete"), [4, 0, 0, 1])
        self.assertEqual(audit.test_cell(audit.compare([])), "—")
        self.assertEqual(
            list(audit.tables(sample())), list(audit.tables(list(reversed(sample()))))
        )

    def test_repeated_script_and_pairs(self):
        rows = sample()
        rows[0]["script_sha256"] = "different"
        with self.assertRaises(ValueError):
            audit.distinct(audit.pairs(rows, 0))
        for invalid in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                list(audit.pairs(invalid, 0))

    def test_outcomes(self):
        row = sample()[0]
        for expected, kind in [
            ("extract", "Extraction"),
            ("cap", "GenerationLimitExceeded"),
            ("syntax", "ParseError"),
            ("runtime", "ToolError"),
            ("runtime", "ExecutionFailure"),
            ("runtime", "CallLimitExceeded"),
        ]:
            trial = {"ok": False, "error": {"kind": kind}}
            record = dict(row, trial=trial, stop="cap" if expected == "cap" else "eos")
            self.assertEqual(audit.stage(record), expected)
            with self.assertRaises(ValueError):
                audit.stage(dict(record, bucket="pass"))
        self.assertEqual(audit.stage(row), "complete")
        with self.assertRaises(ValueError):
            audit.stage(dict(row, stop="cap"))

    def test_identity_ignores_order_and_timing_only(self):
        rows = sample()
        before = audit.receipt_hash(rows)
        rows[0]["latency_s"] = 0.4
        self.assertEqual(before, audit.receipt_hash(reversed(rows)))
        rows[0]["trial"]["events"] = []
        self.assertNotEqual(before, audit.receipt_hash(rows))
