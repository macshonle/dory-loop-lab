"""CPU-only checks for virtual cutoffs, replay integrity and measured compute."""

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from looplab.ptc import lifted_audit as audit
from looplab.ptc import lifted_compute as compute
from looplab.ptc import lifted_curves as curves


class ReplayTests(unittest.TestCase):
    def test_replay_order_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "done.json").write_text("{}")
            rows = [{"passed": True}]
            audit.record(root, rows, 1)
            with self.assertRaises(FileNotFoundError):
                audit.read(root)
            with self.assertRaises(ValueError):
                audit.record(root, [], 2)
            audit.record(root, rows, 2)
            self.assertEqual(audit.read(root), rows)
            (root / "trials.jsonl").write_text("")
            with self.assertRaises(ValueError):
                audit.read(root)

    def test_eos_and_caps(self):
        for budget in (192, 512, 1024, 2048, 4096, 8192):
            row = {"stop": "eos", "emitted": budget}
            self.assertEqual(curves.virtual(row, True, budget), (True, False))
            self.assertEqual(curves.virtual(row, False, budget), (False, False))
            self.assertEqual(curves.virtual(row, True, budget - 1), (False, True))
            row["stop"] = "cap"
            self.assertEqual(curves.virtual(row, True, budget), (False, True))

    def test_tails_count_draws_not_attempts(self):
        outputs = {
            "a4": {
                "Qwen": {
                    (f"sample{n}", "prompt"): {"stop": "cap", "tail_repeat": x}
                    for n, x in enumerate([0.48, 0.50, 0.8, 0.2], 1)
                }
            }
        }
        self.assertIn("four draws | 4/4 (100.0%) | 2 | 2 |", curves.tails(outputs))

    def test_exact_subsets(self):
        self.assertEqual(compute.estimate(1, 2), 0.5)
        self.assertAlmostEqual(compute.estimate(2, 2), float(Fraction(5, 6)))
        self.assertEqual(compute.estimate(0, 4), 0)
        self.assertEqual(compute.estimate(1, 4), 1)
        self.assertEqual(compute.estimate(3, 1), 0.75)
        with self.assertRaises(ValueError):
            compute.estimate(5, 1)

    def test_paid_draws(self):
        rows = []
        for i in range(2):
            row = {("K2", "pass@2"): i == 0}
            for n in (1, 2):
                row["K2", "draw", f"sample{n}"] = {
                    "serial": n,
                    "batch": 2,
                    "wall_s": 5,
                    "n_in": 100,
                    "emitted": 12,
                    "stop": "eos",
                }
            rows.append(row)
        c = compute.cost(rows, "K2", "pass@2")
        self.assertEqual(
            (c["passed"], c["seconds"], c["output"], c["input"]), (1, 10, 48, 400)
        )
        with self.assertRaises(ValueError):
            compute.cost(rows[:1], "K2", "pass@2")

    def test_pairing_must_use_identity(self):
        a = {10: (True, False), 20: (False, True)}
        b = {20: (True, False), 10: (False, True)}
        self.assertIn("1 / 1 | 1 / 1 | 0 | 0 |", curves.agreement("test", "arm", a, b))
        with self.assertRaises(ValueError):
            curves.agreement("test", "arm", a, {})
