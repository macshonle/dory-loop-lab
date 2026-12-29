"""CPU checks for the split boundary, token rankings and aggregate export."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from looplab.s0_evo import (
    calibrate,
    fitness,
    notebook,
    prepare,
    prompts,
    readout,
    search,
)


class ReadoutTest(unittest.TestCase):
    def test_matched_and_original_controls(self):
        a = np.array([[0.75, 0.25]])
        b = np.array([[0.5, 0.5]])
        result = calibrate.compare({"0-A": a, "0-B": b, "0-early_B": a}, a, b)
        self.assertEqual(result["0-A"]["matched"], 0)
        self.assertEqual(result["0-B"]["original"], 0)
        self.assertGreater(result["0-A"]["original"], 0)
        self.assertEqual(result["0-early_B"]["B"], fitness.jsd(a, b))
        self.assertEqual(result["0-early_B"]["A"], 0)

    def test_rank_and_ties(self):
        delta = np.repeat(np.arange(20, dtype=float), 2)
        pos = readout.extremes(delta)
        self.assertEqual(len(pos["boost"]), 15)
        self.assertEqual(pos["boost"][:4].tolist(), [38, 39, 36, 37])
        self.assertEqual(pos["suppress"].tolist(), list(range(15)))
        with self.assertRaises(ValueError):
            readout.extremes(np.array([np.inf]))

    def test_checkpoint_set(self):
        for n in (25, 30):
            self.assertEqual(
                [g for g in range(n + 1) if search.checkpoint(n, g)],
                [0, n // 2, n],
            )

    def test_zero_batch_check(self):
        p = np.full((4, 4), 0.25)
        base = {"texts": list(prompts.HELD)}

        class Zero:
            def evaluate(self, questions, states):
                self.questions = questions
                self.zero = not np.any(states)
                return [(base, p)] * len(states)

        net = Zero()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(readout, "ROOT", Path(tmp)),
            patch.object(readout.genome, "STATE", (1, 2, 3)),
        ):
            prepare.record(Path(tmp) / "zero-held.json", {"row": base})
            readout.fixed_batch_control(net, p)
            self.assertTrue(net.zero)
            self.assertEqual(net.questions, prompts.HELD)
            self.assertEqual(
                prepare.load(Path(tmp) / "readout/batch.json"),
                {"max_jsd": 0, "matches": 16, "max_abs": 0},
            )

    def test_report_all_scalars_escaped(self):
        p = np.array([[0.5, 0.25, 0.25]])
        metrics = fitness.score("diverge", ["A small blue bird."], [0.5], p, p)
        data = {"id": 23, "metrics": metrics, "max_rms": 1.5}
        line = notebook.scalar_line(data)
        self.assertEqual(len(line.split()), len(metrics) + 2)
        self.assertEqual(line.split()[0], "23")
        metrics["unknown"] = 1
        with self.assertRaises(ValueError):
            notebook.scalar_line(data)
        sample = notebook.cell("<html>|[x]\n\x60*")
        self.assertNotIn("<html>", sample)
        self.assertNotIn("|", sample)
        self.assertNotIn("[", sample)
        self.assertIn("<br>", sample)
