"""Synthetic CPU checks for the S0 decay report."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from looplab import decay_summary as ds


class TestDecaySummary(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.x = np.tile(np.arange(1, 513, dtype=float), (32, 1))

    def write(self, arm, x, key="a" * 64):
        rec = {
            "panels_sha256": key,
            "nll": {"256": x[:, :256].tolist(), "512": x.tolist()},
        }
        (self.out / f"{arm}.eval.json").write_text(json.dumps(rec), encoding="utf-8")

    def test_guard_panel_and_records(self):
        self.write("frozen", self.x)
        (self.out / "D-bos.eval.json").write_text(
            json.dumps({"name": "s0"}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "checkpoint name"):
            ds.load(self.out)
        for key in ("", "b" * 64):
            self.write("D-bos", self.x, key)
            with self.assertRaisesRegex(ValueError, "panel"):
                ds.load(self.out)
        for bad in (self.x[:-1], self.x[:, :-1], self.x * np.nan, -self.x):
            self.write("D-bos", bad)
            with self.assertRaisesRegex(ValueError, "losses"):
                ds.load(self.out)

    def test_positions_and_differences(self):
        # Large between-document differences cancel in every paired resample.
        for i, arm in enumerate(ds.ARMS):
            self.write(arm, self.x + 2 * np.arange(32)[:, None] + i)
        _, panels = ds.load(self.out)
        for length, (bands, means, intervals) in ds.summarize(panels).items():
            expected = [34.5, 96.5, 192.5, 384.5][: 3 if length == 256 else 4]
            self.assertEqual(bands[-1][1], length)
            np.testing.assert_equal(means["frozen"] - 31, expected)
            self.assertEqual(tuple(intervals), ds.PAIRS)
            for (a, b), values in intervals.items():
                np.testing.assert_equal(values, ds.ARMS.index(a) - ds.ARMS.index(b))

    def test_shared_draws(self):
        # One unusual document affects every band in both panels.
        for arm in ds.ARMS[:-1]:
            x = self.x.copy()
            if arm == "s0":
                x[0] += 32
            self.write(arm, x)
        _, panels = ds.load(self.out, base_only=True)
        np.testing.assert_equal(ds.attenuation(panels), (0, 0, 0))
        panels["D-bos"][512][:, 4:64] += 2
        np.testing.assert_equal(ds.attenuation(panels), (2, 2, 2))
        panels["D-bos"][512][:, 4:64] -= 2
        for bands, _, contrasts in ds.summarize(panels).values():
            self.assertEqual(len(contrasts), 2)
            for values in contrasts.values():
                np.testing.assert_equal(values, np.tile([1, 0, 3], (len(bands), 1)))

    def test_base_only_cli(self):
        for arm in ds.ARMS[:-1]:
            self.write(arm, self.x)
        with self.assertRaises(FileNotFoundError):
            ds.main(["--out", str(self.out)])
        stream = io.StringIO()
        with redirect_stdout(stream):
            ds.main(["--out", str(self.out), "--base-only"])
        report = stream.getvalue()
        self.assertNotIn("s0-bos", report)
        self.assertEqual(report.count("s0 − D-bos"), 2)
        self.assertEqual(report.count("257–512"), 1)
        self.assertIn("20,000", report)
