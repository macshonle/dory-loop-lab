"""CPU checks for Mac prediction buckets and paired uncertainty."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from looplab import mac_summary as ms


class TestMacSummary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.x = np.tile(np.arange(1, 65, dtype=float), (128, 1))

    def write(self, name, original, bos):
        path = self.out / f"{name}.eval.json"
        record = {"nll": {"original": original.tolist(), "bos": bos.tolist()}}
        path.write_text(json.dumps(record), encoding="utf-8")
        return path

    def test_positions_and_histories(self):
        rows = ms.read_windows(self.write("C", self.x, self.x + 8))
        np.testing.assert_equal(rows[0, 0], [1, 3, 34.5, 48.5, 32.5])
        np.testing.assert_equal(rows[1], rows[0] + 8)

    def test_bad_export(self):
        for bad in (self.x[:-1], self.x[:, :-1], -self.x, self.x * np.nan):
            with self.assertRaises(ValueError):
                ms.read_windows(self.write("D", bad, bad))

    def test_paired_report(self):
        # Large window differences cancel in every paired draw.
        base = self.x + np.arange(128)[:, None]
        for i, name in enumerate(ms.ARMS):
            self.write(name, base + i, base + 2 * i)
        stream = io.StringIO()
        with redirect_stdout(stream):
            ms.main(["--out", str(self.out)])
        original, bos = stream.getvalue().split("## BOS evaluation")
        for a, b in ms.PAIRS:
            diff = ms.ARMS.index(a) - ms.ARMS.index(b)
            for part, value in ((original, diff), (bos, 2 * diff)):
                cell = f"{value:+.5f} [{value:+.5f}, {value:+.5f}]"
                self.assertIn(f"| {a} − {b} |" + f" {cell} |" * 5, part)

    def test_window_sampling(self):
        # A difference in only one window varies across paired resamples.
        rows = {k: np.zeros((2, 128, 5)) for k in ms.ARMS}
        rows["C"][0, 0, 2] = 128
        result = ms.paired(rows)
        np.testing.assert_equal(result[0, 0, 2], [1, 0, 3])
        np.testing.assert_equal(result[:, 1], 0)
