"""Synthetic paired rows, unrelated to benchmark outcomes."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from looplab.compare import compare, main


def summary(mode):
    config = {
        "tiny": True,
        "data_sha256": "fixture",
        "revision": "tiny",
        "mode": mode,
        "seed": 421,
        "batch": 2,
        "length": 8,
        "passes": 4,
    }
    frozen = {"all": [5, 6, 7], "first4": [6, 7, 8], "rest": [4, 5, 6]}
    if mode == "static":
        valid = {"all": [4, 5, 6], "first4": [4, 5, 6], "rest": [4, 5, 6]}
    else:
        valid = {"all": [3.5, 4.5, 5.5], "first4": [5, 6, 7], "rest": [2, 3, 4]}
    return {
        "config": config,
        "step": 3,
        "targets": 48,
        "params": 7,
        "valid": valid,
        "frozen": frozen,
        "peak_bytes": None,
        "targets_per_second": 16.5,
    }


class TestCompare(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.paths = [Path(temp.name) / mode for mode in ("static", "pool")]
        for path in self.paths:
            path.mkdir()
            self.save(path, summary(path.name))

    @staticmethod
    def save(path, data):
        (path / "summary.json").write_text(json.dumps(data), encoding="utf-8")

    def test_history_and_supervision(self):
        other = summary("pool")
        other["config"]["bos"] = True
        self.save(self.paths[1], other)
        with self.assertRaisesRegex(ValueError, "bos"):
            compare(self.paths)
        other["config"].update(bos=False, mask_first=4)
        other["supervised_targets"] = 24
        self.save(self.paths[1], other)
        result = compare(self.paths, samples=5)
        self.assertTrue(any("supervised" in note for note in result["notes"]))

    def test_paired_intervals_across_windows(self):
        report = compare(self.paths, samples=100)
        self.assertTrue(report["exploratory"])
        self.assertEqual(report["reference"], str(self.paths[0]))
        ref, candidate = report["runs"]
        # Perfectly correlated rows. Independent resampling would widen these intervals.
        self.assertEqual(ref["windows"]["all"]["vs_reference"]["mean"], 0)
        windows = candidate["windows"]
        self.assertEqual(windows["all"]["vs_reference"]["ci95"], [-0.5, -0.5])
        self.assertEqual(windows["all"]["vs_frozen"]["ci95"], [-1.5, -1.5])
        self.assertEqual(windows["first4"]["vs_reference"]["mean"], 1)
        self.assertEqual(windows["rest"]["vs_reference"]["mean"], -2)

    def test_mismatch(self):
        for key in (
            "tiny",
            "revision",
            "data_sha256",
            "passes",
            "batch",
            "length",
            "step",
            "targets",
        ):
            bad = summary("pool")
            if key in bad:
                bad[key] += 1
            else:
                bad["config"][key] = (
                    False
                    if key == "tiny"
                    else "other"
                    if key in ("revision", "data_sha256")
                    else 6
                )
            self.save(self.paths[-1], bad)
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(self.paths, samples=10)

    def test_invalid_rows(self):
        for values in ([], [-1, 2, 3], [1, float("nan"), 3], [4, 5]):
            bad = summary("pool")
            for key in bad["valid"]:
                bad["valid"][key] = values
            self.save(self.paths[-1], bad)
            with self.assertRaises(ValueError):
                compare(self.paths, samples=10)

    def test_seed_reproducibility_and_cli(self):
        changed = summary("pool")
        changed["valid"]["all"][0] += 1
        changed["valid"]["rest"][0] += 2
        changed["config"]["seed"] += 1
        self.save(self.paths[-1], changed)
        args = [str(p) for p in self.paths] + ["--samples", "200", "--seed", "71"]
        with redirect_stdout(io.StringIO()) as out:
            main([*args, "--json"])
        report = json.loads(out.getvalue())
        self.assertEqual(report, compare(self.paths, samples=200, seed=71))
        self.assertIn("different training seed", report["notes"][-1])
        with redirect_stdout(io.StringIO()) as out:
            main(args)
        self.assertIn("Exploratory", out.getvalue())
        self.assertIn("rest", out.getvalue())


if __name__ == "__main__":
    unittest.main()
