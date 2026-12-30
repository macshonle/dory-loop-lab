"""Synthetic checks for the positional analysis. No model or internet needed."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from looplab.fetch import digest
from looplab.positions import main, positions


def losses(first, rest):
    return {
        "all": ((first + rest) / 2).tolist(),
        "first4": first.tolist(),
        "rest": rest.tolist(),
    }


class TestPositions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.paths = [self.data / m for m in ("static", "pool")]
        for p in self.paths:
            p.mkdir()
        self.prepare([0, 7, 0, 8])

    def prepare(self, offsets):
        splits = {}
        for key in ("train", "valid"):
            p = self.data / f"{key}.npy"
            np.save(
                p, np.arange(36, dtype="<i4").reshape(4, 9) + 100 * (key == "valid")
            )
            splits[key] = {"targets": 32, "windows": 4, "sha256": digest(p)}
        manifest = {
            "length": 8,
            "splits": splits,
            "accepted": {"valid": [{"offset": s, "tokens": 17} for s in offsets]},
        }
        file = self.data / "manifest.json"
        file.write_text(json.dumps(manifest))
        for p in self.paths:
            a = np.arange(10, 14)
            frozen = losses(a, a)
            shift = np.array([5, 2, 6, 3]) if p.name == "pool" else np.array([1] * 4)
            later = np.array([2, 1, 3, 2]) if p.name == "pool" else np.zeros(4)
            raw = {
                "config": {
                    "tiny": False,
                    "revision": "test",
                    "data_sha256": digest(file),
                    "mode": p.name,
                    "seed": 421,
                    "batch": 1,
                    "length": 8,
                    "passes": 4,
                },
                "step": 3,
                "targets": 24,
                "params": 1,
                "valid": losses(a - shift, a - later),
                "frozen": frozen,
                "peak_bytes": None,
                "targets_per_second": 1,
            }
            (p / "summary.json").write_text(json.dumps(raw))

    def test_pairing(self):
        out = positions(self.data, self.paths, samples=100)
        self.assertEqual(out["rows"], {"opening": 2, "interior": 2})
        ref, model = out["runs"]
        self.assertEqual(ref["interaction"]["vs_reference"]["mean"], 0)
        opening = model["groups"]["opening"]
        self.assertEqual(opening["vs_reference"]["first4"]["mean"], -4.5)
        self.assertEqual(opening["vs_frozen"]["rest"]["mean"], -2.5)
        self.assertEqual(opening["vs_frozen"]["extra_gain"]["ci95"], [3, 3])
        self.assertEqual(model["interaction"]["vs_reference"]["ci95"], [2, 2])

    def test_small_or_missing_group(self):
        self.prepare([0, 1, 2, 3])
        model = positions(self.data, self.paths, 50)["runs"][1]
        self.assertIsNone(model["interaction"]["vs_frozen"]["ci95"])
        self.prepare([4, 1, 2, 3])
        self.assertIsNone(
            positions(self.data, self.paths, 50)["runs"][1]["interaction"]
        )

    def test_bad_manifest_or_budget(self):
        self.prepare([0, 1, 2, 9])
        with self.assertRaisesRegex(ValueError, "offset"):
            positions(self.data, self.paths, 10)
        self.prepare([0, 1, 2, 3])
        p = self.paths[1] / "summary.json"
        changed = json.loads(p.read_text())
        changed.update(step=4, targets=32)
        p.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "budget"):
            positions(self.data, self.paths, 10)
        p = self.data / "manifest.json"
        p.write_text(p.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "manifest"):
            positions(self.data, self.paths, 10)

    def test_cli(self):
        args = ["--data", str(self.data), *map(str, self.paths), "--samples", "100"]
        with redirect_stdout(io.StringIO()) as out:
            main([*args, "--json"])
        self.assertEqual(
            json.loads(out.getvalue()), positions(self.data, self.paths, 100)
        )
        with redirect_stdout(io.StringIO()) as out:
            main(args)
        self.assertIn("Interaction", out.getvalue())
        self.assertIn("Exploratory", out.getvalue())
