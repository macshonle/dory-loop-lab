import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from looplab.fetch import SPEC, digest
from looplab.train import data_arrays, parse, run
from looplab.updates import MODES, SINGLE


class TrainTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def fit(self, folder, steps, *flags):
        args = parse(
            ["--tiny", "--out", str(self.tmp / folder), "--steps", str(steps), *flags]
        )
        with redirect_stdout(io.StringIO()):
            return run(args)

    def test_real_optimizer_all_modes(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                flags = ["--mode", mode]
                if mode in SINGLE:
                    flags += ["--match-rms", "--rank", "4"]
                if mode != "replay":
                    flags.append("--checkpoint")
                result = self.fit(mode, 2, *flags)
                self.assertTrue(all(point["norm"] > 0 for point in result["trace"]))
                self.assertNotEqual(result["frozen"]["all"], result["valid"]["all"])
                self.assertEqual(result["targets"], 12)
                self.assertEqual(len(result["valid"]["rest"]), 4)
                state = torch.load(self.tmp / mode / "last.pt", weights_only=True)
                self.assertEqual(set(state), {"update", "optimizer", "summary"})
                self.assertEqual(
                    state["summary"],
                    json.loads((self.tmp / mode / "summary.json").read_text()),
                )

    def test_exact_resume(self):
        flags = ["--mode", "separate", "--checkpoint", "--batch", "2"]
        self.fit("split", 1, *flags)
        with self.assertRaises(FileExistsError):
            self.fit("split", 2, *flags)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.fit("split", 2, *flags, "--resume", "--seed", "423")
        resumed = self.fit("split", 2, *flags, "--resume")
        full = self.fit("full", 2, *flags)
        self.assertEqual(resumed["valid"], full["valid"])
        a, b = [
            torch.load(self.tmp / name / "last.pt", weights_only=True)["update"]
            for name in ("split", "full")
        ]
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]))

    def test_guards(self):
        with self.assertRaisesRegex(ValueError, "Replay"):
            self.fit("test", 1, "--mode", "replay", "--checkpoint")
        with self.assertRaisesRegex(ValueError, "more windows"):
            self.fit("test", 17, "--mode", "static")

    def test_windows(self):
        meta = {
            "length": 6,
            "tokenizer_sha256": SPEC["files"]["tokenizer.json"]["sha256"],
            "splits": {},
        }
        for i, k in enumerate(("train", "valid")):
            p = self.tmp / f"{k}.npy"
            np.save(p, np.arange(i, i + 7, dtype="<i4")[None])
            meta["splits"][k] = {"windows": 1, "targets": 6, "sha256": digest(p)}
        path = self.tmp / "manifest.json"
        path.write_text(json.dumps(meta))
        train, valid, _ = data_arrays(self.tmp, None)
        self.assertEqual(train.shape, valid.shape)
        self.assertEqual(train.dtype, torch.long)
        p.write_bytes((self.tmp / "train.npy").read_bytes())
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            data_arrays(self.tmp, None)
        meta["splits"]["valid"]["sha256"] = digest(p)
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            data_arrays(self.tmp, None)
