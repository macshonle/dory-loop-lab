"""Offline checks of opt-in fused pointer scoring and saved-run separation."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from looplab import pointers


class FusedPointerTests(unittest.TestCase):
    def test_reject_unsupported_runs(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            pointers.torch_runner(None, "cpu", eos=(), fused=True)
        for options in (["--backend", "mlx"], ["--backend", "cpu", "--parity"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                pointers.main(["--fused", *options])
        with self.assertRaisesRegex(ValueError, "batch"):
            pointers.main(["--fused", "--batch", "9"])

    def test_separate_parity_and_checkpoint_results(self):
        pairs = [(row, [j]) for j, row in enumerate(pointers.items())]
        mapping = {c: [i, i + 5] for i, c in enumerate(pointers.LABELS)}

        def fake(k, seq):
            return np.zeros((len(seq), 10)), [[5, 87] for _ in seq]

        with (
            tempfile.TemporaryDirectory() as folder,
            redirect_stdout(io.StringIO()),
            patch("looplab.pointers.verify"),
            patch("tokenizers.Tokenizer") as tokenizer,
            patch("looplab.pointers.eos_ids", return_value=(71, 87)),
            patch("looplab.pointers.encode", return_value=(pairs, mapping)),
            patch("looplab.pointers.torch_runner", return_value=fake) as runner,
        ):
            tokenizer.from_file.return_value.decode.return_value = " A"
            root = Path(folder)
            fast, ref = root / "fast", root / "reference"
            pointers.main(["--parity", "--fused", "--out", str(fast)])
            self.assertTrue(runner.call_args.kwargs["fused"])
            pointers.main(["--parity", "--out", str(ref)])
            self.assertFalse(runner.call_args.kwargs["fused"])
            self.assertEqual(
                (fast / "parity-cuda.json").read_bytes(),
                (ref / "parity-cuda.json").read_bytes(),
            )
            with self.assertRaisesRegex(ValueError, "separate"):
                pointers.main(["--parity", "--out", str(fast)])
            with self.assertRaisesRegex(ValueError, "separate"):
                pointers.main(["--parity", "--fused", "--out", str(ref)])

            frozen, adapted = root / "frozen", root / "adapted"
            opts = ["--passes", "2", "4", "--batch", "4"]
            pointers.main([*opts, "--fused", "--out", str(frozen)])
            checkpoint = root / "last.pt"
            checkpoint.touch()
            args = [
                *opts, "--frozen", str(frozen), "--updates", str(checkpoint),
                "--out", str(adapted),
            ]
            pointers.main([*args, "--fused"])
            self.assertTrue(runner.call_args.kwargs["fused"])
            self.assertEqual(runner.call_args.args[2], checkpoint)
            for k in (2, 4):
                saved = json.loads((adapted / f"k{k}.json").read_bytes())
                self.assertEqual(saved["spec"]["gdp_cuda"], pointers._fused_spec())
                self.assertEqual(len(saved["rows"]), 100)
            runner.reset_mock()
            pointers.main([*args, "--fused"])
            runner.assert_not_called()
            with self.assertRaisesRegex(ValueError, "baseline"):
                pointers.main(args)
            with self.assertRaisesRegex(ValueError, "saved run"):
                pointers.main([*opts, "--out", str(frozen)])
            with (
                patch("looplab.pointers._fused_spec", return_value={"changed": True}),
                self.assertRaisesRegex(ValueError, "saved run"),
            ):
                pointers.main([*opts, "--fused", "--out", str(frozen)])
