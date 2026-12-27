"""Exercise the real window length and evaluation loader without a checkpoint download."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch

from looplab import qa, train
from looplab.backbone import Dory
from looplab.updates import Update


class RecipeReloadTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_bos_keeps_64_targets_and_excludes_bos_from_load(self):
        model = Dory.tiny()
        rows = torch.arange(65)[None].repeat(2, 1)
        for balance_mode in ("loss", "none", "bias"):
            update = Update(
                "shared", model.width, model.hidden, balance_mode=balance_mode
            )
            train.parity(model, update, rows, bos=True)
            full = train.losses(model, rows, update, bos=True)
            self.assertEqual(full.shape, (2, 64))
            self.assertTrue(all(sum(r["counts"]) == 256 for r in update.stats()))
            masked = train.losses(model, rows, update, bos=True, mask_first=4)
            self.assertTrue(torch.equal(masked, full[:, 4:]))

    def test_reload_bias_and_scale_for_eval(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run"
            args = train.parse(
                [
                    "--tiny",
                    "--steps",
                    "2",
                    "--mode",
                    "shared",
                    "--out",
                    str(path),
                    "--balance-mode",
                    "bias",
                    "--bos",
                    "--rslora",
                    "--bias-step",
                    "0.1",
                ]
            )
            with redirect_stdout(io.StringIO()):
                train.run(args)
            model = Dory.tiny()
            record = qa.check_run(path, True)
            update = qa.load_update(path, record, model, "cpu")
            self.assertFalse(update.training)
            self.assertTrue(update.rslora)
            self.assertEqual(update.balance_mode, "bias")
            rows = torch.randint(
                0, 128, (20, 7), generator=torch.Generator().manual_seed(77)
            )
            valid = train.validate(model, update, rows[16:], 1, "cpu", bos=True)
            self.assertEqual(valid, record["valid"])
            self.assertFalse(update.training)
