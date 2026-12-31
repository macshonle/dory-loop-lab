"""The state-only recipes have no random parameters. Test that the OD contrast does."""

import unittest

import torch

from looplab import aim_dory, b4_fit as fit, ctx_fit, ctx_loss
from looplab.backbone import Dory
from looplab.ptc_parity import fingerprint


class RepeatTests(unittest.TestCase):
    def test_reuse_and_rates(self):
        self.assertNotIn("o421", fit.FITS)
        self.assertNotIn("od421", fit.FITS)
        self.assertEqual(fit.RECIPES["so"], ("s0-offset", dict(s0=1e-4, offset=3e-6)))
        self.assertEqual(fit.RECIPES["low"], ("s0-offset", dict(s0=3e-5, offset=3e-6)))
        self.assertEqual(fit.RECIPES["o"], ctx_fit.recipe("o", None))
        self.assertEqual(fit.RECIPES["od"], ("offset-D", dict(offset=3e-6, d=1e-4)))
        for name, (arm, rates, seed) in fit.FITS.items():
            self.assertEqual(name[-3:], str(seed))
            self.assertEqual(fit.config(name)["seed"], seed)
            self.assertEqual(fit.RECIPES[name[:-3]], (arm, rates))

    def test_seed_effect_and_first_update(self):
        net = Dory.tiny()
        row = ([1, 4, 7, 2, 9], [4, -100, 2, 9, -100])
        teacher = ctx_loss.compress(torch.randn(3, 128, generator=torch.Generator().manual_seed(421)))
        logits = set()
        for family, (arm, rates) in fit.RECIPES.items():
            initial, updated = set(), set()
            for seed in fit.SEEDS:
                edit = aim_dory.make(net, arm, seed, 4)
                initial.add(fingerprint(list(edit.parameters())))
                logits.add(fit.b3_fit.zero(net, edit, row, False))
                opt = aim_dory.optimizer(edit, rates)
                self.assertEqual({g["name"]: g["lr"] for g in opt.param_groups}, rates)
                with aim_dory.mixers(net, edit, False):
                    point = fit.step(net, edit, opt, row, teacher, 1, rates)
                self.assertEqual(point["rates"], rates)
                self.assertGreater(point["norm"], 0.)
                if "d" not in rates:
                    self.assertEqual(len(point["site_norms"]), 11 * len(rates))
                updated.add(fingerprint(list(edit.parameters())))
            expected = 3 if family == "od" else 1
            self.assertEqual((len(initial), len(updated)), (expected, expected))
            self.assertTrue(initial.isdisjoint(updated))
        self.assertEqual(len(logits), 1)

    def test_detect_changed_trace(self):
        name = "so421"
        c = fit.config(name)
        trace = [dict(step=i, labels=91 if i <= 700 else 100, norm=1., loss=.1,
                      rates={k: v * fit.train.lr_factor(i, 703, "cosine", 0, 0)
                             for k, v in c["rates"].items()}) for i in range(1, 704)]
        trace[0]["site_norms"] = [.2] * 22
        summary = dict(config=c, params=4_325_376, trace=trace, targets=64000,
                       valid=dict(rows=78, targets=7068, kl=.01, ce=.7))
        fit.check(summary, name)
        trace[-1]["rates"]["offset"] = 1.e-7
        with self.assertRaisesRegex(ValueError, "trajectory"):
            fit.check(summary, name)
        trace[-1]["rates"]["offset"] = 0.
        trace[0]["site_norms"][0] = 0.
        with self.assertRaisesRegex(ValueError, "gradients"):
            fit.check(summary, name)
