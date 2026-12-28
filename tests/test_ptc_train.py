"""Offline checks for the masked objective and the separate checkpoint contract."""

import unittest

import torch

from looplab import ptc_train as pt
from looplab.ptc_data import Program


class MaskedTraining(unittest.TestCase):
    def setUp(self):
        self.model = pt.Dory.tiny()
        self.row = Program("docs", (1, 7, 8, 9), (2, 3), (9, 11))
        self.cfg = pt.config("s0-D", 421, 16000)

    def test_only_score_selected_predictors(self):
        with torch.no_grad():
            full = self.model(torch.tensor([self.row.ids]))[0]
            logits = pt.logits(self.model, None, self.row)
        torch.testing.assert_close(logits, full[[2, 3]])
        labels = torch.tensor([-100, -100, 9, 11])
        torch.testing.assert_close(pt.losses(logits, self.row).mean(),
                                   torch.nn.functional.cross_entropy(full, labels))

    def test_validation_is_target_weighted(self):
        short = Program("cwe", (1, 20, 21), (2,), (11,))
        refs = [pt.losses(pt.logits(self.model, None, r), r)
                for r in (self.row, short)]
        result = pt.validate(self.model, None, [self.row, short])
        self.assertEqual(result["targets"], 3)
        self.assertEqual(result["families"]["docs"]["targets"], 2)
        self.assertAlmostEqual(result["nll"], torch.cat(refs).double().mean().item())

    def test_joint_step_and_reload(self):
        cfg = self.cfg
        update = pt.make_update(self.model, cfg)
        opt = pt.train.optimizer(update, cfg["initial_lr"], 1)
        record = pt.step(self.model, update, opt, self.row, cfg, 1)
        self.assertGreater(record["norm"], 0)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertTrue(any(p.count_nonzero() for p in update.initial_states.values()))
        copy = pt.make_update(self.model, cfg)
        copy.load_state_dict(update.state_dict())
        self.assertTrue(torch.equal(pt.logits(self.model, update, self.row),
                                    pt.logits(self.model, copy, self.row)))

    def test_wrong_horizon_or_pack_is_rejected(self):
        summary = dict(targets=16000, step=176, config=self.cfg,
                       hardware={"gdp_cuda": pt.backend()}, valid=dict(rows=78, targets=7068))
        pt.check_summary(summary, False)
        for key, value in (("budget", 64000), ("data_sha256", "wrong"),
                           ("schedule_steps", 703), ("bos", False)):
            with self.assertRaises(ValueError):
                pt.check_summary(dict(summary, config={**self.cfg, key: value}), False)
