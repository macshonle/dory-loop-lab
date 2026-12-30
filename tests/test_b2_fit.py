"""CPU fixtures for unprefixed O distillation, masking, gradients and selection."""

import unittest
from unittest.mock import patch

import torch

from looplab import aim_dory, b2_adapter, b2_cache, b2_fit, b2_stage, ctx_cache, ctx_loss, train
from looplab.backbone import Dory


class ConsolidationTests(unittest.TestCase):
    def setUp(self):
        self.net = Dory.tiny()
        self.row = ([1, 12, 21, 5, 8], [-100, -100, 5, -100, 17])
        self.teacher = aim_dory.make(self.net, "offset", 421, 4).requires_grad_(False)
        with torch.no_grad():
            for offset in self.teacher.offsets.values():
                offset.fill_(.125)

    @torch.no_grad()
    def test_unprefixed_teacher_at_original_positions(self):
        x = torch.tensor([self.row[0]])
        expected = self.net(x, passes=4)[0, [2, 4]]
        with aim_dory.mixers(self.net, self.teacher, fast=False):
            self.teacher.reset(bos=True)
            out = self.net(x, passes=4, intervention=self.teacher)[0, [2, 4]]
            self.assertFalse(torch.equal(expected, out))
            with patch("looplab.ctx_prompt.teacher_ids", side_effect=AssertionError("prefix")):
                ids, raw = b2_cache.teacher_row(self.net, self.teacher, self.row)
        self.assertEqual(ids.shape, (2, 64))
        self.assertEqual(raw.shape, (2, 65))
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(raw.dtype, torch.float32)
        torch.testing.assert_close(raw[:, :64], out.topk(64).values)
        # Independent full-vocabulary mask for the remaining probability mass.
        mask = torch.ones_like(out, dtype=torch.bool).scatter_(1, ids.long(), False)
        torch.testing.assert_close(raw[:, -1], out[mask].view(2, -1).logsumexp(1))
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            b2_cache.pack([(ids[:1], raw[:1])], [self.row])

    def test_reject_trainable_or_combined_teacher(self):
        for edit in (self.teacher.requires_grad_(True),
                     aim_dory.make(self.net, "s0-offset", 421, 4).requires_grad_(False)):
            with self.assertRaisesRegex(ValueError, "O-only"):
                b2_cache.teacher_row(self.net, edit, self.row)

    def test_kl_gradient_and_d_only(self):
        d = b2_adapter.make(self.net)
        b2_cache.zero_check(self.net, d, self.row)
        with aim_dory.mixers(self.net, self.teacher, fast=False):
            teacher = b2_cache.teacher_row(self.net, self.teacher, self.row)
        before = ctx_cache.student(self.net, d, self.row)[0].detach()
        self.assertGreater(ctx_loss.kl(before, teacher).mean().item(), 0.)
        point = b2_fit.step(self.net, d, train.optimizer(d, 1e-4, 1), self.row, teacher, 1, 703, 1e-4)
        self.assertEqual((point["labels"], point["zero_a"], point["nonzero_b"]), (2, 128, 128))
        self.assertGreater(point["norm"], 0)
        self.assertFalse(any(p.grad is not None for p in self.net.parameters()))
        with self.assertRaisesRegex(ValueError, "initial Frozen"):
            b2_cache.zero_check(self.net, d, self.row)

    def test_preregistered_rate_rule(self):
        self.assertEqual(b2_stage.extension(.0501, .11, .2), "low")
        self.assertEqual(b2_stage.extension(.05, .101, .2), "high")
        self.assertEqual(b2_stage.extension(.05, .10, .2), "")
        a = dict(kl=.005, rate=1e-4, retained=False, join=40)
        b = dict(kl=.01, rate=3e-5, retained=True, join=0)
        result = b2_stage.select(dict(o=a, olow=b))
        self.assertEqual(result["name"], "olow")
        a.update(retained=True, join=0)
        b.update(join=40)
        self.assertEqual(b2_stage.select(dict(o=a, olow=b))["name"], "o")
        a.update(retained=False)
        b.update(retained=False)
        self.assertFalse(b2_stage.select(dict(o=a, olow=b))["retained"])

    def test_calibration_respects_tail_and_bins(self):
        # The aggregate tail outweighs every individual named token in row 1.
        x = torch.tensor([[.25, .15, .21, .19, .20], [.125, .5, .125, .125, .125]]).log()
        gold = torch.tensor([0, 0])
        ids, raw = ctx_loss.compress(x, k=2)
        compressed = b2_fit.top_one(raw, gold, ids)
        torch.testing.assert_close(compressed, b2_fit.top_one(x, gold))
        proof = b2_fit.calibration([compressed])
        self.assertEqual(proof["accuracy"], .5)
        self.assertAlmostEqual(proof["confidence"], .375, places=6)
        self.assertAlmostEqual(proof["ece"], .625, places=6)
