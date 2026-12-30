import hashlib
import unittest

import torch

from looplab import ctx_fit, ctx_loss, ctx_prompt, ctx_stage, ctx_state
from looplab.backbone import Dory


class TestDistill(unittest.TestCase):
    def test_masked_kl(self):
        proof = ctx_loss.synthetic("cpu")
        self.assertEqual(proof["ignored"], 0)
        self.assertLess(proof["gradient_error"], 1e-12)
        self.assertLess(proof["loss_error"], 1e-12)

    def test_nonvanishing_tail(self):
        x = torch.tensor([[50., 40., 0., 0.]])
        indices, raw = ctx_loss.compress(x, 2)
        self.assertEqual(indices.tolist(), [[0, 1]])
        torch.testing.assert_close(raw[:, -1], torch.tensor([2.]).log())
        self.assertEqual(ctx_loss.kl(x, (indices, raw)).item(), 0.)
        with self.assertRaises(ValueError):
            ctx_loss.compress(x, 4)

    def test_tail_redistribution(self):
        teacher = ctx_loss.compress(torch.tensor([[3., 2., 1., 0.]]), 2)
        pred = torch.tensor([[3., 2., 0., 1.]], requires_grad=True)
        value = ctx_loss.kl(pred, teacher).sum()
        self.assertEqual(value.item(), 0)
        value.backward()
        torch.testing.assert_close(pred.grad, torch.zeros_like(pred), atol=1e-7, rtol=0.)

    def test_bad_masks(self):
        for row in (([1], [-100]), ([1], []), ([1], [-1])):
            with self.assertRaises(ValueError):
                ctx_loss.masked(row, "cpu")

    def test_layout(self):
        visits = ctx_state.visits(Dory.tiny())
        for site in ctx_fit.aim_dory.SITES:
            self.assertEqual(visits.count(site), 4)
        self.assertEqual(visits.count(1), 1)
        self.assertEqual(visits.count(20), 4)

    def test_demo_pinned(self):
        self.assertEqual(hashlib.sha256(ctx_prompt.OWNER.encode()).hexdigest(),
                         "b7eb08dcf33b2642d866af151364010721d63f4789ca0f061c35049f4e554cd4")
        with self.assertRaises(ValueError):
            ctx_prompt.with_example(ctx_prompt.OWNER)

    def test_rate_decisions(self):
        self.assertEqual(ctx_stage.extension(.06, .08, .09), "s0low")
        self.assertEqual(ctx_stage.extension(.05, .08, .09), "s0high")
        self.assertIsNone(ctx_stage.extension(.02, .03, .09))
        self.assertEqual(ctx_stage.select(dict(s0=dict(kl=.03), s0low=dict(kl=.015))), "s0low")
        for name in ctx_fit.S0:
            self.assertEqual(ctx_fit.recipe("ce", name), ctx_fit.recipe(name, None))
            self.assertEqual(ctx_fit.recipe("so", name)[1]["offset"], 3e-6)
            self.assertEqual(ctx_fit.recipe("anchor", name), ctx_fit.recipe("ce", name))
        with self.assertRaises(ValueError):
            ctx_fit.recipe("ce", None)
