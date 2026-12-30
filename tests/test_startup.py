"""CPU regression checks for the separate, non-persistent startup probe."""

import unittest

import torch

from looplab.backbone import Dory
from looplab.boundary import token_losses
from looplab.startup import audit, paired_history
from looplab.train import losses
from looplab.updates import Update


class TestStartup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        cls.model = Dory.tiny()
        cls.rows = torch.randint(
            0, 128, (3, 7), generator=torch.Generator().manual_seed(77)
        )

    def make(self, mode="separate"):
        return Update(mode, self.model.width, self.model.hidden)

    def test_probe_does_not_change_reference_fit(self):
        edited, reference = self.make(), self.make()
        start, second = audit(self.model, edited, self.rows[:2], checkpoint=True)
        self.assertEqual(start["task"]["router"], 0.0)
        self.assertGreater(start["task"]["all"], 0.0)
        self.assertGreater(start["aux"]["router"], 0.0)
        self.assertGreater(second["task"]["router"], 0.0)
        self.assertAlmostEqual(
            start["task"]["loss"],
            start["first"]["loss"] + start["rest"]["loss"],
            places=5,
        )
        self.assertEqual(start["routing"]["token_visits"], 240)
        self.assertTrue(1 <= start["routing"]["mean_support"] <= 2)
        optimizer = torch.optim.AdamW(
            reference.parameters(),
            lr=1e-4,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.1,
            foreach=False,
        )
        for row in self.rows[:2]:
            optimizer.zero_grad(set_to_none=True)
            loss = losses(self.model, row[None], reference, True).mean()
            (loss + 0.01 * reference.balance()).backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), 1)
            optimizer.step()
        for a, b in zip(edited.parameters(), reference.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_no_penalty_and_paired_targets(self):
        u = self.make("shared")
        (first,) = audit(self.model, u, self.rows[:1], balance=0)
        self.assertEqual(first["aux"]["router"], 0.0)
        before = [p.detach().clone() for p in u.parameters()]
        row = self.rows[1:2]
        (pair,) = paired_history(self.model, u, row, checkpoint=True)
        for key in ("bos", "no_marker"):
            nll = token_losses(self.model, row, key == "bos", u)[0]
            self.assertAlmostEqual(
                pair[key]["first"]["loss"], nll[0].item() / len(nll), places=5
            )
            self.assertAlmostEqual(
                pair[key]["rest"]["loss"], nll[1:].sum().item() / len(nll), places=5
            )
        for a, b in zip(before, u.parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
