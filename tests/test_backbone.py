"""Offline tests for the 52-block CPU fixture. No model download."""

import unittest

import torch

from looplab.backbone import Dory


class BackboneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.net = Dory.tiny()
        cls.ids = torch.tensor([[1, 2, 4], [1, 7, 8]])

    def test_frozen_repeatable_and_hidden(self):
        rng = torch.get_rng_state()
        another = Dory.tiny()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(any(p.requires_grad for p in self.net.parameters()))
        self.assertEqual(len(self.net.layers), 52)
        features = self.net(self.ids, hidden=True)
        self.assertEqual(features.shape, (2, 3, self.net.width))
        torch.testing.assert_close(self.net.lm_head(features), another(self.ids))

    def test_causality_and_batch_isolation(self):
        both = self.net(self.ids, passes=2)
        first = self.net(self.ids[:1, :2], passes=2)
        torch.testing.assert_close(both[:1, :2], first, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(both[0, 0], both[1, 0])
        self.assertFalse(torch.allclose(both[0, 1], both[1, 1]))

    def test_sites_and_conditioning(self):
        sites = [16, 18, 21, 23, 25, 28, 30, 32, 35, 37]
        inputs = {}

        def identity(site, cycle, z, up, down):
            self.assertIsNone(up.bias)
            self.assertIsNone(down.bias)
            self.assertEqual(up.out_features, self.net.hidden)
            self.assertEqual(z.shape, (*self.ids.shape, self.net.width))
            visits.append((site, cycle))
            if cycle <= 1 and site in (14, 16):
                inputs[passes, site] = z.clone()
            return down(up(z).relu().square())

        for passes in (1, 2, 3, 4):
            visits = []
            logits = self.net(self.ids, passes, identity)
            expected = [(s, c) for c in range(1, passes + 1) for s in sites]
            self.assertEqual(visits, [(14, 0), *expected, (39, 0)])
            self.assertTrue(torch.equal(logits, self.net(self.ids, passes)))
        torch.testing.assert_close(inputs[1, 14], inputs[4, 14])
        self.assertFalse(torch.allclose(inputs[1, 16], inputs[4, 16]))

    def test_checkpointed_gradient_through_recurrence(self):
        # Perturb one coordinate at the first token. Read out a later token
        # so the gradient must traverse the causal mixers and both seams.
        def compute(scale, checkpoint=False):
            def edit(site, cycle, z, up, down):
                y = down(up(z).relu().square())
                if (site, cycle) == (14, 0):
                    mask = torch.zeros_like(y)
                    mask[:, 0, 0] = 1
                    return y + scale * mask
                return y

            logits = self.net(
                self.ids, passes=2, intervention=edit, checkpoint=checkpoint
            )
            return logits[:, -1, 0].sum()

        scale = torch.tensor(0.1, requires_grad=True)
        loss = compute(scale)
        (grad,) = torch.autograd.grad(loss, scale)
        replayed = compute(scale, checkpoint=True)
        (grad_replayed,) = torch.autograd.grad(replayed, scale)
        torch.testing.assert_close(loss, replayed)
        torch.testing.assert_close(grad, grad_replayed)
        self.assertGreater(grad.abs().item(), 1e-6)
        h = 0.002
        difference = (compute(0.1 + h) - compute(0.1 - h)) / (2 * h)
        torch.testing.assert_close(grad, difference, atol=2e-4, rtol=0.03)

    def test_bad_inputs(self):
        for value in (0, 5, 1.5, True):
            with self.assertRaises(ValueError):
                self.net(self.ids, passes=value)
        for ids in (self.ids[0], self.ids[:, :0]):
            with self.assertRaises(ValueError):
                self.net(ids)
