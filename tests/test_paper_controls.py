import unittest

import torch

from looplab import paper_controls as c, paper_fit as fit, train
from looplab.backbone import Dory


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.net = Dory.tiny()
        self.row = torch.tensor([[8, 1, 7, 4, 2]])

    def test_reset_matches_every_token_and_label(self):
        rows = c.partition(self.row, 2)
        self.assertEqual([p.tolist() for p in rows], [[[8, 1, 7]], [[7, 4, 2]]])
        self.assertTrue(torch.equal(torch.cat([p[:, 1:] for p in rows], 1), self.row[:, 1:]))
        with self.assertRaises(ValueError):
            c.partition(self.row, 3)

    def test_boundaries(self):
        x = torch.arange(1, 513, dtype=torch.float32)[None, :]
        self.assertEqual(c.bands(x), dict(
            all=[256.5], first4=[2.5], rest=[34.5], last32=[48.5],
            **{"65-128": [96.5], "129-256": [192.5], "257-512": [384.5]},
        ))
        with self.assertRaises(ValueError):
            c.bands(x[:, :-1])

    def test_prompt_positions_and_only_bos(self):
        ids = train.inputs(self.row, True)
        raw = self.net.embed_tokens(ids)
        bos = c.make(self.net, "bos")
        with torch.no_grad():
            bos.delta.fill_(2)
        with c.installed(self.net, bos):
            actual = self.net.embed_tokens(ids)
            self.assertTrue(torch.equal(actual[:, 1:], raw[:, 1:]))
            self.assertTrue(torch.equal(actual[:, 0], raw[:, 0] + 2))
        p = c.Prompt(self.net, 421, 3)
        with c.installed(self.net, p):
            x = self.net.embed_tokens(ids)
            self.assertTrue(torch.equal(x[:, 0], raw[:, 0]))
            self.assertTrue(torch.equal(x[:, 1:4], p.base[None]))
            self.assertTrue(torch.equal(x[:, 4:], raw[:, 1:]))
            got = c.predictors(self.net, p, self.row)
            expected = self.net(ids)[:, 4:]
            self.assertTrue(torch.allclose(got, expected))
        self.assertTrue(torch.equal(self.net.embed_tokens(ids), raw))
        self.assertEqual(c.SLOTS * 3072, 2162688)

    def test_visit_binds_by_cycle_under_recomputation(self):
        states = c.make(self.net, "visit")
        shared = c.make(self.net, "s0")
        self.assertEqual(len(states.states), 44)
        with torch.no_grad():
            for key, x in shared.initial_states.items():
                x.fill_(0.01)
                for i in range(1, 5):
                    states.states[f"{key}_v{i}"].copy_(x)
        baseline = c.predictors(self.net, shared, self.row, passes=2)
        with c.installed(self.net, states):
            pred = c.predictors(self.net, states, self.row, passes=2, checkpoint=True)
            self.assertTrue(torch.equal(pred, baseline))
            c.nll(pred, self.row).mean().backward()
            for key, x in states.states.items():
                if int(key[-1]) <= 2:
                    self.assertGreater(x.grad.abs().sum().item(), 0)
                else:
                    self.assertIsNone(x.grad)

    def test_gradients_and_restore(self):
        with torch.no_grad():
            baseline = c.predictors(self.net, None, self.row)
        for arm in c.COMPARATORS:
            update = c.Prompt(self.net, 421, 3) if arm == "soft" else c.make(self.net, arm)
            opt = train.optimizer(update, fit.LR, 1)
            with self.subTest(arm=arm), c.installed(self.net, update):
                actual = c.predictors(self.net, update, self.row)
                self.assertEqual(torch.equal(baseline, actual), arm != "soft")
                point = fit.step(self.net, update, opt, self.row, 4, 1, 1000, audit=True)
                self.assertGreater(point["norm"], 0)
                self.assertFalse(torch.equal(actual, c.predictors(self.net, update, self.row)))
            self.assertTrue(torch.equal(baseline, c.predictors(self.net, None, self.row)))
            self.assertTrue(all(p.grad is None for p in self.net.parameters()))
