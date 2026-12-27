"""CPU controls for router bias, BOS masking, rsLoRA and diagnostics."""

import math
import unittest

import torch
from torch import nn

from looplab.backbone import Dory
from looplab.updates import Update, _route


class TestRecipeUpdates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.model = Dory.tiny()
        cls.up = cls.model.layers[15].mixer.up_proj
        cls.down = cls.model.layers[15].mixer.down_proj
        rng = torch.Generator().manual_seed(57)
        cls.z = torch.randn(2, 5, cls.model.width, generator=rng)

    def make(self, mode="shared", **kwargs):
        return Update(mode, self.model.width, self.model.hidden, **kwargs)

    def change(self, u):
        rng = torch.Generator().manual_seed(22)
        with torch.no_grad():
            for name, p in u.named_parameters():
                if name.split(".")[-1] in ("bu", "bd", "du", "dd"):
                    p.normal_(std=0.1, generator=rng)

    def test_selection_bias_never_enters_weights(self):
        router = nn.Parameter(torch.tensor([[1.0, 0.5, -1.0], [0.0, 0.0, 0.0]]))
        x = torch.tensor([[1.0, 1.0]])
        bias = torch.tensor([0.0, 0.0, 3.0])
        ids, gate, counts, loss = _route(x, router, bias=bias, penalize=False)
        self.assertEqual(ids.tolist(), [[2, 0]])
        self.assertEqual(counts.tolist(), [1, 0, 1])
        self.assertEqual(loss.item(), 0)
        scores = (x / math.sqrt(1 + 1e-6)) @ router
        ref = scores[:, [2, 0]].softmax(-1)
        torch.testing.assert_close(gate, ref)
        torch.testing.assert_close(
            torch.autograd.grad(gate[0, 0], router),
            torch.autograd.grad(ref[0, 0], router),
        )

    def test_bos_dispatch_and_balance(self):
        u = self.make()
        self.change(u)
        z = self.z.clone().requires_grad_()
        all_tokens = u(16, 1, z, self.up, self.down)
        all_ids, all_weights, _ = u._routes[16, 1]
        u.reset(bos=True)
        actual = u(16, 1, z, self.up, self.down)
        self.assertTrue(torch.equal(actual, all_tokens))
        # Same input geometry: require bit-exact dispatch after removing BOS.
        for full, kept in zip((all_ids, all_weights), u._routes[16, 1][:2], strict=True):
            expected = full.reshape(2, 5, 2)[:, 1:].reshape(-1, 2)
            self.assertTrue(torch.equal(expected, kept))
        penalty, stats = u.balance(), u.stats()
        self.assertEqual(sum(stats[0]["counts"]), 16)
        grad = torch.autograd.grad(penalty, z)[0]
        self.assertEqual(grad[:, 0].abs().sum().item(), 0)
        self.assertGreater(grad[:, 1:].abs().sum().item(), 0)
        u.reset()
        u(16, 1, z[:, 1:], self.up, self.down)
        torch.testing.assert_close(penalty, u.balance())
        # The 8-row and 10-row CPU projections can use different reduction
        # trees. Only the two weight-derived summaries differ by an FP32 ulp.
        sliced = u.stats()
        for key in ("gate_max", "ess"):
            self.assertAlmostEqual(stats[0].pop(key), sliced[0].pop(key), delta=2**-23)
        self.assertEqual(stats, sliced)

    def test_bias_step_and_checkpoint(self):
        ids = torch.tensor([[1, 12, 7, 9], [1, 5, 9, 3]])
        for mode in ("shared", "pass_router", "replay"):
            with self.subTest(mode=mode):
                u = self.make(mode, balance_mode="bias", bias_step=0.025)
                u.reset(bos=True)
                y = self.model(ids, intervention=u, checkpoint=mode != "replay")
                self.assertTrue(torch.equal(y, self.model(ids)))
                self.assertEqual(u.balance().item(), 0)
                y.float().square().mean().backward()
                self.assertEqual(len(u._routes), 40)
                visits = sum(len(x) for x in u._pending.values())
                self.assertEqual(visits, 10 if mode == "replay" else 40)
                expected = {}
                for (p, visit), (idx, _, counts) in u._routes.items():
                    self.assertEqual(idx.shape, (6, 2))
                    key = f"p{p}_pass{visit}" if mode == "pass_router" else f"p{p}"
                    if mode != "replay" or visit == 1:
                        expected[key] = expected.get(key, 0) + counts.float()
                torch.optim.SGD(u.parameters(), lr=0.001).step()
                u.step_bias()
                u.step_bias()
                for key, load in expected.items():
                    bias = getattr(u, f"bias_{key}")
                    self.assertFalse(bias.requires_grad)
                    torch.testing.assert_close(
                        bias, 0.025 * (load.mean() - load).sign()
                    )
                copy = self.make(mode, balance_mode="bias")
                copy.load_state_dict(u.state_dict())
                for train, grad in [(True, False), (False, True)]:
                    copy.train(train)
                    copy.reset()
                    with torch.set_grad_enabled(grad):
                        copy(16, 1, self.z, self.up, self.down)
                    copy.step_bias()
                    torch.testing.assert_close(copy.state_dict(), u.state_dict())

    def test_equal_gates_and_zero_deltas(self):
        u = self.make(balance_mode="none")
        with torch.no_grad():
            u.routers["p16"].zero_()
        u(16, 1, self.z, self.up, self.down)
        self.assertEqual(u.balance().item(), 0)
        (row,) = u.stats()
        self.assertEqual(row["ess"], 2)
        self.assertEqual(row["dead_experts"], 14)
        self.assertAlmostEqual(row["load_entropy"], math.log(2), places=6)
        self.assertIsNone(row["output_cosine"])

    def test_output_cosine_matches_materialized_experts(self):
        u = self.make(rslora=True)
        self.change(u)
        z = self.z[:1, :4]
        u(16, 1, z, self.up, self.down)
        bank = u.banks["p16"]
        plain = self.down(self.up(z).relu().square())
        vectors = []
        for i in range(u.experts):
            up = self.up.weight.T + (bank.au[i] @ bank.bu[i]) / 2
            down = self.down.weight.T + (bank.ad[i] @ bank.bd[i]) / 2
            vectors.append(((z @ up).relu().square() @ down - plain)[0])
        pairs = [
            torch.cosine_similarity(a, b, dim=-1)
            for i, a in enumerate(vectors)
            for b in vectors[:i]
        ]
        expected = torch.stack(pairs).mean().item()
        self.assertAlmostEqual(u.stats()[0]["output_cosine"], expected, places=6)
        # Invert one expert's two low-rank bases without changing either map.
        with torch.no_grad():
            for p in bank.parameters():
                p[0].neg_()
        self.assertAlmostEqual(u.stats()[0]["output_cosine"], expected, places=6)

    def test_rs_scaling_applies_to_both_projections(self):
        for mode in ("static", "shared", "rank", "hybrid"):
            u = self.make(mode, rank=4, rslora=True, site=16)
            self.change(u)
            ref = self.make(mode, rank=4, site=16)
            ref.load_state_dict(u.state_dict())
            with torch.no_grad():
                for key, p in ref.named_parameters():
                    if key.split(".")[-1] in ("bu", "bd"):
                        p.div_(math.sqrt(2 if mode == "hybrid" else 4))
            args = (16, 1, self.z, self.up, self.down)
            torch.testing.assert_close(u(*args), ref(*args))

    def test_scaled_lora_plus_calibration(self):
        for mode in ("rank", "hybrid"):
            u = self.make(mode, rank=5, rslora=True, site=16)
            u(16, 1, self.z, self.up, self.down).square().mean().backward()
            rate = u.calibrated_lr(lora_plus_ratio=4)
            groups = [
                {"params": [p], "lr": rate * (4 if name in ("bu", "bd") else 1)}
                for name, p in u.named_parameters()
            ]
            torch.optim.AdamW(groups, weight_decay=0.1).step()
            up, down = u.effective(self.up, self.down)
            du, dd = up - self.up.weight, down - self.down.weight
            rms = ((du.square().mean() + dd.square().mean()) / 2).sqrt()
            self.assertAlmostEqual(rms.item(), 1e-5, delta=5e-8)

    def test_invalid_recipe(self):
        with self.assertRaises(ValueError):
            self.make(balance_mode="unknown")
        for bad in (-1, 0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                self.make(bias_step=bad)
