"""Small CPU tests independent of model downloads and accelerator support."""

import json
import unittest

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from looplab.updates import MODES, PILOT, SINGLE, SITES, Update

W, H = 6, 24


def frozen():
    up = nn.Linear(W, H, bias=False).requires_grad_(False)
    down = nn.Linear(H, W, bias=False).requires_grad_(False)
    return up, down


def perturb(update):
    with torch.no_grad():
        for name, p in update.named_parameters():
            if name.split(".")[-1] in ("bu", "bd", "du", "dd"):
                p.normal_(std=0.2)


def reference(bank, router, z, up, down, first):
    """Explicit per-token full matrices, in FP64, only for this tiny case."""
    x = first.flatten(0, 1).double()
    logits = (x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()) @ router.double()
    ids = logits.argsort(descending=True)[:, :2]
    gates = logits.gather(1, ids).softmax(-1)
    hist = torch.bincount(ids.flatten(), minlength=router.shape[-1])
    balance = router.shape[-1] * (logits.softmax(-1).mean(0) * hist / ids.numel()).sum()
    rows = []
    for token, indices, weights in zip(z.flatten(0, 1).double(), ids, gates):
        parts = []
        for i, weight in zip(indices, weights):
            u = up.weight.T.double() + bank.au[i].double() @ bank.bu[i].double()
            d = down.weight.T.double() + bank.ad[i].double() @ bank.bd[i].double()
            parts.append(weight * ((token @ u).relu().square() @ d))
        rows.append(sum(parts))
    return torch.stack(rows).view_as(z), balance


class TestUpdate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        generator = torch.random.fork_rng(devices=[])
        generator.__enter__()
        self.addCleanup(generator.__exit__, None, None, None)
        torch.manual_seed(5)
        self.up, self.down = frozen()
        self.z = torch.randn(2, 4, W)

    def test_pilot_capacities(self):
        # mode: distinct banks, distinct routers, experts per bank, rank
        allocation = {
            "static": (4, 0, 1, 8),
            "separate": (4, 4, 16, 4),
            "more": (4, 4, 32, 2),
            "shared": (1, 1, 16, 4),
            "pass_router": (1, 4, 16, 4),
            "replay": (1, 1, 16, 4),
            "pool": (1, 1, 64, 4),
        }
        self.assertEqual(set(allocation), set(PILOT))
        self.assertEqual(len(SITES), 10)
        for mode, (banks, routers, e, r) in allocation.items():
            update = Update(mode, W, H)
            n = sum(p.numel() for p in update.parameters())
            self.assertEqual(n, 10 * e * (banks * 2 * r * (W + H) + routers * W))
            self.assertEqual(len(update.banks), 10 * banks)
            self.assertEqual(len(update.routers), 10 * routers)

    def test_zero_parity_and_first_gradient(self):
        for dtype in (torch.float32, torch.bfloat16):
            z = self.z.to(dtype)
            up, down = self.up.to(dtype), self.down.to(dtype)
            expected = down(up(z).relu().square())
            for mode in MODES:
                with self.subTest(mode=mode, dtype=dtype):
                    update = Update(mode, W, H, rank=2)
                    actual = update(37, 1, z, up, down)
                    self.assertEqual(actual.dtype, dtype)
                    self.assertTrue(torch.equal(expected, actual))
                    actual.float().square().mean().backward()
                    self.assertTrue(
                        all(p.dtype == torch.float32 for p in update.parameters())
                    )
                    self.assertTrue(
                        any(
                            p.grad is not None and p.grad.abs().sum() > 0
                            for p in update.parameters()
                        )
                    )
                    self.assertIsNone(up.weight.grad)
                    self.assertIsNone(down.weight.grad)

    def test_routed_paths_and_replay_gradients(self):
        for mode in ("shared", "replay"):
            update = Update(mode, W, H, rank=2)
            perturb(update)
            z = self.z.requires_grad_()
            later = torch.randn_like(z, requires_grad=True)
            update(16, 1, z, self.up, self.down)
            result = update(16, 2, later, self.up, self.down)
            bank, router = update.banks["p16"], update.routers["p16"]
            _, first_penalty = reference(bank, router, z, self.up, self.down, z)
            expected, second_penalty = reference(
                bank,
                router,
                later,
                self.up,
                self.down,
                z if mode == "replay" else later,
            )
            target = (first_penalty + second_penalty) / 2
            torch.testing.assert_close(result, expected.float(), atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(update.balance(), target.float())
            inputs = [z, later, router, *bank.parameters()]
            actual = torch.autograd.grad(
                result.square().mean() + update.balance(), inputs
            )
            ref = torch.autograd.grad(expected.square().mean() + target, inputs)
            for a, b in zip(actual, ref):
                self.assertGreater(a.norm().item(), 0)
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)
            rows = update.stats()
            json.dumps(rows, allow_nan=False)
            self.assertEqual(len(rows), 2)
            self.assertEqual(sum(rows[-1]["counts"]), 16)
            if mode == "replay":
                self.assertEqual(rows[-1]["fraction_retained"], 1)
                self.assertEqual(len(update._penalties), 1)
            update.reset()
            self.assertEqual(update.stats(), [])
            self.assertEqual(update.balance().item(), 0)
            if mode == "replay":
                with self.assertRaises(ValueError):
                    update(16, 2, z, self.up, self.down)

    def test_single_site(self):
        base = self.down(self.up(self.z).relu().square())
        for mode in SINGLE:
            update = Update(mode, W, H, rank=2, site=14)
            n = sum(p.numel() for p in update.parameters())
            self.assertEqual(n, 2 * W * H if mode == "dense" else 4 * (W + H))
            perturb(update)
            self.assertTrue(
                torch.equal(base, update(37, 1, self.z, self.up, self.down))
            )
            u, d = self.up.weight.clone(), self.down.weight.clone()
            if mode in ("rank", "hybrid"):
                u = u + update.bu @ update.au
                d = d + update.bd @ update.ad
            if mode == "dense":
                u += update.du
                d += update.dd
            if mode in ("sparse", "hybrid"):
                ids = update.channels
                self.assertEqual(ids.unique().numel(), 10 if mode == "sparse" else 5)
                u[ids] += update.du
                d[:, ids] += update.dd
            expected = (self.z @ u.T).relu().square() @ d.T
            result = update(14, 0, self.z, self.up, self.down)
            self.assertFalse(torch.equal(base, result))
            torch.testing.assert_close(result, expected)
            self.assertEqual(update.balance().item(), 0)
            result.square().mean().backward()
            for p in update.parameters():
                self.assertGreater(p.grad.norm().item(), 0)

    def test_non_reentrant_checkpoint(self):
        for mode in ("shared", "separate", "static", "hybrid"):
            update = Update(mode, W, H, rank=2)
            perturb(update)

            def run(recompute, update=update):
                z = self.z.clone()
                update.reset()
                for cycle in (1, 2, 3, 4):
                    args = 37, cycle, z, self.up, self.down
                    change = (
                        checkpoint(update, *args, use_reentrant=False)
                        if recompute
                        else update(*args)
                    )
                    z = z + change * 0.1
                loss = z.square().mean() + 0.01 * update.balance()
                grads = torch.autograd.grad(
                    loss, tuple(update.parameters()), allow_unused=True
                )
                return loss, grads, update.stats()

            base, expected, stats = run(False)
            actual, grads, observed = run(True)
            torch.testing.assert_close(actual, base)
            torch.testing.assert_close(grads, expected)
            self.assertEqual(stats, observed)

    def test_first_step_calibration(self):
        for mode in SINGLE:
            update = Update(mode, W, H, rank=2)
            out = update(37, 1, self.z, self.up, self.down)
            out.square().mean().backward()
            torch.nn.utils.clip_grad_norm_(update.parameters(), 1)
            rate = update.calibrated_lr()
            torch.optim.AdamW(update.parameters(), lr=rate, weight_decay=0.1).step()
            with torch.no_grad():
                u, d = update.effective(self.up, self.down)
                du = u - self.up.weight
                dd = d - self.down.weight
                rms = ((du.square().mean() + dd.square().mean()) / 2).sqrt()
                self.assertAlmostEqual(rms.item(), 1e-5, delta=5e-8)

    def test_seeding_and_validation(self):
        rng = torch.get_rng_state()
        a = Update("shared", W, H)
        b = Update("replay", W, H)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        torch.testing.assert_close(a.state_dict(), b.state_dict())
        with self.assertRaises(ValueError):
            Update("bad", W, H)
        with self.assertRaises(ValueError):
            Update("sparse", W, H, rank=5)
        with self.assertRaises(ValueError):
            a(16, 0, self.z, self.up, self.down)


if __name__ == "__main__":
    unittest.main()
