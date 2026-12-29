"""CPU-only checks of Qwen's text boundary and component learning rates."""

import math
import unittest

import torch
from torch.nn import functional as F

from looplab import qwen_train as qt
from looplab.ptc_data import Program


def adapter(arm="s0-D"):
    config = dict(
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        hidden_size=2, intermediate_size=4, linear_num_value_heads=1,
        linear_key_head_dim=1, linear_value_head_dim=1,
    )
    return qt.Adapter(config, arm, 421)


class TinyText:
    """The leading EOT changes every prediction. All adapter tensors get gradients."""

    device = "cpu"

    def __init__(self):
        self.seen = []

    def hidden(self, ids, edit, *, fast=True, recompute=False):
        self.seen.append(ids.clone())
        z = ids.float() + (ids[:, :1] == qt.EOT).float()
        if edit is not None:
            z = z + 4 * sum(p.sum() for p in edit.states.values())
            z = z + 0.01 * sum(p.sum() for p in edit.a.values())
            z = z + sum(p.sum() for p in edit.b.values())
        return torch.stack((z, torch.zeros_like(z)), -1)

    def logits(self, hidden):
        return hidden


class FollowupTests(unittest.TestCase):
    def test_removing_eot_preserves_all_adjacent_pairs(self):
        for n in (64, 512):
            row = (torch.arange(n + 1) % 2)[None, :]
            ids, pos, labels = qt.prepare(row, "cpu")
            bare, idx, targets = qt.prepare(row, "cpu", no_eot_boundary=True)
            self.assertEqual(ids[0, 0].item(), qt.EOT)
            self.assertTrue(torch.equal(ids[:, pos], bare[:, idx]))
            self.assertTrue(torch.equal(bare, row[:, :-1]))
            self.assertTrue(torch.equal(targets, row[0, 1:]))
            self.assertTrue(torch.equal(labels, targets))
            model = TinyText()
            actual = qt.validate(model, None, row, no_eot_boundary=True)
            self.assertTrue(torch.equal(model.seen[0], bare))
            logits = torch.stack((bare[0].float(), torch.zeros(n)), -1)
            expected = F.cross_entropy(logits, targets, reduction="none")
            self.assertEqual(actual, qt.bands(expected[None, :]))
            self.assertNotEqual(actual["all"], qt.validate(model, None, row)["all"])

    def test_curve_step_without_eot_keeps_first_prediction(self):
        row = ((torch.arange(65) // 7) % 2)[None, :]
        model, edit = TinyText(), adapter()
        opt = qt.optimizer(edit, 1e-4)
        expected = qt.validate(model, edit, row, no_eot_boundary=True)
        rec = qt.step(model, edit, opt, row, "curve", 1, 1000, 1e-4, no_eot_boundary=True)
        self.assertEqual(rec["labels"], 64)
        self.assertTrue(torch.equal(model.seen[-1], row[:, :-1]))
        self.assertEqual(rec["nll"], expected["all"][0])

    def test_ptc_positions_remain_native(self):
        row = Program("join", (1, 3, 4, 5), (1, 3), (4, 8))
        for flag in (False, True):
            ids, positions, labels = qt.prepare(row, "cpu", no_eot_boundary=flag)
            self.assertEqual(ids.tolist(), [[1, 3, 4, 5]])
            self.assertEqual(positions.tolist(), [1, 3])
            self.assertEqual(labels.tolist(), [4, 8])

    def test_default_matches_original_adamw(self):
        for arm in ("s0", "D", "s0-D"):
            with self.subTest(arm=arm):
                edit = adapter(arm)
                opt = qt.optimizer(edit, 1e-4)
                original = qt.train.optimizer(edit, 1e-4, 1)
                self.assertEqual(opt.defaults, original.defaults)
                self.assertEqual(len(opt.param_groups), 1)
                self.assertNotIn("initial_lr", opt.param_groups[0])
                self.assertEqual(
                    list(map(id, opt.param_groups[0]["params"])), list(map(id, edit.parameters()))
                )

    def test_component_membership_and_fallback(self):
        for rates in (dict(lr_s0=3e-5), dict(lr_d=3e-4), dict(lr_s0=3e-5, lr_d=3e-4)):
            with self.subTest(rates=rates):
                edit = adapter()
                opt = qt.optimizer(edit, 1e-4, **rates)
                state_ids = set(map(id, edit.states.values()))
                lora_ids = set(map(id, edit.a.values())) | set(map(id, edit.b.values()))
                self.assertEqual(len(opt.param_groups), 2)
                groups = {frozenset(map(id, g["params"])): g for g in opt.param_groups}
                for params, name in ((state_ids, "lr_s0"), (lora_ids, "lr_d")):
                    group = groups[frozenset(params)]
                    self.assertEqual(group["initial_lr"], rates.get(name, 1e-4))
                    self.assertEqual(group["lr"], group["initial_lr"])

    def test_single_arm_has_only_its_own_group(self):
        for arm, name, peak in (("s0", "s0", 3e-5), ("D", "d", 3e-4)):
            edit = adapter(arm)
            opt = qt.optimizer(edit, 1e-4, lr_s0=3e-5, lr_d=3e-4)
            group, = opt.param_groups
            self.assertEqual((group["name"], group["lr"]), (name, peak))
            self.assertCountEqual(map(id, group["params"]), map(id, edit.parameters()))

    def test_cosine_scales_each_peak_and_clips_globally(self):
        row = torch.ones((1, 65), dtype=torch.long)
        model = TinyText()
        for rates in ({}, dict(lr_s0=3e-5, lr_d=3e-4)):
            edit = adapter()
            opt = qt.optimizer(edit, 1e-4, **rates)
            peaks = [g["lr"] for g in opt.param_groups]
            for i in range(1, 6):
                before = [p.detach().clone() for p in edit.parameters()]
                rec = qt.step(model, edit, opt, row, "curve", i, 5, 1e-4)
                self.assertEqual(model.seen[-1][0, 0].item(), qt.EOT)
                self.assertGreater(rec["norm"], 1.)
                grads = torch.cat([p.grad.flatten() for p in edit.parameters()])
                self.assertAlmostEqual(grads.norm().item(), 1., places=5)
                factor = (1 + math.cos(math.pi * (i - 1) / 4)) / 2
                for group, peak in zip(opt.param_groups, peaks, strict=True):
                    self.assertAlmostEqual(group["lr"], factor * peak, places=12)
                    key = "lr_" + group["name"] if rates else "lr"
                    self.assertEqual(rec[key], group["lr"])
                unchanged = all(torch.equal(x, p) for x, p in zip(before, edit.parameters()))
                self.assertEqual(unchanged, i == 5)
