"""Offline checks for independent depths, unchanged scoring and replay records."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from looplab import paper_depth as depth
from looplab import ptc_train, train
from looplab.ptc_data import Program


class ElasticDepthTests(unittest.TestCase):
    def setUp(self):
        self.model = depth.Dory.tiny()
        self.rows = torch.arange(3, 68).reshape(1, 65)

    def test_curve_each_budget_is_a_fresh_conditioned_execution(self):
        visits = []
        self.model.loop_conditioner.register_forward_pre_hook(
            lambda _, args: visits.append(args)
        )
        cfg = ptc_train.config("s0-D", 421, 64000)
        update = ptc_train.make_update(self.model, cfg).eval()
        with torch.no_grad():
            update.initial_states["p15"].fill_(0.125)
        for k in (1, 2, 3, 4):
            visits.clear()
            valid = depth.evaluate(self.model, update, "curve", self.rows, k)
            self.assertEqual(visits, [(i, k) for i in range(1, k + 1)])
            self.assertTrue(update._bos)
            self.assertEqual(set(valid), set(depth.BANDS))
        self.assertEqual(valid, train.validate(self.model, update, self.rows, 1, "cpu", bos=True))
        with self.assertRaises(ValueError):
            depth.evaluate(self.model, update, "curve", self.rows, 0)

    def test_curve_bos_position_bands(self):
        valid = depth.evaluate(self.model, None, "curve", self.rows, 2)
        ids = torch.tensor([[1, *range(3, 67)]])
        logits = self.model(ids, passes=2)[0, 1:]
        expected = F.cross_entropy(logits, self.rows[0, 1:], reduction="none")
        self.assertEqual(valid["all"], [expected.mean().item()])
        self.assertEqual(valid["first4"], [expected[:4].mean().item()])
        self.assertEqual(valid["rest"], [expected[4:].mean().item()])
        self.assertEqual(valid["last32"], [expected[32:].mean().item()])

    def test_ptc_only_active_labels_target_weighted(self):
        rows = [
            Program("docs", (1, 45, 46, 47), (2, 3), (47, 11)),
            Program("reach", (1, 94, 51), (2,), (11,)),
        ]
        valid = depth.evaluate(self.model, None, "ptc", rows, 3)
        first = self.model(torch.tensor([rows[0].ids]), passes=3)[0, 2:]
        second = self.model(torch.tensor([rows[1].ids]), passes=3)[0, 2:]
        ce = F.cross_entropy(
            torch.cat([first, second]), torch.tensor([47, 11, 11]), reduction="none"
        )
        self.assertEqual(valid["targets"], 3)
        self.assertAlmostEqual(valid["nll"], ce.double().mean().item(), places=5)
        self.assertAlmostEqual(valid["families"]["reach"]["nll"], ce[2].item(), places=5)
        self.assertEqual(depth.evaluate(self.model, None, "ptc", rows, 4),
                         ptc_train.validate(self.model, None, rows))

    def test_replay_checks_rows_even_if_means_are_unchanged(self):
        valid = {key: [1.0, 2.0] for key in depth.BANDS}
        self.assertTrue(depth.replay("curve", valid, valid)["exact"])
        changed = dict(valid, rest=[2.0, 1.0])
        record = depth.replay("curve", changed, valid)
        self.assertFalse(record["exact"])
        self.assertEqual(record["max_abs"], 0)
        self.assertEqual(record["row_max_abs"], 1)

    def test_ptc_replay_checks_families(self):
        valid = dict(nll=0.125, families={"join": {"nll": 0.125}})
        changed = dict(nll=0.125, families={"join": {"nll": 0.25}})
        record = depth.replay("ptc", changed, valid)
        self.assertFalse(record["exact"])
        self.assertEqual(record["abs_diff"], {"nll": 0, "join": 0.125})


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name) / "last.pt"

    def check(self, summary, task, manifest):
        self.dest.with_name("summary.json").write_text(json.dumps(summary), encoding="utf8")
        return depth.check_fit(self.dest, task, manifest)

    def test_curve_checkpoint_must_match_panel_recipe_and_sources(self):
        cfg = dict(
            mode="static", rank=8, attention_rank=8, s0=True, revision=depth.SPEC["revision"],
            data_sha256="fixture", tiny=False, passes=4, bos=True, mask_first=0,
            batch=1, length=64, valid_windows=128, schedule="cosine", schedule_steps=1000,
            warmup_steps=0, min_lr_ratio=0.0, checkpoint=True, rslora=False,
            balance_mode="none", lora_plus_ratio=1.0,
            source={name: depth.digest(Path(train.__file__).with_name(name))
                    for name in ("train.py", "updates.py", "backbone.py")},
        )
        summary = dict(
            config=cfg, targets=64000, supervised_targets=64000, step=1000,
            hardware={"gdp_cuda": depth.CURVE_BACKEND},
            valid={key: [0] * 128 for key in depth.BANDS},
        )
        self.assertEqual(self.check(summary, "curve", "fixture")[1], "s0-D")
        for change in (dict(bos=False), dict(rank=64), dict(source={}),
                       dict(length=32), dict(valid_windows=2), dict(data_sha256="mix")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check(dict(summary, config={**cfg, **change}), "curve", "fixture")
        with self.assertRaises(ValueError):
            self.check(dict(summary, hardware={"gdp_cuda": {}}), "curve", "fixture")

    def test_ptc_rejects_wrong_panel_and_short_fits(self):
        for budget in (64000, 16000):
            cfg = ptc_train.config("D", 421, budget)
            summary = dict(config=cfg, targets=budget, step=cfg["schedule_steps"],
                           hardware={"gdp_cuda": ptc_train.backend()},
                           valid=dict(rows=78, targets=7068))
            key = cfg["data_sha256"]
            if budget == 64000:
                self.assertEqual(self.check(summary, "ptc", key)[1], "D")
            else:
                with self.assertRaises(ValueError):
                    self.check(summary, "ptc", key)
            with self.assertRaises(ValueError):
                self.check(summary, "curve", key)
