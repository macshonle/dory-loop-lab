"""CPU integration checks for the training controls in the second review."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from torch.nn import functional as F

from looplab import train
from looplab.backbone import Dory
from looplab.updates import Update


class RecipeTrainTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.rows = torch.tensor([[7, 3, 2, 1, 5, 9, 8], [1, 8, 4, 9, 6, 2, 5]])

    def fit(self, name, steps, *flags):
        args = train.parse(
            ["--tiny", "--out", str(self.root / name), "--steps", str(steps), *flags]
        )
        with redirect_stdout(io.StringIO()):
            return train.run(args)

    def state(self, name):
        return torch.load(
            self.root / name / "last.pt", map_location="cpu", weights_only=True
        )

    @torch.no_grad()
    def test_zero_update_parity_uses_intended_history(self):
        model = Dory.tiny()
        seen = []
        hook = model.register_forward_hook(
            lambda _, args, out: seen.append((args[0], out))
        )
        self.addCleanup(hook.remove)
        # Include the storage-matched static rank and all three router objectives.
        recipes = [
            ("static", 64, "loss", True),
            ("separate", 4, "loss", True),
            ("separate", 4, "none", False),
            ("separate", 4, "bias", True),
        ]
        for bos in (False, True):
            ids = self.rows[:, :-1]
            if bos:
                ids = F.pad(ids, (1, 0), value=1)
            expected = model(ids)
            for mode, rank, balance, scale in recipes:
                with self.subTest(bos=bos, mode=mode, balance=balance):
                    update = Update(
                        mode,
                        model.width,
                        model.hidden,
                        rank=rank,
                        balance_mode=balance,
                        rslora=scale,
                    )
                    seen.clear()
                    train.parity(model, update, self.rows, bos=bos)
                    self.assertEqual(len(seen), 2)
                    for inputs, logits in seen:
                        self.assertTrue(torch.equal(inputs, ids))
                        self.assertTrue(
                            torch.equal(
                                logits.view(torch.uint8), expected.view(torch.uint8)
                            )
                        )

    @torch.no_grad()
    def test_mask_only_changes_training_targets(self):
        model = Dory.tiny()
        update = Update("shared", model.width, model.hidden, balance_mode="bias")
        for bos in (False, True):
            # The first record token stays in context but is never a target.
            ids = self.rows[:, :-1]
            if bos:
                ids = F.pad(ids, (1, 0), value=1)
            logits = model(ids)[:, int(bos) :]
            gold = self.rows[:, 1:, None]
            expected = -logits.log_softmax(-1).gather(-1, gold).squeeze(-1)
            for skip in (0, 1, 4, 5):
                with self.subTest(bos=bos, mask_first=skip):
                    got = train.losses(
                        model, self.rows, update, bos=bos, mask_first=skip
                    )
                    torch.testing.assert_close(got, expected[:, skip:], atol=0, rtol=0)
            valid = train.validate(model, update, self.rows, 2, "cpu", bos=bos)
            self.assertTrue(update.training)
            self.assertEqual(valid["all"], expected.mean(1).tolist())
            self.assertEqual(valid["first4"], expected[:, :4].mean(1).tolist())
            self.assertEqual(valid["rest"], expected[:, 4:].mean(1).tolist())

    def test_learning_rate_endpoints_and_warmup(self):
        # One-based steps. Zero warmup uses the first step as the peak.
        cases = [
            ("constant", 0, [1, 1, 1]),
            ("constant", 2, [0.5, 1, 1]),
            ("cosine", 0, [1]),
            ("cosine", 0, [1, 0.8, 0.4, 0.2]),
            ("cosine", 2, [0.5, 1, 0.8, 0.4, 0.2]),
        ]
        for schedule, warmup, expected in cases:
            for step, value in enumerate(expected, 1):
                with self.subTest(schedule=schedule, warmup=warmup, step=step):
                    actual = train.lr_factor(step, len(expected), schedule, warmup, 0.2)
                    self.assertAlmostEqual(actual, value)

    def test_reject_unusable_recipes(self):
        cases = [
            ["--mode", "static", "--balance-mode", "bias"],
            ["--mode", "dense", "--rslora"],
            ["--mode", "sparse", "--lora-plus-ratio", "2"],
            ["--mode", "separate", "--mask-first", "6"],
            ["--mode", "separate", "--mask-first", "-1"],
            ["--mode", "separate", "--bias-step", "nan"],
            ["--mode", "separate", "--lora-plus-ratio", "0"],
            ["--mode", "separate", "--schedule", "cosine", "--schedule-steps", "1"],
            ["--mode", "separate", "--schedule", "cosine", "--warmup-steps", "2"],
            ["--mode", "separate", "--schedule", "cosine", "--min-lr-ratio", "1.1"],
        ]
        for flags in cases:
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.fit("invalid", 2, *flags)
            self.assertFalse((self.root / "invalid").exists())

    def test_b_multiplier_changes_only_b_on_first_step(self):
        flags = ["--mode", "shared", "--rslora", "--bos", "--valid-windows", "1"]
        self.fit("equal", 1, *flags)
        self.fit("plus", 1, *flags, "--lora-plus-ratio", "3")
        reference = self.state("equal")["update"]
        actual = self.state("plus")["update"]
        changed = set()
        for name, a in reference.items():
            suffix = name.rsplit(".", 1)[-1]
            if suffix in ("bu", "bd"):
                torch.testing.assert_close(actual[name], 3 * a, atol=1e-10, rtol=1e-6)
                if a.count_nonzero():
                    changed.add(suffix)
            else:
                self.assertTrue(torch.equal(actual[name], a), name)
        self.assertEqual(changed, {"bu", "bd"})

    def test_bias_checkpoint_cosine_resume(self):
        flags = [
            "--mode",
            "separate",
            "--bos",
            "--mask-first",
            "4",
            "--rslora",
            "--lora-plus-ratio",
            "3",
            "--balance-mode",
            "bias",
            "--bias-step",
            "0.015",
            "--schedule",
            "cosine",
            "--schedule-steps",
            "4",
            "--warmup-steps",
            "2",
            "--min-lr-ratio",
            "0.2",
            "--valid-windows",
            "1",
            "--eval-every",
            "2",
            "--checkpoint",
        ]
        first = self.fit("split", 2, *flags)
        config = first["config"]
        data = torch.randint(
            0, 128, (20, 7), generator=torch.Generator().manual_seed(77)
        )
        model = Dory.tiny()
        nll = train.losses(model, data[:1], bos=True, mask_first=4).mean()
        self.assertEqual(first["trace"][0]["nll"], nll.item())
        self.assertEqual(
            first["frozen"],
            train.validate(model, None, data[16:17], 1, "cpu", bos=True),
        )
        self.assertTrue(config["bos"] and config["rslora"])
        self.assertEqual(config["balance_mode"], "bias")
        self.assertEqual(config["mask_first"], 4)
        self.assertEqual(config["schedule_steps"], 4)
        self.assertEqual(config["lora_plus_ratio"], 3)
        self.assertEqual(config["bias_step"], 0.015)
        for key, new in [("--schedule-steps", "5"), ("--bias-step", "0.01")]:
            with (
                self.subTest(changed=key),
                self.assertRaisesRegex(ValueError, "changed"),
            ):
                self.fit("split", 4, *flags, "--resume", key, new)
        resumed = self.fit("split", 4, *flags, "--resume")
        full = self.fit("full", 4, *flags)
        self.assertEqual(full["valid"], resumed["valid"])
        self.assertEqual(full["curve"], resumed["curve"])
        self.assertEqual(resumed["targets"], 4 * 6)
        self.assertEqual(resumed["processed_tokens"], 4 * 7)
        self.assertEqual(resumed["supervised_targets"], 4 * 2)
        routes = resumed["routes_last_train_batch"]
        self.assertEqual(len(routes), 40)
        # All six history positions participate, including masked positions,
        # with two assignments per token. BOS must not count as a seventh.
        self.assertTrue(all(sum(row["counts"]) == 12 for row in routes))
        self.assertEqual(routes, full["routes_last_train_batch"])
        for point, factor in zip(resumed["trace"], [0.5, 1, 0.6, 0.2], strict=True):
            self.assertAlmostEqual(point["lr"], 1e-4 * factor, places=12)
            self.assertAlmostEqual(point["lr_b"], 3e-4 * factor, places=12)
        split_state, full_state = self.state("split"), self.state("full")
        for key in ("update", "optimizer"):
            torch.testing.assert_close(
                split_state[key], full_state[key], rtol=0, atol=0
            )
        offsets = [v for k, v in full_state["update"].items() if k.startswith("bias_")]
        self.assertEqual(len(offsets), 40)
        self.assertTrue(any(v.count_nonzero() for v in offsets))
