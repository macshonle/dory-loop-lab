"""CPU fixtures for validation replay and prefill timing integrity."""

import json
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from looplab import qwen_score as score


class FakeText:
    device = "cpu"

    def __init__(self, restore=True):
        self.folded = False
        self.restore = restore
        self.calls = []

    def hidden(self, ids, edit):
        if torch.is_grad_enabled() or ids.dtype != torch.long:
            raise AssertionError("Expected integer inputs and disabled gradients")
        if not torch.all(ids[:, 0] == score.qwen_model.EOT):
            raise AssertionError("Missing boundary token")
        self.calls.append((self.folded, ids.size(1)))
        return ids.float().unsqueeze(-1) + int(self.folded)

    def logits(self, h):
        if h.shape != (1, 1):
            raise AssertionError("Prefill must project only the final state")
        return torch.cat((h, h + 1), -1)

    @contextmanager
    def merged(self, edit):
        self.folded = True
        try:
            yield None
        finally:
            if self.restore:
                self.folded = False


def prompts():
    result = {}
    for n in (65, 513):
        row = torch.arange(n).unsqueeze(0)
        result[str(n)] = score.qwen_train.prepare(row, "cpu")[0]
    return result


class ScoringTest(unittest.TestCase):
    def test_prefill_sync_warmups_and_merge(self):
        model = FakeText()
        edit = torch.nn.Module()
        edit.a = {"0_down_proj": True}
        with patch.object(torch.cuda, "synchronize") as sync:
            table = score.prefill(model, edit, prompts())
        self.assertEqual(sync.call_count, 4 * 22)
        self.assertFalse(model.folded)
        for n in (65, 513):
            self.assertEqual(model.calls.count((False, n)), 25)
            self.assertEqual(model.calls.count((True, n)), 24)
            row = table["merged"][str(n)]
            self.assertEqual(len(row["ms"]), 21)
            self.assertEqual(row["median_ms"], sorted(row["ms"])[10])
            self.assertTrue(row["same_top1"])
            self.assertEqual(row["max_abs"], 1)
        with patch.object(torch.cuda, "synchronize"):
            with self.assertRaisesRegex(ValueError, "Unmerged logits"):
                score.prefill(FakeText(restore=False), edit, prompts())

    def test_frozen_and_state_only_skip_merge(self):
        edit = torch.nn.Module()
        edit.a = {}
        with patch.object(torch.cuda, "synchronize"):
            for arm in (None, edit):
                self.assertEqual(set(score.prefill(FakeText(), arm, prompts())), {"unmerged"})

    def test_validation_replay_and_adapter_digest(self):
        edit = torch.nn.Linear(2, 2)
        weights = score.fingerprint(list(edit.parameters()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.pt"
            for task in ("long", "reset", "ptc"):
                meta = dict(config=dict(task=task), valid=dict(all=[0.25]), weights=weights)
                path.with_name("summary.json").write_text(json.dumps(meta), encoding="utf8")
                score._verify(path, edit, meta["valid"])
                if task == "ptc":
                    score._verify(path, edit, dict(all=[0.5]))  # cross-task evaluation
                else:
                    with self.assertRaisesRegex(ValueError, "validation replay"):
                        score._verify(path, edit, dict(all=[0.5]))
            with torch.no_grad():
                edit.weight.add_(1)
            with self.assertRaisesRegex(ValueError, "adapter"):
                score._verify(path, edit, meta["valid"])

    def test_retention_delta_uses_frozen_and_skips_timing(self):
        edit = torch.nn.Linear(2, 2)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out.json"
            checkpoint = Path(tmp) / "last.pt"
            checkpoint.write_bytes(b"fixture")
            summary = dict(config=dict(task="ptc"), weights=score.fingerprint(list(edit.parameters())))
            checkpoint.with_name("summary.json").write_text(json.dumps(summary), encoding="utf8")
            args = ["score", "--out", str(dest), "--no-timing", "--fit", "ptc", tmp]
            with (
                patch("sys.argv", args),
                patch("builtins.print"),
                patch.object(torch, "use_deterministic_algorithms") as deterministic,
                patch.object(score, "_validation", return_value=None) as panel,
                patch.object(score.qwen_model, "Text", return_value=FakeText()) as model,
                patch.object(score.qwen_train, "hardware", return_value={}),
                patch.object(score.qwen_train, "load", return_value=edit),
                patch.object(score.qwen_train, "validate", side_effect=[
                    {"all": [1., 2.]}, {"all": [2., 4.]},
                ]),
                patch.object(score, "prefill") as timing,
            ):
                score.main()
            deterministic.assert_called_once_with(True)
            panel.assert_called_once_with("long")
            model.assert_called_once()
            timing.assert_not_called()
            result = json.loads(dest.read_bytes())["results"]
            self.assertEqual(result["frozen"]["drift"]["all"], 0)
            self.assertEqual(result["ptc"]["drift"]["all"], 1.5)
            self.assertEqual(result["ptc"]["checkpoint"], score.digest(checkpoint))
