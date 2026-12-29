"""No model or archived data required for A4 sampling and pairing checks."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from looplab.ptc import aim_thinking as a


def panel():
    return [
        {
            "id": f"{family}-{i}",
            "family": family,
            "template": "logic/join" if family == "logic" else "catalog",
            "k4_thinking": family == "logic" and i < 9,
            "sampled": (family == "logic" and i in (0, 1, 2, 3, 4, 5, 9))
            or (family == "store" and i < 2),
        }
        for family in a.decode_panel.FAMILIES
        for i in range(10)
    ]


class ThinkingTests(unittest.TestCase):
    def test_dory_seed_and_cap(self):
        self.assertEqual((a.CAP, a.TOP_P, a.TEMP), (8192, 0.95, 1.0))
        prompt = a.decode_panel.thinking("question" + a.decode_panel.END)
        self.assertEqual(
            prompt,
            "question\n\n{reasoning effort: efficient}<|im_end|>\n<|im_start|>assistant\n<think>\n",
        )
        self.assertEqual(
            a.draw_seed([11]),
            int(a.greedy.fingerprint([50421, "thinking", [[11]]])[:8], 16),
        )
        self.assertNotEqual(a.draw_seed([11]), a.draw_seed([12]))
        a.guard(a.PEAK_LIMIT - 1)
        with self.assertRaises(MemoryError):
            a.guard(a.PEAK_LIMIT)

    def test_sampling_boundary_and_eos(self):
        # CPU fakes exercise the decoding loop without importing the MLX runtime.
        temp = []

        def top_p(logp, threshold):
            temp.append(threshold)
            np.testing.assert_allclose(np.exp(logp), [[0.25, 0.75]], rtol=1e-6)
            return logp

        logits = np.log(np.array([[0.25, 0.75]]))

        def sample(ids):
            draws = iter(ids)
            fake = SimpleNamespace(
                random=SimpleNamespace(
                    seed=lambda s: None,
                    categorical=lambda p, axis: np.array([next(draws)]),
                ),
                float32=np.float32,
                logsumexp=lambda z, axis, keepdims: np.log(
                    np.exp(z).sum(axis=axis, keepdims=keepdims)
                ),
                get_peak_memory=lambda: 1024,
                reset_peak_memory=lambda: None,
                clear_cache=lambda: None,
            )
            mods = {
                "mlx": SimpleNamespace(core=fake),
                "mlx.core": fake,
                "mlx_lm.sample_utils": SimpleNamespace(apply_top_p=top_p),
            }
            net = SimpleNamespace(
                encode=lambda p: [44],
                tok=SimpleNamespace(
                    decode=lambda tokens, skip_special_tokens: "".join(
                        {3: "hidden", 4: "</think>", 5: "return 1"}[t] for t in tokens
                    )
                ),
                prefill=lambda k, seq: (logits, None, 0),
                head=lambda x: logits,
                net=lambda x, cache: x,
                eos=(2, 11),
            )
            with patch.dict(sys.modules, mods), patch.object(a, "CAP", 4):
                return a.draw(net, "test")

        for eos in (2, 11):
            result = sample([3, 4, 5, eos])
            self.assertEqual(
                (result["text"], result["emitted"], result["stop"]),
                ("return 1", 4, "eos"),
            )
            self.assertNotIn("hidden", str(result))
            self.assertNotIn("tokens", result)
        capped = sample([3, 3, 4, 5])
        self.assertEqual((capped["stop"], capped["closed"]), ("cap", True))
        self.assertEqual(sample([3, 4, 4, 2])["text"], "")
        self.assertEqual(temp, [0.95] * 16)

    def test_resumable_singletons(self):
        items = [
            {"id": str(i), "prompt": str(i) + a.decode_panel.END} for i in range(3)
        ]
        gen = {
            "text": "return 1",
            "closed": True,
            "stop": "eos",
            "emitted": 3,
            "peak_bytes": 80,
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(a, "ROOT", Path(tmp)),
            patch.object(a, "draw", return_value={**gen, "wall_s": 1}) as draw,
        ):
            for r in items:
                r["family"] = "logic"
            rows = a.journal(items, "a", object())
            self.assertEqual(rows, a.journal(items, "a", object()))
            self.assertEqual(draw.call_count, 3)
            with self.assertRaises(ValueError):
                a.journal(items, "wrong")
            path = Path(tmp) / "item-01.json"
            bad = json.loads(path.read_text())
            bad["generation"]["stop"] = "cap"
            bad["hash"] = a.greedy.fingerprint(
                {k: v for k, v in bad.items() if k != "hash"}
            )
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                a.journal(items, "a")

    def test_qwen_exact_ranges(self):
        data = panel()
        # Of nine common join opportunities, six sampled winners overlap 1..4 of four.
        v = a.qwen_pairs(data, 8192)
        self.assertEqual([t[:2] for t in v["items"]], [(8, 3), (7, 2), (6, 1), (5, 0)])
        self.assertEqual(v["grouped"], (2, 0, 0.5))
        v = a.qwen_pairs(data, 32768)
        self.assertEqual([t[:2] for t in v["items"]], [(6, 3), (5, 2), (4, 1), (3, 0)])
        self.assertEqual(v["grouped"], (2, 0, 0.5))
        # A known flag map collapses the feasible range to one exact comparison.
        exact = a.qwen_pairs(data, 8192, [i in {0, 2, 3, 7} for i in range(10)])
        self.assertEqual(exact["items"], [(6, 1, a.confirm.exact(6, 1))])
        for bad in ([True] * 10, [1, 0] * 5, [False] * 6 + [True] * 4):
            with self.assertRaises(ValueError):
                a.qwen_pairs(data, 8192, bad)
        with self.assertRaises(ValueError):
            a.qwen_pairs(data[:-1], 8192)

    def test_qwen_pairing_saturated(self):
        data = panel()
        for r in data:
            r["sampled"] = r["k4_thinking"]
        self.assertEqual(a.qwen_pairs(data, 8192)["items"], [(5, 0, 0.0625)])
        self.assertEqual(a.qwen_pairs(data, 32768)["items"], [(4, 1, 0.375)])
        self.assertEqual(a.qwen_pairs(data, 32768)["grouped"], (1, 0, 1.0))

    def test_export_refuses_unsealed_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = {
                "family": "logic",
                "virtual": {"8192": {"passed": False}, "32768": {"passed": True}},
            }
            for i in (1, 2):
                (root / f"replay-{i}.json").write_text(json.dumps([row] * 10))
            with self.assertRaises(ValueError):
                a.export_flags(root)
            with patch.object(a, "GENERAL", a.digest(root / "replay-1.json")):
                self.assertEqual(
                    a.export_flags(root), {"8192": [False] * 10, "32768": [True] * 10}
                )
