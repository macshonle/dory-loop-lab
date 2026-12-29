"""Offline A3 checks. No weights, cache kernel or host execution required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from looplab import aim_dory_eval as ev, ptc_decode as cache
from looplab.backbone import _rms


class CachedOffsetTests(unittest.TestCase):
    def test_offset_only_changes_readout(self):
        # Fake projections and a CPU write stub. The read must use the exact
        # repeated, normalized key-space q supplied to the recurrence.
        def fixed(values):
            return lambda x: x.new_tensor(values).expand(*x.shape[:2], -1)

        m = SimpleNamespace(
            hk=1, hv=2, dk=2, dv=2, v_proj=fixed([0] * 12), k_proj=fixed([0] * 6),
            q_proj=fixed([3, 4]), conv1d=lambda x: x[:, :, 3:],
            a_proj=fixed([1, 1]), dt_bias=torch.zeros(2), A_log=torch.zeros(2),
            b_proj=fixed([0] * 6), z_proj=fixed([1] * 4),
            norm=SimpleNamespace(weight=torch.ones(4)), out_proj=lambda x: x,
        )
        x = torch.zeros((1, 1, 4))
        c = cache._Cache([1], 3, x.device)
        offset = torch.tensor([[[1., 2.], [-3., 0.]], [[1., 4.], [2., 0.]]])
        module = cache._CachedGDP(m, c, offset)
        seen = []

        def kernel(*, grid, block, args, stream):
            q, state, out = args[0], args[5], args[6]
            seen.append(q.clone())
            state.add_(1)
            out.fill_(0.25)

        with patch.object(cache, "_kernel", return_value=kernel), patch("torch.cuda.current_stream"):
            for step in range(2):
                c.prefill = step == 0
                c.begin()
                got = module(x, initial=torch.ones_like(offset))
                self.assertTrue(c.slots[0][0].eq(2 + step).all())
                q = _rms(F.silu(torch.tensor([3., 4.])), 1e-6 / 2) / 2
                torch.testing.assert_close(seen[-1], q.expand(1, 1, 2, 2))
                raw = .25 + (offset * q).sum(-1).flatten()
                expected = _rms(raw * F.silu(torch.ones_like(raw)))
                torch.testing.assert_close(got.flatten(), expected)

    def test_missing_offset_site_rejected(self):
        net = SimpleNamespace(layers=[SimpleNamespace(kind="D", site=i) for i in (15, 17)])
        with self.assertRaisesRegex(ValueError, "offset per recurrent"):
            with cache._cached(net, None, {"15": torch.zeros(1)}):
                self.fail("invalid offset mapping installed")


class ProgramChecks(unittest.TestCase):
    def test_batched_prompt_and_depth_selection(self):
        raw = {"baseline": ([("store-0", 4, 256, ["x", "y"])], 16)}
        with patch.object(ev.b4, "design", return_value=(raw, {})):
            k1, _ = ev.design([], 1)
            k4, _ = ev.design([], 4)
            self.assertEqual(k1["baseline"], ([("store-0", 1, 256, ["x", "y"])], 16))
            self.assertEqual(k4, raw)
            with self.assertRaises(ValueError):
                ev.design([], 2)
        with self.assertRaises(ValueError):
            ev.checkpoint(None, "frozen", 1)
        with self.assertRaises(ValueError):
            ev.checkpoint(Path("other/last.pt"), "frozen", 4)

    def test_matching_checkpoint(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            cfg = dict(passes=1, budget=64000, task="ptc")
            (p / "summary.json").write_text(json.dumps({"config": cfg}))
            self.assertEqual(ev.checkpoint(p / "last.pt", None, 1), p / "last.pt")
            with self.assertRaises(ValueError):
                ev.checkpoint(p / "last.pt", None, 4)

    def test_order_conjunction_and_fault_flags(self):
        row = dict(id="x", hop=3, family="join", equals_sites=1,
                   equals_fault_normal=True, equals_fault_reversed=False)
        for order, bucket in zip(ev.b4.ORDERS, ("runtime_or_budget", "pass"), strict=True):
            row[order] = dict(bucket=bucket, stop="eos", trial={"score": {"grounded": True}})
        result = ev.flags("logic", [row])[0]
        self.assertFalse(result["passed"])
        self.assertEqual(result["equals_sites"], 1)
        self.assertTrue(result["equals_fault_normal"])
        self.assertTrue(result["grounded_reversed"])

    def test_archives_ignore_only_latency_or_unscored_formats(self):
        p = dict(family="store", k=4, shot=0, bucket="pass", stop="eos",
                 script_sha256="x", world="edited")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            old = [dict(p, k=2), dict(p, latency_s=100.)]
            (folder / "trials.jsonl").write_bytes(b"".join(map(ev._bytes, old)))
            ev.check_archive("baseline", folder, [p])
            bad = dict(p, bucket="wrong_answer", script_sha256="y")
            with self.assertRaises(ValueError):
                ev.check_archive("baseline", folder, [bad])
            flags = ev.flags("baseline", [bad], [p])[0]
            self.assertFalse(flags["passed"])
            self.assertTrue(flags["spacing_passed"])
            self.assertTrue(flags["spacing_edited"])
            self.assertEqual(flags["world"], "edited")
