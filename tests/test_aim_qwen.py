"""CPU fixtures for persistent read offsets, including the incremental path."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from looplab import aim_qwen as a, aim_qwen_gate as gate
from looplab import qwen_decode, qwen_gdn, qwen_model as qm, qwen_train as qt
from looplab.ptc_data import Program
from looplab.ptc_parity import fingerprint


def config(kinds):
    return dict(num_hidden_layers=len(kinds), layer_types=kinds,
                linear_num_value_heads=32, linear_value_head_dim=128, linear_key_head_dim=128,
                hidden_size=4, intermediate_size=6)


def fixture():
    """One synthetic GDN block. Only the GDN heads have production dimensions."""
    net = object.__new__(a.Text)
    net.c = config(["linear_attention"])
    gen = torch.Generator().manual_seed(7)

    def weight(*shape):
        return torch.randn(shape, generator=gen) * 0.125

    net.embed, net.norm = weight(16, 4), weight(4)
    net.device, net.inv = torch.device("cpu"), torch.ones(32)
    net.layers = [{
        "input_layernorm.weight": weight(4),
        "post_attention_layernorm.weight": weight(4),
        "linear_attn.in_proj_qkv.weight": weight(8192, 4),
        "linear_attn.conv1d.weight": weight(8192, 1, 4),
        "linear_attn.in_proj_a.weight": weight(32, 4),
        "linear_attn.in_proj_b.weight": weight(32, 4),
        "linear_attn.in_proj_z.weight": weight(4096, 4),
        "linear_attn.dt_bias": weight(32),
        "linear_attn.A_log": weight(32),
        "linear_attn.norm.weight": weight(128),
        "linear_attn.out_proj.weight": weight(4, 4096),
        "mlp.gate_proj.weight": weight(6, 4),
        "mlp.up_proj.weight": weight(6, 4),
        "mlp.down_proj.weight": weight(4, 6),
    }]
    return net


def cached_cpu(q, k, v, decay, beta, initial, *, cache, lengths=None):
    # Single unpadded sequence, tracing the native prefill and per-token state.
    if lengths is not None and initial is not None:
        cache.copy_(initial)
    outputs = []
    for t in range(q.size(1)):
        key = k[:, t, :, None, :]
        cache.mul_(decay[:, t, :, None, None])
        error = v[:, t] - (cache * key).sum(-1)
        cache.add_(key * (error * beta[:, t, :, None]).unsqueeze(-1))
        outputs.append((cache * q[:, t, :, None, :]).sum(-1))
    return torch.stack(outputs, dim=1)


class OffsetTests(unittest.TestCase):
    def test_counts_and_lora_initialization(self):
        c = config((["linear_attention"] * 3 + ["full_attention"]) * 8)
        self.assertEqual(a.counts(dict(c, hidden_size=2560, intermediate_size=9216)),
                         {"offset": 12582912, "s0-offset": 25165824, "offset-D": 21626880})
        c = config(["linear_attention", "full_attention"])
        edit = a.Adapter(c, "offset-D", 421)
        self.assertEqual(list(edit.offsets), ["0"])
        self.assertEqual(edit.offsets["0"].dtype, torch.float32)
        self.assertFalse(edit.states)
        base = qm.Adapter(c, "D", 421)
        self.assertEqual(fingerprint(list(base.a.values())), fingerprint(list(edit.a.values())))
        self.assertEqual(fingerprint(list(base.b.values())), fingerprint(list(edit.b.values())))
        with self.assertRaises(ValueError):
            a.optimizer(edit, 1e-4)
        with self.assertRaises(ValueError):
            a.optimizer(edit, 1e-4, lr_s0=1e-5, lr_d=1e-4)

    def test_layout_and_derivatives(self):
        self.assertTrue(gate.layout("cpu")["exact"])
        self.assertLess(max(gate.finite_difference("cpu").values()), 1e-8)
        q = torch.arange(24.).reshape(2, 2, 2, 3)
        state = torch.arange(30.).reshape(2, 5, 3)
        expected = (q.unsqueeze(-2) * state).sum(-1)
        self.assertTrue(torch.equal(a.read_offset(q, state), expected))

    def test_offset_stays_visible_after_forgetting_s0(self):
        q = torch.ones((1, 3, 2, 128))
        x, rate = torch.zeros_like(q), torch.zeros_like(q[..., 0])
        initial = torch.eye(128).expand(2, -1, -1).clone()
        offset = initial * 2
        out = a.readout(q, x, x, rate, rate, initial, offset, False)
        self.assertTrue(torch.equal(out, q * (2 * 128**-0.5)))

    def test_frozen_identity_gradients_and_masked_step(self):
        model = fixture()
        row = Program("join", (1, 2, 3, 4), (0, 2), (2, 4))
        frozen, targets = qt.forward(model, None, row, False)
        self.assertEqual(targets.tolist(), [2, 4])
        for arm in a.ARMS:
            with self.subTest(arm=arm):
                edit = a.Adapter(model.c, arm, 421)
                rates = dict(lr_offset=1e-4)
                if edit.states:
                    rates["lr_s0"] = 1e-5
                if edit.a:
                    rates["lr_d"] = 3e-4
                opt = a.optimizer(edit, **rates)
                seen = [p for g in opt.param_groups for p in g["params"]]
                self.assertCountEqual(map(id, seen), map(id, edit.parameters()))
                rec = qt.step(model, edit, opt, row, "ptc", 1, 694, 1e-4, fast=False, audit=True)
                self.assertEqual(rec["logits"], fingerprint(frozen))
                self.assertEqual(rec["labels"], 2)
                for key, rate in rates.items():
                    self.assertEqual(rec[key], rate)
                self.assertTrue(edit.offsets["0"].grad.count_nonzero())
                self.assertFalse(torch.equal(qt.forward(model, edit, row, False)[0], frozen))

    @torch.no_grad()
    def test_cached_reads_never_write_offset_to_state(self):
        model = fixture()
        edit = a.Adapter(model.c, "s0-offset", 421)
        edit.offsets["0"].copy_(torch.eye(128) * 0.2)
        edit.states["0"].copy_(torch.eye(128) * 0.1)
        ids = torch.tensor([[1, 2, 3, 4]])
        expected = model.hidden(ids, edit, fast=False)
        cache = qwen_decode.Cache([[1, 2]], 4, "cpu")
        with patch.object(qwen_gdn, "scan", cached_cpu):
            output = [model.hidden(ids[:, :2], edit, cache=cache)]
            cache.prefill = False
            for t in range(2, 4):
                output.append(model.hidden(ids[:, t:t+1], edit, cache=cache))
                cache.cursor.add_(1)
        torch.testing.assert_close(torch.cat(output, 1), expected, rtol=1e-5, atol=1e-5)

    def test_reload_and_corruption(self):
        model = fixture()
        edit = a.Adapter(model.c, "offset", 421)
        c = dict(arm="offset", seed=421, task="curve", revision=qt.REV, source=a.source(),
                 deterministic=True, boundary=None, manifest=qt.manifest("curve"), budget=16000, steps=250)
        summary = dict(config=c, targets=16000, trace=[{"lr": 0}] * 250,
                       weights=fingerprint(list(edit.parameters())))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            state = dict(summary=summary, update=edit.state_dict())
            qt.train.persist(folder, state)
            loaded = a.load(model, folder / "last.pt")
            self.assertEqual(fingerprint(list(loaded.parameters())), summary["weights"])
            state["update"]["offsets.0"].fill_(1)
            qt.train.persist(folder, state)
            with self.assertRaisesRegex(ValueError, "weights changed"):
                a.load(model, folder / "last.pt")

    def test_bare_extension_preserves_entire_prefix(self):
        class Predictor:
            device = "cpu"

            def hidden(self, ids, edit):
                self.seen = ids
                return torch.zeros(1, ids.size(1), 2)

            def logits(self, h):
                return h + torch.tensor([0., 2.])

        model = Predictor()
        docs = np.zeros((1, 1025), dtype=np.int64)
        docs[0, 513:] = 1
        val, = a.extra_band(model, None, docs)
        self.assertEqual(model.seen.tolist(), docs[:, :-1].tolist())
        self.assertAlmostEqual(val, np.log1p(np.exp(-2)), places=6)
        with self.assertRaises(ValueError):
            a.extra_band(model, None, docs[:, :-1])
