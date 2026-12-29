"""Small tensor tests for the text-only Qwen port. No pretrained files needed."""

import unittest

import torch

from looplab import qwen_boundary, qwen_gdn, qwen_model as qm, qwen_train as qt
from looplab.qwen_decode import Cache
from looplab.ptc_data import Program


class Controls(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(
            num_hidden_layers=4, layer_types=["linear_attention"]*3 + ["full_attention"],
            hidden_size=12, intermediate_size=16, linear_num_value_heads=2,
            linear_key_head_dim=4, linear_value_head_dim=4,
        )

    def test_parameter_budget(self):
        small = qm.counts(self.cfg)
        self.assertEqual(small, {"s0": 96, "D": 2688, "s0-D": 2784})
        real = dict(self.cfg, num_hidden_layers=32, layer_types=self.cfg["layer_types"]*8,
                    hidden_size=2560, intermediate_size=9216, linear_num_value_heads=32,
                    linear_key_head_dim=128, linear_value_head_dim=128)
        self.assertEqual(qm.counts(real), {"s0": 12582912, "D": 9043968, "s0-D": 21626880})

    def test_identical_factors_and_zero_edits(self):
        joint = qm.Adapter(self.cfg, "s0-D", 421)
        d = qm.Adapter(self.cfg, "D", 421)
        self.assertEqual(len(joint.states), 3)
        self.assertEqual(len(joint.a), 12)
        self.assertTrue(all(t.count_nonzero() == 0 for t in joint.states.values()))
        for name in joint.a:
            self.assertTrue(torch.equal(d.a[name], joint.a[name]))
            x = torch.randn(2, joint.a[name].size(0))
            y = torch.randn(2, joint.b[name].size(1))
            self.assertTrue(torch.equal(joint.project(x, y, name), y))
            joint.project(x, y, name).sum().backward()
            self.assertGreater(joint.b[name].grad.abs().sum().item(), 0)
        other = qm.Adapter(self.cfg, "D", 422)
        self.assertFalse(torch.equal(d.a["0_up_proj"], other.a["0_up_proj"]))

    def test_merge_restores_even_on_error(self):
        net = object.__new__(qm.Text)
        net.c = self.cfg
        edit = qm.Adapter(self.cfg, "s0-D", 421)
        net.layers = [{} for _ in range(4)]
        with torch.no_grad():
            for key in edit.a:
                i, layer = key.split("_", 1)
                edit.b[key].fill_(0.03)
                net.layers[int(i)][f"mlp.{layer}.weight"] = (edit.a[key] @ edit.b[key]).T
            orig = net.layers[0]["mlp.up_proj.weight"]
            with self.assertRaisesRegex(RuntimeError, "stop"), net.merged(edit) as merged:
                self.assertIs(merged.states, edit.states)
                self.assertFalse(len(merged.a))
                self.assertTrue(torch.equal(net.layers[0]["mlp.up_proj.weight"], 2*orig))
                raise RuntimeError("stop")
            self.assertIs(net.layers[0]["mlp.up_proj.weight"], orig)

    def test_text_and_ptc_alignment(self):
        row = torch.tensor([[1, 8, 4, 9, 2]])
        x, idx, y = qt.prepare(row, "cpu")
        self.assertEqual(x.tolist(), [[qm.EOT, 1, 8, 4, 9]])
        self.assertTrue(torch.equal(x[:, idx], row[:, :-1]))
        self.assertTrue(torch.equal(y, row[0, 1:]))
        cuts = [qt.prepare(a, "cpu") for a in qt.partition(row, 2)]
        self.assertTrue(torch.equal(y, torch.cat([a[2] for a in cuts])))
        ptc = Program("join", (1, 7, 9, 8), (0, 3), (7, 13))
        ids, pos, labels = qt.prepare(ptc, "cpu")
        self.assertEqual(ids.tolist(), [[1, 7, 9, 8]])
        self.assertEqual(pos.tolist(), [0, 3])
        self.assertEqual(labels.tolist(), [7, 13])
        with self.assertRaises(ValueError):
            qt.data("curve", 1000000)

    def test_cache_positions_tail_and_padding(self):
        c = Cache([[1, 2, 3], [9]], 3, "cpu")
        x = torch.tensor([[[1], [2], [3]], [[9], [0], [0]]])
        c.convolution(0, x)
        self.assertEqual(c.tails[0].squeeze(-1).tolist(), [[1, 2, 3], [0, 0, 9]])
        c.prefill = False
        c.begin()
        self.assertEqual(c.positions().tolist(), [[3], [1]])
        self.assertEqual(c.mask[1].flatten().long().tolist(), [1, 0, 0, 1, 0, 0])
        c.convolution(0, torch.tensor([[[4]], [[7]]]))
        self.assertEqual(c.tails[0].squeeze(-1).tolist(), [[2, 3, 4], [0, 9, 7]])

    def test_bare_keeps_exactly_the_same_targets(self):
        class Next:
            device = "cpu"

            def hidden(self, ids, edit, *, fast=True, recompute=False):
                if not fast or recompute or torch.is_grad_enabled():
                    raise AssertionError("Expected inference-only validation")
                self.inputs = ids
                return ((ids + 1) % 3).unsqueeze(-1)

            def logits(self, h):
                return torch.nn.functional.one_hot(h.flatten(), 3).float() * 40

        for length in (64, 512):
            x = torch.arange(length+1)[None, :] % 3
            prefixed, bare = Next(), Next()
            expected = qt.validate(prefixed, None, x)
            self.assertEqual(qwen_boundary.bare(bare, None, x), expected)
            self.assertEqual(prefixed.inputs[0, 0].item(), qt.EOT)
            self.assertTrue(torch.equal(prefixed.inputs[:, 1:], bare.inputs))
            self.assertTrue(torch.equal(bare.inputs, x[:, :-1]))
            self.assertEqual(expected["all"], [0.0])

    def test_literal_scan_against_matrix_action(self):
        shape = (1, 4, 3, 4)
        q, k, v = (torch.randn(shape, dtype=torch.float64, requires_grad=True) for _ in range(3))
        beta, decay = (torch.rand(shape[:-1], dtype=torch.float64, requires_grad=True)
                       for _ in range(2))
        s = torch.randn(3, 4, 4, dtype=torch.float64, requires_grad=True)
        xs = q, k, v, decay, beta, s
        actual = qwen_gdn.reference(*xs)
        state = s.transpose(-1, -2)
        expected = []
        for i in range(4):
            key = k[:, i, :, None, :]
            state = state * decay[:, i, :, None, None]
            delta = (v[:, i, :, None, :] - key @ state) * beta[:, i, :, None, None]
            state = state + key.transpose(-1, -2) @ delta
            expected.append((q[:, i, :, None, :] @ state).squeeze(-2))
        target = torch.stack(expected, 1)
        torch.testing.assert_close(actual, target)
        for a, b in zip(torch.autograd.grad(actual.sum(), xs),
                        torch.autograd.grad(target.sum(), xs), strict=True):
            torch.testing.assert_close(a, b)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_recurrence_gradients_and_cache(self):
        rng = torch.Generator(device="cuda").manual_seed(421)
        def normal(*shape):
            return torch.randn(shape, generator=rng, device="cuda").requires_grad_()
        shape = (1, 65, 32, 128)
        xs = (*(normal(*shape)/12 for _ in range(3)),
              *(normal(*shape[:-1]).sigmoid() for _ in range(2)), normal(32, 128, 128))
        y = qwen_gdn.reference(*xs)
        z = qwen_gdn.scan(*xs)
        dy = normal(*shape)
        targets = (y, *torch.autograd.grad(y, xs, dy))
        results = (z, *torch.autograd.grad(z, xs, dy))
        for a, b in zip(targets, results, strict=True):
            self.assertTrue(torch.equal(a.contiguous().view(torch.uint8),
                                        b.contiguous().view(torch.uint8)))
        with torch.no_grad():
            state = torch.zeros_like(xs[-1]).unsqueeze(0)
            qwen_gdn.scan(*xs, cache=state, lengths=torch.tensor([64], device="cuda",
                                                                 dtype=torch.int32))
            end = qwen_gdn.scan(*(x[:, -1:] for x in xs[:-1]), cache=state)
            self.assertTrue(torch.equal(end, z[:, -1:]))
