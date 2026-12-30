"""Offline parity checks for the optional batch-one CUDA GDP kernels."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.checkpoint import checkpoint

from looplab import check_gdp, train
from looplab.backbone import _GDP, Dory, _Shape
from looplab.gdp_cuda import fused, recurrence
from looplab.train import parse
from looplab.train_gdp import backend, check_args
from looplab.updates import Update


def reference(q, k, v, decay, beta):
    """Literal recurrence from _GDP.forward, before rounding back to BF16."""
    batch, length, heads, dk = q.shape
    state = q.new_zeros((batch, heads, v.size(-1), dk))
    outputs = []
    for t in range(length):
        state = state * decay[:, t, :, None, None]
        for step in range(3):
            key = k[:, t, step, :, None, :]
            residual = v[:, t, step] - (state * key).sum(-1)
            state = state + (residual * beta[:, t, step]).unsqueeze(-1) * key
        outputs.append((state * q[:, t, :, None, :]).sum(-1))
    return torch.stack(outputs, dim=1)


def small_mixer():
    shape = _Shape(hidden_size=128, linear_num_key_heads=2, linear_num_value_heads=4)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(421)
        return _GDP(shape).requires_grad_(False).eval()


class GDPGuards(unittest.TestCase):
    def test_saved_fit_ignores_only_throughput_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, fast = Path(tmp) / "ref", Path(tmp) / "fast"
            ref.mkdir()
            fast.mkdir()
            hw = {"name": "fixture", "torch": "test", "cuda_build": "test"}
            summary = {
                "hardware": hw, "peak_bytes": 10, "seconds": 2.0, "targets_per_second": 32.0,
                "supervised_targets": 60, "supervised_targets_per_second": 30.0,
                "trace": [{"seconds": 2.0, "nll": 2.5}],
            }
            state = {"summary": summary, "update": {"weight": torch.ones(1)}}
            train.persist(ref, state)
            hw["gdp_cuda"] = backend()
            summary.update(
                seconds=1.0, targets_per_second=64.0, supervised_targets_per_second=60.0,
                trace=[{"seconds": 1.0, "nll": 2.5}],
            )
            train.persist(fast, state)
            check_gdp.compare_saved(ref, fast)

            # An older summary may lack this optional timing field.
            del summary["supervised_targets_per_second"]
            # The JSON and checkpoint must still agree within each run.
            (fast / "summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "saved state and summary disagree"):
                check_gdp.compare_saved(ref, fast)
            train.persist(fast, state)
            check_gdp.compare_saved(ref, fast)
            for key, value in (
                ("supervised_targets", 59),
                ("trace", [{"seconds": 1.0, "nll": 2.4}]),
            ):
                with self.subTest(field=key), patch.dict(summary, {key: value}):
                    train.persist(fast, state)
                    with self.assertRaisesRegex(ValueError, key):
                        check_gdp.compare_saved(ref, fast)
            state["update"]["weight"].zero_()
            train.persist(fast, state)
            with self.assertRaisesRegex(ValueError, "weight differs in bits"):
                check_gdp.compare_saved(ref, fast)

    def test_bos_window_dispatch_limit(self):
        # Exercise the actual shape guard and launch arguments without a GPU.
        with FakeTensorMode(), patch("looplab.gdp_cuda._launch") as launch:
            for t in (64, 65, 66):
                tensors = [torch.empty(*s, device="cuda") for s in (
                    (1, t, 4, 64), (1, t, 3, 4, 64), (1, t, 3, 4, 32),
                    (1, t, 4), (1, t, 3, 4, 1),
                )]
                with self.subTest(length=t):
                    if t == 66:
                        with self.assertRaisesRegex(ValueError, "65"):
                            recurrence(*tensors)
                    else:
                        self.assertEqual(recurrence(*tensors).shape, (1, t, 4, 32))
                        self.assertEqual(launch.call_args.args[-2], t)
            self.assertEqual(launch.call_count, 2)

    def test_bos_parity_step_preserves_targets_and_router_counts(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = Dory.tiny()
        row = torch.arange(2, 67).unsqueeze(0)
        update = Update("shared", model.width, model.hidden)
        optimizer = torch.optim.AdamW(update.parameters(), lr=1e-4)
        with patch("torch.cuda.synchronize"):
            logits, loss, _, _, routes, _ = check_gdp.step(
                model, update, optimizer, row, fast=False, bos=True
            )
        self.assertEqual(logits.size(1), 65)
        expected = torch.nn.functional.cross_entropy(
            logits[0, 1:], row[0, 1:], reduction="none"
        ).mean()
        self.assertEqual(loss, expected.item())
        self.assertTrue(routes)
        self.assertTrue(all(sum(r["counts"]) == 2 * 64 for r in routes))

    def test_run_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = parse([
                "--data", "data/curve-v1", "--mode", "pool",
                "--checkpoint", "--out", tmp,
            ])
            check_args(args)
            args.batch = 2
            with self.assertRaisesRegex(ValueError, "batch-one"):
                check_args(args)
            args.batch = 1
            args.resume = True
            meta = {"hardware": {"gdp_cuda": backend()}}
            for valid in (True, False):
                if not valid:
                    meta["hardware"]["gdp_cuda"]["source"]["gdp.cu"] = "changed"
                (Path(tmp) / "summary.json").write_text(json.dumps(meta))
                torch.save({"summary": meta}, Path(tmp) / "last.pt")
                if valid:
                    check_args(args)
                else:
                    with self.assertRaisesRegex(ValueError, "GDP backend"):
                        check_args(args)

    def test_cpu_rejected(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            recurrence(
                torch.zeros(1, 2, 4, 64),
                torch.zeros(1, 2, 3, 4, 64),
                torch.zeros(1, 2, 3, 4, 32),
                torch.ones(1, 2, 4),
                torch.ones(1, 2, 3, 4, 1),
            )

    def test_unsupported_head_size(self):
        mixer = _GDP(_Shape(hidden_size=8, linear_key_head_dim=4))
        block = SimpleNamespace(mixer=mixer)
        with self.assertRaises(ValueError), fused(SimpleNamespace(layers=[block])):
            self.fail("Incompatible GDP head size accepted")
        self.assertIs(block.mixer, mixer)

    def test_restore_on_exception(self):
        mixer = small_mixer()
        block = SimpleNamespace(mixer=mixer)
        model = SimpleNamespace(layers=[block])
        with self.assertRaisesRegex(RuntimeError, "aborted"), fused(model):
            self.assertIsNot(block.mixer, mixer)
            raise RuntimeError("aborted")
        self.assertIs(block.mixer, mixer)


@unittest.skipUnless(
    callable(getattr(torch.cuda, "_compile_kernel", None))
    and torch.version.cuda is not None
    and torch.cuda.is_available(),
    "Requires a CUDA device and torch.cuda._compile_kernel",
)
class GDPCudaTest(unittest.TestCase):
    def test_invalid_cuda_shapes(self):
        q, k, v, d, b = [
            torch.empty(*s, device="cuda") for s in (
                (1, 1, 4, 64), (1, 1, 3, 4, 64), (1, 1, 3, 4, 32),
                (1, 1, 4), (1, 1, 3, 4, 1),
            )
        ]
        for bad in ((q, k, v, d, b.half()), (q, k[:, :, :2], v, d, b),
                    (q, k, v[..., :31], d, b), (q, k, v, d.cpu(), b)):
            with self.assertRaisesRegex(ValueError, "FP32"):
                recurrence(*bad)

    def assert_bits(self, expected, actual, label):
        self.assertEqual(expected.shape, actual.shape, label)
        self.assertEqual(expected.dtype, actual.dtype, label)
        self.assertTrue(torch.isfinite(expected).all().item(), label)
        self.assertTrue(
            torch.equal(
                expected.detach().contiguous().view(torch.uint8),
                actual.detach().contiguous().view(torch.uint8),
            ),
            label,
        )

    def test_recurrence_and_all_input_gradients(self):
        rng = torch.Generator(device="cuda").manual_seed(421)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", generator=rng)

        # Revisit a shape with new data to catch stale outputs or state.
        for t, h in ((1, 4), (7, 4), (7, 4), (8, 96), (64, 96), (65, 96)):
            with self.subTest(length=t, heads=h):
                inputs = (
                    rand(1, t, h, 64) / 64,
                    rand(1, t, 3, h, 64) / 8,
                    rand(1, t, 3, h, 32),
                    rand(1, t, h).sigmoid(),
                    rand(1, t, 3, h, 1).sigmoid(),
                )
                if t == 8:
                    inputs[-1].zero_()
                    inputs[0][:, 0].fill_(-1.0)
                for x in inputs:
                    x.requires_grad_()
                dy = rand(1, t, h, 64)[..., ::2]
                y = reference(*inputs)
                grads = torch.autograd.grad(y, inputs, dy)
                with torch.no_grad():
                    self.assert_bits(y, recurrence(*inputs), "inference")
                out = recurrence(*inputs)
                self.assert_bits(y, out, "training")
                actual = torch.autograd.grad(out, inputs, dy)
                names = ("dq", "dk", "dv", "ddecay", "dbeta")
                for name, ref, got in zip(names, grads, actual, strict=True):
                    self.assert_bits(ref, got, name)

    def test_checkpointed_mixer(self):
        def run(block, inputs, dy):
            x = inputs.detach().requires_grad_()
            first = checkpoint(block.mixer, x, use_reentrant=False)
            out = checkpoint(block.mixer, x + first, use_reentrant=False)
            (dx,) = torch.autograd.grad(out, x, dy)
            return out, dx

        rng = torch.Generator(device="cuda").manual_seed(422)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                    self.skipTest("Requires BF16 support")
                mixer = small_mixer().to(device="cuda", dtype=dtype)
                block = SimpleNamespace(mixer=mixer)
                model = SimpleNamespace(layers=[block])
                x, dy = torch.randn(2, 1, 8, 128, generator=rng, device="cuda").to(dtype)
                expected, grad = run(block, x, dy)
                self.assertTrue(grad.count_nonzero().item())
                with fused(model):
                    self.assertIsNot(block.mixer, mixer)
                    actual, dx = run(block, x, dy)
                self.assertIs(block.mixer, mixer)
                self.assert_bits(expected, actual, "checkpointed mixer output")
                self.assert_bits(grad, dx, "checkpointed mixer input gradient")
