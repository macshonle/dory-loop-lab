"""Opt-in MLX tests with random tensors, no model weights or network access.

Set DORY_TEST_METAL=1 to exercise the Metal VJP. For full mixer parity,
also set DORY_MLX_DIR to the directory containing the pinned dory2.py.
"""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(os.getenv("DORY_TEST_METAL") == "1", "Mac Metal test")
class TestMacS0(unittest.TestCase):
    def setUp(self):
        from looplab import mac_s0

        self.impl = mac_s0
        mx = mac_s0.mx
        self.assertTrue(mx.metal.is_available() and mx.default_device() == mx.gpu)
        self.assertNotEqual(os.getenv("EARLY_DELTA_REFERENCE"), "1")

    def close(self, actual, expected, tol):
        mx = self.impl.mx
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        a, b = (x.astype(mx.float32) for x in (actual, expected))
        self.assertLess((mx.linalg.norm(a - b) / mx.linalg.norm(b)).item(), tol)

    def test_metal_vjp_nonzero_state_partial_chunk(self):
        mx = self.impl.mx
        for dtype in (mx.float32, mx.bfloat16):
            # Two key groups. Two full chunks and a final partial chunk.
            def rand(shape, seed):
                return mx.random.normal(shape, key=mx.random.key(seed))

            args = [
                (rand((2, 21, 2, 64), 1) / 8).astype(dtype),
                (rand((2, 21, 2, 64), 2) / 8).astype(dtype),
                rand((2, 21, 24, 32), 3).astype(dtype),
                mx.sigmoid(rand((2, 21, 24), 4)),
                mx.sigmoid(rand((2, 21, 24), 5)).astype(dtype),
                rand((2, 24, 32, 64), 6),
            ]
            dy = rand(args[2].shape, 7).astype(dtype)

            def reference(*args):
                return self.impl.gated_delta_ops(*args)[0]

            y, grad = mx.vjp(self.impl.gdp, args, [dy])
            ref, expected = mx.vjp(reference, args, [dy])
            self.assertGreater(mx.linalg.norm(grad[-1]).item(), 0)
            for a, b in zip(y + grad, ref + expected, strict=True):
                self.close(a, b, 4e-6 if dtype == mx.float32 else 0.01)

    @unittest.skipUnless(os.getenv("DORY_MLX_DIR"), "Requires verified MLX source")
    def test_shared_state_and_native_inference(self):
        from looplab.fetch import digest
        from looplab.pointers import MODEL_CODE

        mx, delta = self.impl.mx, self.impl.delta
        path = Path(os.environ["DORY_MLX_DIR"]) / "dory2.py"
        self.assertEqual(digest(path), MODEL_CODE)
        spec = importlib.util.spec_from_file_location("fixture_dory", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        mx.random.seed(313)
        args = module.ModelArgs(
            hidden_size=64,
            linear_num_key_heads=1,
            linear_num_value_heads=12,
            block_types=["linear_attention"] * 52,
        )
        mixer = module.GatedDeltaProduct(args)
        mixer.set_dtype(mx.bfloat16)
        mixer.eval()
        x = mx.random.normal((2, 7, 64)).astype(mx.bfloat16)
        state = mx.random.normal((12, 32, 64)) * 0.1
        for initial in (None, mx.zeros_like(state), state):
            actual = delta(mixer, x, initial)
            native = delta(mixer, x, initial, training=False)
            self.assertTrue(mx.array_equal(actual, native).item())
            if initial is not state:
                self.assertTrue(mx.array_equal(native, mixer(x)).item())
        self.assertFalse(mx.array_equal(delta(mixer, x, state), mixer(x)).item())

        def objective(s):
            return delta(mixer, x, s).astype(mx.float32).square().mean()

        actual = mx.grad(objective)(state)
        with patch.dict(os.environ, EARLY_DELTA_REFERENCE="1"):
            expected = mx.grad(objective)(state)
        self.assertGreater(mx.linalg.norm(actual).item(), 0)
        self.close(actual, expected, 0.03)
        with self.assertRaises(ValueError):
            delta(mixer, x, state.swapaxes(-2, -1))
