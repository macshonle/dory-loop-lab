"""Numerical boundary checks for the optional native MLX driver."""

import os
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.getenv("DORY_TEST_METAL") == "1", "Mac Metal test")
class TestMacHistory(unittest.TestCase):
    def test_loss_alignment_and_gradient(self):
        from looplab import mac_controls as mc

        mx = mc.mx
        seq = (mx.arange(130) % 7).reshape(2, 65)
        # Give the right class a margin equal to its one-based position.
        z = (mx.arange(7) == seq[:, 1:, None]) * mx.arange(1, 65)[None, :, None]
        z = z.astype(mx.float32)
        ref = mc.losses(z, seq, False)
        self.assertEqual(ref.shape, (2, 64))
        self.assertAlmostEqual(ref[0, 0].item(), 1.165422, places=5)
        for bos, mask in ((True, 0), (False, 4)):
            left = int(bos)
            ids = mc.inputs(seq, bos)
            self.assertTrue(mx.array_equal(ids[:, left:], seq[:, :-1]).item())
            if bos:
                self.assertTrue(mx.all(ids[:, 0] == 1).item())
            padded = mx.pad(z, [(0, 0), (left, 1 - left), (0, 0)])
            self.assertTrue(mx.array_equal(mc.losses(padded, seq, bos), ref).item())
            self.assertEqual(mc.inputs(seq, bos, True).shape, (2, 65))

            def logits(net, arm, params, tokens, training, bos, ids=ids):
                self.assertTrue(mx.array_equal(tokens, ids).item())
                return params, mx.array(0.0)

            with patch.object(mc, "forward", logits):
                (_, nll, _), g = mc.grad(
                    None, "D", padded[:, : ids.shape[1]], seq, bos, mask
                )
            self.assertAlmostEqual(nll.item(), ref[:, mask:].mean().item(), places=6)
            self.assertTrue(mx.all(g[:, : left + mask] == 0).item())
            self.assertGreater(mx.max(mx.abs(g[:, left + mask])).item(), 0)

    def test_bos_routes_without_changing_load(self):
        import mlx.core as mx

        from looplab import mac_adapters as ma

        x = mx.random.normal((8, 16), key=mx.random.key(113))
        router = mx.random.normal((16, 16), key=mx.random.key(115))
        marked = ma._route(x, router, 4, True)
        unmarked = ma._route(x, router, 4, False)
        filtered = ma._route(ma._without_bos(x, 4), router, 3, False)
        for i in (0, 1):
            self.assertTrue(mx.array_equal(marked[i], unmarked[i]).item())
        self.assertAlmostEqual(marked[2].item(), filtered[2].item(), places=5)
        self.assertNotAlmostEqual(marked[2].item(), unmarked[2].item(), places=5)
