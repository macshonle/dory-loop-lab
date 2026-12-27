"""Optional Mac-only checks of BOS alignment and checkpoint injection."""

import os
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv("DORY_TEST_METAL") == "1", "Mac Metal test")
class DecayMetalTest(unittest.TestCase):
    def test_exact_targets_across_chunk_boundaries(self):
        import mlx.core as mx
        import numpy as np

        from looplab import decay

        for n in (256, 512):
            seq = mx.arange(2 * (n + 1)).reshape(2, -1) % 9
            logits = mx.random.normal((2, n + 1, 9), key=mx.random.key(n))

            def mock(ids, seq=seq, logits=logits):
                np.testing.assert_array_equal(np.array(ids[:, 0]), [1, 1])
                np.testing.assert_array_equal(
                    np.array(ids[:, 1:]), np.array(seq[:, :-1])
                )
                return logits

            ref = mx.logsumexp(logits[:, 1:], axis=-1) - mx.take_along_axis(
                logits[:, 1:], seq[:, 1:, None], axis=-1
            ).squeeze(-1)
            actual = decay.nll(mock, "frozen", {}, seq)
            np.testing.assert_allclose(actual, np.array(ref), atol=2e-6)

    @unittest.skipUnless(os.getenv("DORY_S0_ARCHIVE"), "Real checkpoint test")
    def test_native_k4_prefill_matches_adapter(self):
        from looplab import decay, pointers

        model = Path(os.environ["DORY_MLX_DIR"])
        archive = Path(os.environ["DORY_S0_ARCHIVE"])
        decay.verify(model)
        self.assertEqual(decay.digest(model / "dory2.py"), pointers.MODEL_CODE)
        net, _ = decay.load_model(model, trust_remote_code=True)
        net.eval()
        net.set_loops(4)
        mx = decay.mx
        mx.set_cache_limit(192 * 1024**2)
        ids = mx.array(decay.mc.data(Path("data/curve-v1"), "valid")[:2, :64])
        p = decay.archived(archive, "s0")
        cache = net.make_cache()
        pointers.seed_s0(net, cache, p, 2, broadcast_to=mx.broadcast_to)
        actual = net(ids, cache=cache)
        ref = decay.mc.forward(net, "s0", p, ids)[0]
        self.assertTrue(mx.array_equal(actual, ref).item())
        self.assertFalse(mx.array_equal(actual, net(ids)).item())
