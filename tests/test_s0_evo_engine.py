"""Fast CPU cache checks and opt-in actual pinned BF16 equality before evolution."""

import os
import unittest
from types import SimpleNamespace

import numpy as np

from looplab.s0_evo import engine as e


class CacheTest(unittest.TestCase):
    def test_four_visits_not_kv(self):
        layers = ["mlp"] * 52
        for p in e.S0_SITES:
            layers[p - 1] = "linear_attention"
        args = SimpleNamespace(
            n_recurrent_loops=4,
            n_input_layers=14,
            n_recurrent_layers=24,
            layer_types=layers,
            recurrent_kv_cache_mode="per_loop",
        )
        plan = {
            (p - 1, k): 4 * i + k + 1
            for i, p in enumerate(e.S0_SITES)
            for k in range(4)
        }
        slots = e.visits(SimpleNamespace(args=args, _cache_plan=lambda: (plan, 45)))
        cache = [[None, None] for i in range(45)]
        e.install(cache, slots, list(range(11)))
        self.assertEqual(cache[0], [None, None])
        self.assertTrue(all(c[0] is None for c in cache))
        self.assertEqual([c[1] for c in cache[1:]], [i // 4 for i in range(44)])
        with self.assertRaises(ValueError):
            e.install(cache, slots, list(range(11)))
        for i, c in enumerate(cache):
            c[1] = i
        self.assertEqual(e.final_visit(cache, slots), list(range(4, 45, 4)))

    @unittest.skipUnless(
        os.environ.get("S0_EVO_METAL") == "1", "requires pinned BF16 and MLX"
    )
    def test_dory_zero_state_and_cached_step(self):
        with e.locked():
            import mlx.core as mx

            model = e.Engine()
            seq = [
                model.encode(e.chat(x))
                for x in ("What is two plus two?", "Describe wind.")
            ]
            native, cache, _ = model.prefill(4, seq, share=False)
            zero = np.zeros((1, *e.SHAPE), dtype=np.float32)
            z, c = model.start(seq, zero)
            self.assertTrue(mx.array_equal(z, native).item())
            for a, b in zip(
                e.final_visit(c, model.slots),
                e.final_visit(cache, model.slots),
                strict=True,
            ):
                self.assertTrue(mx.array_equal(a, b).item())
            ids = mx.argmax(z, axis=-1)[:, None]

            def next_token(k):
                return model.head(model.net(ids, cache=k)[:, -1])

            self.assertTrue(mx.array_equal(next_token(cache), next_token(c)).item())
            b = model.snapshots(["Wind lifts a small blue kite."])
            self.assertEqual(b.shape, zero.shape)
            self.assertGreater(np.linalg.norm(b), 0)
            diff, _ = model.start(seq, b)
            self.assertFalse(mx.array_equal(diff, native).item())
            two, _ = model.start(seq, np.concatenate([zero, b]))
            self.assertTrue(
                mx.array_equal(two[0], native[0]).item()
                or mx.argmax(two[0]).item() == mx.argmax(native[0]).item()
            )
            self.assertTrue(mx.argmax(two[1]).item() == mx.argmax(diff[1]).item())
            row = seq[0]
            labels = [ids[0, 0].item()]
            loss = model.teacher([(row, labels)])[0]
            logits, _ = model.start([row])
            v = logits[0].astype(mx.float32)
            self.assertAlmostEqual(
                loss, (mx.logsumexp(v) - v[labels[0]]).item(), places=4
            )
