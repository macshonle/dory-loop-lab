"""CPU checks for the learned GDP initial states in the MLX pointer runner."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save

from looplab import pointers


class TestPointerS0(unittest.TestCase):
    def test_runner_seeds_only_prefill_and_keeps_decode_state(self):
        # A single GDP layer and ndarray-backed stand-ins exercise the runner
        # without importing MLX or loading any model.
        class Net:
            args = SimpleNamespace(
                n_input_layers=0, n_recurrent_layers=1, layer_types=["linear_attention"]
            )

            def eval(self):
                pass

            def set_loops(self, k):
                self.args.n_recurrent_loops = k

            def _cache_plan(self):
                k = self.args.n_recurrent_loops
                return {(0, v): v for v in range(k)}, k

            def make_cache(self):
                return [Slot([None, None]) for _ in range(self.args.n_recurrent_loops)]

            def __call__(self, x, cache):
                seen.append((x.shape[1], [slot[1].item() for slot in cache]))
                for v, slot in enumerate(cache):
                    slot[1] = slot[1] + 1 + v
                return np.zeros((*x.shape, 3))

            def lm_head(self, h):
                return h

        class Slot(list):
            state = None

        seen = []
        mx = SimpleNamespace(
            array=np.array,
            broadcast_to=np.broadcast_to,
            float32=np.float32,
            argmax=np.argmax,
            eval=lambda *a: None,
            set_cache_limit=lambda n: None,
        )
        modules = {
            "mlx": SimpleNamespace(core=mx, nn=SimpleNamespace(Identity=lambda: None)),
            "mlx.core": mx,
            "mlx_lm.utils": SimpleNamespace(load_model=lambda *a, **kw: (Net(), None)),
        }
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(sys.modules, modules),
            patch.dict("os.environ"),
            patch("looplab.pointers.digest", return_value=pointers.MODEL_CODE),
        ):
            (Path(td) / "dory2.py").touch()
            run = pointers.mlx_runner(
                Path(td), eos=set(), max_tokens=2, s0={"p1": np.array([7])}
            )
            for k in (2, 4, 2):
                seen.clear()
                run(k, [[1, 2, 3]])
                self.assertEqual(seen, [(3, [7] * k), (1, list(range(8, 8 + k)))])

    def test_distinct_visits_and_untouched_flanks(self):
        # Include both GDP flanks, three attention sites, and all ten MLPs.
        layout = ["linear_attention"] * 52
        for p in (16, 18, 21, 23, 25, 28, 30, 32, 35, 37):
            layout[p - 1] = "mlp"
        for p in (20, 27, 34):
            layout[p - 1] = "full_attention"
        states = {f"p{p}": np.full((2, 3, 4), p, np.float32) for p in pointers.S0_SITES}
        for k in (2, 4):
            args = SimpleNamespace(
                n_input_layers=14,
                n_recurrent_layers=24,
                n_recurrent_loops=k,
                layer_types=layout,
            )
            visits = [
                (i, v)
                for i, kind in enumerate(layout)
                if kind != "mlp"
                for v in range(k if 14 <= i < 38 else 1)
            ]
            # A nonsequential mock plan catches hard-coded cache offsets.
            plan = {key: j for j, key in enumerate(reversed(visits))}
            net = SimpleNamespace(
                args=args, _cache_plan=lambda plan=plan: (plan, len(plan))
            )
            cache = [[None, None] for _ in plan]
            pointers.seed_s0(net, cache, states, 3, broadcast_to=np.broadcast_to)
            written = 0
            for (i, _), slot in plan.items():
                conv, state = cache[slot]
                self.assertIsNone(conv)
                if 14 <= i < 38 and layout[i] == "linear_attention":
                    self.assertEqual(state.shape, (3, 2, 3, 4))
                    np.testing.assert_array_equal(state, i + 1)
                    written += 1
                else:
                    self.assertIsNone(state)
            self.assertEqual(written, 11 * k)
            cache[plan[14, 0]][1] = np.zeros_like(cache[plan[14, 0]][1])
            np.testing.assert_array_equal(cache[plan[14, 1]][1], 15)
            np.testing.assert_array_equal(states["p15"], 15)
            with self.assertRaisesRegex(ValueError, "fresh"):
                pointers.seed_s0(net, cache, states, 3, broadcast_to=np.broadcast_to)

    def test_checked_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s0.safetensors"
            meta = path.with_suffix(".json")
            states = {
                f"p{p}": np.full((96, 32, 64), p, np.float32) for p in pointers.S0_SITES
            }

            def write():
                raw = save(states)
                path.write_bytes(raw)
                record = {
                    "sha": hashlib.sha256(raw).hexdigest(),
                    "signature": dict(pointers.S0_SIGNATURE),
                }
                meta.write_text(json.dumps(record))
                return record

            fit = write()
            sha, loaded = pointers.load_s0(path)
            self.assertEqual(sha, fit["sha"])
            np.testing.assert_array_equal(loaded["p38"], states["p38"])
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                pointers.load_s0(path)
            fit["signature"]["K"] = 2
            meta.write_text(json.dumps(fit))
            with self.assertRaisesRegex(ValueError, "signature"):
                pointers.load_s0(path)
            states["p38"] = states["p38"].reshape(96, 64, 32)
            write()
            with self.assertRaisesRegex(ValueError, "tensors"):
                pointers.load_s0(path)

    def test_s0_cannot_be_a_frozen_reference(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            obj = {"spec": {"s0": "fitted", "updates": None}, "rows": []}
            (folder / "k2.json").write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError, "frozen"):
                pointers.read_reference(folder, {})
