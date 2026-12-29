"""Audit the budget-only intervention against independent PyTorch logits."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from looplab.ptc import aim_budget


def _oracle():
    """Run a synthetic Dory with K4 visits and a hook on the conditioner only."""
    from dataclasses import asdict

    import torch

    from looplab import backbone

    shape = backbone._Shape(96, 32, 64, 2, 1, 32, 1, 2, 64, 32, 8, 4)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(71)
        net = backbone.Dory(shape).float().eval()
    args = asdict(shape)
    args["layer_types"] = [backbone._KINDS[t] for t in backbone._LAYOUT]
    weights = {}
    for key, tensor in net.state_dict().items():
        if key.endswith("conv1d.weight"):
            tensor = tensor.transpose(1, 2)
        weights[key if key.startswith("lm_head.") else "model." + key] = tensor.numpy()
    ids = torch.tensor([[2, 31, 45, 17]])
    calls = []

    def remap(module, pair):
        calls.append(pair)
        cycle, _ = pair
        # PyTorch embeds cycle/passes and passes/4. Halving both arguments
        # leaves progress untouched. Physical passes are still four.
        return cycle / 2, 2

    with torch.inference_mode():
        outputs = {f"K{k}": net(ids, passes=k).numpy() for k in (2, 4)}
        handle = net.loop_conditioner.register_forward_pre_hook(remap)
        try:
            outputs["control"] = net(ids, passes=4).numpy()
        finally:
            handle.remove()
    if calls != [(1, 4), (2, 4), (3, 4), (4, 4)]:
        raise AssertionError("Unexpected physical schedule")
    return args, weights, ids.numpy(), outputs


class BudgetTest(unittest.TestCase):
    def test_all_conditioned_sites(self):
        args = SimpleNamespace(
            n_input_layers=14,
            n_recurrent_layers=24,
            num_hidden_layers=52,
            loop_conditioning_max_loops=4,
            recurrent_kv_cache_mode="per_loop",
        )
        model = SimpleNamespace(
            loop_conditioner=lambda p, b: (p, b),
            loop_seam=SimpleNamespace(vectors=lambda c, i: (c, i)),
            layers=[
                SimpleNamespace(
                    loop_conditioning=SimpleNamespace(vectors=lambda c, i=i: (i, c))
                )
                for i in range(52)
            ],
        )
        net = SimpleNamespace(args=args, model=model)
        rec, out, seam = aim_budget._vectors(net)
        self.assertEqual(len(rec), 4)
        self.assertEqual(len(seam), 4)
        for i, progress in enumerate((0.25, 0.5, 0.75, 1.0)):
            cond = (progress, 0.5)
            self.assertEqual(rec[i], {j: (j, cond) for j in range(14, 38)})
            self.assertEqual(seam[i], (cond, i))
        self.assertEqual(out, {j: (j, (1.0, 0.5)) for j in range(38, 52)})
        args.recurrent_kv_cache_mode = "last_loop"
        with self.assertRaises(ValueError):
            aim_budget._vectors(net)

    def test_oracle_changes_both_native_conditions(self):
        _, _, _, out = _oracle()
        for k in ("K2", "K4"):
            self.assertFalse(np.allclose(out[k], out["control"]))

    @unittest.skipUnless(os.getenv("DORY_TEST_METAL") == "1", "Mac Metal parity")
    def test_mlx_prefill_cached_step_and_restoration(self):
        shape, weights, ids, expected = _oracle()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "shape.json").write_text(json.dumps(shape))
            np.savez(root / "fixture.npz", ids=ids, **weights)
            subprocess.run(
                [
                    os.getenv("DORY_MLX_PYTHON", "../ouro/.venv/bin/python"),
                    "-B",
                    "-m",
                    "tests.test_aim_budget",
                    tmp,
                ],
                check=True,
            )
            with np.load(root / "output.npz") as actual:
                for name, logits in expected.items():
                    for mode in ("full", "cached"):
                        out = actual[f"{name}-{mode}"]
                        error = np.abs(out - logits).max()
                        print(f"{name} {mode} max absolute error {error:.7g}")
                        np.testing.assert_allclose(out, logits, atol=2e-4, rtol=2e-4)
                np.testing.assert_array_equal(actual["restored"], actual["K4-full"])


def _mlx(root):
    """Use the pinned model implementation with the oracle's synthetic weights."""
    import importlib.util

    import mlx.core as mx

    from looplab import pointers

    source = Path(os.getenv("DORY_MLX_DIR", "../dory2/bf16")) / "dory2.py"
    if pointers.digest(source) != pointers.MODEL_CODE:
        raise ValueError("MLX implementation mismatch")
    spec = importlib.util.spec_from_file_location("dory2", source)
    dory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dory)
    net = dory.Model(dory.ModelArgs(**json.loads((root / "shape.json").read_text())))
    with np.load(root / "fixture.npz") as data:
        ids = mx.array(data["ids"], dtype=mx.int32)
        net.load_weights([(k, mx.array(data[k])) for k in data if k != "ids"])
    net.eval()
    result = {}

    def collect(name, n):
        net.set_loops(n)
        cache = net.make_cache()
        result[f"{name}-full"] = np.asarray(net(ids))
        prefix = net(ids[:, :-1], cache=cache)
        last = net(ids[:, -1:], cache=cache)
        result[f"{name}-cached"] = np.asarray(mx.concatenate([prefix, last], axis=1))
        return len(cache)

    collect("K2", 2)
    count = collect("K4", 4)
    net.set_loops(2)
    table = net._vec.table
    with aim_budget.k4_budget2(net):
        if net.args.n_recurrent_loops != 4 or collect("control", 4) != count:
            raise AssertionError("K4 physical schedule changed")
    if net._vec.table is not table or net.args.n_recurrent_loops != 2:
        raise AssertionError("Context failed to restore native configuration")
    net.set_loops(4)
    result["restored"] = np.asarray(net(ids))
    np.savez(root / "output.npz", **result)


if __name__ == "__main__":
    import sys

    from looplab.ptc.greedy import exclusive

    with exclusive(Path("../atlas/.metal.lock")):
        _mlx(Path(sys.argv[1]))
