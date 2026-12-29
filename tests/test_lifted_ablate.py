"""Sprint 07. Compare the native MLX forward with an independent CPU oracle."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from looplab.ptc import lifted_ablate as hooks


class ConditioningTest(unittest.TestCase):
    def test_vectors_on_every_visit_and_output(self):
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
        for variant, terminal in [("K4@2", 0.5), ("K2-as-K4-tail", 1.0)]:
            rec, out, seam = hooks._vectors(net, variant)
            first, second = (0.25, 1.0), (terminal, 1.0)
            self.assertEqual(seam, [(first, 0), (second, 1)])
            self.assertEqual(len(rec), 2)
            for visit, cond in zip(rec, [first, second], strict=True):
                self.assertEqual(visit, {i: (i, cond) for i in range(14, 38)})
            self.assertEqual(out, {i: (i, second) for i in range(38, 52)})
        with self.assertRaises(ValueError):
            hooks._vectors(net, "K2")
        args.recurrent_kv_cache_mode = "last_loop"
        with self.assertRaises(ValueError):
            hooks._vectors(net, "K4@2")

    def test_pytorch_two_visits(self):
        _, _, _, outputs = _oracle()
        for name in hooks.SCHEDULES:
            self.assertFalse(np.allclose(outputs[name], outputs["K2"]))
        self.assertFalse(np.allclose(outputs["K4@2"], outputs["K2-as-K4-tail"]))

    @unittest.skipUnless(os.getenv("DORY_TEST_METAL") == "1", "Mac Metal parity")
    def test_native_mlx_prefill_and_cached_step(self):
        shape, weights, ids, expected = _oracle()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "shape.json").write_text(json.dumps(shape))
            np.savez(root / "fixture.npz", ids=ids, **weights)
            # The CPU and MLX runtimes are in different Python environments.
            subprocess.run(
                [
                    os.getenv("DORY_MLX_PYTHON", "../ouro/.venv/bin/python"),
                    "-B",
                    "-m",
                    "tests.test_lifted_ablate",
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
                np.testing.assert_array_equal(actual["restored"], actual["K2-full"])


def _oracle():
    """Generate synthetic weights once and remap only PyTorch conditioner inputs."""
    from dataclasses import asdict

    import torch

    from looplab import backbone

    # Full layer layout with Metal-compatible attention and delta kernel widths.
    shape = backbone._Shape(96, 32, 64, 2, 1, 32, 1, 2, 64, 32, 8, 4)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(71)
        model = backbone.Dory(shape).float().eval()
    args = asdict(shape)
    args["layer_types"] = [backbone._KINDS[t] for t in backbone._LAYOUT]
    weights = {}
    for key, tensor in model.state_dict().items():
        if key.endswith("conv1d.weight"):
            tensor = tensor.transpose(1, 2)
        weights[key if key.startswith("lm_head.") else "model." + key] = tensor.numpy()
    ids = torch.tensor([[2, 31, 45, 17]])
    outputs = {"K2": model(ids, passes=2).numpy()}
    for variant, cycles in [("K4@2", (1, 2)), ("K2-as-K4-tail", (1, 4))]:
        calls = []

        def remap(module, pair, cycles=cycles, calls=calls):
            calls.append(pair)
            return cycles[pair[0] - 1], 4

        hook = model.loop_conditioner.register_forward_pre_hook(remap)
        try:
            outputs[variant] = model(ids, passes=2).numpy()
        finally:
            hook.remove()
        if calls != [(1, 2), (2, 2)]:
            raise AssertionError("Wrong physical visit schedule")
    return args, weights, ids.numpy(), outputs


def _mlx(root):
    """Load only the pinned implementation and synthetic parameters."""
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
    net.set_loops(2)
    count = len(net.make_cache())
    result = {}
    for name in ("K2", *hooks.SCHEDULES):
        if name != "K2":
            hooks.install(net, name)
        net.set_loops(2)
        cache = net.make_cache()
        if len(cache) != count:
            raise AssertionError("Changed physical cache count")
        result[f"{name}-full"] = np.asarray(net(ids))
        prefix = net(ids[:, :-1], cache=cache)
        last = net(ids[:, -1:], cache=cache)
        result[f"{name}-cached"] = np.asarray(mx.concatenate([prefix, last], axis=1))
    net.clear_loop_cache()
    result["restored"] = np.asarray(net(ids))
    np.savez(root / "output.npz", **result)


if __name__ == "__main__":
    import fcntl
    import sys

    with open("../atlas/.metal.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _mlx(Path(sys.argv[1]))
