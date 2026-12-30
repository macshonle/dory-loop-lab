"""CPU tests for B1 to MLX export. No trained weights or MLX runtime required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import load, save
import torch

from looplab import aim_dory, b2b_export as ex, ctx_state
from looplab.fetch import SPEC, digest
from looplab.pointers import S0_SITES
from looplab.ptc_parity import fingerprint


class ExportTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(ex, "OUT", root / "exports"))
        self.enterContext(patch.object(ctx_state, "ROOT", root / "b1"))

    def fit(self, name):
        arm = "offset" if name == "o" else "s0"
        config = dict(arm=arm, stage="B1", seed=421, passes=4,
                      source=aim_dory.source(), revision=SPEC["revision"])
        if name == "snapshot":
            config.update(loss="snapshot", visit=4, prefix_length=327)
        else:
            config.update(loss="kl", name=name, rates={arm: 3e-6 if name == "o" else 1e-4})
        prefix = "offsets." if name == "o" else "initial_states.p"
        x = np.arange(96 * 32 * 64, dtype=np.float32).reshape(96, 32, 64)
        update = {prefix + str(i): torch.from_numpy(x + i) for i in S0_SITES}
        summary = dict(config=config, weights=fingerprint(list(update.values())),
                       params=2_162_688, targets=0 if name == "snapshot" else 64000)
        p = ctx_state.ROOT / "fits" / name / "last.pt"
        ctx_state.write(p.with_name("summary.json"), summary)
        torch.save(dict(summary=summary, update=update), p)
        ctx_state.write(ctx_state.ROOT / "eval" / name / "summary.json", dict(adapter=digest(p)))
        return x

    def test_round_trip_all_three_exports(self):
        for name, stem in (("o", "o_kl_3e-6"), ("s0", "s0_kl_1e-4"), ("snapshot", "s0_snapshot")):
            with self.subTest(name=name):
                x = self.fit(name)
                result = ex.export(name)
                p = ex.OUT / (stem + ".safetensors")
                self.assertEqual(ctx_state.read(p.with_suffix(".json")), result)
                self.assertEqual(result["sha256"], digest(p))
                self.assertEqual(result["source_checkpoint"], ex.checkpoint(name).as_posix())
                self.assertEqual(result["source_sha256"], digest(ex.checkpoint(name)))
                self.assertTrue(result["b1_commit"].startswith("07256c1"))
                self.assertEqual(result["kind"], "s_offset" if name == "o" else "s0")
                self.assertEqual(result["max_abs_diff"], 0.0)
                states = load(p.read_bytes())
                self.assertEqual(set(states), {f"p{i}" for i in S0_SITES})
                self.assertEqual(sum(t.size for t in states.values()), 2_162_688)
                for i in S0_SITES:
                    np.testing.assert_array_equal(states[f"p{i}"], x + i, strict=True)

    def test_reject_wrong_sites_shape_precision_or_nonfinite_values(self):
        t = torch.from_numpy(np.zeros((96, 32, 64), dtype=np.float32))
        offset = {f"offsets.{i}": t for i in S0_SITES}
        for bad in (t.transpose(1, 2), t.half(), torch.full_like(t, float("inf"))):
            with self.assertRaisesRegex(ValueError, "Invalid B1 tensor"):
                ex.arrays("o", {**offset, "offsets.24": bad})
        with self.assertRaisesRegex(ValueError, "sites"):
            ex.arrays("s0", offset)
        del offset["offsets.38"]
        with self.assertRaisesRegex(ValueError, "sites"):
            ex.arrays("o", offset)

    def test_reverify_without_overwriting_changed_exports_or_sources(self):
        self.fit("o")
        meta = ex.export("o")
        self.assertEqual(ex.export("o"), meta)
        p = ex.path("o")
        p.with_suffix(".json").write_text(json.dumps(dict(meta, sha256="wrong")))
        with self.assertRaisesRegex(ValueError, "sidecar"):
            ex.export("o")
        states = load(p.read_bytes())
        states["p15"] = states["p17"]
        p.write_bytes(save(states))
        p.with_suffix(".json").write_text(json.dumps(dict(meta, sha256=digest(p))))
        with self.assertRaisesRegex(ValueError, "changed B1 tensors"):
            ex.verify("o")
        ex.checkpoint("o").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "evaluated adapter"):
            ex.export("o")
