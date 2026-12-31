"""Round-trip SO exports and discriminate the two same-shaped state components."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.numpy import load_file

from looplab import b4_export as ex
from looplab.fetch import digest, SPEC


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(ex, "OUT", self.folder))
        self.update = {}
        for p in ex.aim_dory.SITES:
            self.update[f"initial_states.p{p}"] = torch.full(ex.b2b_export.SHAPE, float(p))
            self.update[f"offsets.{p}"] = torch.full(ex.b2b_export.SHAPE, float(-p))
        source = self.folder / "last.pt"
        source.write_bytes(b"fixture")
        saved = dict(update=self.update, summary=dict(config=dict(
            seed=422, rates=dict(offset=3e-6, s0=3e-5), revision=SPEC["revision"])))
        self.enterContext(patch.object(ex.b4_eval, "checkpoint", return_value=source))
        self.enterContext(patch.object(ex.b4_stage, "endpoint", return_value=({"checkpoint": digest(source)}, {})))
        self.enterContext(patch.object(ex.b4_fit, "saved", return_value=saved))

    def test_round_trip_and_stale_export(self):
        info = ex.export("low422")
        self.assertEqual(info, ex.export("low422"))
        for key in ("s0", "o"):
            path = ex.path(key)
            self.assertEqual(info[key]["sha256"], digest(path))
            self.assertEqual(info[key]["max_abs_diff"], 0.)
            x = load_file(path)
            self.assertEqual(len(x), 11)
            self.assertEqual(sum(a.size for a in x.values()), 2_162_688)
            self.assertEqual(x["p15"][0, 0, 0], 15 if key == "s0" else -15)
        ex.path("o").write_bytes(ex.path("s0").read_bytes())
        with self.assertRaises(ValueError):
            ex.export("low422")

    def test_reject_partial_foreign_or_invalid_parameters(self):
        with self.assertRaisesRegex(ValueError, "non-state"):
            ex.split(dict(self.update, d=torch.zeros(1)))
        self.update["offsets.15"][0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            ex.split(self.update)
        del self.update["offsets.15"]
        with self.assertRaises(ValueError):
            ex.split(self.update)
        with self.assertRaises(ValueError):
            ex.export("od422")
