"""CPU checks for B4 SO component isolation and replay identity."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from looplab import aim_dory, b4_eval as ev, ctx_state, train
from looplab.backbone import Dory
from looplab.fetch import digest


class MultiseedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(ev, "ROOT", self.root))
        self.enterContext(patch.object(ev.b4_fit, "ROOT", self.root))
        self.net = Dory.tiny()
        # Tiny fixtures bypass the full-sized training trace but use the real
        # B4 checkpoint reader, including summary, precision and digest checks.
        self.check = self.enterContext(patch.object(ev.b4_fit, "check"))

    def save_tiny(self, name):
        arm, _, seed = ev.b4_fit.FITS[name]
        edit = aim_dory.make(self.net, arm, seed, 4)
        with torch.no_grad():
            for k, param in edit.named_parameters():
                param.fill_((seed - 420) * (.02 if k.startswith("offsets.") else -.03))
        path = ev.checkpoint(name)
        path.parent.mkdir(parents=True)
        summary = dict(config=dict(name=name, arm=arm, seed=seed),
                       weights=ev.fingerprint(list(edit.parameters())))
        train.persist(path.parent, dict(summary=summary, update=edit.state_dict()))
        folder = self.root / "eval" / name
        prov = folder / "provenance.json"
        ctx_state.write(prov, dict(decoder=dict(name=name), adapter=digest(path)))
        ctx_state.write(folder / "done.json", {prov.name: digest(prov)})
        return path

    @torch.no_grad()
    def predict(self, edit):
        edit.reset()
        with aim_dory.mixers(self.net, edit, fast=False):
            return self.net(torch.tensor([[1, 52, 7]]), passes=4, intervention=edit)

    def test_primary_and_lower_rates_retain_both_exact_surfaces(self):
        for fit in ("so421", "low422"):
            parent = self.save_tiny(fit)
            before = digest(parent)
            joint = ev.load(self.net, fit)
            full = self.predict(joint)
            pieces = {}
            for name in ev.halves(fit):
                self.assertEqual(ev.checkpoint(name), parent)
                solo = ev.load(self.net, name)
                self.assertFalse(solo.training or any(p.requires_grad for p in solo.parameters()))
                state = solo.state_dict()
                self.assertEqual(len(state), 11)
                prefix = "offsets." if name.endswith("_o") else "initial_states."
                self.assertTrue(all(k.startswith(prefix) for k in state))
                self.assertFalse(pieces.keys() & state.keys())
                pieces.update(state)
                reference = ev.load(self.net, fit)
                for k, tensor in reference.state_dict().items():
                    if k not in state:
                        tensor.zero_()
                out = self.predict(solo)
                self.assertTrue(torch.equal(out, self.predict(reference)))
                self.assertFalse(torch.equal(full, out))
            self.assertEqual(pieces.keys(), joint.state_dict().keys())
            for k, tensor in joint.state_dict().items():
                self.assertTrue(torch.equal(tensor, pieces[k]))
            self.assertEqual(digest(parent), before)

    def test_only_so_fits_have_halves(self):
        for seed in (421, 422, 423):
            for prefix in ("so", "low"):
                fit = f"{prefix}{seed}"
                self.assertEqual(ev.halves(fit), (fit + "_s0", fit + "_o"))
        for name in ("o422", "o423", "od422", "od423"):
            self.assertEqual(ev.halves(name), ())
            path = self.save_tiny(name)
            control = ev.load(self.net, name)
            info = ev._identity(name, path, control.state_dict())
            self.assertEqual(info["seed"], int(name[-3:]))
            self.assertEqual(info["component"], "joint" if name.startswith("od") else "offset")
            with self.assertRaisesRegex(ValueError, "endpoint"):
                ev.checkpoint(name + "_s0")

    def test_replay_rejects_swapped_tensors_seed_and_parent(self):
        name = "so423_s0"
        path = self.save_tiny("so423")
        identity = ev._identity(name, path, ev.load(self.net, name).state_dict())
        stamp = dict(passes=4, archive=None, adapter=digest(path),
                     decoder=dict(**identity, owner_example=False, deterministic=True,
                                  sources=ev._sources()))
        ctx_state.write(self.root / "eval" / name / "text.json", dict(**identity, checkpoint=digest(path)))
        self.check.reset_mock()
        ev.verify(name, stamp)
        self.check.assert_called_once_with(ctx_state.read(path.with_name("summary.json")), "so423")
        sibling = ev._identity("so423_o", path, ev.load(self.net, "so423_o").state_dict())
        for change in (dict(seed=422), dict(fingerprint=sibling["fingerprint"]), dict(component="offset")):
            with self.assertRaisesRegex(ValueError, "active checkpoint"):
                ev.verify(name, dict(stamp, decoder={**stamp["decoder"], **change}))
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "parent changed"):
            ev.checkpoint(name)
