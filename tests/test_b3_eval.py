"""CPU ablation tests on tiny K4 Dory, including binding to a selected extension."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from looplab import aim_dory, b3_eval as ev, ctx_state, train
from looplab.backbone import Dory
from looplab.fetch import digest


class B3EvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(ev, "ROOT", folder))
        self.net = Dory.tiny()
        selection = {}
        for family, name in (("od", "odlow"), ("j", "jhigh")):
            selection[family] = dict(name=name, retained=True, candidates={family: {}, name: {}})
            joint = aim_dory.make(self.net, ev.b3_fit.FITS[name][0], 421, 4)
            with torch.no_grad():
                for n, param in joint.named_parameters():
                    if aim_dory.component(n) != "d" or n.rsplit(".", 1)[1].startswith("b"):
                        param.fill_(.04)
            path = ev.checkpoint(name)
            path.parent.mkdir(parents=True)
            train.persist(path.parent, dict(summary=dict(name=name), update=joint.state_dict()))
            ctx_state.write(folder / "eval" / name / "summary.json", dict(adapter=digest(path)))
        ctx_state.write(folder / "selection.json", selection)
        self.enterContext(patch.object(ev.b3_fit, "load", self.read_tiny))

    @staticmethod
    def read_tiny(net, path):
        arm = ev.b3_fit.FITS[path.parent.name][0]
        edit = aim_dory.make(net, arm, 421, 4)
        edit.load_state_dict(torch.load(path, weights_only=True)["update"], strict=True)
        return edit.eval().requires_grad_(False)

    @torch.no_grad()
    def predict(self, edit):
        edit.reset()
        with aim_dory.mixers(self.net, edit, fast=False):
            return self.net(torch.tensor([[1, 52, 7]]), passes=4, intervention=edit)

    def test_each_half_matches_joint_with_other_surface_zeroed(self):
        for family, fit in (("od", "odlow"), ("j", "jhigh")):
            parent = ev.checkpoint(fit)
            before = digest(parent)
            joint = ev.load(self.net, fit)
            full = self.predict(joint)
            pieces = {}
            for suffix in ("state", "d"):
                name = family + "_" + suffix
                self.assertEqual(ev.checkpoint(name), parent)
                half = ev.load(self.net, name)
                self.assertFalse(half.training or any(p.requires_grad for p in half.parameters()))
                self.assertEqual(len(half.state_dict()), 11 if suffix == "state" else 256)
                self.assertFalse(pieces.keys() & half.state_dict().keys())
                pieces.update(half.state_dict())
                reference = ev.load(self.net, fit)
                for k, tensor in reference.state_dict().items():
                    if k not in half.state_dict():
                        tensor.zero_()
                solo = self.predict(half)
                self.assertTrue(torch.equal(solo, self.predict(reference)))
                self.assertFalse(torch.equal(solo, full))
            self.assertEqual(pieces.keys(), joint.state_dict().keys())
            for k, tensor in joint.state_dict().items():
                self.assertTrue(torch.equal(tensor, pieces[k]))
            self.assertEqual(digest(parent), before)

    def test_replay_rejects_substituted_solo_and_changed_parent(self):
        name = "od_state"
        path = ev.checkpoint(name)
        identity = ev._identity(name, path, ev.load(self.net, name).state_dict())
        stamp = dict(passes=4, archive=None, adapter=digest(path),
                     decoder=dict(**identity, owner_example=False, deterministic=True,
                                  sources=ev._sources()))
        text = ev.ROOT / "eval" / name / "text.json"
        ctx_state.write(text, dict(**identity, checkpoint=digest(path)))
        ev.verify(name, stamp)
        stamp["decoder"]["fingerprint"] = ev._identity(
            "od_d", path, ev.load(self.net, "od_d").state_dict())["fingerprint"]
        with self.assertRaisesRegex(ValueError, "active checkpoint"):
            ev.verify(name, stamp)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            ev.checkpoint(name)

    def test_reject_cross_family_or_missing_candidate(self):
        path = ev.ROOT / "selection.json"
        selection = ctx_state.read(path)
        for choice in (selection["j"], dict(name="odlow", candidates={"od": {}})):
            path.write_text(json.dumps(dict(od=choice)))
            with self.assertRaisesRegex(ValueError, "parent"):
                ev.checkpoint("od_d")
