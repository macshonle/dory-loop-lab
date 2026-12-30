"""CPU fixtures for the K4 D adapter and exact composition with either B1 S0."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from looplab import aim_dory, b2_adapter as b2, ctx_state
from looplab.backbone import Dory
from looplab.fetch import digest


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.net = Dory.tiny()
        self.x = torch.tensor([[1, 13, 22, 9]])
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(b2, "ROOT", folder / "b2"))
        self.enterContext(patch.object(ctx_state, "ROOT", folder / "b1"))

    @torch.no_grad()
    def predict(self, edit=None):
        if edit is not None:
            edit.reset()
        return self.net(self.x, passes=4, intervention=edit)

    def test_zero_D_is_exact_at_K4(self):
        d = b2.make(self.net)
        self.assertEqual((len(d.banks), len(d.attention), d.rank), (40, 12, 8))
        self.assertFalse(hasattr(d, "initial_states") or d.offsets)
        self.assertEqual(b2.fingerprint(self.predict(d)), b2.fingerprint(self.predict()))

    def fit(self):
        d = b2.make(self.net)
        with torch.no_grad():
            d.banks["p16_pass1"].bu.fill_(.07)
            d.attention["p20_pass2"]["v"].b.fill_(.15)
        b2.ROOT.mkdir()
        cache = b2.ROOT / "teacher.pt"
        cache.write_bytes(b"mock teacher")
        ctx_state.write(b2.ROOT / "cache.json", dict(sha256=digest(cache)))
        config = dict(name="o", rate=1e-4, teacher="o", loss="kl", cache=digest(cache),
                      steps=703, budget=64000)
        trace = [dict(labels=91)] * 702 + [dict(labels=118)]
        b2.save(self.net, "o", d, config, trace=trace, valid=dict(rows=78, targets=7068))
        return d

    def state(self, name):
        s0 = aim_dory.make(self.net, "s0", 421, 4)
        with torch.no_grad():
            for p in s0.parameters():
                p.fill_(.17 if name == "s0" else -.23)
        folder = ctx_state.ROOT / "fits" / name
        if name == "s0":
            config = dict(arm="s0", name=name, loss="kl", rates={"s0": 1e-4})
            ctx_state.save(folder, s0, config, 64000)
        else:
            config = dict(arm="s0", loss="snapshot", visit=4, prefix_length=327)
            ctx_state.save(folder, s0, config, 0)
        ctx_state.write(ctx_state.ROOT / "eval" / name / "summary.json",
                        dict(adapter=digest(folder / "last.pt")))
        return s0

    def test_both_stacks_preserve_D_and_S0_and_change_logits(self):
        d = self.fit()
        for name, parent in b2.STACKS.items():
            s0 = self.state(parent)
            composed = b2.stack(self.net, name, "o")
            self.assertFalse(any(p.requires_grad for p in composed.parameters()))
            self.assertFalse(composed.offsets)
            actual = composed.state_dict()
            for k, v in {**d.state_dict(), **s0.state_dict()}.items():
                self.assertTrue(torch.equal(actual[k], v))
            self.assertFalse(torch.equal(self.predict(composed), self.predict(d)))
            self.assertFalse(torch.equal(self.predict(composed), self.predict(s0)))
            self.assertEqual(ctx_state.read(b2.ROOT / "fits" / name / "summary.json")["targets"], 0)

    def test_reject_changed_parent_and_substitution(self):
        self.fit()
        self.state("s0")
        with self.assertRaisesRegex(ValueError, "trained from O"):
            b2.stack(self.net, "stack", "ctx")
        b2.stack(self.net, "stack", "o")
        folder = b2.ROOT / "fits/stack"
        path = folder / "last.pt"
        saved = torch.load(path, weights_only=True)
        saved["update"]["initial_states.p15"].zero_()
        saved["summary"]["weights"] = b2.fingerprint(list(saved["update"].values()))
        b2.train.persist(folder, saved)
        with self.assertRaisesRegex(ValueError, "frozen parents"):
            b2.load(self.net, path)
        (b2.ROOT / "teacher.pt").write_bytes(b"another teacher")
        with self.assertRaisesRegex(ValueError, "teacher cache"):
            b2.load(self.net, b2.ROOT / "fits/o/last.pt")
