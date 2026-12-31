"""Synthetic joint grades, intervention overlap, and selection receipt checks."""

import json
from unittest import TestCase
from unittest.mock import patch

from looplab import b3_eval, b3_fit, b3_stats as stats
from tests.test_b2_stats import fake


def choices():
    selection = {}
    for family, key in (("od", "offset"), ("j", "s0")):
        point = dict(rates={key: 3e-6 if family == "od" else 1e-4, "d": 1e-4}, kl=.002,
                     drift=dict(bare=0., bos=0.), a1=84, retained=True)
        selection[family] = dict(name=family, retained=True, candidates={family: point})
    return selection


class JointStatsTests(TestCase):
    def test_calibration_checks_component_not_just_parent(self):
        endpoints, files = {}, {}
        metric = dict(kl=b3_fit.FROZEN_KL, ce=.6, rows=78, targets=7068,
                      calibration=dict(accuracy=.85, confidence=.9, ece=.05))
        for group, names in (("controls", stats.CONTROLS), ("halves", b3_eval.HALVES)):
            receipt = dict(cache=b3_fit.CACHE, arms={})
            files[stats.B3 / f"{group}.json"] = receipt
            for name in names:
                info = dict(checkpoint=name.split("_")[0], component=b3_eval.HALVES.get(name),
                            fingerprint=name)
                endpoints[name] = info
                receipt["arms"][name] = dict(info, valid=metric)
        with patch.object(stats, "read", side_effect=files.__getitem__):
            self.assertEqual(set(stats.validation(endpoints)), set(endpoints))
            endpoints["j_d"]["fingerprint"] = "j_state"
            with self.assertRaisesRegex(ValueError, "adapters"):
                stats.validation(endpoints)
            endpoints["j_d"]["fingerprint"] = "j_d"
            metric["calibration"]["ece"] = float("nan")
            with self.assertRaisesRegex(ValueError, "metrics"):
                stats.validation(endpoints)

    def test_text_interaction_uses_same_documents_in_all_four_arms(self):
        def record(bare, bos):
            return dict(manifest="panel", text=dict(bare=[i+bare for i in range(32)],
                                                    bos=[i+bos for i in range(32)]))

        joint, state, d, frozen = record(2, 3), record(2, 2), record(2, 1), record(1, 1)
        result = stats.interaction(joint, state, d, frozen)
        self.assertEqual(result["bare"], dict(mean=-1., ci95=[-1., -1.]))
        self.assertEqual(result["bos"], dict(mean=1., ci95=[1., 1.]))
        with self.assertRaisesRegex(ValueError, "manifest"):
            stats.interaction(joint, state, dict(d, manifest="other"), frozen)

    def test_extension_coverage(self):
        ledger = choices()
        for family, extension in (("od", "odlow"), ("j", "jhigh")):
            ledger[family]["candidates"][extension] = {}
            ledger[family]["name"] = extension
        pairs = list(stats.contrasts(ledger))
        self.assertEqual(len(set(pairs)), len(pairs))
        for arm in ("od", "odlow", "j", "jhigh"):
            for control in ("frozen", "o", "s0", "b2o", "stack", "OD421", "J421", "ctx"):
                self.assertIn((arm, control), pairs)
        for pair in (("odlow", "jhigh"), ("odlow", "od"), ("jhigh", "j"), ("odlow", "od_d"),
                     ("odlow", "od_state"), ("jhigh", "j_state"), ("jhigh", "j_d"),
                     ("od_state", "o"), ("j_state", "s0"), ("od_d", "ctx"), ("j_d", "ctx")):
            self.assertIn(pair, pairs)
        self.assertNotIn(("od", "od_d"), pairs)

    def test_replay_and_frozen_gate(self):
        ledger = choices()
        files = {stats.B3 / "selection.json": ledger}
        cal = dict(accuracy=.85, confidence=.9, ece=.05)
        files[stats.ROOT / "b2/fits/ctx/summary.json"] = dict(
            config=dict(cache=b3_fit.CACHE), valid=dict(rows=78, targets=7068, calibration=dict(ctx=cal)))
        values = {"frozen": dict(kl=.14, ce=.68, calibration=cal)}
        for family in ledger:
            rates = ledger[family]["candidates"][family]["rates"]
            files[stats.B3 / "fits" / family / "summary.json"] = dict(
                config=dict(rates=rates), valid=dict(kl=.002))

        def fixture(name):
            failed = name in ("od_state", "od_d", "OD421")
            info, data = fake("ce" if failed else "other")
            parent = name.split("_")[0]
            info.update(parent=parent, checkpoint=parent)
            if name == "OD421":
                data["text"]["bare"] = [2.125] * 32
            return info, data

        with patch.object(stats, "validation", return_value=values), patch.object(
            stats, "endpoint", side_effect=fixture
        ), patch.object(
            stats, "read", side_effect=files.__getitem__
        ):
            report = stats.analyze()
            self.assertFalse(report["endpoints"]["OD421"]["retained"])
            pairs = report["pairs"]
            result = pairs["OD_KL vs Stage A OD421"]
            self.assertEqual(result["text"]["bare"]["ci95"], [-.125, -.125])
            for k in ("strict", "no_fault"):
                self.assertEqual(result[k]["item"], dict(n=40, wins=5, losses=0, ties=35, p=.0625))
                self.assertEqual(result[k]["family_hop"], dict(n=4, wins=1, losses=0, ties=3, p=1.))
            groups = report["overlap"]["od"]["strict"]
            self.assertEqual(groups["neither"], dict(n=5, passed=5))
            self.assertEqual(groups["both"], dict(n=35, passed=35))
            out = "\n\n".join(stats.tables(json.loads(json.dumps(report, allow_nan=False))))
            self.assertIn("OD_KL | Strict joins | 35/35 | — | — | 5/5", out)
            self.assertIn("OD_KL vs Stage A OD421 | 5/0 (0.0625)", out)
            self.assertIn("J_KL vs D from J_KL", out)
            self.assertIn("PTC by template", out)
            self.assertIn("85.000 | 90.000 | 5.000", out)
            self.assertNotIn("private", out)
            self.assertNotIn("property-", out)
            self.assertNotIn("runs/", out)

            endpoints = report["endpoints"]
            endpoints["od_d"]["parent"] = "odlow"
            with self.assertRaisesRegex(ValueError, "Ablation"):
                stats.verify_selection(ledger, endpoints)
            endpoints["od_d"]["parent"] = "od"
            endpoints["od"]["text"]["bare"]["mean"] = .0001
            with self.assertRaisesRegex(ValueError, "inputs"):
                stats.verify_selection(ledger, endpoints)
            endpoints["od"]["text"]["bare"]["mean"] = 0.
            files[stats.B3 / "fits/od/summary.json"]["valid"]["kl"] = .003
            with self.assertRaisesRegex(ValueError, "inputs"):
                stats.verify_selection(ledger, endpoints)

    def test_reject_mismatched_backend_or_documents(self):
        for mismatch in ("backend", "manifest"):
            def fixture(name):
                info, data = fake(name)
                if name == "j":
                    data[mismatch] = "changed"
                return info, data

            with self.subTest(mismatch=mismatch), patch.object(
                stats, "endpoint", side_effect=fixture
            ), patch.object(stats, "read", return_value=choices()):
                with self.assertRaisesRegex(ValueError, "backend|manifest"):
                    stats.analyze()
