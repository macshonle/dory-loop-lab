"""Offline checks of Stage B4 validation reuse and long-window score receipts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from looplab import b4_measure as m


def validation(kl=.01):
    return dict(rows=78, targets=7068, kl=kl, ce=.7,
                calibration=dict(accuracy=.82, confidence=.89, ece=.07))


class MeasurementTests(unittest.TestCase):
    def test_only_solo_components_need_fresh_validation(self):
        joint, solo = validation(), validation(.03)
        with patch.object(m.ctx_pack, "load_pack", return_value=([], "rows", "audit")) as pack, \
                patch.object(m.b3_fit, "cache", return_value=([], "targets")) as cache, \
                patch.object(m.b3_fit, "validate", return_value=solo) as validate:
            self.assertEqual(m._validation("net", "both", joint), joint)
            pack.assert_not_called()
            self.assertEqual(m._validation("net", "component", None), solo)
            cache.assert_called_once_with("audit")
            validate.assert_called_once_with("net", "component", "rows", "targets")

    def test_long_receipt_bound_to_fit_and_component(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(m, "ROOT", root))
        self.enterContext(patch.object(m, "_panel", return_value=(None, {}, {})))
        identity = dict(name="low423_o", checkpoint="same", fingerprint="O")
        folder = root / identity["name"]
        folder.mkdir()
        losses = folder / "losses.npz"
        np.savez(losses, bare=np.ones((8, 2048)), bos=np.full((8, 2048), 2.))
        valid = validation()
        info = dict(identity=identity, valid=valid, losses=m.digest(losses),
                    prefix={k: dict(replayed=8) for k in m.MODES})
        m.write(folder / "run.json", info)
        m.write(folder / "done.json", {"run.json": m.digest(folder / "run.json")})
        with patch.object(m, "_inputs", return_value=({}, identity, None)):
            saved, result = m.measure("low423_o")
            self.assertEqual(saved, valid)
            self.assertTrue((result["bare"] == 1.).all())
            self.assertTrue((result["bos"] == 2.).all())
            with self.assertRaisesRegex(ValueError, "identity"):
                m._long(folder, dict(identity, fingerprint="S0"), None)
            with self.assertRaisesRegex(ValueError, "validation"):
                m._long(folder, identity, validation(.03))
            losses.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "losses"):
                m.measure("low423_o")
            (folder / "run.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "receipt"):
                m.measure("low423_o")

    def test_reject_invalid_scores_and_mismatched_archived_control(self):
        values = {k: np.ones((8, 2048)) for k in m.MODES}
        for v in (validation(float("nan")), dict(validation(), targets=7067)):
            with self.assertRaisesRegex(ValueError, "validation"):
                m._check(v, values)
        for bad in (np.zeros((8, 512)), np.zeros((7, 2048)), np.full((8, 2048), np.inf)):
            with self.assertRaisesRegex(ValueError, "losses"):
                m._check(validation(), dict(values, bos=bad))

        expected = dict(checkpoint="offset", valid=validation())
        prior = dict(cache=m.b3_fit.CACHE, panel={}, arms={"o": expected})
        with patch.object(m, "_panel", return_value=(None, {}, {"o": values})), \
                patch.object(m, "read", return_value=prior), \
                patch.object(m.b3_controls, "archived", return_value=(None, None, expected)), \
                patch.object(m.b3_controls, "check_valid") as check:
            valid, actual = m.measure("o421")
            self.assertEqual(valid, validation())
            self.assertIs(actual, values)
            check.assert_called_once_with("o", None, valid)
            prior["cache"] = "other"
            with self.assertRaisesRegex(ValueError, "B3 reference"):
                m.measure("o421")
