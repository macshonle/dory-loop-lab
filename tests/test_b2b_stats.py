"""CPU fixtures for Stage B2b label alignment and document bootstrap."""

import json
from unittest import TestCase

import numpy as np

from looplab import b2b_stats as stats


def panel(n):
    return {arm: {mode: np.zeros((n, 2048)) for mode in ("bare", "bos")}
            for arm in ("frozen", "o", "s0", "snapshot", "b2o", "ce")}


class HorizonTests(TestCase):
    def test_every_label_once_and_first_four_in_full_mean_only(self):
        data = panel(1)
        x = data["ce"]["bos"][0]
        x[:4] = 1000
        for value, (first, last) in enumerate(((5, 64), (65, 128), (129, 256),
                                              (257, 512), (513, 1024), (1025, 2048)), 1):
            x[first-1:last] = value
        report = stats.analyze(data)
        values = report["arms"]["ce"]
        expected = {"5-64": 1, "65-128": 2, "129-256": 3, "257-512": 4,
                    "513-1024": 5, "1025-2048": 6, "1-2048": x.mean()}
        self.assertEqual(values["bos"].keys(), expected.keys())
        for band, mean in expected.items():
            point = dict(mean=mean, ci95=[mean, mean])
            self.assertEqual(values["bos"][band], dict(nll=point, delta=point))
            self.assertEqual(values["bare"][band]["nll"]["mean"], 0.)

    def test_resample_paired_documents_with_fixed_draws(self):
        n = 13
        data = panel(n)
        base = np.arange(1, n+1)**2
        # Common variation must cancel from matched differences. Within-document
        # variation must never become an independent bootstrap unit.
        effect = np.arange(n) % 5
        for arm, values in (("frozen", base), ("o", base + effect),
                            ("s0", base + 2), ("b2o", base + effect + 1)):
            data[arm]["bare"][:, 512:768] = values[:, None] * 2
        report = stats.analyze(data)
        self.assertEqual((report["documents"], report["draws"], report["seed"]), (n, 20000, 421))

        def expected(x):
            draws = np.random.default_rng(421).choice(x, size=(20000, n))
            lo, hi = np.percentile(draws.mean(axis=1), [2.5, 97.5])
            return dict(mean=x.mean(), ci95=[lo, hi])

        arm = report["arms"]["o"]["bare"]["513-1024"]
        self.assertEqual(arm["nll"], expected(base + effect))
        self.assertEqual(arm["delta"], expected(effect))
        pairs = report["contrasts"]
        self.assertEqual(set(pairs), {"o-s0", "o-b2o", "s0-snapshot"})
        self.assertEqual(pairs["o-s0"]["bare"]["513-1024"], expected(effect - 2))
        self.assertEqual(pairs["o-b2o"]["bare"]["513-1024"]["ci95"], [-1., -1.])
        self.assertEqual(pairs["s0-snapshot"]["bare"]["513-1024"], expected(base + 2))
        for pair in pairs.values():
            self.assertEqual(set(pair["bare"]), {"513-1024", "1025-2048"})
            self.assertEqual(pair["bare"]["1025-2048"]["mean"], 0.)

    def test_incomplete_or_corrupt_panels(self):
        data = panel(2)
        for x in (np.zeros((2, 2047)), np.zeros((2, 2049)), np.zeros((1, 2048)),
                  np.zeros(2048), np.zeros((2, 2048, 1))):
            data["o"]["bos"] = x
            with self.assertRaises(ValueError):
                stats.analyze(data)
        data["o"]["bos"] = np.zeros((2, 2048))
        for value in (np.nan, np.inf, -1.):
            data["o"]["bos"][0, 0] = value
            with self.assertRaisesRegex(ValueError, "finite"):
                stats.analyze(data)
        for damaged in (panel(0), {**panel(2), "o": {}}, {"frozen": panel(2)["frozen"]}):
            with self.assertRaises(ValueError):
                stats.analyze(damaged)

    def test_markdown_from_aggregates(self):
        data = panel(2)
        data["o"]["bos"] += .125
        values = stats.analyze(data)
        encoded = json.dumps(values, allow_nan=False, sort_keys=True)
        result = "\n\n".join(stats.tables(json.loads(encoded)))
        self.assertIn("20,000", result)
        self.assertIn("default_rng(421)", result)
        self.assertEqual(result.count("| 5–64 |"), 12)
        self.assertEqual(result.count("| 1–2048 |"), 12)
        self.assertEqual(result.count("| 1025–2048 |"), 15)
        self.assertIn("O KL 3e-6 vs O → D 1e-4 | 1025–2048 | +0.000000", result)
        self.assertIn("+0.125000 [+0.125000, +0.125000]", result)
