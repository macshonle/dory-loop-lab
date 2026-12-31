"""Synthetic B4 repeated-item and document-resampling checks."""

import json
from unittest import TestCase

import numpy as np

from looplab import b4_stats as stats


def endpoint(name):
    # The unchosen SO pilot passes everything. Selected SO gains one item per seed.
    passed = {"so421": 40, "low421": 1, "low422": 2, "low423": 3}.get(name, 0)
    primary = {k: {i: i < passed for i in range(size)} for k, size in stats.SIZES.items()}
    info = {k: sum(v.values()) for k, v in primary.items()}
    short = np.arange(32) / 32
    if name == "low421":
        short += 1
    if name == "low423":
        short = 1 - short
    info.update(orders=dict(normal=passed, reversed=passed), joins=dict(strict=info["strict"]),
                equals=dict(fault_either=40-passed),
                text={m: dict(mean=float(short.mean()) - 31/64) for m in stats.MODES})
    return info, dict(backend="cpu", manifest="fixed", primary=primary,
                      text={m: 2 + short for m in stats.MODES})


def measure(name):
    losses = np.full((8, 2048), 2.)
    if name == "low423":
        losses[:, 1024:] += np.arange(8)[:, None] * 3
    return dict(kl=.2 if name == "frozen" else .1), dict(bare=losses, bos=losses + 1)


class RepeatedItemTests(TestCase):
    def test_nominal_pool_repeats_the_same_discordances(self):
        a = dict.fromkeys(range(40), True)
        b = {i: i >= 5 for i in reversed(range(40))}
        r = stats.compare([a]*3, [b]*3)
        self.assertEqual(r["421"], dict(n=40, wins=5, losses=0, ties=35, p=.0625))
        self.assertEqual(r["pooled"], dict(n=120, wins=15, losses=0, ties=105, p=2/2**15))
        self.assertEqual(r["shared"], r["421"])

    def test_shared_test_aligns_ids_and_discards_net_ties(self):
        a = [{1: False, 2: True}, {2: False, 1: True}, {1: True, 2: True}]
        b = [{2: False, 1: True}, {1: False, 2: True}, {2: True, 1: True}]
        r = stats.compare(a, b)
        self.assertEqual(r["pooled"]["wins"], 2)
        self.assertEqual(r["shared"], dict(n=2, wins=0, losses=0, ties=2, p=1.))
        a[1] = b[1] = {3: False, 2: True}
        with self.assertRaisesRegex(ValueError, "item identities"):
            stats.compare(a, b)

    def test_shapes_and_nan_rejected(self):
        _, record = endpoint("frozen")
        _, x = measure("low421")
        for bad in (x["bare"][:, :-1], np.full((8, 2048), np.nan)):
            with self.assertRaisesRegex(ValueError, "document"):
                stats.documents(record, dict(x, bos=bad))
        record["text"]["bare"] = np.zeros(31)
        with self.assertRaisesRegex(ValueError, "document"):
            stats.documents(record, x)

    def test_single_pilot_and_misaligned_panel(self):
        choice = dict(family="so", pilots=["so421"])
        self.assertEqual(stats.groups(choice)["S0 only"], ["so421_s0", "so422_s0", "so423_s0"])
        with self.assertRaisesRegex(ValueError, "pilot"):
            stats.groups(dict(choice, family="low"))

        def moved(name):
            info, data = endpoint(name)
            if name == "o421":
                flags = data["primary"]["strict"]
                flags[40] = flags.pop(0)
            return info, data

        with self.assertRaisesRegex(ValueError, "strict panel"):
            stats.summarize(choice, moved, measure)


class AggregateTests(TestCase):
    @classmethod
    def setUpClass(cls):
        selection = dict(family="low", pilots=["so421", "low421"])
        results = stats.summarize(selection, endpoint, measure)
        cls.report = json.loads(json.dumps(results, allow_nan=False))

    def test_pilot_kept_separate_and_all_halves_covered(self):
        report = self.report
        self.assertEqual(report["groups"]["SO"], ["low421", "low422", "low423"])
        self.assertEqual(report["seeds"]["SO"]["strict"], dict(mean=2, sd=1, min=1, max=3))
        self.assertEqual(report["seeds"]["SO"]["equals"]["min"], 37)
        self.assertEqual(report["seeds"]["SO"]["kl_pct"]["mean"], 50.)
        self.assertEqual(len(report["endpoints"]), 19)
        self.assertIn("so421_s0", report["text"])
        self.assertEqual(report["pairs"]["SO vs OD"]["ptc"]["pooled"]["n"], 516)
        self.assertEqual(report["pairs"]["O vs SO"]["strict"]["pooled"]["losses"], 6)
        self.assertEqual(report["pairs"]["O vs OD"]["ptc"]["shared"]["ties"], 172)
        self.assertEqual(report["overlap"]["low423"]["ptc"]["neither"], dict(n=172, passed=3))
        md = "\n".join(stats.tables(report))
        for phrase in ("SO 421 · S0 only", "SO low 422", "Shared · 40/172", "1025–2048", "KL left"):
            self.assertIn(phrase, md)

    def test_bootstrap_pairs_documents_after_averaging_seeds(self):
        text = self.report["text"]
        for key, expected in (("bare512", (2 - 2*np.arange(32)/32) / 3),
                              ("bos2048", np.arange(8)/2), ("bos_late", np.arange(8))):
            result = text["SO"][key]["delta"]
            self.assertEqual(result["n"], len(expected))
            self.assertAlmostEqual(result["mean"], expected.mean())
            sample = np.random.default_rng(421).choice(expected, size=(20000, len(expected)))
            np.testing.assert_allclose(result["ci95"], np.percentile(sample.mean(1), [2.5, 97.5]))
            self.assertEqual(text["frozen"][key]["delta"]["ci95"], [0., 0.])
        self.assertEqual(text["SO"]["bos_late"]["nll"]["mean"], 6.5)
        self.assertEqual(self.report["deltas"]["O vs SO"]["bos_late"]["mean"], -3.5)
        self.assertEqual(self.report["interaction"]["SO"]["bos_late"]["mean"], 3.5)
