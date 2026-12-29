"""Numerical checks for question-specific credit and direct policy derivatives."""

import unittest
from copy import deepcopy

import numpy as np

from looplab.s0_evo import credit, fitness


def panels():
    texts = [
        "Rain falls today",
        "Birds sing softly",
        "Sky turns dark",
        "Apples grow here",
        "Clay pots break",
        "Trees stand tall",
    ]
    return [{"texts": texts.copy(), "nll": [1.0] * 6} for _ in range(4)]


class CounterfactualTests(unittest.TestCase):
    def test_overlap_recomputes_all_pairs_and_keeps_other_answers(self):
        rows = panels()
        rows[0]["texts"][0] = rows[0]["texts"][1]
        saved = deepcopy(rows)
        actual = credit.advantages("diverge", rows)
        self.assertEqual(actual.shape, (4, 6))
        self.assertEqual(actual.dtype, np.float32)
        expected = np.zeros_like(actual)
        # One overlap among 15 pairs. Only prompt zero varies across samples.
        expected[0, 0] = -1 / 15
        expected[1:, 0] = 1 / 45
        np.testing.assert_allclose(actual, expected, atol=1e-8)
        self.assertEqual(saved, rows)

    def test_native_nll_moves_with_its_answer(self):
        rows = panels()
        rows[2]["nll"][4] = fitness.TAU + 1.5
        expected = np.zeros((4, 6))
        expected[:, 4] = 1.5 / (6 * 3)
        expected[2, 4] = -1.5 / 6
        for kind in ("lipogram", "haiku", "rhyme", "diverge"):
            np.testing.assert_allclose(
                credit.advantages(kind, rows), expected, atol=1e-8
            )

    def test_exact_single_replacements_against_full_reward(self):
        rows = panels()
        rows[0]["texts"][1] = "A thin cloud slips across a hill."
        rows[1]["texts"][2] = "Night and light\nThings in flight"
        rows[2]["texts"][3] = "Rain falls today\nRain falls today"
        rows[3]["texts"][4] = ""
        rows[3]["nll"][4] = 4.1
        p = np.tile([0.99, 0.005, 0.005], (6, 1))
        q = np.roll(p, 1, axis=1)
        for kind in ("lipogram", "haiku", "rhyme", "diverge"):

            def reward(panel, kind=kind):
                return fitness.score(kind, panel["texts"], panel["nll"], p, q, [q])[
                    "fitness"
                ]

            actual = credit.advantages(kind, rows)
            for b, i in [(0, 1), (1, 2), (2, 3), (3, 4)]:
                alternatives = []
                for c in set(range(4)) - {b}:
                    variant = deepcopy(rows[b])
                    for key in ("texts", "nll"):
                        variant[key][i] = rows[c][key][i]
                    alternatives.append(reward(variant))
                self.assertAlmostEqual(
                    actual[b, i], reward(rows[b]) - np.mean(alternatives), places=7
                )

    def test_equal_replicates_and_missing_data(self):
        rows = panels()
        np.testing.assert_array_equal(credit.advantages("haiku", rows), 0)
        with self.assertRaises(ValueError):
            credit.advantages("haiku", rows[:3])
        rows[1]["texts"].pop()
        with self.assertRaises(ValueError):
            credit.advantages("haiku", rows)


def softmax(logits):
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


class DirectGradientTests(unittest.TestCase):
    def test_against_numerical_full_fitness(self):
        rng = np.random.default_rng(7102)
        shape = (6, 5)
        ref, a, b = [softmax(rng.normal(size=shape)) for _ in range(3)]
        row = panels()[0]
        for below, prior in [(False, ()), (False, (a, b)), (True, (b, a))]:
            z = rng.normal(scale=0.3, size=shape)
            if below:
                # Some questions still have high entropy. The guard tests the mean.
                z[:5, 0] += 5
            p = softmax(z)
            self.assertEqual(fitness.entropy(p) < fitness.MIN_ENTROPY, below)

            def objective(logits, prior=prior):
                return fitness.score(
                    "diverge", row["texts"], row["nll"], softmax(logits), ref, prior
                )["fitness"]

            expected = np.empty_like(z)
            eps = 1e-5
            for index in np.ndindex(z.shape):
                step = np.zeros_like(z)
                step[index] = eps
                expected[index] = (objective(z + step) - objective(z - step)) / (
                    2 * eps
                )
            actual = credit.direct_logits(p, ref, prior)
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-6)
            np.testing.assert_allclose(actual.sum(axis=1), 0, atol=1e-8)

    def test_zero_mass_and_shape_checks(self):
        p = np.tile([0.75, 0.25, 0.0, 0.0], (6, 1))
        q = np.tile([0.0, 0.1, 0.9, 0.0], (6, 1))
        with np.errstate(all="raise"):
            grad = credit.direct_logits(p, q, [p])
        np.testing.assert_array_equal(grad[:, 2:], 0)
        self.assertTrue(np.isfinite(grad).all())
        with self.assertRaises(ValueError):
            credit.direct_logits(p, q[:1])
        with self.assertRaises(ValueError):
            credit.direct_logits(p, q, [q[:1]])
        with self.assertRaises(ValueError):
            credit.direct_logits(p * 2, q)
