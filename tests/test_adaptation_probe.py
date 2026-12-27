"""CPU tests for the frozen-feature diagnostic."""

import unittest

import numpy as np

from looplab.adaptation_probe import ridge_scores


class TestRidge(unittest.TestCase):
    def test_primal_and_independent_queries(self):
        rng = np.random.default_rng(1203)
        x = rng.normal(size=(16, 6))
        y = np.arange(16) % 4
        q = rng.normal(size=(12, 6))
        z = x - x.mean(0)
        t = np.eye(4)[y]
        reg = (z**2).sum() / len(x)
        weights = np.linalg.solve(z.T @ z + reg * np.eye(6), z.T @ (t - t.mean(0)))
        expected = t.mean(0) + (q - x.mean(0)) @ weights
        actual = ridge_scores(x, y, q)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        np.testing.assert_allclose(
            ridge_scores(2 * x + 1, y, 2 * q[:1] + 1), actual[:1], atol=1e-12
        )

    def test_identity_and_single_example(self):
        x = np.eye(4)
        y = np.array([1, 3, 0, 2])
        np.testing.assert_array_equal(ridge_scores(x, y, x).argmax(1), y)
        np.testing.assert_array_equal(ridge_scores(x[:1], y[:1], x).argmax(1), [1] * 4)
        with self.assertRaises(ValueError):
            ridge_scores(x, [1, 2, 3, 4], x)
