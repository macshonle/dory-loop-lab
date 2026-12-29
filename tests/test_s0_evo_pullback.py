"""Finite differences of the original CPU genome materialization."""

import unittest
from unittest.mock import patch

import numpy as np

from looplab.s0_evo import genome as g
from looplab.s0_evo.pullback import states_vjp


def small_geometry():
    return patch.multiple(
        g, B=4, LAYERS=4, HEADS=3, DV=4, DK=5, STATE=(4, 3, 4, 5), GENOME=(4, 22)
    )


class PullbackTests(unittest.TestCase):
    def test_every_coordinate_with_both_clamps_and_exclusion(self):
        with small_geometry():
            rng = np.random.default_rng(401)
            basis = rng.standard_normal((g.B, *g.STATE), dtype=np.float32)
            sigma = np.array([0.2, 0.8, 1.1, 1.5], np.float32)
            genes = rng.standard_normal(g.GENOME, dtype=np.float32) * 0.08
            # Sites 1 and 3 have large basis mixtures. Sites 2 and 3
            # activate the rank clamp. Cover all four combinations.
            genes[1::2, 0] = 6
            genes[2:, g.B :] *= 20
            upstream = rng.standard_normal(g.STATE, dtype=np.float32)
            upstream.setflags(write=False)
            rank = g.rms(g.residual(genes, sigma)[:, None])
            np.testing.assert_array_equal(rank > 0.249 * sigma, [0, 0, 1, 1])
            for exclude in (None, 1):
                if exclude is not None:
                    basis[exclude] = np.nan
                y = g.states(genes, basis, sigma, exclude)
                np.testing.assert_array_equal(g.rms(y) > 1.49 * sigma, [0, 1, 0, 1])
                grad = states_vjp(genes, basis, sigma, upstream, exclude)
                dx = np.zeros_like(genes)
                expected = np.empty_like(genes)
                for ij in np.ndindex(genes.shape):
                    dx[ij] = 0.002
                    plus = g.states(genes + dx, basis, sigma, exclude)
                    minus = g.states(genes - dx, basis, sigma, exclude)
                    expected[ij] = np.sum(
                        (plus - minus) * upstream, dtype=np.float64
                    ) / (2 * dx[ij])
                    dx[ij] = 0
                np.testing.assert_allclose(grad, expected, atol=0.0006, rtol=0.002)
                self.assertEqual(grad.dtype, np.float32)
                if exclude is not None:
                    np.testing.assert_array_equal(grad[:, exclude], 0)

    def test_full_size_head_broadcast_and_zero_scale(self):
        basis = np.broadcast_to(np.float32(0.5), (g.B, *g.STATE))
        genes = np.zeros(g.GENOME, np.float32)
        genes[:, g.B] = 0.25
        sigma = np.ones(g.LAYERS, np.float32)
        sigma[-1] = 0
        upstream = np.broadcast_to(np.float32(1), g.STATE)
        grad = states_vjp(genes, basis, sigma, upstream)
        expected = np.zeros_like(genes)
        expected[:-1, : g.B] = g.HEADS * g.DV * g.DK / 2
        expected[:-1, g.B + g.DV * g.RANK :: g.RANK] = 0.25 * g.HEADS
        np.testing.assert_array_equal(grad, expected)

    def test_invalid_gradient_rejected(self):
        with small_geometry():
            genes = np.zeros(g.GENOME, np.float32)
            sigma = np.ones(g.LAYERS, np.float32)
            basis = np.zeros((g.B, *g.STATE), np.float32)
            upstream = np.zeros(g.STATE, np.float32)
            with self.assertRaises(ValueError):
                states_vjp(genes[None], basis, sigma, upstream)
            with self.assertRaises(ValueError):
                states_vjp(genes, basis, sigma, upstream[None])
            upstream[0, 0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                states_vjp(genes, basis, sigma, upstream)
