"""Deterministic CPU checks for S0 genome geometry and isolation."""

import unittest

import numpy as np

from looplab.s0_evo import genome as g


def constants(values):
    return np.broadcast_to(
        np.asarray(values, dtype=np.float32)[..., None, None, None], (g.B, *g.STATE)
    )


class EvoGenomeTests(unittest.TestCase):
    def test_natural_and_ablation_never_read_excluded_snapshot(self):
        scales = np.arange(1, g.B + 1, dtype=np.float32)[:, None]
        site = np.arange(1, len(g.SITES) + 1, dtype=np.float32)
        values = scales * site
        np.testing.assert_allclose(g.natural(constants(values)), 8.5 * site)
        values[8] = np.nan
        basis = constants(values)
        sigma = g.natural(basis, exclude=8)
        np.testing.assert_array_equal(sigma, 8 * site)
        pop = np.zeros((2, *g.GENOME), dtype=np.float32)
        pop[:, :, 8] = 1
        pop[0, :, 0] = 1
        pop[1, :, 10] = 1
        out = g.states(pop, basis, sigma, exclude=8)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(g.rms(out), [site, 11 * site])
        np.testing.assert_array_equal(g.states(pop[0], basis, sigma, exclude=8), out[0])
        with self.assertRaises(ValueError):
            g.natural(basis)

    def test_rank_two_delta_and_total_clamps(self):
        sigma = np.linspace(0.1, 1.1, g.LAYERS, dtype=np.float32)
        genome = g.initial(np.random.default_rng(89))[0]
        genome[:, g.B :] *= 10
        residual = g.residual(genome, sigma)
        np.testing.assert_array_equal(
            np.linalg.matrix_rank(residual), np.full(g.LAYERS, 2)
        )
        np.testing.assert_allclose(g.rms(residual[:, None]), 0.25 * sigma, rtol=1e-6)
        out = g.states(genome, constants(0), sigma)
        np.testing.assert_array_equal(out[:, 0], out[:, -1])
        np.testing.assert_allclose(out[:, 0], residual)
        genome[:, 0] = 100
        saturated = g.states(genome, constants(1), sigma)
        np.testing.assert_allclose(g.rms(saturated), 1.5 * sigma, rtol=1e-6)
        zeros = np.zeros(g.GENOME, dtype=np.float32)
        self.assertFalse(g.states(zeros, constants(1), sigma).any())

    def test_crossover_and_mutation_are_paired(self):
        full = g.initial(np.random.default_rng(17))
        without = g.initial(np.random.default_rng(17), 8)
        self.assertEqual(full.shape, (16, 11, 208))
        self.assertFalse(without[..., 8].any())
        full[..., 8] = 0
        np.testing.assert_array_equal(full, without)
        parents = full[:4].copy()
        mixed = g.crossover(parents, np.random.default_rng(334))
        for child in mixed:
            matching = np.all(child[None, :, :] == parents, axis=-1)
            self.assertTrue(np.all(matching.sum(0) == 1))
            self.assertEqual(matching.any(1).sum(), 2)
        new = g.offspring(parents, np.random.default_rng(334), 8)
        self.assertFalse(new[..., 8].any())
        self.assertTrue(np.any(new[..., : g.B] != mixed[..., : g.B]))
        self.assertTrue(np.any(new[..., g.B :] != mixed[..., g.B :]))
        np.testing.assert_array_equal(full[:4], parents)
        np.testing.assert_array_equal(
            new, g.offspring(parents, np.random.default_rng(334), 8)
        )

    def test_chimera_boundary_and_raw_blend(self):
        basis = constants(np.arange(16)[:, None])
        c = g.chimeras(basis, np.full(g.LAYERS, 10), 3, 6)
        for name, val in (("A", 3), ("B", 6), ("blend", 4.5)):
            self.assertTrue((c[name] == val).all())
        for i, site in enumerate(g.SITES):
            self.assertTrue((c["early_A"][i] == (3 if site <= 24 else 6)).all())
            self.assertTrue((c["early_B"][i] == (6 if site <= 24 else 3)).all())

    def test_stability_draws_preserve_amplitude_and_sign_pairing(self):
        sigma = np.linspace(0, 1, g.LAYERS, dtype=np.float32)
        state = np.broadcast_to((1.5 * sigma)[:, None, None, None], g.STATE)
        draws = g.perturbations(state, sigma, np.random.default_rng(141))
        for tag, scale in (("norm_minus", 0.9), ("norm_plus", 1.1)):
            name, y = next(draws)
            self.assertEqual(name, tag)
            np.testing.assert_array_equal(y, scale * state)
        previous = None
        for i in range(1, 4):
            minus, lo = next(draws)
            plus, hi = next(draws)
            self.assertEqual((minus, plus), (f"noise_{i}_minus", f"noise_{i}_plus"))
            np.testing.assert_allclose((lo + hi) * 0.5, state, rtol=2e-7)
            np.testing.assert_allclose(g.rms(hi - state), 0.1 * g.rms(state), rtol=1e-6)
            if previous is not None:
                self.assertFalse(np.array_equal(previous, hi))
            previous = hi
        self.assertIsNone(next(draws, None))
        with self.assertRaises(ValueError):
            next(g.perturbations(state * 1.1, sigma, np.random.default_rng(1)))
