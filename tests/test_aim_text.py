import unittest

import numpy as np

from looplab.aim_text import persistence, stats


class Persistence(unittest.TestCase):
    def test_early_minus_late_benefit(self):
        # Each arm's benefit is frozen minus adapted. The offset loses less.
        z = np.broadcast_to(np.array([4., 3., 3., 2.])[None, :, None], (1, 4, 3))
        a = z - np.array([.5, .3, .2, .25])[None, :, None]
        b = z - np.array([1., .5, .3, .25])[None, :, None]
        result = persistence({"frozen": z, "offset": a, "s0": b})
        self.assertEqual(result["O"]["mean"], .25)
        self.assertEqual(result["S0"]["mean"], .75)
        self.assertEqual(result["O-S0"]["ci95"], [-.5, -.5])

    def test_pair_before_sampling(self):
        sample = np.array([[2., -2.], [-2., 2.], [0., 0.]])
        self.assertEqual(stats(sample)["ci95"], [0., 0.])
        with self.assertRaises(ValueError):
            stats(np.array([float("nan")]))
