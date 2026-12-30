"""Independent CPU checks for the post hoc literal-field classifier."""

import unittest

import numpy as np

from looplab import field_overlap as control
from looplab import meta_tasks


class TestFieldOverlap(unittest.TestCase):
    def test_literal_support_vocabulary(self):
        train = ["A\nX=0 X=0 Y=8\nB", "B\nX=1\nA"]
        query = ["X=1\nY=8 X=0 X=4\nX=1", "A\nZ=8 X=01\nB"]
        x, q = control.features(train, query)
        np.testing.assert_array_equal(x, [[1, 0, 1], [0, 1, 0]])
        np.testing.assert_array_equal(q, [[1, 0, 1], [0, 0, 0]])

    def test_absolute_tie_credit(self):
        scores = np.array([[0, -1e-12, -2e-12, -3], [3, 3, 3, 3], [1, 2, 3, 4]])
        self.assertEqual(control.accuracy(scores, [1, 3, 3]), (0.5 + 0.25 + 1) / 3)
        self.assertEqual(control.accuracy(scores[:1], [2]), 0.0)

    def test_prompt_reuse(self):
        train, query = meta_tasks.records("field", 0)
        with self.assertRaisesRegex(ValueError, "Repeated prompt"):
            control.curve(train, [(train[-1][0], (train[-1][1] + 1) % 4)])
        with self.assertRaisesRegex(ValueError, "Repeated prompt"):
            control.curve(train, query + query[:1])

    def test_balanced_unseen_fields(self):
        # An unseen literal weight has the same representation at every test
        # point. Balanced gold forces exactly one quarter credit on average.
        for seed in control.SEEDS:
            curve = control.curve(*meta_tasks.records("threshold", seed))
            np.testing.assert_allclose(curve, 0.25, atol=1e-12, rtol=0)
