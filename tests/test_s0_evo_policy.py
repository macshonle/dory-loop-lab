import unittest
from types import SimpleNamespace

import numpy as np

from looplab.s0_evo import policy, prompts
from looplab.s0_evo import reinforce as pg


class PolicyTests(unittest.TestCase):
    def test_scored_positions_include_stop_but_never_prompt_or_padding(self):
        data, pos, first, owners, targets = policy.pack(
            [[2, 3], [7, 8, 9, 3]], [[33, 2], [1, 2, 3]]
        )
        self.assertEqual(data.tolist(), [[2, 3, 33, 0, 0, 0], [7, 8, 9, 3, 1, 2]])
        self.assertEqual(pos, [1, 2, 9, 10, 11])
        self.assertEqual(first, [0, 2])
        self.assertEqual(owners, [0, 0, 1, 1, 1])
        self.assertEqual(targets, [33, 2, 1, 2, 3])
        with self.assertRaises(ValueError):
            policy.pack([[1]], [[]])

    def test_eos_count_and_split(self):
        fake = SimpleNamespace(
            eos=(2, 11),
            teacher=lambda pairs: [len(y) for p, y in pairs],
            tok=SimpleNamespace(decode=lambda ids, skip_special_tokens: str(ids)),
        )
        rows = policy.rows(fake, [[1]] * 4, [[4, 11], [9, 3], [2], [9, 2]], 2)
        self.assertEqual(rows[0]["texts"], ["[4]", "[9, 3]"])
        self.assertEqual(rows[0]["eos"], [True, False])
        self.assertEqual(rows[1]["texts"], ["[]", "[9]"])
        self.assertEqual(rows[1]["nll"], [1, 2])

    def test_fixed_budget_and_rng(self):
        self.assertEqual(pg.ROUND * pg.genome.LAMBDA, pg.STEPS * pg.REPS)
        self.assertFalse(set(pg.FRESH) & set(prompts.HELD + prompts.TRAIN))
        self.assertEqual(pg.gallery("mode3"), ["mode1", "mode2"])
        self.assertEqual(pg.gallery("haiku"), [])
        keys = [
            pg.draw_key(seed, j) + t
            for seed in {a[1] for a in pg.SPECS.values()}
            for j in range(1, pg.STEPS + 1)
            for t in range(64)
        ]
        self.assertEqual(len(keys), len(set(keys)))

    def test_last_feasible_never_picks_best_training_score(self):
        records = [
            {"j": i + 1, "metrics": [{"entropy_ok": ok}]}
            for i, ok in enumerate([True, True, False])
        ]
        self.assertEqual(pg.eligible_step("diverge", 0.7, records), 3)
        self.assertEqual(pg.eligible_step("diverge", 0.69, records), 1)
        self.assertEqual(pg.eligible_step("haiku", 0.69, records), 3)

    def test_ascent_and_masked_parameter(self):
        x = np.zeros((3, 2, 2), np.float32)
        d = np.array([[1.0, 0.0], [-1.0, 0.0]], np.float32)
        for j in (1, 2):
            x = pg.adam(x, d, j)
            np.testing.assert_allclose(x[0], d * pg.LR * j, atol=1e-6)
            self.assertTrue((x[:, :, 1] == 0).all())
        with self.assertRaises(ValueError):
            pg.adam(x, d * np.nan, 3)
