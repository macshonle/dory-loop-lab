"""CPU fixtures for paired 100-item four-hop retention."""

import unittest
from unittest.mock import Mock

import torch

from looplab import aim_pointers as q


class AimPointersTests(unittest.TestCase):
    def test_both_splits_are_four_hop_and_scored_after_one_prefix(self):
        items = [r for r in q.p.items() if r["hop"] == 4] + q.extra.supplement()
        pairs = [(r, [9] * (7 + i % 2)) for i, r in enumerate(items)]
        mapping = {c: [i, i + 5] for i, c in enumerate(q.p.LABELS)}
        tok = Mock()
        tok.decode.return_value = " B"

        def predict(batch):
            self.assertLessEqual(len(batch), 5)
            self.assertEqual(len({len(s) for s in batch}), 1)
            z = torch.full((len(batch), 12), -20.0)
            if batch[0][-1] == 1:
                z[:, 10] = 1.0
            else:
                z[:, 0] = z[:, 5] = 0.0
                z[:, 1] = 0.5
            return z

        for k in (1, 4):
            rows = list(q._decode(pairs, tok, mapping, [10, 11], k, predict))
            ordered = q._order(rows, pairs, k)
            self.assertEqual([r["id"] for r in ordered], [r["id"] for r in items])
            self.assertTrue(all(r["hop"] == 4 and r["k"] == k for r in ordered))
            self.assertTrue(all((r["forced"], r["generated"]) == ("A", "B") for r in rows))
            self.assertEqual(q._counts(ordered)["forced"], 20)
            self.assertEqual(q._counts(ordered)["generated"], 20)
            self.assertEqual(sum(len(ids) for _, ids in pairs), 750)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                q._order(rows[:-1] + rows[:1], pairs, k)
            with self.assertRaisesRegex(ValueError, "identities"):
                q._order(rows, pairs, 5 - k)

    def test_unrestricted_generation_at_cap_and_refusal(self):
        item = dict(id="row", gold="C", hop=4)
        pairs = [(item, [9])]
        tok = Mock()
        tok.decode.return_value = "sorry"

        def predict(batch):
            return torch.tensor([[0, 1, 2, 3, 4]])

        mapping = {c: [i] for i, c in enumerate(q.p.LABELS)}
        rows = list(q._decode(pairs, tok, mapping, [5, 6], 4, predict))
        self.assertTrue(rows[0]["capped"])
        self.assertTrue(rows[0]["explicit"])
        self.assertIsNone(rows[0]["generated"])
        self.assertEqual(q._counts(rows)["unparsed"], 1)
        rows[0]["generated"] = "E"
        with self.assertRaisesRegex(ValueError, "generation"):
            q._order(rows, pairs, 4)
