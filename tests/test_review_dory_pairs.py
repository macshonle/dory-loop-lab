"""Paper B paired tests on artificial outcomes only."""

import json
import tempfile
import unittest
from pathlib import Path

from looplab import review_dory_pairs as audit


def graphs():
    return [
        dict(id=f"{family}-{hop}-{i}", family=family, hop=hop,
             normal={"bucket": "pass"}, reversed={"bucket": "pass"})
        for family in ("reach", "join") for hop in range(3, 7) for i in range(10)
    ]


def programs():
    for split, count in (("popqa_tail", 20), ("post_cutoff", 24), ("counterfactual", 20)):
        for i in range(count):
            for world in (("original", "edited") if split == "counterfactual" else ("original",)):
                yield dict(k=4, shot=0, family="store", split=split, qid=f"{split}-{i}",
                           pid=f"p{i%2}", world=world, bucket="pass")
    for family, split, count in (
        ("knowledge", "train", 32), ("knowledge", "heldout", 24),
        ("workflow", "train", 16), ("workflow", "heldout", 16),
    ):
        for i in range(count):
            yield dict(k=4, shot=0, family=family, split=split, seed=i // 2,
                       template=f"{split}-{i//8}", renamed=bool(i % 2),
                       world="original", bucket="pass")


class TestReviewDoryPairs(unittest.TestCase):
    def test_both_orders_and_group_cancellation(self):
        a, b = graphs(), graphs()
        a[41]["normal"]["bucket"] = "wrong_answer"
        for i in (42, 50, 51, 60, 70):
            b[i]["reversed"]["bucket"] = "wrong_answer"
        left = audit.collect(a, "logic")
        right = audit.collect(reversed(b), "logic")
        stats = audit.compare(left, right, "logic")
        self.assertEqual((stats["left"], stats["right"]), (79, 75))
        self.assertEqual(stats["item"], dict(n=80, wins=5, losses=1, ties=74, p=14/64))
        self.assertEqual(stats["family_hop"], dict(n=8, wins=3, losses=0, ties=5, p=.25))
        self.assertEqual(len(audit.slices(left, "logic")["reach"]), 40)

    def test_zero_shot_splits_templates_and_switches(self):
        rows = list(programs())
        rows.extend([dict(rows[0], k=2), dict(rows[0], shot=1)])
        a = audit.slices(audit.collect(rows, "ptc"), "ptc")
        rows[44]["bucket"] = rows[47]["bucket"] = "wrong_answer"
        b = audit.slices(audit.collect(reversed(rows), "ptc"), "ptc")
        self.assertEqual(len(b["heldout"]), 40)
        self.assertEqual(len(b["evaluation"]), 124)
        self.assertEqual(len(b["store"]), 84)
        self.assertEqual(sum(b["switches"].values()), 18)
        stats = audit.compare(a["ptc"], b["ptc"], "ptc")
        self.assertEqual(stats["item"], dict(n=172, wins=2, losses=0, ties=170, p=.5))
        self.assertEqual(stats["template"]["n"], 12)
        self.assertEqual(stats["template"]["wins"], 1)
        self.assertEqual(stats["split"]["n"], 5)
        self.assertEqual(stats["template_split"]["n"], 14)
        self.assertEqual(stats["template_or_property"]["n"], 13)
        self.assertEqual(audit.compare(a["heldout"], b["heldout"], "ptc")["item"]["p"], 1)
        rows[45]["world"] = "unexpected"
        with self.assertRaisesRegex(ValueError, "counterfactual world"):
            audit.slices(audit.collect(rows, "ptc"), "ptc")

    def test_reject_mismatched_identities_and_hash(self):
        a = graphs()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit.collect(a[:-1], "logic")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit.collect(a + [a[0]], "logic")
        left = audit.collect(a, "logic")
        a[0]["id"] = "different"
        with self.assertRaisesRegex(ValueError, "Nonmatching"):
            audit.compare(left, audit.collect(a, "logic"), "logic")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trials.jsonl"
            path.write_text(json.dumps(a[0]))
            path.with_name("summary.json").write_text(json.dumps({"trials": "bad"}))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                audit.read(path, "logic")


if __name__ == "__main__":
    unittest.main()
