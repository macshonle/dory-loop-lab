"""Synthetic matched outcomes, independent of the evaluation panels."""

import json
import unittest
from itertools import product

from looplab.ptc.grading import BUCKETS
from looplab.ptc.paired import summarize


def fixtures(template="mock", seeds=(1, 2, 3, 4)):
    rows = []
    for seed, renamed, k, shot in product(seeds, (False, True), (2, 4), (0, 1)):
        passed = seed == 1 or (seed == 2 and k == 4) or (seed == 3 and k == 2)
        passed = passed and (not renamed or shot == 1)
        rows.append(
            {
                "family": "workflow",
                "template": template,
                "seed": seed,
                "split": "train",
                "k": k,
                "shot": shot,
                "world": "original",
                "renamed": renamed,
                "bucket": "pass" if passed else "wrong_answer",
                "answer_correct": passed,
                "grounded": True,
            }
        )
    return rows


def store():
    # (returned, grounded) in the original and edited worlds. Expected labels X and Y.
    pairs = [
        (("X", True), ("Y", True)),  # verified switch
        (("X", True), ("X", True)),  # stale
        ((None, False), ("Y", True)),  # missing answer on the first trial
        (("Z", True), ("W", True)),  # changed but still incorrect
        (("X", False), ("Y", False)),  # correct without evidence
        (([], False), ("Z", False)),  # malformed output
    ]
    rows = []
    for i, k, shot, edited in product(range(len(pairs)), (2, 4), (0, 1), (False, True)):
        value, grounded = pairs[i][edited]
        correct = value == ("Y" if edited else "X")
        bucket = "pass" if correct else "wrong_answer"
        if not grounded:
            bucket = "schema_or_grounding"
        rows.append(
            {
                "family": "store",
                "split": "counterfactual",
                "k": k,
                "shot": shot,
                "qid": f"Q{i + 1}",
                "pid": "P1",
                "world": "edited" if edited else "original",
                "returned": value,
                "grounded": grounded,
                "answer_correct": correct,
                "bucket": bucket,
            }
        )
    return rows


class PairedTest(unittest.TestCase):
    def test_exact_pairs_direction_and_marginal_ties(self):
        result = summarize(fixtures())
        self.assertEqual(
            result["loops"][0],
            {
                "family": "workflow",
                "split": "train",
                "renamed": False,
                "world": "original",
                "shot": 0,
                "n": 4,
                "pass2": 2,
                "pass4": 2,
                "wins": 1,
                "losses": 1,
                "both": 1,
                "neither": 1,
            },
        )
        change = result["renaming"][0]
        self.assertEqual((change["original"], change["renamed"]), (2, 0))
        self.assertEqual((change["wins"], change["losses"]), (0, 2))
        shot = next(r for r in result["shots"] if r["renamed"] and r["k"] == 4)
        self.assertEqual(
            (shot["pass0"], shot["pass1"], shot["wins"], shot["losses"]), (0, 2, 2, 0)
        )
        self.assertEqual(result["counterfactual"], [])

    def test_correct_switch_vs_arbitrary_flip(self):
        result = summarize(store())
        self.assertEqual(len(result["loops"]), 4)
        self.assertEqual(len(result["by_condition"]), 8)
        self.assertEqual(result["renaming"], [])
        self.assertEqual({r["world"] for r in result["loops"]}, {"original", "edited"})
        self.assertTrue(all(r["renamed"] is None for r in result["by_condition"]))
        self.assertEqual(
            result["counterfactual"][0],
            {
                "k": 2,
                "shot": 0,
                "n": 6,
                "original": 2,
                "edited": 2,
                "both": 1,
                "wins": 1,
                "losses": 1,
                "neither": 3,
                "both_answer_correct": 2,
                "both_grounded": 3,
                "paired_strings": 4,
                "flips": 3,
                "grounded_flips": 2,
            },
        )

    def test_counts_are_complete_and_order_independent(self):
        controls = [
            {**r, "qid": "Q97", "split": "popqa_tail"}
            for r in store()
            if r["qid"] == "Q1" and r["world"] == "original"
        ]
        rows = store() + fixtures() + controls
        result = summarize(rows)
        self.assertEqual(result, summarize(reversed(rows)))
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        for key in ("by_condition", "by_budget"):
            self.assertEqual(sum(r["n"] for r in result[key]), len(rows))
            for r in result[key]:
                self.assertEqual(sum(r[b] for b in BUCKETS), r["n"])
        self.assertEqual(len(result["by_budget"]), 4)
        self.assertEqual(result["by_budget"][0]["n"], 21)
        self.assertEqual(result["by_budget"][0]["pass"], 7)

    def test_incomplete_or_ambiguous_pairs_fail_closed(self):
        rows = fixtures()
        for bad in [
            [],
            rows[:-1],
            rows + [rows[0]],
            store()[:-1],
            [r for r in rows if not r["renamed"]],
            [r for r in store() if r["world"] == "original"],
            rows + fixtures(template="mock2", seeds=(1,)),
        ]:
            with self.assertRaises(ValueError):
                summarize(bad)
        for field, value in [
            ("seed", None),
            ("renamed", 0),
            ("grounded", None),
            ("k", 2.0),
            ("shot", False),
            ("bucket", "other"),
            ("world", "edited"),
            ("split", "unknown"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize([{**rows[0], field: value}, *rows[1:]])


if __name__ == "__main__":
    unittest.main()
