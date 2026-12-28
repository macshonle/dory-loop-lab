"""Synthetic grader fields only. The statistician needs no generated text."""

import json
import unittest
from copy import deepcopy

from looplab.ptc import hateoas
from looplab.ptc.affordance_stats import compare, summarize


def turn(bucket="pass", *, state=None, violations=None, **costs):
    passed = bucket == "pass"
    return {
        "bucket": bucket,
        "score": {
            "milestones": {
                "done": passed if state is None else state,
                "answer": passed,
            },
            "minefields": violations or [],
            "passed": passed,
        },
        "calls": 3,
        "blocked": 0,
        "illegal": 0,
        "commits": int(passed),
        "why": 0,
        "n_in": 100,
        "emitted": 20,
        **costs,
    }


def panel(partial=False):
    return [
        {"family": family, "seed": seed, "arm": arm, "turns": [turn()]}
        for family in (("partial",) if partial else ("planner", "pipeline"))
        for seed in (range(1200, 1209) if partial else hateoas.SEEDS)
        for arm in ("flat", "page")
    ]


class AffordanceTests(unittest.TestCase):
    def test_state_and_answer_separated_with_joint_recovery(self):
        rows = panel()
        bad = turn("wrong_answer", state=True, commits=1)
        failure = turn("schema_or_grounding", illegal=1)
        # Flat only, Page only, then both recover and a duplicate spoils one state.
        rows[1]["turns"] = [bad, turn("runtime_or_budget", state=True)]
        rows[2]["turns"] = [failure, failure]
        rows[4]["turns"] = [failure, turn()]
        rows[5]["turns"] = [bad, turn(commits=0)]
        rows[7]["turns"] = [
            bad,
            turn(
                "state_or_minefield",
                state=True,
                violations=["duplicate_write"],
                commits=1,
            ),
        ]
        summary = summarize(reversed(rows))
        planner = summary["planner"]
        self.assertEqual(
            (planner["wins"], planner["losses"], planner["both"]), (1, 2, 6)
        )
        self.assertEqual(planner["first_pairs"]["losses"], 2)
        self.assertEqual(planner["state_pairs"]["losses"], 1)
        self.assertEqual(planner["recovery_pairs"]["n"], 1)
        self.assertEqual(planner["recovery_pairs"]["both"], 1)
        page = planner["page"]
        self.assertEqual((page["n"], page["first"], page["pass"]), (9, 6, 7))
        self.assertEqual(
            (page["failed_first"], page["recovered"], page["recovery_rate"]),
            (3, 1, 1 / 3),
        )
        self.assertEqual((page["first_state"], page["state"]), (9, 8))
        self.assertEqual(
            (page["first_state_without_pass"], page["state_without_pass"]), (3, 1)
        )
        self.assertEqual(page["first_buckets"]["wrong_answer"], 3)
        self.assertEqual(page["final_buckets"]["runtime_or_budget"], 1)
        self.assertEqual(page["turn_buckets"]["pass"], 7)
        self.assertEqual(
            (page["turns"], page["calls"], page["solved_turns"], page["solved_calls"]),
            (12, 36, 8, 24),
        )
        self.assertEqual(page["n_in_per_pass"], 1200 / 7)
        self.assertEqual(page["tokens_per_pass"], 1440 / 7)
        self.assertIsNone(summary["pipeline"]["page"]["recovery_rate"])
        self.assertEqual(summary, json.loads(json.dumps(summary, allow_nan=False)))
        # All old C1 fields retain their original meaning and denominator.
        legacy = hateoas.stats(
            {(r["family"], r["seed"], r["arm"]): r["turns"] for r in rows}
        )
        for group, record in legacy.items():
            for arm in hateoas.ARMS:
                for k, v in record[arm].items():
                    self.assertEqual(summary[group][arm][k], v)
            for k in ("wins", "losses", "both"):
                self.assertEqual(summary[group][k], record[k])

    def test_partial_setup_excluded_from_voluntary_counts(self):
        rows = panel(partial=True)
        for row in rows:
            row["initial_blocked"] = 1
            if row["arm"] == "flat":
                row["turns"] = [turn("runtime_or_budget"), turn("wrong_answer")]
        rows[1]["turns"] = [turn("state_or_minefield", blocked=2, why=1), turn(why=1)]
        partial = summarize(rows)["partial"]
        page, flat = partial["page"], partial["flat"]
        self.assertEqual(
            (page["forced_blocked"], page["blocked"], page["blocked_cases"]), (9, 2, 1)
        )
        self.assertEqual((page["why"], page["why_cases"]), (2, 1))
        self.assertEqual(
            (flat["forced_blocked"], flat["blocked"], flat["why"]), (9, 0, 0)
        )
        self.assertIsNone(flat["tokens_per_pass"])
        both = summarize(rows + panel())
        self.assertEqual(both["partial"], partial)
        self.assertEqual(both["all"]["page"]["forced_blocked"], 0)
        self.assertEqual(both["all"]["n"], 18)
        self.assertEqual(both["all"]["page"]["pass"], 18)

    def test_paired_versions_use_matching_seeds_and_c1_only(self):
        old = panel()
        new = panel() + panel(partial=True)
        fail = [turn("runtime_or_budget"), turn("runtime_or_budget")]
        old[0]["turns"] = fail
        new[2]["turns"] = fail
        old[3]["turns"] = fail
        new[3]["turns"] = fail
        old[-1]["turns"] = fail
        pairs = compare(old, reversed(new))
        self.assertEqual(set(pairs), {"all", "planner", "pipeline"})
        a, b = pairs["all"]["flat"], pairs["all"]["page"]
        self.assertEqual(
            (a["wins"], a["losses"], a["neither"], a["both"]), (1, 1, 0, 16)
        )
        self.assertEqual(
            (b["wins"], b["losses"], b["neither"], b["both"]), (1, 0, 1, 16)
        )
        self.assertEqual(pairs["planner"]["page"]["wins"], 0)
        self.assertEqual(pairs["pipeline"]["page"]["wins"], 1)
        with self.assertRaises(ValueError):
            compare(old, panel(partial=True))

    def test_reject_duplicate_missing_and_wrong_keys(self):
        rows = panel()
        partial = panel(partial=True)
        for bad in (
            [],
            rows[:-1],
            rows[:-2],
            rows + [rows[0]],
            rows[:18],
            partial[:-1],
            rows + partial[2:],
            [{**rows[0], "seed": 900.0}, *rows[1:]],
            [{**rows[0], "arm": "other"}, *rows[1:]],
            [{**rows[0], "seed": 1199}, *rows[1:]],
            [*rows[:-1], rows[0]],
        ):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_reject_malformed_attempts(self):
        for trial in (
            [],
            [{}],
            [turn(), turn()],
            [turn("runtime_or_budget")],
            [turn(n_in=-1)],
            [turn(emitted=False)],
            [turn(why=1)],
            [turn(calls=1, blocked=1)],
            [turn(state=False)],
            [turn(violations=["violation"])],
            [turn("bad_bucket"), turn()],
        ):
            rows = deepcopy(panel())
            rows[0]["turns"] = trial
            with self.assertRaises(ValueError):
                summarize(rows)
