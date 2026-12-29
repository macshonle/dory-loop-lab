"""CPU-only fixtures for the A4 thinking boundary, censoring and accounting."""

import unittest
from unittest.mock import patch

from looplab import qwen_thinking_grade as q
from looplab.ptc import logic_v2


class Tokens:
    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens:
            raise AssertionError("Boundary tags must be preserved")
        words = {1: "private", 2: "</think>", 3: "return 1;", 4: "<think>"}
        return "".join(words.get(i, " ") for i in ids)


def fixture(family="logic", i=0, tokens=(1, 2, 3), stop="eos"):
    item = dict(id=f"{family}-{i}", family=family, identity={}, cluster=family)
    row = dict(
        id=item["id"], family=family, tokens=list(tokens), stop=stop,
        emitted=len(tokens) + (stop == "eos"), input=12, wall_s=2, prefill_s=0.5,
        peak_bytes=100 + i, reserved_bytes=150 + i,
    )
    return item, row


def trial(item, row):
    return q._grade_one(item, row, {}, None, None, Tokens())


class ThinkingGradeTests(unittest.TestCase):
    def test_eos_is_inclusive_both_orders_only_receive_the_answer(self):
        with patch.object(logic_v2, "evaluate", return_value=("pass", {})) as evaluate:
            t = trial(*fixture(tokens=[1] * 2045 + [2, 3]))
            self.assertEqual([c.kwargs["reverse"] for c in evaluate.call_args_list], [False, True])
            self.assertEqual([c.args[2]["text"] for c in evaluate.call_args_list], ["return 1;"] * 2)
            self.assertTrue(t["virtual"]["2048"]["passed"])
            self.assertNotIn("private", str(t))
            u = trial(*fixture(tokens=[1] * 2046 + [2, 3]))
            self.assertEqual(u["virtual"]["2048"], dict(
                passed=False, closed=True, capped=True, repetitive=True,
            ))
            self.assertTrue(u["virtual"]["4096"]["passed"])
            self.assertFalse(u["virtual"]["4096"]["repetitive"])

    def test_duplicate_or_extra_opening_prevents_extraction(self):
        for extra in (2, 4):
            t = trial(*fixture(tokens=[1] * 2047 + [2, extra, 3]))
            self.assertTrue(t["virtual"]["2048"]["closed"])
            self.assertFalse(t["virtual"]["4096"]["closed"])
            self.assertFalse(t["thinking"]["passed"])
            self.assertEqual([b for b, _ in t["thinking"]["attempts"]], ["extract_or_syntax"] * 2)

    def test_cap_fails_even_after_closed_thinking(self):
        t = trial(*fixture(tokens=[1] * 32766 + [2, 3], stop="cap"))
        self.assertFalse(t["virtual"]["16384"]["closed"])
        self.assertEqual(t["virtual"]["32768"], dict(
            passed=False, closed=True, capped=True, repetitive=True,
        ))
        self.assertEqual([b for b, _ in t["thinking"]["attempts"]], ["runtime_or_budget"] * 2)
        with self.assertRaisesRegex(ValueError, "stop"):
            trial(*fixture(stop="cap"))

    def test_repeated_occurrences_in_last_128_only(self):
        # A cycle of 62 distinct symbols yields 63 repeats in 125 windows.
        for cycle, expected in ((62, True), (63, False)):
            tail = [i % cycle for i in range(128)]
            self.assertEqual(q.repetition([42] * 8192 + tail) >= 0.5, expected)
        with self.assertRaises(ValueError):
            q.repetition([0] * 127)

    def test_panel_counts_worlds_separately(self):
        def fake(item, gen, *args):
            attempts = [("pass", {})]
            if item["family"] in ("logic", "counterfactual"):
                attempts.append(("wrong_answer", {}))
            return dict(passed=len(attempts) == 1, attempts=attempts, emitted=gen["emitted"])

        items, rows = zip(*(fixture(f, i) for f in q.decode_panel.FAMILIES for i in range(10)))
        with patch.object(q.decode_scores, "evaluate", side_effect=fake):
            trials = q.grade(items, rows, [], None, None, Tokens())
            with self.assertRaisesRegex(ValueError, "identity"):
                q.grade(items, rows[::-1], [], None, None, Tokens())
        summary = q.summarize(trials)
        self.assertEqual(summary["logic"]["passed"], 0)
        self.assertEqual(summary["store"]["passed"], 10)
        total = summary["all"]
        self.assertEqual(total["passed"], 20)
        self.assertEqual(sum(total["world_buckets"].values()), 60)
        self.assertEqual(total["input"], 480)
        self.assertEqual(total["output"], 160)
        self.assertEqual(total["wall_s"], 80)
        self.assertEqual(total["peak_bytes"], 109)
        with self.assertRaises(ValueError):
            q.summarize(trials[:-1] + [trials[0]])


if __name__ == "__main__":
    unittest.main()
