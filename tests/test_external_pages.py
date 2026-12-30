"""CPU-only page comparisons. No model, VM, PTC data or archived logs."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from looplab.ptc import external_pages as pages


def answers(turn, plan, failures=()):
    return {
        (name, text): {
            "text": "fail" if name in failures else "ok",
            "stop": "eos",
            "n_in": 100 * turn,
            "emitted": 10,
        }
        for name, _, _, prompts in plan
        for text in prompts
    }


def execute(world, seed, gen):
    failed = gen["text"] == "fail"
    world.visits = getattr(world, "visits", 0) + 1
    return {
        "bucket": "schema_or_grounding" if failed else "pass",
        "score": {
            "milestones": {"state": not failed, "answer": not failed},
            "minefields": [],
        },
        "outcome": {"events": [], "value": "visible"},
        "n_in": gen["n_in"],
        "emitted": gen["emitted"],
        "blocked": 0,
        "illegal": int(failed),
        "commits": int(not failed),
        "calls": 2,
        "why": 0,
        "visits": world.visits,
    }


class TestExternalPages(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)

    def test_changed_template_rejected_before_generation(self):
        callback = Mock()
        with (
            patch.object(pages.hateoas_v2, "BINDING", "modified"),
            self.assertRaisesRegex(ValueError, "seal"),
        ):
            pages.evaluate(self.root, callback)
        callback.assert_not_called()

    def test_invalid_generation_contract(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            pages.evaluate(self.root, lambda turn, plan: {})

    @patch.object(pages.hateoas, "execute", execute)
    def test_stateful_retry_and_replay(self):
        def generate(turn, plan):
            self.assertTrue((self.root / f"page-plan-{turn}.sha256").exists())
            self.assertEqual(len(plan), 9)
            self.assertEqual({(k, cap) for _, k, cap, _ in plan}, {(4, 320)})
            if turn == 2:
                self.assertEqual([a for a, _, _, p in plan if p], ["planner-flat"])
                for text in plan[0][-1]:
                    self.assertIn("visible", text)
                    self.assertNotIn("schema_or_grounding", text)
            return answers(turn, plan, ("planner-flat",) if turn == 1 else ())

        run = pages.evaluate(self.root, generate)
        self.assertEqual(
            [(p["exposures"], p["unique"]) for p in run["plans"]], [(180, 147), (20, 9)]
        )
        summary = run["results"]["counts"]["all"]["flat"]
        self.assertEqual(
            (summary["first"], summary["pass"], summary["illegal"]), (40, 60, 20)
        )
        self.assertEqual(
            (summary["first_in"], summary["n_in"], summary["tokens"]),
            (6000, 10000, 10800),
        )
        rows, _ = pages._load(self.root)
        self.assertEqual(sum(t[-1]["visits"] == 2 for t in rows.values()), 20)
        self.assertEqual(run, pages.evaluate(self.root, generate))
        with self.assertRaisesRegex(ValueError, "replay drift"):
            pages.evaluate(self.root, answers)
        with (self.root / "traces.jsonl").open("ab") as f:
            f.write(b" ")
        with self.assertRaisesRegex(ValueError, "receipts"):
            pages._load(self.root)

    @patch.object(pages.hateoas, "execute", execute)
    def test_comparison_tables(self):
        k2, k4, qwen = (self.root / name for name in ("k2", "k4", "qwen"))
        one = pages.evaluate(qwen, answers)
        self.assertEqual(len(one["plans"]), 1)
        pages.evaluate(k2, lambda t, p: answers(t, p, ("planner-flat",)))
        old = pages.evaluate(k4, lambda t, p: answers(t, p, ("pipeline-flat",)))
        with (
            patch.object(pages.page_panel, "OUT", k4),
            patch.object(pages, "K4_TRACES", old["traces"]),
        ):
            md = pages.tables(qwen, k2)
        self.assertIn("| Planner | Flat | 20 | 0 → 0 | 20 → 20 | 20 → 20 |", md)
        self.assertIn("| All | Flat | 60 | 20/0, 1.90735e-06 | 20/0, 1.90735e-06 |", md)
        self.assertIn("| Planner by goal | Flat | 9 | 9/0, 0.00390625 | 0/0, 1 |", md)
        self.assertIn("| All | Flat → Page | 60 | 0/0, 1 | 0/0, 1 |", md)
