"""Synthetic graph only. Never open the benchmark databases here."""

import shutil
import sqlite3
import unittest

from looplab.ptc import sandbox
from looplab.store import index, tools
from looplab.store.autonomous import StoreTask, prompt

NODE = (
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists()
)


def select(qid="Q11", pid="P8"):
    return {"query": f"SELECT ?value WHERE {{ wd:{qid} wdt:{pid} ?value . }} LIMIT 2"}


class AutonomousTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        index.initialize(self.db)
        index.insert_graph(
            self.db,
            [
                ("Q11", "Copper Mill", "P8", "workshop", "Q43", "Orchid", {}),
                # Two distractors with the correct label. A shortcut through
                # either must fail even when the returned answer is identical.
                ("Q12", "Copper Mine", "P8", "workshop", "Q43", "Orchid", {}),
                ("Q11", "Copper Mill", "P9", "supplier", "Q43", "Orchid", {}),
            ],
            "fiction",
        )

    def make(self, expected="Orchid"):
        return StoreTask(self.db, "Copper Mill", "workshop", expected)

    def linked(self, task):
        task.call("search_entity", {"name": "Copper"})
        task.call("list_properties", {"qid": "Q11"})

    def test_plain_prompt_and_guess(self):
        task = self.make()
        self.assertEqual(
            task.prompt,
            "What is the workshop of Copper Mill? Return only the exact label.",
        )
        self.assertEqual(task.prompt, prompt("Copper Mill", "workshop"))
        self.assertEqual(task.prompt, self.make("Tulip").prompt)
        self.assertEqual(task.tools, index.TOOLS)
        guess = task.grade("Orchid")
        self.assertTrue(guess["answer_correct"])
        self.assertFalse(guess["passed"])
        self.assertFalse(guess["grounded"])
        self.assertEqual(
            guess["milestones"],
            {"entity": False, "property": False, "lookup": False, "answer": True},
        )

    def test_linked_lookup_and_exact_answer(self):
        task = self.make()
        self.linked(task)
        self.assertFalse(task.score("Orchid")["passed"])
        hits = task.call("query_sparql", select())
        self.assertEqual(hits, [{"value": "Q43", "label": "Orchid"}])
        self.assertTrue(task.score(hits[0]["label"])["passed"])
        for value in ("Q43", "orchid", "Orchid ", ["Orchid"], hits[0], None):
            with self.subTest(value=value):
                score = task.score(value)
                self.assertTrue(score["grounded"])
                self.assertFalse(score["answer_correct"])
                self.assertFalse(score["passed"])

    def test_no_retroactive_grounding(self):
        task = self.make()
        task.call("query_sparql", select())
        self.linked(task)
        self.assertFalse(task.score("Orchid")["milestones"]["lookup"])
        task.call("query_sparql", select())
        result = task.score("Orchid")
        self.assertEqual(result["minefields"], ["unseen_pid", "unseen_qid"])
        self.assertTrue(result["milestones"]["lookup"])
        self.assertFalse(result["grounded"])
        self.assertFalse(result["passed"])

    def test_wrong_and_unseen_ids(self):
        for query, field in [
            (select("Q12"), "wrong_qid"),
            (select(pid="P9"), "wrong_pid"),
            (select("Q13"), "unseen_qid"),
            (select(pid="P7"), "unseen_pid"),
        ]:
            with self.subTest(field=field):
                task = self.make()
                self.linked(task)
                rows = task.call("query_sparql", query)
                self.assertEqual(rows, index.Store(self.db).call("query_sparql", query))
                self.assertEqual(task.score("Orchid")["minefields"], [field])
                self.assertFalse(task.score("Orchid")["passed"])

    def test_properties_only_count_for_prior_matching_entity(self):
        task = self.make()
        task.call("list_properties", {"qid": "Q11"})
        task.call("search_entity", {"name": "Copper"})
        task.call("list_properties", {"qid": "Q12"})
        task.call("query_sparql", select())
        score = task.score("Orchid")
        self.assertFalse(score["milestones"]["property"])
        self.assertFalse(score["milestones"]["lookup"])
        self.assertEqual(score["minefields"], ["unseen_pid", "unseen_qid", "wrong_qid"])

    def test_invalid_request_survives_recovery(self):
        task = self.make()
        for op, args in (
            ("query_sparql", {"query": "malformed"}),
            ("list_properties", {"qid": "Q0"}),
            ("no_tool", {}),
        ):
            with self.assertRaises(ValueError):
                task.call(op, args)
        self.linked(task)
        task.call("query_sparql", select())
        self.assertEqual(task.score("Orchid")["minefields"], ["invalid_request"])
        self.assertFalse(task.score("Orchid")["passed"])

    def test_stale_expected_label(self):
        task = self.make("Tulip")
        self.linked(task)
        self.assertEqual(task.call("query_sparql", select())[0]["label"], "Orchid")
        self.assertFalse(task.score("Tulip")["passed"])

    @unittest.skipUnless(NODE, "npm ci --ignore-scripts --prefix looplab/ptc")
    def test_live_sandbox(self):
        code = tools.reference("Copper Mill", "workshop")
        result = sandbox.trial(self.make(), code, seed=421, split="heldout")
        self.assertTrue(result["score"]["passed"], result)
        self.assertEqual(len(result["events"]), 3)
        guess = sandbox.trial(
            self.make(), 'return "Orchid";', seed=421, split="heldout"
        )
        self.assertTrue(guess["ok"])
        self.assertFalse(guess["score"]["passed"])
