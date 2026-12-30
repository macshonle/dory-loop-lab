import unittest
from itertools import product

from looplab.ptc.logic import Logic, LogicLimit


def usage(engine):
    return engine.rows, engine.peak_rows, engine.steps


def fan_in(**caps):
    engine = Logic(**caps)
    engine.assert_facts("dep", [["s", "a"], ["s", "b"]])
    engine.assert_facts("owner", [["a", "team"], ["b", "team"]])
    return engine


class LogicTest(unittest.TestCase):
    def test_all_directed_three_node_graphs_against_transitive_closure(self):
        nodes = "abc"
        edges = list(product(nodes, repeat=2))
        for mask in range(1 << len(edges)):
            initial = [e for i, e in enumerate(edges) if mask & (1 << i)]
            closure = set(initial)
            # Independent Warshall recurrence, including loops and diamonds.
            for mid in nodes:
                closure |= {
                    (a, b)
                    for a, b in edges
                    if (a, mid) in closure and (mid, b) in closure
                }
            engine = Logic()
            if initial:
                engine.assert_facts("dep", [list(e) for e in reversed(initial)])
            engine.assert_facts("marked", [["b"], ["c"]])
            engine.assert_facts("owner", [["c", "red"], ["c", "blue"], ["a", "red"]])
            for start in nodes:
                reached = {v for u, v in closure if u == start}
                self.assertEqual(engine.query_reach(start), sorted(reached))
                self.assertEqual(
                    engine.run_rules(start, "marked"), sorted(reached & {"b", "c"})
                )
                expected = set()
                if "a" in reached:
                    expected.add("red")
                if "c" in reached:
                    expected.update(("red", "blue"))
                self.assertEqual(engine.run_rules(start, "owner"), sorted(expected))

    def test_missing_relations_and_new_assertions(self):
        engine = Logic()
        self.assertEqual(engine.query_reach("x"), [])
        facts = [["x", "z"], ["x", "z"], ["b", "a"]]
        self.assertEqual(engine.assert_facts("dep", facts), 2)
        facts[0][1] = "changed"
        self.assertEqual(engine.query_reach("x"), ["z"])
        self.assertEqual(engine.run_rules("x", "missing"), [])
        self.assertEqual(engine.assert_facts("dep", [["z", "b"], ["x", "z"]]), 1)
        answers = engine.query_reach("x")
        self.assertEqual(answers, ["a", "b", "z"])
        answers.clear()
        self.assertEqual(engine.query_reach("x"), ["a", "b", "z"])
        self.assertEqual(engine.run_rules("x", "dep"), ["a", "b"])

    def test_join_budget_is_charged_before_projection(self):
        for cap, reason in [({"max_rows": 7}, "Row"), ({"max_steps": 15}, "Step")]:
            engine = fan_in(**cap)
            before = usage(engine)
            with self.assertRaisesRegex(LogicLimit, reason):
                engine.run_rules("s", "owner")
            self.assertEqual(usage(engine), before)
            self.assertEqual(engine.query_reach("s"), ["a", "b"])
        engine = fan_in(max_rows=8, max_steps=17)
        self.assertEqual(engine.run_rules("s", "owner"), ["team"])
        self.assertEqual(usage(engine), (4, 8, 17))
        with self.assertRaisesRegex(LogicLimit, "Step"):
            engine.query_reach("no-output")
        self.assertEqual(usage(engine), (4, 8, 17))

    def test_repeated_assertions_and_query_costs(self):
        engine = Logic(max_rows=2, max_steps=9)
        self.assertEqual(engine.assert_facts("dep", [["x", "y"]]), 1)
        self.assertEqual(engine.assert_facts("dep", [["x", "y"]]), 0)
        self.assertEqual(engine.query_reach("x"), ["y"])
        self.assertEqual(usage(engine), (1, 2, 9))
        with self.assertRaisesRegex(LogicLimit, "Step"):
            engine.assert_facts("dep", [["x", "y"]])
        self.assertEqual(usage(engine), (1, 2, 9))

    def test_no_partial_mutation_on_row_overflow(self):
        engine = Logic(max_rows=3)
        engine.assert_facts("dep", [["x", "y"], ["z", "w"]])
        before = usage(engine)
        with self.assertRaisesRegex(LogicLimit, "Row"):
            engine.assert_facts("dep", [["y", "x"], ["w", "z"]])
        self.assertEqual(usage(engine), before)
        self.assertEqual(engine.query_reach("x"), ["y"])
        engine.assert_facts("active", [["y"]])
        before = usage(engine)
        with self.assertRaisesRegex(LogicLimit, "Row"):
            engine.query_reach("x")
        self.assertEqual(usage(engine), before)
        self.assertEqual(engine.query_reach("y"), [])

    def test_invalid_batches_and_names(self):
        for n in [0, -1, True, None, "3", 1.5]:
            with self.assertRaises(ValueError):
                Logic(max_rows=n)
            with self.assertRaises(ValueError):
                Logic(max_steps=n)
        engine = Logic()
        for batch in (
            None,
            [],
            ["xy"],
            [("x", "y")],
            [[]],
            [["x"]],
            [["a", "b", "c"]],
            [["x", "y"], ["x"]],
        ):
            with self.assertRaises(ValueError):
                engine.assert_facts("dep", batch)
        for x in ("", " space", "a\n", "n" * 129, True, 1, None, ["x"], {}):
            with self.assertRaises(ValueError):
                engine.assert_facts("dep", [["x", "y"], ["y", x]])
            with self.assertRaises(ValueError):
                engine.query_reach(x)
        for relation in ("", "bad predicate", "r" * 33, "rule(X)", None, 1):
            with self.assertRaises(ValueError):
                engine.assert_facts(relation, [["x", "y"]])
            with self.assertRaises(ValueError):
                engine.run_rules("x", relation)
        self.assertEqual(usage(engine), (0, 0, 0))
        engine.assert_facts("visible", [["y"]])
        with self.assertRaises(ValueError):
            engine.assert_facts("visible", [["x", "y"]])
        self.assertEqual(usage(engine), (1, 1, 2))
        self.assertEqual(engine.query_reach("x"), [])


if __name__ == "__main__":
    unittest.main()
