import unittest
from collections import Counter
from copy import deepcopy

from looplab.ptc import logic_panel, logic_v2


def names(world):
    return {word for edge in world["dep"] + world["owner"] for word in edge}


class TestFreshGraphs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = logic_v2.cases()

    def test_disjoint_and_balanced(self):
        self.assertEqual(self.data, logic_v2.cases())
        seen = set().union(*map(names, logic_panel.cases()))
        self.assertEqual(len(self.data), 80)
        self.assertEqual(len({r["seed"] for r in self.data}), 80)
        counts = Counter()
        for row in self.data:
            self.assertGreater(row["seed"], 9)
            self.assertFalse(names(row) & seen)
            seen.update(names(row))
            counts[row["family"], row["hop"], row["gold"]] += 1
            for arm in logic_v2.CAPS:
                self.assertIn(row["question"], logic_v2.prompt(row, arm))
        self.assertEqual(len(counts), 40)
        self.assertEqual(set(counts.values()), {2})

    def test_lexical_endpoints_and_all_suffixes(self):
        self.assertEqual(sum(map(logic_v2.verify_world, self.data)), 180)
        for row in self.data:
            if not row["owner"]:
                continue
            expected = set(row["options"][row["gold"]])
            for reverse in (True, False):
                world = logic_v2.World(row, reverse=reverse)
                values = world.call("__graph_query_reach", {"start": row["start"]})
                for endpoint in (values[0], values[-1]):
                    returned = world.call(
                        "__graph_run_rules", {"relation": "owner", "start": endpoint}
                    )
                    self.assertTrue(set(returned) < expected)

    def test_vm_shortcut_fails_with_valid_root_read(self):
        row = self.data[-1]
        for reverse in (False, True):
            for pos in ("0", "nodes.length-1"):
                query = (
                    'const nodes = await logic.query_reach({start:"'
                    + row["start"]
                    + '"});\n'
                )
                code = query + logic_v2.reference(row).replace(
                    '"' + row["start"] + '"', f"nodes[{pos}]"
                )
                bucket, trial = logic_v2.evaluate(
                    row, "logic_ptc_192", {"text": code, "stop": "eos"}, reverse=reverse
                )
                self.assertTrue(trial["ok"] and trial["score"]["grounded"])
                self.assertEqual(bucket, "wrong_answer")
                self.assertIsNone(trial["value"])

    def test_controls_and_corruption(self):
        for row in (self.data[0], self.data[-1]):
            logic_v2.check_case(row)
        row = deepcopy(self.data[-1])
        row["owner"].pop()
        with self.assertRaises(ValueError):
            logic_v2.verify_world(row)

    def test_strict_last_line(self):
        row = self.data[0]
        gold = row["gold"]
        for text, stop, bucket in [
            ("reason\n" + gold, "eos", "pass"),
            ("reason " + gold, "eos", "extract_or_syntax"),
            (gold, "cap", "runtime_or_budget"),
        ]:
            self.assertEqual(
                logic_v2.evaluate(row, "direct_cot_192", {"text": text, "stop": stop})[
                    0
                ],
                bucket,
            )
        self.assertNotEqual(
            logic_v2.evaluate(
                row, "direct_8", {"text": "reason\n" + gold, "stop": "eos"}
            )[0],
            "pass",
        )
