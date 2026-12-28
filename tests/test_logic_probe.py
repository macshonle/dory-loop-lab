"""No weights or network needed to check the scoring and bridge."""

import shutil
import unittest

from looplab.ptc import logic_probe as probe
from looplab.ptc import sandbox
from looplab.ptc.logic import LogicLimit
from looplab.ptc.logic_panel import cases

NODE = (
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists()
)


class TestLogicProbe(unittest.TestCase):
    def setUp(self):
        self.reach, self.join = cases()[0::40]

    def test_prompt_pairing_and_gold_isolation(self):
        for row in [self.reach, self.join]:
            a, b = (probe.prompt(row, m) for m in ("direct", "logic"))
            self.assertEqual(
                a.split("<|im_start|>user")[-1], b.split("<|im_start|>user")[-1]
            )
            self.assertNotIn("logic.", a)
            self.assertIn("logic.", b)
            for m in ("direct", "logic"):
                self.assertEqual(
                    probe.prompt(row, m), probe.prompt({**row, "gold": "sentinel"}, m)
                )

    def test_evidence_validates_start(self):
        row = self.reach
        graph = probe.Graph(row)
        graph.call("__graph_query_reach", {"start": row["options"]["A"]})
        self.assertFalse(graph.score(row["gold"])["passed"])
        graph.call("__graph_query_reach", {"start": row["start"]})
        self.assertTrue(graph.score(row["gold"])["passed"])
        with self.assertRaises(ValueError):
            graph.call(
                "__graph_assert_facts", {"relation": "dep", "rows": [["N", "T"]]}
            )
        self.assertFalse(graph.score(row["gold"])["passed"])

    def test_exhaustion_sticks(self):
        graph = probe.Graph(self.reach)
        graph.engine.max_steps = graph.engine.steps
        with self.assertRaises(LogicLimit):
            graph.call("__graph_query_reach", {"start": self.reach["start"]})
        graph.engine.max_steps = 1000
        with self.assertRaises(LogicLimit):
            graph.call("__graph_query_reach", {"start": self.reach["start"]})

    def test_output_contract(self):
        row = self.join
        self.assertEqual(
            probe.direct(row, {"text": row["gold"], "stop": "eos"})[0], "pass"
        )
        self.assertEqual(
            probe.direct(row, {"text": "A or B", "stop": "eos"})[0], "extract_or_syntax"
        )
        for score in (probe.direct, probe.execute):
            self.assertEqual(
                score(row, {"text": row["gold"], "stop": "cap"})[0], "runtime_or_budget"
            )

    @unittest.skipUnless(NODE, "Install the locked PTC runtime first")
    def test_all_three_methods_in_vm(self):
        for row in (self.reach, self.join):

            def attempt(script, row=row):
                return probe.execute(row, {"text": script, "stop": "eos"})

            self.assertEqual(attempt(probe.reference(row))[0], "pass")
            self.assertEqual(
                attempt('return "' + row["gold"] + '";')[0], "schema_or_grounding"
            )
            result = attempt(
                'await logic.assert_facts({relation:"flag",rows:[["LHS"]]});\n'
                + probe.reference(row)
            )
            self.assertEqual(result[0], "pass")
            self.assertEqual(len(result[1]["events"]), 2)
            invalid = attempt(
                'try {await logic.assert_facts({relation:"owner",rows:[["G","V"]]});} catch (e) {}\n'
                + probe.reference(row)
            )
            self.assertEqual(invalid[0], "schema_or_grounding")
