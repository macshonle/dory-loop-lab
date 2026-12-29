import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from looplab.ptc import aim_graph as g
from looplab.ptc import logic_v2 as v


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.cases = v.cases()
        self.join = self.cases[40]

    def test_base_and_reversal(self):
        for case in self.cases:
            for method, arm in (("base", g.PROGRAM), ("written", g.COT)):
                orig = g.prompt(case, "original", method)
                self.assertEqual(orig, v.prompt(case, arm))
                alt = g.prompt(case, "flipped", method)
                self.assertNotEqual(orig, alt)
                self.assertEqual(orig.splitlines()[-2:], alt.splitlines()[-2:])
                self.assertEqual(sorted(orig.split()), sorted(alt.split()))

    def test_factorial(self):
        for arm in g.ARMS:
            text = g.prompt(self.join, "original", arm)
            self.assertEqual(g.DOC in text, arm in ("both", "doc"))
            self.assertEqual(g.DEMO in text, arm in ("both", "example"))
            self.assertIn(g.logic_v2.v1.SAMPLE.replace("Oak", "Birch"), text)
        with self.assertRaises(ValueError):
            g.prompt(self.cases[1], "flipped", "doc")

    def test_worked_example_runs_in_both_orders(self):
        case = {
            "dep": [["Willow", "Marsh"], ["Marsh", "Dune"]],
            "owner": [["Marsh", "Blue"], ["Dune", "Red"]],
            "gold": "B",
            "start": "Willow",
            "options": {"A": ["Blue", "Green"], "B": ["Red", "Blue"]},
        }
        row = {"stop": "eos", "text": g.DEMO.split("Response:\n")[1]}
        for trial in g.grade(case, "both", row).values():
            self.assertTrue(g.aim_audit.inspect_join(case, trial)["strict"])

    def test_retry_uses_exact_exception_never_label(self):
        code = (
            'const nodes = await logic.query_reach({start:"'
            + self.join["start"]
            + '"});\nreturn await logic.run_rules({start:nodes,relation:"owner"});'
        )
        normal = g.grade(self.join, "base", {"stop": "eos", "text": code})["normal"]
        self.assertEqual(normal["trial"]["error"]["kind"], "ToolError")
        msg = normal["trial"]["error"]["message"]
        text = g.retry("request", code, normal)
        self.assertIn(msg, text)
        self.assertIn(code, text)
        self.assertIn(g.RETRY.format(msg), text)
        for code in ("return null;", "return 'A';", "let = ;", v.reference(self.join)):
            order = g.grade(self.join, "doc", {"stop": "eos", "text": code})["normal"]
            self.assertIsNone(g.retry("request", code, order))
        self.assertIsNone(g.retry("request", "incomplete", {**normal, "stop": "cap"}))

    def test_offline_journal_validation(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)
            plan = [(self.join, "example")]
            raw = {
                "request": g.greedy.fingerprint(
                    [
                        {
                            "plan": g.greedy.fingerprint(
                                [[self.join["id"], "example"]]
                            ),
                            "n": 1,
                            "variant": "K2",
                            "k": 2,
                            "seal": "abc",
                        },
                        0,
                        [[self.join["id"], "example"]],
                    ]
                ),
                "rows": [{"text": "", "stop": "eos", "emitted": 1, "tokens": []}],
                "timing": {},
            }
            g.write(f / "batch-00.json", {**raw, "hash": g.greedy.fingerprint(raw)})
            g.journal(f, "K2", plan, "abc", runner=object())
            self.assertIn(self.join["id"], g.journal(f, "K2", plan, "abc"))
            with self.assertRaises(ValueError):
                g.journal(f, "K2", plan, "different")
            with self.assertRaises(ValueError):
                g.journal(f, "K2", plan + plan, "abc")

    def test_schedule(self):
        calls = []

        def log(seal, variant, order, arm, cases, runner):
            calls.append((variant, order, arm, cases[0]["family"]))
            self.assertEqual(len(cases), 40)
            return []

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(g, "ROOT", Path(d)),
            patch.object(g, "evaluate_arm", log),
        ):
            from contextlib import nullcontext
            from types import SimpleNamespace

            with patch.object(g.aim_budget, "k4_budget2", return_value=nullcontext()):
                g.run("test", SimpleNamespace(net=None))
        self.assertEqual(len(calls), 38)
        self.assertEqual(len(set(calls)), 38)
