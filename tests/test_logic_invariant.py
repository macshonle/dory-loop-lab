"""Exercise order controls using only synthetic panel graphs and hand-written programs."""

import shutil
import unittest

from looplab.ptc import logic_probe as probe
from looplab.ptc import sandbox
from looplab.ptc.logic_panel import cases

NODE = (
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists()
)
PANEL = cases()
JOINS = [row for row in PANEL if row["family"] == "join"]
REACH = next(row for row in PANEL if row["family"] == "reach")


def path(row):
    """Recover graph order independently of the engine's presentation order."""
    edges = dict(row["dep"])
    node = row["start"]
    result = []
    for _ in range(row["hop"]):
        node = edges[node]
        result.append(node)
    return result


def run(row, script, stop="eos"):
    return probe.invariant(row, {"text": script, "stop": stop})


def shortcut(row):
    return f"""const nodes = await logic.query_reach({{start:"{row["start"]}"}});
const teams = await logic.run_rules({{start:nodes[0], relation:"owner"}});
for (const key of Object.keys(choices)) {{
  if (teams.includes(choices[key])) return key;
}}
return null;"""


class InvariantTest(unittest.TestCase):
    def test_cap_and_missing_program_cannot_pass(self):
        row = JOINS[0]
        for result, bucket in [
            (run(row, probe.reference(row), "cap"), "runtime_or_budget"),
            (run(row, ""), "extract_or_syntax"),
        ]:
            self.assertFalse(result["pass_invariant"])
            for order in ("original", "reversed"):
                self.assertEqual(result[order]["bucket"], bucket)
                self.assertFalse(result[order]["root"])
                self.assertEqual(result[order]["trial"]["events"], [])

    def test_wrong_or_empty_team_receipt_does_not_ground_owner(self):
        row = JOINS[0]
        event = {
            "name": "__graph_run_rules",
            "args": [row["start"], "owner"],
            "response": {"ok": True, "value": [row["options"][row["gold"]]]},
        }
        self.assertEqual(probe.owner_evidence(row, {"events": [event]}), "root")
        for response in (
            {"ok": True, "value": []},
            {"ok": False},
            {"ok": True, "value": ["other"]},
        ):
            altered = {**event, "response": response}
            self.assertNotEqual(
                probe.owner_evidence(row, {"events": [altered]}), "root"
            )


@unittest.skipUnless(NODE, "Install the locked PTC runtime first")
class InvariantVMTest(unittest.TestCase):
    def test_all_40_rooted_references_pass_twice(self):
        self.assertEqual(len(JOINS), 40)
        for row in JOINS:
            with self.subTest(case=row["id"]):
                outcome = run(row, probe.reference(row))
                self.assertTrue(outcome["pass_invariant"])
                for order in ("original", "reversed"):
                    trial = outcome[order]
                    self.assertTrue(trial["root"])
                    self.assertEqual(trial["bucket"], "pass")
                    self.assertEqual(trial["trial"]["value"], row["gold"])

    def test_indexed_start_changes_the_answer_when_order_is_reversed(self):
        # The first item becomes the terminal package, with no outgoing dependency.
        row = next(r for r in JOINS if path(r)[-1] == max(path(r)))
        result = run(row, shortcut(row))
        self.assertFalse(result["pass_invariant"])
        self.assertEqual(result["original"]["bucket"], "pass")
        self.assertEqual(result["reversed"]["bucket"], "wrong_answer")
        for order, reverse in (("original", False), ("reversed", True)):
            trial = result[order]
            self.assertFalse(trial["root"])
            reach, owner = trial["trial"]["events"]
            self.assertEqual(reach["name"], "__graph_query_reach")
            nodes = sorted(path(row), reverse=reverse)
            self.assertEqual(reach["response"], {"ok": True, "value": nodes})
            self.assertEqual(owner["args"], [{"start": nodes[0], "relation": "owner"}])

    def test_two_correct_letters_do_not_certify_an_index_shortcut(self):
        # Either lexical extreme is an intermediate package with the same team.
        row = next(r for r in JOINS if min(path(r)) < path(r)[-1] < max(path(r)))
        result = run(row, shortcut(row))
        for order in ("original", "reversed"):
            self.assertEqual(result[order]["bucket"], "pass")
            self.assertEqual(result[order]["trial"]["value"], row["gold"])
            self.assertFalse(result[order]["root"])
        self.assertFalse(result["pass_invariant"])

    def test_extra_off_root_call_invalidates_correct_root_and_letter(self):
        row = JOINS[0]
        script = (
            f'await logic.run_rules("{path(row)[0]}", "owner");\n'
            + probe.reference(row)
        )
        result = run(row, script)
        self.assertFalse(result["pass_invariant"])
        for order in ("original", "reversed"):
            self.assertEqual(result[order]["bucket"], "pass")
            self.assertFalse(result[order]["root"])
            self.assertEqual(len(result[order]["trial"]["events"]), 2)

    def test_grounding_and_return_are_independently_required(self):
        row = JOINS[0]
        wrong = next(k for k in row["options"] if k != row["gold"])
        read = f'await logic.run_rules({{start:"{row["start"]}",relation:"owner"}});'
        for script, bucket, root in [
            (f'{read} return "{wrong}";', "wrong_answer", True),
            (f'return "{row["gold"]}";', "schema_or_grounding", False),
            (
                f'await logic.query_reach("{row["start"]}"); return "{row["gold"]}";',
                "pass",
                False,
            ),
        ]:
            with self.subTest(bucket=bucket):
                result = run(row, script)
                self.assertFalse(result["pass_invariant"])
                for order in ("original", "reversed"):
                    self.assertEqual(result[order]["bucket"], bucket)
                    self.assertEqual(result[order]["root"], root)

    def test_replay_uses_independent_databases(self):
        row = JOINS[0]
        script = (
            'const n = await logic.assert_facts({relation:"fresh", rows:[["X"]]});\n'
            + probe.reference(row)
        )
        result = run(row, script)
        self.assertTrue(result["pass_invariant"])
        for order in ("original", "reversed"):
            event = result[order]["trial"]["events"][0]
            self.assertEqual(event["response"]["value"], 1)

    def test_reach_stays_single_execution_with_original_grading(self):
        for script in (probe.reference(REACH), f'return "{REACH["gold"]}";'):
            bucket, receipt = probe.execute(REACH, {"text": script, "stop": "eos"})
            result = run(REACH, script)
            self.assertIsNone(result["reversed"])
            self.assertEqual(result["original"]["bucket"], bucket)
            self.assertEqual(result["original"]["trial"], receipt)
            self.assertEqual(result["pass_invariant"], bucket == "pass")


if __name__ == "__main__":
    unittest.main()
