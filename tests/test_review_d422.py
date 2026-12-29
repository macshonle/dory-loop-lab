"""CPU fixtures for the second Dory D run. No checkpoint or GPU required."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from looplab import review_d422 as q


def examples():
    return [
        dict(qid=f"Q{i}", pid="P1", name=f"Item {i}", relation="color",
             split="counterfactual" if i < 20 else "popqa_tail" if i < 40 else "post_cutoff",
             edited="B" if i < 20 else None, original_text="red", edited_text="blue")
        for i in range(64)
    ]


class ReviewTests(unittest.TestCase):
    def test_k4_zero_shot_only(self):
        cases = examples()
        _, supplied = q.store_control.design(cases)
        with (
            patch.object(q, "_check_manifest"),
            patch.object(q.baseline, "manifest", return_value={}),
            patch.object(q, "SUPPLIED", q.greedy.fingerprint(supplied)),
        ):
            plans, data = q.design(cases)
        self.assertEqual(set(plans), {"baseline", "logic", "a1"})
        self.assertEqual(
            [(a, k, c, len(set(s))) for plan, _ in plans.values() for a, k, c, s in plan],
            [("store-0", 4, 256, 64), ("knowledge-0", 4, 384, 56),
             ("workflow-0", 4, 512, 16), ("supplied_program", 4, 256, 84),
             ("logic_ptc_192", 4, 192, 80)],
        )
        capped = {(k, c, s): {"text": "return 1;", "stop": "cap"}
                  for plan, _ in plans.values() for _, k, c, strings in plan for s in strings}
        by_id = {(r["qid"], r["pid"]): r for r in cases}
        with patch.object(q.sandbox, "execute", side_effect=AssertionError("Cap ran")):
            ptc = list(q._ptc(data["baseline"], capped, by_id, None, None))
            a1 = list(q._a1(data["a1"], capped, plans["a1"][0][0][-1]))
        self.assertEqual(q._counts("baseline", ptc)["caps"], 172)
        self.assertTrue(all(r["shot"] == 0 and r["k"] == 4 and "latency_s" not in r for r in ptc))
        self.assertEqual(q._counts("a1", a1), dict(caps=84, passed=0))

    def test_both_orders_and_fault_accounting(self):
        graphs = q.logic_v2.cases()
        prompts = [q.logic_v2.prompt(g, q.PROGRAM) for g in graphs]
        outputs = {(4, 192, s): {"text": "return 1;", "stop": "eos"} for s in prompts}
        fault = dict(kind="ExecutionFailure",
                     message="TypeError: The called value is not a function.\n at <program>:3:1")

        def grade(case, arm, gen, *, reverse):
            if reverse and case["family"] == "join":
                return "runtime_or_budget", {"error": fault}
            return "pass", {}

        with (
            patch.object(q, "_sites", return_value=[[[3, 1]]] * 80),
            patch.object(q.logic_v2, "evaluate", side_effect=grade),
        ):
            rows = list(q._logic(graphs, outputs, prompts))
        result = q._counts("logic", rows)
        self.assertEqual(result["passed"], 40)
        self.assertEqual(result["join_equals_programs"], 40)
        self.assertEqual(result["join_equals_faults"], dict(normal=0, reversed=40))
        self.assertFalse(q._fault({"error": fault}, [[3, 2]]))
        with self.assertRaises(ValueError):
            q._counts("logic", rows[1:])

    def test_acorn_counts_calls_only(self):
        try:
            q.sandbox.runtime()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        self.assertEqual(q._sites([
            '// a.equals(x)\nreturn "a.equals(x)";', '  choices[k].equals (t);',
            'choices.equals;', 'const x = ',
        ]), [[], [[1, 3]], [], None])

    def test_replay_rejects_changed_journal(self):
        class Fixture:
            def encode(self, text, **options):
                return [1] if not options else type("Encoded", (), {"ids": [1]})()

            def decode(self, *args, **kwargs):
                if kwargs:
                    return "x"
                return [dict(text="x", tokens=[100], emitted=2, stop="eos")], {}

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            args = root, [("store-0", 4, 256, ["prompt"])], 16, Fixture(), {"adapter": "test"}
            rows = q._journal(*args, Fixture())
            self.assertEqual(rows, q._journal(*args, None))
            batch = root / "batch-0001.json"
            batch.write_bytes(batch.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "drift"):
                q._journal(*args, None)


if __name__ == "__main__":
    unittest.main()
