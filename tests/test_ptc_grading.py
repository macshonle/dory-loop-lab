"""No model calls, prompts, evaluation worlds or stored examples needed."""

import shutil
import unittest

from looplab.ptc import sandbox
from looplab.ptc.grading import BUCKETS, classify


class TaxonomyTest(unittest.TestCase):
    def test_skipped_lookup_vs_failed_state(self):
        skipped = {
            "ok": True,
            "events": [],
            "score": {"passed": False, "milestones": {"scan": False, "answer": False}},
        }
        self.assertEqual(classify(skipped, family="workflow"), "schema_or_grounding")
        skipped["events"].append({"response": {"ok": True}})
        self.assertEqual(classify(skipped, family="workflow"), "state_or_minefield")
        skipped["score"]["milestones"] = {
            "entity": True,
            "property": False,
            "answer": True,
        }
        self.assertEqual(classify(skipped, family="store"), "schema_or_grounding")
        skipped["score"]["milestones"] = {"lookup": True, "answer": False}
        for family in ("workflow", "knowledge", "store"):
            self.assertEqual(classify(skipped, family=family), "wrong_answer")
        skipped["score"]["grounded"] = False
        self.assertEqual(classify(skipped, family="store"), "schema_or_grounding")

    def test_primary_bucket_on_mixed_failure(self):
        result = {
            "ok": False,
            "error": {"kind": "ExecutionFailure"},
            "score": {"passed": False, "milestones": {"state": False, "answer": False}},
        }
        self.assertEqual(
            classify(result, family="workflow", schema=True), "runtime_or_budget"
        )
        for name in (
            "blind_retry",
            "forbidden_write",
            "unverified_write",
            "unresolved_timeout",
            "duplicate_write",
        ):
            result["score"]["minefields"] = [name]
            self.assertEqual(classify(result, family="workflow"), "state_or_minefield")
        result["score"]["minefields"] = ["wrong_qid"]
        self.assertEqual(classify(result, family="store"), "schema_or_grounding")
        for kind in (
            "CallLimitExceeded",
            "TimeoutExceeded",
            "WallTimeout",
            "OutputLimitExceeded",
        ):
            result["error"] = {"kind": kind}
            self.assertEqual(classify(result), "runtime_or_budget")

    def test_guards_and_missing_extraction(self):
        self.assertEqual(classify(None, syntax=True), "extract_or_syntax")
        complete = {
            "ok": True,
            "score": {"passed": True, "milestones": {"answer": True}},
        }
        self.assertEqual(classify(complete), "pass")
        self.assertEqual(classify(complete, schema=True), "schema_or_grounding")
        self.assertEqual(classify(complete, syntax=True), "extract_or_syntax")
        no_source = {
            "ok": False,
            "error": {
                "kind": "ExecutionFailure",
                "message": "ReferenceError: Unknown identifier 'read'.\n    at <program>:2:3",
            },
        }
        self.assertEqual(classify(no_source), "schema_or_grounding")


class TinyFixture:
    def __init__(self):
        self.tools = [
            {"name": "sample", "params": ["number"], "idempotent": True},
            {"name": "append", "params": ["number"], "idempotent": False},
        ]
        self.found = False

    def call(self, name, kwargs):
        if name != "sample" or kwargs["number"] != 17:
            raise ValueError("Invalid request")
        self.found = True
        return "peach"

    def score(self, value):
        steps = {"lookup": self.found, "answer": value == "peach"}
        return {"passed": all(steps.values()), "minefields": [], "milestones": steps}


@unittest.skipUnless(
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists(),
    "Run npm ci --ignore-scripts --prefix looplab/ptc first",
)
class VMTest(unittest.TestCase):
    @staticmethod
    def category(code, **limits):
        result = sandbox.trial(TinyFixture(), code, seed=8, split="train", **limits)
        return classify({**result, "code": code})

    def test_all_six_outcomes(self):
        categories = {
            "return {": "extract_or_syntax",
            'throw new SyntaxError("guest error")': "runtime_or_budget",
            "return await noSuchAPI({number:17})": "schema_or_grounding",
            "return await append({typo:1})": "state_or_minefield",
            'sample(17); return "pear"': "wrong_answer",
            "return await sample({number:17})": "pass",
        }
        self.assertEqual(set(categories.values()), set(BUCKETS))
        for code, expected in categories.items():
            with self.subTest(code=code):
                self.assertEqual(self.category(code), expected)

    def test_callee_vs_local(self):
        for code in [
            "function f(){\n  return api.read({});\n} return f()",
            'const x = "🌱"; return (missing)({value:x});',
            "return bogus?.({})",
        ]:
            self.assertEqual(self.category(code), "schema_or_grounding")
        for code in [
            "return sample({number:missing})",
            "if (false) missing(); return missing;",
            "throw new ReferenceError(\"Unknown identifier 'sample'.\")",
        ]:
            self.assertEqual(self.category(code), "runtime_or_budget")

    def test_rejected_calls_survive_catch_and_limits(self):
        self.assertEqual(
            self.category("try {sample({id:17})} catch {} return sample(17);"),
            "schema_or_grounding",
        )
        self.assertEqual(
            self.category('try {append(17)} catch {} throw new Error("later")'),
            "state_or_minefield",
        )
        self.assertEqual(
            self.category("sample(17); return sample(17)", max_calls=1),
            "runtime_or_budget",
        )
        self.assertEqual(
            self.category('return "x".repeat(300)', max_output=80), "runtime_or_budget"
        )


if __name__ == "__main__":
    unittest.main()
