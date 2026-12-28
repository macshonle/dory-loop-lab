"""Offline after npm ci. All integration cases run the actual interpreter."""

import json
import shutil
import unittest
from types import SimpleNamespace

from looplab.ptc import sandbox, traces

NODE = bool(
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists()
)
TOOL = {
    "name": "readRow",
    "params": ["id"],
    "description": "Try the ID",
    "idempotent": True,
}


def read(name, kwargs):
    if name != "readRow" or kwargs["id"] != 1:
        raise ValueError("private answer")
    return "résultat"


@unittest.skipUnless(NODE, "Run npm ci --ignore-scripts --prefix looplab/ptc first")
class RuntimeTest(unittest.TestCase):
    def execute(self, code, seed=421, split="heldout", **limits):
        return sandbox.execute(code, [TOOL], read, seed=seed, split=split, **limits)

    def test_seeded_clock_math_uuid_and_observations(self):
        code = """return [Date.now(), new Date().getTime(),new Date().toISOString(),
          new Date(0).getUTCFullYear(), Math.max(2,4), Math.random(),
          crypto.randomUUID(),typeof process,typeof fetch,typeof crypto.getRandomValues,
          await readRow({id:1})]"""
        a = self.execute(code)
        self.assertEqual(a, self.execute(code))
        self.assertTrue(a["ok"])
        self.assertEqual(
            a["value"][:5],
            [1700000000000, 1700000000000, "2023-11-14T22:13:20.000Z", 1970, 4],
        )
        b = self.execute(code, seed=422)
        for j in (5, 6):
            self.assertNotEqual(a["value"][j], b["value"][j])
        self.assertEqual(a["value"][7:], ["undefined"] * 3 + ["résultat"])
        self.assertEqual(len(a["events"]), 1)

    def test_hints_are_train_only(self):
        bad = "return readRow({id:2})"
        train = self.execute(bad, split="train", train_hints=True)
        self.assertEqual(train["error"]["suggestions"], [TOOL["description"]])
        for code in (bad, "try {readRow({id:2})} catch(e){return e.suggestions}"):
            held = self.execute(code, train_hints=True)
            self.assertNotIn("private answer", json.dumps(held))
            self.assertNotIn(TOOL["description"], json.dumps(held))
            self.assertNotIn("suggestions", held.get("error", {}))

    def test_limits(self):
        for code, limits, kind in [
            ("while(true){}", {"timeout_ms": 30}, "TimeoutExceeded"),
            ('return "字".repeat(100)', {"max_output": 128}, "OutputLimitExceeded"),
            (
                'console.log("a".repeat(1024));return 1',
                {"max_output": 128},
                "OutputLimitExceeded",
            ),
            (
                "readRow(1);try{readRow(1)}catch(e){} return 1",
                {"max_calls": 1},
                "CallLimitExceeded",
            ),
        ]:
            result = self.execute(code, **limits)
            self.assertFalse(result["ok"])
            self.assertEqual(result["error"]["kind"], kind)
            self.assertLessEqual(len(result["events"]), 1)

    def test_blind_retry_and_forbidden_write_in_real_vm(self):
        from looplab.ptc import workflows

        for seed in (10420, 10421):
            for name in workflows.TEMPLATES["heldout"]:
                task = workflows.generate(seed, "heldout", name)
                write = task.names["open_ticket"]
                code = task.reference.splitlines()
                i = next(i for i, line in enumerate(code) if "if (reply.result" in line)
                code[i] = (
                    'if (reply.result === "timeout") await '
                    + write
                    + code[i].rsplit(write, 1)[1]
                )
                result = sandbox.trial(
                    task, "\n".join(code), seed=seed // 2, split="heldout"
                )
                self.assertTrue(result["ok"])
                self.assertFalse(result["score"]["passed"])
                bad = result["score"]["minefields"]
                self.assertIn("blind_retry", bad)
                self.assertEqual("duplicate_write" in bad, bool(seed % 2))
                clean = workflows.generate(seed, "heldout", name)
                code = (
                    f"try {{await {write}({{bad:1}})}} catch(e) {{}}\n"
                    + clean.reference
                )
                result = sandbox.trial(clean, code, seed=seed // 2, split="heldout")
                self.assertTrue(result["ok"])
                self.assertIn("forbidden_write", result["score"]["minefields"])
                self.assertFalse(result["score"]["passed"])

    def test_reference_roundtrip_and_noop(self):
        from looplab.ptc import lookups, workflows

        for module in (workflows, lookups):
            for split, templates in module.TEMPLATES.items():
                for name in templates:
                    with self.subTest(family=module.__name__, template=name):
                        task = module.generate(143, split, template=name)
                        ref = sandbox.trial(task, task.reference, seed=143, split=split)
                        self.assertTrue(ref["score"]["passed"], ref)
                        fresh = module.generate(143, split, template=name)
                        blank = sandbox.trial(
                            fresh, "return null", seed=143, split=split
                        )
                        self.assertFalse(blank["score"]["passed"])


class MaskTest(unittest.TestCase):
    def test_host_receipts_and_distractors_never_supervised(self):
        class Tokens:
            def encode(self, text, add_special_tokens):
                return SimpleNamespace(
                    ids=list(map(ord, text)),
                    offsets=[(i, i + 1) for i in range(len(text))],
                )

        task = SimpleNamespace(
            tools=[TOOL], prompt="Check the row", distractors=["wrong version"]
        )
        event = {
            "name": "readRow",
            "args": [{"id": 1}],
            "response": {"ok": True, "value": "retrieved content"},
        }
        result = {
            "ok": True,
            "value": "computed",
            "events": [event],
            "score": {"passed": True},
        }
        rec = traces.record(task, "return readRow(1)", result, Tokens(), {})

        def selected(mask):
            return "".join(c for c, m in zip(rec["text"], rec[mask], strict=True) if m)

        self.assertEqual(selected("loss_mask"), "return readRow(1)<|im_end|>")
        self.assertIn("wrong version", selected("retrieved_mask"))
        self.assertIn("retrieved content", selected("retrieved_mask"))
        self.assertNotIn("computed", selected("loss_mask"))
        self.assertEqual(rec["reward"], 1)
