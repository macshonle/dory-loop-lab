import shutil
import unittest

from looplab.ptc import sandbox
from looplab.ptc.pipeline import RULES, Pipeline, signature


def prepare(task):
    source = task.call("source", {"project": task.project})["source"]
    manifest = task.call("manifest", {"source": source})["manifest"]
    return task.call("check", {"manifest": manifest})["check"]


class PipelineTest(unittest.TestCase):
    def test_matched_arms_and_distinct_seeds(self):
        receipts = []
        for seed in (17, 18):
            flat, page = (Pipeline(seed, arm) for arm in ("flat", "page"))
            self.assertEqual(flat.prompt, page.prompt)
            self.assertEqual(flat.reference, page.reference)
            self.assertEqual(flat.tools, page.tools[:-1])
            self.assertEqual(page.tools[-1]["name"], "whyBlocked")
            self.assertEqual(
                [t["name"] for t in flat.tools if not t["idempotent"]], ["publish"]
            )
            checks = [prepare(t) for t in (flat, page)]
            self.assertEqual(*checks)
            outputs = [
                t.call("publish", {"check": check})["receipt"]
                for t, check in zip((flat, page), checks, strict=True)
            ]
            self.assertEqual(*outputs)
            receipts.append(outputs[0])
        self.assertNotEqual(*receipts)

    def test_page_reflects_only_materialized_refs(self):
        t = Pipeline(2, "page")
        self.assertIn(signature("source"), t.page())
        values = {"project": t.project}
        for op, (required, effect, _) in RULES.items():
            self.assertIn(signature(op), t.page())
            self.assertFalse(t.call("whyBlocked", {"action": op})["blocked"])
            before = t.page()
            reply = t.call(op, {required: values[required]})
            self.assertNotIn(reply[effect], before)
            values[effect] = reply[effect]
            if op != "publish":
                self.assertIn(reply[effect], t.page())
                again = t.call(op, {required: values[required]})
                self.assertEqual(reply, again)
        self.assertEqual(t.commits, 1)
        receipt = values["receipt"]
        for text in [
            t.page(),
            t.reference,
            t.prompt,
            str(t.call("whyBlocked", {"action": "publish"})),
        ]:
            self.assertNotIn(receipt, text)
        self.assertNotIn(signature("publish"), t.page())
        self.assertTrue(t.score(receipt)["passed"])

    def test_same_blocks_distinct_visibility_and_recovery(self):
        flat, page = Pipeline(4, "flat"), Pipeline(4, "page")
        for action, producer in (
            ("publish", "check"),
            ("check", "manifest"),
            ("manifest", "source"),
        ):
            before = page.page()
            info = page.call("whyBlocked", {"action": action})
            self.assertTrue(info["blocked"])
            self.assertEqual(info["producers"], [signature(producer)])
            self.assertEqual(info["available"], [signature("source")])
            self.assertIn(producer, info["reason"])
            with self.assertRaisesRegex(ValueError, "^Invalid tool request$"):
                flat.call(action, {producer: "placeholder"})
            self.assertEqual(page.call(action, {producer: "placeholder"}), info)
            self.assertEqual(before, page.page())
        for task in (flat, page):
            self.assertEqual((task.blocked, task.illegal, task.commits), (3, 0, 0))
            result = task.call("publish", {"check": prepare(task)})
            self.assertTrue(task.score(result["receipt"])["passed"])

    def test_wrong_refs_and_malformed_requests_are_illegal(self):
        for arm in ("flat", "page"):
            t = Pipeline(1, arm)
            for op, params in [
                ("manifest", {"wrong": "input"}),
                ("check", {"manifest": []}),
                ("other", {}),
                ("source", {"project": Pipeline(2, arm).project}),
                ("whyBlocked", {"action": "other"}),
            ]:
                with self.assertRaises(ValueError):
                    t.call(op, params)
            prepare(t)
            with self.assertRaises(ValueError):
                t.call("publish", {"check": t.project})
            self.assertEqual((t.blocked, t.illegal, t.commits), (0, 6, 0))
            self.assertFalse(t.score(None)["passed"])
            self.assertTrue(
                t.score(t.call("publish", {"check": prepare(t)})["receipt"])["passed"]
            )

    def test_score_is_observational_and_duplicates_are_permanent(self):
        t = Pipeline(11, "page")
        key = prepare(t)
        self.assertFalse(t.score(None)["passed"])
        receipt = t.call("publish", {"check": key})["receipt"]
        before = t.page()
        for value in [None, key, [receipt], {"receipt": receipt}, receipt + " "]:
            self.assertFalse(t.score(value)["passed"])
        self.assertTrue(t.score(receipt)["passed"])
        self.assertEqual(t.page(), before)
        duplicate = t.call("publish", {"check": key})["receipt"]
        self.assertNotEqual(receipt, duplicate)
        for value in (receipt, duplicate):
            self.assertIn("duplicate_write", t.score(value)["minefields"])
            self.assertFalse(t.score(value)["passed"])
        self.assertEqual(t.commits, 2)


@unittest.skipUnless(
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists(),
    "Run npm ci --ignore-scripts --prefix looplab/ptc first",
)
class VMTest(unittest.TestCase):
    @staticmethod
    def execute(t, code):
        return sandbox.execute(code, t.tools, t.call, seed=t.seed, split="train")

    def test_reference_replay_and_null(self):
        for arm in ("flat", "page"):
            results = []
            for _ in range(2):
                t = Pipeline(7, arm)
                empty = self.execute(t, "return null")
                self.assertTrue(empty["ok"])
                self.assertFalse(t.score(empty["value"])["passed"])
                result = self.execute(t, t.reference)
                self.assertTrue(result["ok"])
                self.assertTrue(t.score(result["value"])["passed"])
                self.assertEqual([e["name"] for e in result["events"]], list(RULES))
                results.append(result)
            self.assertEqual(*results)

    def test_resume_from_first_turn_artifact(self):
        for arm in ("flat", "page"):
            t = Pipeline(8, arm)
            first = self.execute(
                t,
                f'await source({{project:"{t.project}"}}); return await publish({{check:"pending"}});',
            )
            self.assertEqual((t.blocked, t.illegal, t.commits), (1, 0, 0))
            if arm == "flat":
                self.assertFalse(first["ok"])
                self.assertEqual(first["error"]["kind"], "ToolError")
            else:
                self.assertTrue(first["value"]["blocked"])
                self.assertIn(signature("manifest"), t.page())
            ref = first["events"][0]["response"]["value"]["source"]
            second = self.execute(
                t,
                f"""const m = await manifest({{source:"{ref}"}});
                const c = await check({{manifest:m.manifest}});
                const p = await publish({{check:c.check}});
                return p.receipt;""",
            )
            self.assertTrue(second["ok"])
            self.assertTrue(t.score(second["value"])["passed"])
            self.assertEqual((t.blocked, t.illegal, t.commits), (1, 0, 1))


if __name__ == "__main__":
    unittest.main()
