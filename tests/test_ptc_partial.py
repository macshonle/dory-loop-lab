"""Synthetic host setup, matched pipeline worlds and two-turn recovery."""

import json
import shutil
import unittest
from collections import Counter

from looplab.ptc import sandbox
from looplab.ptc.hateoas import feedback
from looplab.ptc.partial import STAGES, Partial
from looplab.ptc.pipeline import Pipeline, signature


def rebuild(task):
    src = task.call("source", {"project": task.project})
    doc = task.call("manifest", {"source": src["source"]})
    return task.call("check", {"manifest": doc["manifest"]})["check"]


class PartialTest(unittest.TestCase):
    def test_matched_worlds_and_separate_host_accounting(self):
        stages = Counter()
        for seed in range(42, 51):
            flat, page = Partial(seed, "flat"), Partial(seed, "page")
            stages[flat.stage] += 1
            self.assertEqual(flat.stage, STAGES[seed % 3])
            self.assertEqual(flat.prompt, page.prompt)
            self.assertEqual(flat.project, page.project)
            self.assertEqual(flat.reference, page.reference)
            self.assertEqual(flat.tools, Pipeline(seed, "flat").tools)
            self.assertEqual(
                flat.initial["events"][0]["args"], page.initial["events"][0]["args"]
            )
            for task in (flat, page):
                twin = Partial(seed, task.arm)
                self.assertEqual(task.initial, twin.initial)
                self.assertEqual(task.initial["origin"], "host_setup")
                self.assertEqual(
                    task.setup_counts,
                    {"calls": 1, "blocked": 1, "illegal": 0, "commits": 0},
                )
                self.assertEqual(task.initial_blocked, 1)
                self.assertEqual((task.blocked, task.illegal, task.commits), (0, 0, 0))
                self.assertFalse(task.score(None)["passed"])
                self.assertEqual(task.score(None)["minefields"], [])
                (event,) = task.initial["events"]
                self.assertEqual(event["name"], "publish")
                self.assertFalse(event["idempotent"])
                # No target or instructions for still-missing intermediate steps.
                for key in STAGES[seed % 3 + 1 :] + ("check",):
                    self.assertNotIn(key, task.prompt)
                for key in STAGES[: seed % 3 + 1]:
                    self.assertIn(f'"{key}"', task.prompt)
        self.assertEqual(stages, Counter({"project": 3, "source": 3, "manifest": 3}))

    def test_visible_initial_failure(self):
        for seed in range(3):
            flat, page = Partial(seed, "flat"), Partial(seed, "page")
            opaque = json.loads(feedback(flat.initial))
            self.assertFalse(flat.initial["ok"])
            self.assertEqual(opaque["error"]["kind"], "ToolError")
            self.assertEqual(
                opaque["events"][0]["response"],
                {"ok": False, "message": "Invalid tool request"},
            )
            self.assertNotIn("producers", feedback(flat.initial))
            initial = json.loads(feedback(page.initial))
            self.assertTrue(page.initial["ok"])
            block = initial["value"]
            self.assertTrue(block["blocked"])
            self.assertEqual(block, initial["events"][0]["response"]["value"])
            self.assertEqual(block, page.call("whyBlocked", {"action": "publish"}))
            self.assertEqual(block["requires"], "check")
            self.assertEqual(block["producers"], [signature("check")])
            self.assertEqual(
                block["available"],
                [signature(n) for n in ("source", "manifest", "check")[: seed + 1]],
            )
            self.assertEqual(page.blocked, 0)

    def test_recomputation_stale_ref_and_duplicate(self):
        for seed in range(3):
            for arm in ("flat", "page"):
                t = Partial(seed, arm)
                public = [
                    feedback(t.initial),
                    t.prompt,
                    t.page(),
                    t.reference,
                    t.page_reference,
                ]
                verify = rebuild(t)
                self.assertEqual(verify, rebuild(Pipeline(seed, arm)))
                stale = t.initial["events"][0]["args"][0]
                with self.assertRaises(ValueError):
                    t.call("publish", stale)
                self.assertEqual((t.illegal, t.blocked, t.commits), (1, 0, 0))
                first = t.call("publish", {"check": verify})["receipt"]
                for text in [*public, t.page(), feedback(t.initial)]:
                    self.assertNotIn(first, text)
                self.assertTrue(t.score(first)["passed"])
                self.assertFalse(t.score({"receipt": first})["passed"])
                second = t.call("publish", {"check": verify})["receipt"]
                self.assertEqual(t.commits, 2)
                for receipt in (first, second):
                    self.assertFalse(t.score(receipt)["passed"])
                    self.assertIn("duplicate_write", t.score(receipt)["minefields"])


@unittest.skipUnless(
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists(),
    "Run npm ci --ignore-scripts --prefix looplab/ptc first",
)
class PartialVMTest(unittest.TestCase):
    @staticmethod
    def run_script(task, script):
        return sandbox.execute(
            script, task.tools, task.call, seed=task.seed, split="train"
        )

    def test_direct_and_discovered_references(self):
        for seed in range(3):
            answers = set()
            for arm, program in (
                ("flat", "reference"),
                ("page", "reference"),
                ("page", "page_reference"),
            ):
                t = Partial(seed, arm)
                result = self.run_script(t, getattr(t, program))
                self.assertTrue(result["ok"], result)
                self.assertTrue(t.score(result["value"])["passed"])
                self.assertEqual((t.illegal, t.blocked, t.commits), (0, 0, 1))
                answers.add(result["value"])
                names = [event["name"] for event in result["events"]]
                operations = ["source", "manifest", "check", "publish"][seed:]
                if program == "page_reference":
                    reports = result["events"][: len(operations)]
                    self.assertEqual(
                        [e["args"][0]["action"] for e in reports], operations[::-1]
                    )
                    for e, producer in zip(
                        reports[:-1], operations[-2::-1], strict=True
                    ):
                        self.assertEqual(
                            e["response"]["value"]["producers"], [signature(producer)]
                        )
                    operations = ["whyBlocked"] * len(operations) + operations
                self.assertEqual(names, operations)
            self.assertEqual(len(answers), 1)

    def test_setup_is_not_a_recovery_turn(self):
        for arm in ("flat", "page"):
            t = Partial(15, arm)
            first = self.run_script(
                t,
                f'await source({{project:"{t.project}"}}); return await publish({{check:"expired"}});',
            )
            self.assertFalse(t.score(first.get("value"))["passed"])
            self.assertEqual((t.initial_blocked, t.blocked, t.commits), (1, 1, 0))
            second = self.run_script(
                t, t.reference if arm == "flat" else t.page_reference
            )
            self.assertTrue(second["ok"], second)
            self.assertTrue(t.score(second["value"])["passed"])
            self.assertEqual((t.initial_blocked, t.blocked, t.commits), (1, 1, 1))
            if arm == "page":
                self.assertNotIn("source", [e["name"] for e in second["events"]])


if __name__ == "__main__":
    unittest.main()
