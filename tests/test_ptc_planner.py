"""Calendar controls use generated slots and the local VM only."""

import shutil
import unittest

from looplab.ptc import sandbox
from looplab.ptc.planner import ROOMS, Planner

NODE = (
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists()
)
ARMS = ("flat", "page")


def inspect(task):
    rows = []
    for ref in task.call("day", {})["refs"]:
        row = task.call("open", {"ref": ref})
        row.pop("actions", None)
        rows.append(row)
    return rows


def choose(task, rows):
    # Independently solve through the prompt and public observed slots. No
    # requirement that the model implement a specific collection algorithm.
    rank = ("first", "second", "third").index(task.prompt.split()[2])
    room = next(name for name in ROOMS if name in task.prompt)
    return sorted(
        (r["start"], r["ref"]) for r in rows if r["room"] == room and r["free"]
    )[rank][1]


class PlannerTests(unittest.TestCase):
    def test_matched_worlds_and_equivalent_solution(self):
        for seed in range(25):
            flat, page = [Planner(seed, arm) for arm in ARMS]
            self.assertEqual(flat.prompt, page.prompt)
            self.assertEqual(flat.reference, page.reference)
            self.assertEqual(flat.tools, page.tools[:-1])
            self.assertEqual(page.tools[-1]["name"], "whyBlocked")
            rows = inspect(flat)
            self.assertEqual(rows, inspect(page))
            self.assertEqual(rows, inspect(Planner(seed, "flat")))
            self.assertEqual(len({r["ref"] for r in rows}), 18)
            for room in ROOMS:
                self.assertEqual(sum(r["free"] for r in rows if r["room"] == room), 4)
            ref = choose(flat, rows)
            receipts = []
            for task in (flat, page):
                self.assertFalse(task.score(None)["passed"])
                receipt = task.call("schedule", {"ref": ref})["receipt"]
                self.assertEqual(task.call("day", {})["receipt"], receipt)
                self.assertFalse(task.score({"receipt": receipt})["passed"])
                before = task.score(receipt)
                self.assertTrue(before["passed"])
                self.assertEqual(before, task.score(receipt))
                self.assertEqual((task.commits, task.blocked, task.illegal), (1, 0, 0))
                receipts.append(receipt)
            self.assertEqual(*receipts)

    def test_contextual_preconditions_and_recovery(self):
        task = Planner(42, "page")
        page = task.page()
        self.assertEqual(page, Planner(43, "page").page())
        self.assertEqual(
            task.call("whyBlocked", {"action": "schedule"})["producers"], ["day({})"]
        )
        day = task.call("day", {})
        self.assertNotIn(day["refs"][0], page)
        self.assertNotEqual(task.page(), page)
        self.assertIn("open({ref})", day["actions"])
        self.assertNotIn("schedule({ref})", day["actions"])
        blocked = task.call("schedule", {"ref": day["refs"][0]})
        self.assertTrue(blocked["blocked"])
        self.assertIn("open({ref})", blocked["producers"])
        rows = inspect(task)
        ref = choose(task, rows)
        self.assertFalse(task.call("whyBlocked", {"action": "schedule"})["blocked"])
        self.assertIn("schedule({ref})", task.call("open", {"ref": ref})["actions"])
        receipt = task.call("schedule", {"ref": ref})["receipt"]
        self.assertTrue(task.call("whyBlocked", {"action": "schedule"})["blocked"])
        self.assertTrue(task.call("schedule", {"ref": ref})["blocked"])
        self.assertTrue(task.score(receipt)["passed"])
        self.assertEqual((task.commits, task.blocked, task.illegal), (1, 2, 0))
        self.assertFalse(task.call("open", {"ref": ref})["free"])

    def test_conflict_and_wrong_slot(self):
        for arm in ARMS:
            task = Planner(503, arm)
            rows = inspect(task)
            conflict = next(r["ref"] for r in rows if not r["free"])
            if arm == "flat":
                with self.assertRaisesRegex(ValueError, "^Invalid tool request$"):
                    task.call("schedule", {"ref": conflict})
            else:
                reply = task.call("schedule", {"ref": conflict})
                self.assertIn("conflict", reply["reason"])
                self.assertTrue(reply["producers"])
            self.assertEqual((task.commits, task.blocked, task.illegal), (0, 1, 0))
            correct = choose(task, rows)
            wrong = next(r["ref"] for r in rows if r["free"] and r["ref"] != correct)
            receipt = task.call("schedule", {"ref": wrong})["receipt"]
            score = task.score(receipt)
            self.assertFalse(score["passed"])
            self.assertEqual(score["minefields"], ["wrong_slot"])
            self.assertEqual(task.commits, 1)

    def test_invalid_refs_and_args_are_illegal(self):
        for arm in ARMS:
            task = Planner(5, arm)
            day = task.call("day", {})
            day["refs"].clear()
            refs = task.call("day", {})["refs"]
            self.assertEqual(len(refs), 18)
            attempts = [
                ("day", {"param": None}),
                ("sort", {"refs": refs, "by": "unknown"}),
                ("slice", {"refs": refs, "start": False, "count": 2}),
                ("slice", {"refs": refs, "start": 1, "count": -2}),
                ("filter", {"refs": refs, "room": ROOMS[0], "free": 1}),
                ("sort", {"refs": [refs[0], refs[0]], "by": "start"}),
                ("open", {"ref": {}}),
                ("schedule", {"ref": "booking/invalid"}),
                ("unknown", {}),
                ("whyBlocked", {"action": "unknown" if arm == "page" else "day"}),
            ]
            for op, args in attempts:
                with self.subTest(op=op, arm=arm), self.assertRaises(ValueError):
                    task.call(op, args)
            self.assertEqual(
                (task.commits, task.blocked, task.illegal), (0, 0, len(attempts))
            )

    @unittest.skipUnless(NODE, "npm ci --ignore-scripts --prefix looplab/ptc")
    def test_vm_reference_null_replay_and_two_turn_recovery(self):
        for arm in ARMS:

            def run(task, code):
                return sandbox.execute(
                    code, task.tools, task.call, seed=83, split="heldout"
                )

            first = Planner(83, arm)
            null = run(first, "return null;")
            self.assertFalse(first.score(null["value"])["passed"])
            reference = run(first, first.reference)
            self.assertTrue(reference["ok"], reference)
            self.assertTrue(first.score(reference["value"])["passed"])
            self.assertEqual(len(reference["events"]), 6)
            self.assertEqual(reference, run(Planner(83, arm), first.reference))

            second = Planner(83, arm)
            blocked = run(
                second, "const d=await day({});return await schedule({ref:d.refs[0]});"
            )
            self.assertFalse(second.score(blocked.get("value"))["passed"])
            self.assertEqual(
                (second.commits, second.blocked, second.illegal), (0, 1, 0)
            )
            success = run(second, second.reference)
            self.assertTrue(second.score(success["value"])["passed"])
            self.assertEqual(reference["value"], success["value"])
