import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from looplab.ptc import hateoas as ab
from looplab.ptc import sandbox

NODE = (
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists()
)


def output(text, stop="eos"):
    return {"text": text, "stop": stop, "n_in": 9, "emitted": 5}


class Policy:
    def __init__(self, script):
        self.script = script

    def encode(self, text):
        return list(text.encode())

    def decode(self, k, seq, limit):
        return [output(self.script(bytes(row).decode())) for row in seq], {
            "wall_s": 1,
            "prefill_s": 0.1,
            "peak_bytes": 0,
        }


class PairedControls(unittest.TestCase):
    def test_goal_coverage(self):
        seen = {}
        for seed in range(900, max(ab.SEEDS) + 1):
            seen.setdefault(ab.Planner(seed, "flat").prompt, seed)
        self.assertEqual(len(seen), 9)
        self.assertEqual(tuple(seen.values()), ab.SEEDS)

    def test_page_and_opaque_share_public_goal(self):
        for klass in ab.FAMILIES.values():
            a, b = (klass(811, arm) for arm in ab.ARMS)
            self.assertEqual(a.prompt, b.prompt)
            self.assertIn("whyBlocked", ab.prompt(b, "page"))
            self.assertNotIn("whyBlocked", ab.prompt(a, "flat"))
            self.assertNotIn("Hidden", ab.feedback({"events": [], "score": "Hidden"}))
            self.assertLess(len(ab.feedback({"events": [], "value": "x" * 3000})), 930)

    def test_no_partial_execution(self):
        task = ab.Pipeline(0, "page")
        r = ab.execute(task, 0, output(task.reference, "cap"))
        self.assertEqual(
            (r["calls"], r["commits"], r["bucket"]), (0, 0, "runtime_or_budget")
        )

    @unittest.skipUnless(NODE, "Install the locked PTC dependencies first")
    def test_noncommitting_block_recovery_and_schema_count(self):
        for arm in ab.ARMS:
            t = ab.Pipeline(18, arm)
            r = ab.execute(t, 18, output('return await publish({check:"too early"});'))
            self.assertEqual((r["illegal"], r["blocked"], t.commits), (0, 1, 0))
            r = ab.execute(t, 18, output('return await publish({oops:"wrong"});'))
            self.assertEqual((r["illegal"], r["blocked"], t.commits), (1, 0, 0))
            self.assertEqual(ab.execute(t, 18, output(t.reference))["bucket"], "pass")
            self.assertEqual(
                ab.execute(t, 18, output(t.reference))["bucket"], "state_or_minefield"
            )

    @unittest.skipUnless(NODE, "Install the locked PTC dependencies first")
    def test_paired_recovery_costs_and_replay(self):
        seed = 888

        def policy(s):
            return (
                ab.Pipeline(seed, "flat").reference
                if ("whyBlocked" in s or "Final attempt" in s)
                else "return null;"
            )

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(ab, "SEEDS", [seed]),
            patch.object(ab, "FAMILIES", {"pipeline": ab.Pipeline}),
        ):
            root = Path(temp)
            report = ab.evaluate(root, Policy(policy))
            self.assertEqual(ab.evaluate(root), report)
            a, b = [report["summary"]["all"][arm] for arm in ab.ARMS]
            self.assertEqual((a["n"], a["turns"], a["solved_calls"]), (1, 2, 4))
            self.assertEqual((b["first"], b["turns"], b["solved_calls"]), (1, 1, 4))
            self.assertEqual(len((root / "traces.jsonl").read_text().splitlines()), 2)
            (root / "traces.jsonl").write_text("changed")
            with self.assertRaises(ValueError):
                ab.evaluate(root)
