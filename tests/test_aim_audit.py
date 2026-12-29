"""Exercise audit predicates on fresh miniature scripts without archive access."""

import copy
import unittest

from looplab.ptc import aim_audit as a
from looplab.ptc import aim_traces as traces
from looplab.ptc import logic_v2, sandbox
from looplab.ptc.logic_v2_scores import ORDERS, PROGRAM


def execute(case, text, *, order="normal", stop="eos"):
    bucket, trial = logic_v2.evaluate(
        case, PROGRAM, {"text": text, "stop": stop}, reverse=order == "reversed"
    )
    return {"bucket": bucket, "trial": trial, "stop": stop}


class AimAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.join = logic_v2.cases()[40]
        cls.reach = logic_v2.cases()[20]

    def test_host_event_required_on_top_of_the_original_grader(self):
        c = self.join
        start = sandbox.compact(c["start"])
        picked = f'return "{c["gold"]}";'
        reach = f"await logic.query_reach({{start:{start}}});"
        off = sandbox.compact(dict(c["dep"])[c["start"]])
        examples = [
            (picked, False, False),
            (reach + picked, True, False),
            (
                reach
                + f'await logic.run_rules({{start:{off},relation:"owner"}});'
                + picked,
                True,
                False,
            ),
            (
                reach
                + f'await logic.run_rules({{start:{start},relation:"dep"}});'
                + picked,
                True,
                False,
            ),
            (f'await logic.run_rules({start},"owner");' + picked, True, True),
            (logic_v2.reference(c), True, True),
        ]
        for text, original, strict in examples:
            with self.subTest(text=text):
                flags = a.inspect_join(c, execute(c, text))
                self.assertEqual(flags["pass"], original)
                self.assertEqual(flags["strict"], strict)

    def test_bucket_precedence_covers_every_category(self):
        c = self.join
        start = sandbox.compact(c["start"])
        reach = f"const nodes = await logic.query_reach({{start:{start}}});"
        bad = reach + 'return await logic.run_rules({start:nodes,relation:"owner"});'
        reject = execute(c, bad)
        self.assertEqual(
            a.inspect_join(c, reject)["error"], reject["trial"]["error"]["message"]
        )
        trials = [
            execute(c, logic_v2.reference(c)),
            execute(c, f'await logic.run_rules({start},"owner"); return null;'),
            reject,
            execute(c, "var = ;"),
            execute(c, logic_v2.reference(c), stop="cap"),
            execute(c, reach + "return null;"),
        ]
        self.assertEqual(
            tuple(a.inspect_join(c, r)["bucket"] for r in trials), a.BUCKETS
        )
        self.assertFalse(a.inspect_join(c, trials[4])["strict"])

    def test_full_array_is_checked_in_each_order(self):
        c = self.join
        code = f'const ids=await logic.query_reach({{start:"{c["start"]}"}}); return await logic.run_rules({{start:ids,relation:"owner"}});'
        for order in ORDERS:
            t = execute(c, code, order=order)["trial"]
            self.assertTrue(traces.whole_array(c, t))
            tampered = copy.deepcopy(t)
            tampered["events"][1]["args"][0]["start"].reverse()
            self.assertFalse(traces.whole_array(c, tampered))

    def test_replay_only_ignores_seen_reach_keys(self):
        c = self.reach
        text = logic_v2.reference(c).replace(
            "query_reach({", "query_reach({depth:5,relation:'dep',"
        )
        for order in ORDERS:
            original = execute(c, text, order=order)
            self.assertEqual(original["bucket"], "schema_or_grounding")
            g = {"text": text, "stop": "eos"}
            replay = a.relaxed(c, g, original, reverse=order == "reversed")
            self.assertEqual(replay["bucket"], "pass")
            self.assertEqual(replay["ignored"], ["depth", "relation"])
            self.assertEqual(
                replay["trial"]["events"][0]["args"],
                original["trial"]["events"][0]["args"],
            )
            with self.assertRaises(ValueError):
                a.relaxed(c, {**g, "stop": "cap"}, original, reverse=False)
            with self.assertRaises(ValueError):
                a.relaxed(
                    c,
                    {**g, "text": text.replace("depth:5", "depth:6")},
                    original,
                    reverse=False,
                )
        with self.assertRaises(ValueError):
            a.RelaxedReach(self.join, ["depth"], reverse=False)
        with self.assertRaises(ValueError):
            a.RelaxedReach(c, ["unsupported"], reverse=False)
        self.assertEqual(execute(c, text)["bucket"], "schema_or_grounding")

    def test_markers_and_template_are_extracted_from_the_driver(self):
        report = "\n".join(traces.prompt_text(self.join))
        self.assertIn(
            'await logic.run_rules({start,relation:"owner"}) returns an array of owners of reached packages.',
            report,
        )
        self.assertIn(
            r"\n\n{reasoning effort: efficient}<|im_end|>\n<|im_start|>assistant\n<think>\n",
            report,
        )

    def test_paired_sign_groups_count_each_world_once(self):
        rows = [{"writing": True, "program": False, "hop": 3}] * 4 + [
            {"writing": False, "program": True, "hop": 4}
        ]
        self.assertEqual(traces.test_text(rows, "program", "writing"), "4/1, 0.375")
        self.assertEqual(
            traces.test_text(rows, "program", "writing", lambda r: r["hop"]), "1/1, 1"
        )
