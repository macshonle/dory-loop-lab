"""Lifted-cap grading on synthetic completions, no model or archive."""

import unittest
from unittest.mock import patch

from looplab.ptc import (
    baseline,
    decode_panel,
    external_logic,
    external_store,
    greedy,
    lifted_grade,
    logic_v2,
    sandbox,
    store_control,
)
from looplab.ptc.logic_v2_scores import COT, ORDERS, PROGRAM, SHORT
from looplab.store import probe


def capped(limit=1024, text=""):
    return {"text": text, "emitted": limit, "stop": "cap"}


def catalog():
    return [
        {
            "split": "counterfactual"
            if i < 20
            else "popqa_tail"
            if i < 40
            else "post_cutoff",
            "qid": f"Tile{i}",
            "pid": "color",
            "name": f"Tile {i}",
            "relation": "color",
            "gold": "A",
            "edited": "B" if i < 20 else None,
            "original_text": "Blue",
            "edited_text": "Gold",
            "options": dict(
                zip("ABCDE", ["Blue", "Gold", "Red", "Violet", "Green"], strict=True)
            ),
        }
        for i in range(64)
    ]


class LiftedGrades(unittest.TestCase):
    def test_graph_caps_orders_and_two_pass_controls(self):
        data = logic_v2.cases()
        outputs = {
            (arm, logic_v2.prompt(r, arm)): capped(8 if arm == SHORT else 1024)
            for r in data
            for arm in logic_v2.CAPS
        }
        first = data[0]
        program = (PROGRAM, logic_v2.prompt(first, PROGRAM))
        direct = (COT, logic_v2.prompt(first, COT))
        outputs[program]["text"] = logic_v2.reference(first)
        outputs[direct]["text"] = "Work\n" + first["gold"]

        def replay(variant, generations):
            return lifted_grade.grade("a2", variant, generations, [], [], None, None)

        rows = replay("K1", outputs)
        self.assertEqual(len(rows), 80)
        for key in (*ORDERS, COT):
            self.assertEqual(rows[0][key]["bucket"], "runtime_or_budget")
        outputs[program]["stop"] = outputs[direct]["stop"] = "eos"
        rows = replay("K3", outputs)
        for key in (*ORDERS, COT):
            self.assertEqual(rows[0][key]["bucket"], "pass")
        program_only = {k: v for k, v in outputs.items() if k[0] == PROGRAM}
        for ablation in lifted_grade.ABLATIONS:
            ablated = replay(ablation, program_only)
            stripped = [
                {k: v for k, v in r.items() if k not in (SHORT, COT)} for r in rows
            ]
            self.assertEqual(sandbox.compact(ablated), sandbox.compact(stripped))
            with self.assertRaisesRegex(ValueError, "matching"):
                replay(ablation, outputs)
        with self.assertRaisesRegex(ValueError, "matching"):
            replay("K2", program_only)
        for arm, limit in [(SHORT, 9), (COT, 192), (PROGRAM, 1025)]:
            with self.assertRaisesRegex(ValueError, "budget"):
                replay(
                    "Qwen",
                    {**outputs, (arm, logic_v2.prompt(first, arm)): capped(limit)},
                )

    def test_store_shared_prompts_and_edits(self):
        cases = catalog()
        pairs, supplied = store_control.design(cases)
        plan, _ = baseline.design(cases)
        automatic = {
            (a, p): capped(text='return "Blue";')
            for a, k, _, prompts in plan
            if k == 4 and a.endswith("-1")
            for p in prompts
        }
        scores = {key: i for i, key in enumerate("EDCBA")}
        outputs = {
            **automatic,
            **{
                ("forced", probe.prompt(r, w)): {"choice": "A", "scores": scores}
                for r, w in pairs
            },
            **{
                (a, p): capped(text="Blue")
                for a, _, _, prompts in supplied
                for p in prompts
            },
        }
        free = (store_control.ARMS[0], supplied[0][-1][0])
        outputs[free]["stop"] = "eos"
        with (
            patch.object(external_store, "BASELINE", greedy.fingerprint(plan)),
            patch.object(external_store, "SUPPLIED", greedy.fingerprint(supplied)),
        ):
            rows = lifted_grade.grade("a1", "K4", outputs, cases, [], None, None)
            self.assertEqual(len(rows), 256)
            self.assertTrue(rows[0]["forced"] and rows[0]["supplied_freeform"])
            self.assertFalse(rows[1]["forced"] or rows[0]["supplied_program"])
            self.assertTrue(all(r["panel"] == "supplied" for r in rows[:84]))
            ablated = lifted_grade.grade("a1", "K4@2", automatic, cases, [], None, None)
            self.assertEqual(sandbox.compact(rows[84:]), sandbox.compact(ablated))
            self.assertEqual(len(automatic), 136)
            self.assertEqual(len(ablated), 172)
            for r in ablated:
                self.assertEqual(r["panel"], "autonomous")
                self.assertEqual(r["bucket"], "runtime_or_budget")
                self.assertEqual(r["calls"], 0)
                self.assertNotIn("latency_s", r)
            outputs[free] = capped(256)
            with self.assertRaisesRegex(ValueError, "budget"):
                lifted_grade.grade("a1", "Qwen", outputs, cases, [], None, None)

    def test_thinking_span_and_ordered_samples(self):
        cases = catalog()
        items = decode_panel.select(cases)
        expected = greedy.fingerprint(decode_panel.plans(items))
        outputs = {
            (mode, r["prompt"]): {**capped(8192), "closed": False}
            if mode == "thinking"
            else capped()
            for r in items
            for mode in decode_panel.MODES
        }
        q = next(r for r in items if r["family"] == "logic")
        code = logic_v2.reference(q["identity"])
        key = ("thinking", q["prompt"])
        outputs[key] = {**capped(8192, code), "closed": True}
        outputs["sample2", q["prompt"]] = {**capped(text=code), "stop": "eos"}

        def replay(variant="Qwen"):
            return lifted_grade.grade("a4", variant, outputs, cases, items, None, None)

        with patch.object(external_logic, "DECODE_PLAN", expected):
            trial = replay()[items.index(q)]
            self.assertFalse(trial["thinking"]["passed"])
            self.assertTrue(trial["thinking"]["closed"])
            self.assertEqual(
                [s["passed"] for s in trial["samples"]], [False, True, False, False]
            )
            outputs[key]["stop"] = "eos"
            self.assertTrue(replay("K2")[items.index(q)]["thinking"]["passed"])
            for bad in (
                {"stop": "cap", "emitted": 2048},
                {"closed": False},
                {"emitted": 8193},
            ):
                with (
                    patch.dict(outputs[key], bad),
                    self.assertRaisesRegex(ValueError, "boundary"),
                ):
                    replay("K4")
        with self.assertRaisesRegex(ValueError, "drift"):
            replay()

    def test_reject_unplanned_combinations(self):
        for panel, variant in [
            ("a3", "K2"),
            ("a2", "K5"),
            ("a4", "K1"),
            ("a4", "K2-as-K4-tail"),
        ]:
            with self.assertRaisesRegex(ValueError, "Unscheduled"):
                lifted_grade.grade(panel, variant, {}, [], [], None, None)
