import unittest
from collections import Counter
from unittest.mock import patch

from looplab.ptc import decode_panel as panel
from looplab.ptc import decode_scores


def fixtures():
    return [
        {
            "name": f"Thing {s}{i}",
            "relation": "tone",
            "qid": f"Q{s}{i}",
            "pid": "P9",
            "split": s,
        }
        for s in ("popqa_tail", "post_cutoff", "counterfactual")
        for i in range(15)
    ]


class TestDecodePanel(unittest.TestCase):
    def test_design(self):
        data = panel.select(fixtures())
        self.assertEqual(data, panel.select(fixtures()))
        self.assertEqual(len({x["prompt"] for x in data}), 40)
        self.assertEqual(
            Counter(r["family"] for r in data), dict.fromkeys(panel.FAMILIES, 10)
        )
        flow = [x["identity"] for x in data if x["family"] == "workflow"]
        self.assertEqual(sum(x["split"] == "heldout" for x in flow), 5)
        self.assertEqual(sum(x["seed"] % 2 for x in flow), 5)
        self.assertEqual(sum(x["renamed"] for x in flow), 5)
        plans = panel.plans(data)
        self.assertEqual(len(plans), 6)
        self.assertTrue(
            all(plans["greedy"] == plans[f"sample{n}"] for n in range(1, 5))
        )
        self.assertEqual([x[2] for x in plans["greedy"]], [256, 256, 512, 192])
        for _, k, cap, texts in plans["thinking"]:
            self.assertEqual((k, cap, len(texts)), (4, 2048, 10))
            for s in texts:
                self.assertTrue(s.endswith("<|im_start|>assistant\n<think>\n"))
                self.assertEqual(s.count("{reasoning effort: efficient}"), 1)
        with self.assertRaises(ValueError):
            panel.thinking("unframed")

    def test_unique_boundary(self):
        def finish(s):
            return panel.finish(
                {"text": s, "tokens": [1, 2], "emitted": 3, "stop": "eos"}
            )

        result = finish("discard</think>return 7;")
        self.assertEqual(result["text"], "return 7;")
        self.assertNotIn("tokens", result)
        for s in ("unclosed", "a</think>b</think>c", "<think>b</think>"):
            self.assertFalse(finish(s)["closed"])
            self.assertEqual(finish(s)["text"], "")

    def test_same_script_two_orderings(self):
        item = next(r for r in panel.select(fixtures()) if r["family"] == "logic")
        gen = {"text": "return null;", "stop": "eos", "emitted": 3}
        with patch.object(
            panel.logic_v2, "evaluate", side_effect=[("pass", {}), ("wrong_answer", {})]
        ) as m:
            result = decode_scores.evaluate(item, gen, {}, None, None)
            self.assertFalse(result["passed"])
            self.assertEqual(
                [c.kwargs["reverse"] for c in m.call_args_list], [False, True]
            )
            self.assertTrue(all(c.args[2] is gen for c in m.call_args_list))

    def test_counterfactual_both_required(self):
        item = next(
            r for r in panel.select(fixtures()) if r["family"] == "counterfactual"
        )
        gen = {"text": "", "stop": "cap", "emitted": 256}
        key = item["identity"]["qid"], item["identity"]["pid"]
        case = {
            "name": "Thing",
            "relation": "tone",
            "original_text": "red",
            "edited_text": "blue",
            "edited": "D",
        }
        result = decode_scores.evaluate(item, gen, {key: case}, None, None)
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["attempts"]), 2)
        self.assertTrue(all(b == "runtime_or_budget" for b, _ in result["attempts"]))
