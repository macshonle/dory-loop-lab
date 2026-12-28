"""A5 store grading on fictional prompts and program receipts."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from looplab.ptc import external_store as scores
from looplab.ptc import store_control
from looplab.store import probe


def case(i):
    return {
        "split": "counterfactual" if i < 20 else "popqa_tail",
        "qid": f"Q{i}",
        "pid": "P0",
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


def result(text, stop="eos"):
    return {"text": text, "stop": stop}


class ExternalStore(unittest.TestCase):
    def test_grade_and_replay(self):
        cases = [case(1)]
        pairs, plan = store_control.design(cases)
        forced = {
            probe.prompt(r, w): {
                "choice": "A",
                "scores": {"A": 4, "B": 3, "C": 2, "D": 1, "E": 0},
            }
            for r, w in pairs
        }
        free, program = store_control.ARMS
        outputs = {
            (free, plan[0][-1][0]): result("Blue\n"),
            (free, plan[0][-1][1]): result("Gold"),
            (program, plan[1][-1][0]): result('return "Blue";'),
            (program, plan[1][-1][1]): result('return "Gold";', "cap"),
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(scores, "SUPPLIED", scores.greedy.fingerprint(plan)),
            patch.object(scores, "BASELINE", scores.greedy.fingerprint([])),
            patch.object(scores.baseline, "design", return_value=([], [])),
        ):
            root = Path(tmp)

            def replay():
                return scores.grade(root, cases, None, None, outputs, forced)

            self.assertEqual(replay(), replay())
            self.assertFalse((root / "autonomous.jsonl").exists())
            rows = [
                json.loads(s)
                for s in (root / "supplied.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [(r["forced"], r[free], r[program]) for r in rows],
                [(True, False, True), (False, True, False)],
            )
            outputs[free, plan[0][-1][0]] = result("Blue")
            with self.assertRaisesRegex(ValueError, "replay"):
                replay()
            forced[next(iter(forced))]["choice"] = "E"
            with self.assertRaisesRegex(ValueError, "decision"):
                replay()
            outputs.popitem()
            with self.assertRaisesRegex(ValueError, "generations"):
                replay()

    def test_program_reuse_and_grounding(self):
        row = case(1)
        identity = {"family": "store", **{k: row[k] for k in ("split", "qid", "pid")}}
        requests = [(identity, k, s, "catalog") for k in (2, 4) for s in (0, 1)]
        outputs = {("store-1", "catalog"): result('return "Gold";')}
        original, edited = scores._one_shot(requests, [row], None, None, outputs)
        self.assertEqual(original["script_sha256"], edited["script_sha256"])
        self.assertFalse(original["answer_correct"])
        self.assertTrue(edited["answer_correct"])
        self.assertEqual(edited["bucket"], "schema_or_grounding")
        self.assertNotIn("latency_s", edited)

    def test_pairing_and_switches(self):
        pairs, _ = store_control.design([case(i) for i in range(64)])
        rows = [
            {
                "split": c["split"],
                "qid": c["qid"],
                "pid": c["pid"],
                "world": w,
                **dict.fromkeys(scores.store_scores.LADDER, True),
                **{a + "_trial": {} for a in store_control.ARMS},
            }
            for c, w in pairs
        ]
        changed = [{**r, "auto": r["world"] == "original"} for r in reversed(rows)]
        markdown = "\n".join(scores._evidence([rows, rows, changed]))
        self.assertIn(
            "Switches · Autonomous | 20 | 20 | 20 | 0 | 0/20, 1.90735e-06", markdown
        )
        with self.assertRaisesRegex(ValueError, "unpaired"):
            list(scores._evidence([rows, rows, changed[:-1] + [changed[0]]]))

    def test_conditional_subset(self):
        trial = {"ok": True, "events": []}
        good = {"bucket": "pass", "stop": "eos", "trial": trial}
        cap = {
            "bucket": "runtime_or_budget",
            "stop": "cap",
            "trial": {"ok": False, "error": {"kind": "GenerationLimitExceeded"}},
        }
        thrown = {
            "bucket": "runtime_or_budget",
            "stop": "eos",
            "trial": {"ok": False, "error": {"kind": "ToolError"}},
        }
        pairs = []
        for i in range(136):
            base = {
                "family": "knowledge",
                "template": "test",
                "world": "original",
                "split": "heldout",
                "renamed": False,
                "seed": i,
                "script_sha256": str(i),
            }
            pairs.append(
                {
                    "K2": {**base, **good},
                    "K4": {**base, **good},
                    "Qwen": {**base, **(cap if i == 0 else thrown if i == 1 else good)},
                }
            )
        markdown = "\n".join(scores._programs(pairs))
        self.assertIn("K4 → Qwen | valid | 135 | 135 | 134 | 0/1, 1", markdown)
        self.assertIn("K4 → Qwen | complete | 134 | 134 | 134 | 0/0, 1", markdown)
        self.assertIn("Qwen | 0 | 2 | 0 | 0 | 0 | 134 | 1/136", markdown)
