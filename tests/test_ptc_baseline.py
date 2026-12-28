"""The generation, scoring and resume contracts need no real prompts or GPU."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from looplab.ptc import baseline, greedy, measure, protocol
from looplab.ptc.baseline_scores import instances


class FakeEngine:
    def __init__(self):
        self.calls = []

    def encode(self, text):
        return list(text.encode())

    def decode(self, k, seq, limit):
        self.calls.append((k, limit))
        return [{"emitted": 1, "text": "", "tokens": [], "stop": "eos"} for s in seq], {
            "wall_s": 0.5,
            "prefill_s": 0.25,
            "peak_bytes": 42,
        }


class BaselineTests(unittest.TestCase):
    def test_wrapper_is_strict(self):
        self.assertEqual(protocol.extract("return 9;"), "return 9;")
        self.assertEqual(protocol.extract("```js\nreturn 1;\n```"), "return 1;")
        self.assertEqual(protocol.extract("```javascript\nreturn 1;\n```"), "return 1;")
        for text in (
            "",
            "```\nreturn 1;",
            "Answer:\n```js\nreturn 1;\n```",
            "```\nx\n```\n```\ny\n```",
            "<think>why</think>return 1;",
        ):
            self.assertIsNone(protocol.extract(text))

    def test_no_truncated_execution(self):
        with patch("looplab.ptc.measure.trial") as trial:
            for stop, expected in (
                ("cap", "runtime_or_budget"),
                ("eos", "extract_or_syntax"),
            ):
                kind, result, _ = measure.run(
                    None,
                    {"text": "```js\nreturn 1", "stop": stop},
                    family="workflow",
                    seed=421,
                )
                self.assertEqual(kind, expected)
                self.assertFalse(result["events"])
            trial.assert_not_called()

    def test_demo_isolation_and_pairing(self):
        # Artificial name and IDs, no real panel files.
        fake = {
            "qid": "Q901",
            "pid": "P15",
            "name": "Reserved Z",
            "relation": "zeta",
            "original_text": "Hidden One",
            "edited_text": "Hidden Two",
            "edited": "B",
            "split": "counterfactual",
        }
        plan, requests = baseline.design([fake])
        self.assertEqual(len(requests), 4 * (88 + 1))
        self.assertEqual(len(plan), 12)
        for identity, k, shot, s in requests:
            self.assertEqual(
                sum(code in s for _, code in protocol.EXAMPLES.values()), shot
            )
            self.assertNotIn("Hidden One", s)
            self.assertNotIn("Hidden Two", s)
            self.assertNotIn("Reserved Z", s.split("<|im_start|>user")[0])
            self.assertTrue(s.endswith("<think></think>"))
        for group, _, _, prompts in plan:
            if group.startswith("workflow"):
                self.assertEqual(len(set(prompts)) * 2, len(prompts))
        identity = {"family": "store", "qid": fake["qid"], "pid": fake["pid"]}
        pairs = list(instances(identity, {("Q901", "P15"): fake}, None, None))
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0][1].prompt, pairs[1][1].prompt)
        self.assertEqual(pairs[0][2:], pairs[1][2:])

    def test_suffix_boundary(self):
        self.assertEqual(greedy.common([[2, 3], [2, 3, 4]]), 1)
        self.assertEqual(greedy.common([[2, 3], [4]]), 0)
        self.assertEqual(greedy.common([[2, 3, 4], [2, 5, 4]]), 1)
        with self.assertRaises(ValueError):
            greedy.common([[]])

    def test_resume_fresh_budget_and_hash(self):
        job = FakeEngine()
        plan = [("fixture", k, 5, ["w", "w", "xy"]) for k in (2, 4)]
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            for _ in range(2):
                greedy.generate(job, root, plan, {}, batch=2)
            self.assertEqual(job.calls, [(2, 5), (4, 5)])
            data = greedy.read(root, plan)
            self.assertEqual(len(data), 4)
            self.assertEqual(
                [row["input"] for row in measure.costs(plan, data)], [3, 3]
            )
            self.assertEqual(
                [row["wall_s"] for row in measure.costs(plan, data)], [0.5, 0.5]
            )
            with self.assertRaises(ValueError):
                greedy.generate(job, root, plan, {"changed": 1}, batch=2)
            file = root / "batch-0001.json"
            original = json.loads(file.read_text())
            original["rows"].pop()
            file.write_text(json.dumps(original))
            with self.assertRaises(ValueError):
                greedy.read(root, plan)
