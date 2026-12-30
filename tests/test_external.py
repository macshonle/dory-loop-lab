"""No checkpoint, archive or accelerators are required for the driver tests."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from looplab.ptc import decode_panel, external, protocol
from looplab.ptc import external_model as model


class Engine:
    def __init__(self):
        self.calls = []

    def respond(self, arm, texts, cap):
        self.calls.append((arm, texts, cap))
        return [
            {"text": "ok", "emitted": 2, "stop": "eos", "n_in": 5} for _ in texts
        ], {"wall_s": 1.0, "prefill_s": 0.25}


class ModelTest(unittest.TestCase):
    def test_wrapper(self):
        text = protocol.render([], "Keep  these\nlines.", protocol.EXAMPLES["store"])
        suffix = "<think></think>"
        self.assertTrue(text.endswith(suffix))
        body = text.removesuffix(suffix)
        self.assertEqual(model.native(text, "qwen"), body + "<think>\n\n</think>\n\n")
        self.assertEqual(
            model.native(text + "Answer:\n", "qwen"),
            body + "<think>\n\n</think>\n\nAnswer:\n",
        )
        self.assertEqual(model.native(text, "qwen", True), body + "<think>\n")
        self.assertEqual(model.native(text, "dory2", True), decode_panel.thinking(text))
        self.assertEqual(model.native(text, "dory2"), text)
        with self.assertRaises(ValueError):
            model.native(text + "Answer:\n", "qwen", True)
        with self.assertRaises(ValueError):
            model.native(text + "UNPLANNED", "qwen")

    def test_single_pass(self):
        net = model._SinglePass(type("Mock", (), {"language_model": None}))
        net.set_loops(1)
        with self.assertRaises(ValueError):
            net.set_loops(4)

    def test_only_pinned_files(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(model, "QWEN", Path(tmp)),
        ):
            (Path(tmp) / "extra.safetensors").touch()
            with self.assertRaises(ValueError):
                model.check_weights()

    def test_own_depth_and_plan(self):
        text = protocol.render([], "data")
        plan = [("greedy", 4, 256, [text]), ("thinking", 4, 2048, [text])]
        self.assertEqual(
            [x[1:3] for x in external.prepare(plan, "qwen")], [(1, 256), (1, 2048)]
        )
        self.assertEqual(
            [x[1:3] for x in external.prepare(plan, "dory2")], [(2, 256), (2, 2048)]
        )
        self.assertNotEqual(*[x[3] for x in external.prepare(plan, "qwen")])


class JournalTest(unittest.TestCase):
    def setUp(self):
        versions = patch.object(external, "version", return_value="test")
        versions.start()
        self.addCleanup(versions.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.engine = Engine()
        self.prompts = [protocol.render([], s) for s in ("a", "b", "a", "c")]
        self.plan = [("demo", 4, 8, self.prompts), ("empty", 4, 10, [])]

    def run_batches(self, engine, seal="pin"):
        return external.generate(self.root, "dory2", self.plan, engine, seal, 2)

    def test_duplicate_prompt_and_resume(self):
        result = self.run_batches(self.engine)
        self.assertEqual(set(result), {("demo", s) for s in self.prompts})
        self.assertEqual(result, self.run_batches(None))
        self.assertEqual(result, self.run_batches(self.engine))
        self.assertEqual(len(self.engine.calls), 2)
        with self.assertRaises(ValueError):
            self.run_batches(self.engine, "changed")
        self.prompts.reverse()
        with self.assertRaises(ValueError):
            self.run_batches(None)

    def test_malformed_response(self):
        self.run_batches(self.engine)
        p = self.root / "batch-001.json"
        data = json.loads(p.read_text())
        data["rows"][0]["text"] = "corrupt"
        p.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.run_batches(None)

    @patch.object(model, "verify_template")
    def test_native_keyed_by_original(self, checker):
        result = external.generate(self.root, "qwen", self.plan, self.engine, "pin", 2)
        self.assertEqual(len(result), 3)
        self.assertTrue(all(k[1].endswith("<think></think>") for k in result))
        self.assertTrue(self.engine.calls[0][1][0].endswith("</think>\n\n"))
        checker.assert_called_once()

    def test_timing_verifies_receipt_and_counts(self):
        from looplab.ptc import external_timing

        self.run_batches(self.engine)
        costs = external_timing.costs(external_timing.new_batches(self.root))
        self.assertEqual(costs["demo"]["n"], 3)
        self.assertEqual(costs["demo"]["wall_s"], 2)
        self.assertEqual(costs["demo"]["emitted"], 6)
        path = self.root / "done.json"
        record = json.loads(path.read_text())
        record["costs"][0]["emitted"] += 1
        path.write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            list(external_timing.new_batches(self.root))

    def test_grouping(self):
        from looplab.ptc import external_timing

        for name in ("sample1", "sample2", "sample3", "sample4"):
            self.assertEqual(external_timing.group(name), "pass@4")
        for family in ("pipeline", "partial", "planner"):
            self.assertEqual(external_timing.group(family + "-flat"), "flat")
        self.assertEqual(external_timing.group("workflow-1"), "workflow-1")

    def test_receipt_includes_only_scored_tables(self):
        from looplab.ptc import external_report

        with self.assertRaises(ValueError):
            external_report.receipts(self.root)
        path = self.root / "grades.jsonl"
        path.write_text("{}\n")
        before = external_report.receipts(self.root)
        self.run_batches(self.engine)
        self.assertEqual(before, external_report.receipts(self.root))
        path.write_text("{}\n{}\n")
        self.assertNotEqual(before, external_report.receipts(self.root))
