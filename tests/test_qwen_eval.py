"""CPU fixtures for Qwen's three sealed B5.3 panels. No model files required."""

import copy
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from looplab import qwen_eval as q
from looplab import qwen_metrics as stats


def fixtures():
    """A synthetic 64-subject catalog, paired with the published fixture identities."""
    cases = [
        dict(
            split="counterfactual" if i < 20 else "popqa_tail" if i < 40 else "post_cutoff",
            qid=f"Q{i}", pid="P1", name=f"Item-{i}", relation="color",
            gold="A", edited="B" if i < 20 else None,
            original_text="red", edited_text="blue" if i < 20 else "red",
        )
        for i in range(64)
    ]
    plan, requests = q.baseline.design(cases)
    pairs, supplied = q.store_control.design(cases)
    keys = {g: rows for g, k, _, rows in plan if k == 4 and g.endswith("-0")}
    keys.update({g: rows for g, _, _, rows in supplied})
    keys["forced"] = [f"choose-{i}" for i in range(84)]
    graph = q.logic_v2.cases()
    keys["logic"] = [q.logic_v2.prompt(row, q.LOGIC) for row in graph]
    return SimpleNamespace(
        store=None, keys=keys, graph=graph, pairs=pairs,
        cases={(r["qid"], r["pid"]): r for r in cases},
        requests=[(r, s) for r, k, shot, s in requests if k == 4 and shot == 0],
    )


def capped():
    plan = fixtures()
    results = {
        s: {"stop": "cap", "text": "return 1;"} for rows in plan.keys.values() for s in rows
    }
    results.update({s: {"choice": "A"} for s in plan.keys["forced"]})
    with (
        patch.object(q, "_stores", return_value=nullcontext((None, None))),
        patch.object(q.sandbox, "execute", side_effect=AssertionError("No VM on cap")),
    ):
        return dict(
            ptc=list(q._baseline(plan, results)), logic=list(q._graphs(plan, results)),
            a1=list(q._supplied(plan, results)),
        )


class B5PanelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_caps_and_shared_hidden_worlds(self):
        data = capped()
        result = stats.summarize(data)
        self.assertEqual(result["ptc"]["all"]["caps"], 172)
        self.assertEqual(result["ptc"]["evaluation"]["caps"], 124)
        self.assertEqual(result["ptc"]["development"]["caps"], 48)
        self.assertEqual(result["ptc"]["workflow/heldout/renamed"]["n"], 8)
        self.assertEqual(result["logic"]["all"]["caps"], 80)
        self.assertEqual(result["logic"]["all"]["both"], 0)
        self.assertEqual(result["a1"]["all"]["caps"]["supplied_program"], 84)
        self.assertEqual(result["a1"]["all"]["forced"], 64)
        self.assertEqual(result["switches"]["forced"], 0)
        self.assertTrue(all(r["shot"] == 0 and r["k"] == 1 for r in data["ptc"]))

    def test_strict_both_orders_and_paired_clusters(self):
        base = capped()
        fit = copy.deepcopy(base)
        for i, row in enumerate(fit["logic"][:5]):
            row["normal"]["bucket"] = "pass"
            if i:
                row["reversed"]["bucket"] = "pass"
        for row in fit["a1"]:
            row["forced"] = True
        counts = stats.summarize(fit)
        self.assertEqual(counts["switches"]["forced"], 20)
        self.assertEqual(counts["logic"]["all"]["changes"], 1)
        result = stats.paired(base, fit)
        self.assertEqual(result["ptc"]["all"]["template"], [12, 0, 0, 1.0])
        self.assertEqual(result["logic"]["all"]["normal"]["wins"], 5)
        both = result["logic"]["all"]["both"]
        self.assertEqual((both["wins"], both["losses"], both["p"]), (4, 0, 0.125))
        self.assertEqual(both["family_hop"], [8, 1, 0, 1.0])
        self.assertEqual(result["a1"]["all"]["forced"]["subject"][:3], [64, 20, 0])
        self.assertEqual(result["switches"]["forced"]["wins"], 20)
        fit["logic"].reverse()
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            stats.paired(base, fit)
        fit["a1"][0] = fit["a1"][1]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            stats.summarize(fit)

    def test_both_letter_forms_can_outweigh_single_max(self):
        decision = q._choice([1.0, 1.0, 1.5, -5] + [-4] * 6)
        self.assertEqual(decision["choice"], "A")
        with self.assertRaises(ValueError):
            q._choice([float("nan")] * 10)

    def test_qwen_stop_contract(self):
        tok = Mock()
        tok.decode.return_value = "x"
        row = dict(tokens=[32], stop="eos", emitted=2, text="x")
        q._check_generation(tok, row)
        for change in (dict(tokens=[248044]), dict(tokens=[248046]), dict(emitted=1),
                       dict(stop="cap"), dict(text="y"), dict(tokens=[248320])):
            with self.assertRaisesRegex(ValueError, "tokens"):
                q._check_generation(tok, dict(row, **change))

    def test_endpoint_contract(self):
        path = self.out / "last.pt"
        path.write_bytes(b"checkpoint")
        cfg = dict(task="ptc", arm="s0-D", seed=421)
        q._record(path.with_name("summary.json"), dict(config=cfg, targets=64000))
        self.assertEqual(q._checkpoint("s0-D-421", path), q.digest(path))
        self.assertIsNone(q._checkpoint("frozen", None))
        for name in ("s0-D-422", "D-421", "frozen"):
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                q._checkpoint(name, path)
        with self.assertRaises(ValueError):
            q._bind(self.out, "frozen", "seal", None, {"driver": "A"})

    def test_resumable_and_immutable_batches(self):
        plan = SimpleNamespace(
            batches=[("logic", ["x"]), ("forced", ["y"])],
            seq={"x": [10], "y": [20]}, letters=list(range(10)), tok=Mock(),
        )
        q._bind(self.out, "frozen", "seal", None, {"driver": "A"})
        engine = Mock()
        engine.decode.return_value = (
            [dict(tokens=[], text="", stop="eos", emitted=1)],
            dict(wall_s=2, prefill_s=1, steps=1, peak_bytes=3),
        )
        plan.tok.decode.return_value = ""
        engine.scores.side_effect = [RuntimeError("interruption"), [list(range(10))]]
        with patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                q._journal(plan, self.out, engine)
            out, costs = q._journal(plan, self.out, engine)
        self.assertEqual(out["y"]["choice"], "E")
        self.assertEqual(costs["logic"]["emitted"], 1)
        engine.decode.assert_called_once_with([[10]], 1024)
        self.assertEqual((out, costs), q._journal(plan, self.out))
        path = self.out / "batches/batch-0002.json"
        raw = q._read(path)
        raw["rows"][0][1] = 20
        path.write_text(q.sandbox.compact(raw), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "outputs"):
            q._journal(plan, self.out)

    def test_two_execution_receipts_required(self):
        with (
            patch.object(q, "_journal", return_value=({}, {})),
            patch.object(q, "_baseline", side_effect=([{"calls": 1}], [{"calls": 2}])),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(ValueError, "CPU replay mismatch"):
                q.grade(None, self.out)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_infrastructure_failures_are_not_model_scores(self):
        for failure in ("WorkerFailure", "ProtocolError", "WallTimeout"):
            with self.assertRaises(RuntimeError):
                q._worker({"error": {"kind": failure}})
        q._worker({"error": {"kind": "ExecutionFailure"}})
