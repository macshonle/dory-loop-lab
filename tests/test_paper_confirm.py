"""CPU-only checks of the locked designs and synthetic journal handling."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from looplab import paper_confirm as p


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_published_hashes_and_budgets(self):
        data, logic, pages = p._design()
        p._seal(self.out, data, logic, pages, 600)
        self.assertEqual(len(p._ids(data)), 2500)
        self.assertEqual([(k, cap, len(s)) for _, k, cap, s in logic],
                         [(4, 8, 80), (4, 192, 80), (4, 192, 80)])
        self.assertEqual(len(pages), 9)
        self.assertEqual(sum(len(set(x[-1])) for x in pages), 147)
        self.assertTrue(all((k, cap, len(s)) == (4, 320, 20) for _, k, cap, s in pages))
        for suite, expected in p.SEALS.items():
            f = self.out / suite / "freeze.json"
            self.assertEqual(p.digest(f), expected)
            self.assertNotIn(b"\r", f.read_bytes())
        with self.assertRaisesRegex(ValueError, "logic seal"):
            p._seal(self.out, data, list(reversed(logic)), pages, 600)

    def test_next_turn_never_sees_failed_worker(self):
        outcome = {"error": {"kind": "WorkerFailure"}}
        trial = {"outcome": outcome, "bucket": "runtime_or_budget"}
        key = ("pipeline", 123, "flat")
        with (
            patch.object(p.page_panel.panel, "worlds", return_value={key: Mock()}),
            patch.object(p.page_panel, "schedule", return_value=({key: "prompt"}, [])) as plan,
            patch.object(p, "_results", return_value={(4, 320, "prompt"): {"stop": "eos"}}),
            patch.object(p.hateoas, "execute", return_value=trial),
        ):
            with self.assertRaisesRegex(RuntimeError, "WorkerFailure"):
                p._pages(self.out, None, None)
            plan.assert_called_once()
            self.assertFalse((self.out / "traces.jsonl").exists())

    def test_logic_worker_failure_is_never_published(self):
        def grade(data, plan, result, stage):
            trial = {"trial": {"error": {"kind": "WallTimeout"}}}
            (stage / "trials.jsonl").write_bytes(p._bytes({"normal": trial, "reversed": trial}))

        with (
            patch.object(p, "_results", return_value={}),
            patch.object(p.scores, "grade", side_effect=grade),
        ):
            with self.assertRaisesRegex(RuntimeError, "WallTimeout"):
                p._logic(self.out, [], [], None, None)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_token_accounting_and_stops(self):
        tok = Mock()
        tok.encode.return_value = SimpleNamespace(ids=[9])
        tok.decode.return_value = "x"
        gen = dict(tokens=[7], text="x", stop="eos", n_in=1, emitted=2)
        p._check_output(tok, "input", 2, gen)
        p._check_output(tok, "input", 1, dict(gen, stop="cap", emitted=1))
        for bad in (dict(n_in=2), dict(stop="cap"), dict(tokens=[11]),
                    dict(tokens=[2]), dict(emitted=1), dict(text="other")):
            with self.assertRaisesRegex(ValueError, "tokens"):
                p._check_output(tok, "input", 2, {**gen, **bad})

    def test_immutable_partial_or_complete_journals(self):
        folder = self.out / "logic"
        p._pin(folder / "batch-0001.json", b"{}")
        with self.assertRaisesRegex(ValueError, "Orphaned"):
            p._results(folder, "logic", [], None, None)
        p._pin(self.out / "complete.json", p._bytes(p._inventory(self.out)))
        (folder / "batch-0001.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "drift"):
            p._read(self.out)

    def test_exact_world_and_cluster_signs_and_invariance(self):
        def case(positive, reverse):
            return dict(
                family="join", hop=3,
                **{
                    arm: {"bucket": "pass" if (reverse if arm == "reversed" else positive)
                          else "wrong_answer"}
                    for arm in p.scores.SCORES[:-1]
                },
            )

        a = [case(False, False)] * 4
        b = [case(True, True)] * 3 + [case(True, False)]
        stats = p._logic_pairs(a, b)
        self.assertEqual(stats["normal"][-1]["wins"], 4)
        overall = stats["both"][-1]
        self.assertEqual((overall["wins"], overall["losses"], overall["p"]), (3, 0, 0.25))
        self.assertEqual(overall["clusters"]["family"], [1, 1, 0, 1.0])

    def test_page_gains_are_by_task_and_turn(self):
        passed = {"bucket": "pass"}
        failed = {"bucket": "runtime_or_budget"}
        trial = dict(family="planner", arm="flat", goal="same", stage=None)
        old = [dict(trial, turns=[failed, failed])] * 2
        new = [dict(trial, turns=[passed]), dict(trial, turns=[failed, passed])]
        result = {
            r["turn"]: r for r in p._page_pairs(old, new)
            if r["family"] == "planner" and r["arm"] == "flat"
        }
        self.assertEqual(result["first"]["wins"], 1)
        self.assertEqual(result["final"]["wins"], 2)
        self.assertEqual(result["final"]["clusters"]["goal"], [1, 1, 0, 1.0])

    def test_controls_shared_only_for_same_runtime(self):
        data, logic, pages = p._design()
        traces = ["stub"] * 180
        with (
            patch.object(p.sandbox, "runtime", return_value=__file__) as runtime,
            patch.object(p, "_disjoint", return_value=600),
            patch.object(p.logic_v2, "check_case", side_effect=[0] * 79 + [180]) as check,
            patch.object(p.page_panel, "controls", return_value="stub") as control,
            patch.object(p, "PAGE_CONTROLS", p.greedy.fingerprint(traces)),
        ):
            for _ in range(2):
                p.controls(self.out, data, logic, pages)
            self.assertEqual(check.call_count, 80)
            self.assertEqual(control.call_count, 180)
            runtime.return_value = p.__file__
            with self.assertRaisesRegex(ValueError, "provenance"):
                p.controls(self.out, data, logic, pages)

    def test_full_replay_fixture_keeps_caps_in_both_denominators(self):
        # Synthetic cap receipts only. No text reaches a VM or decoder.
        data, logic, _ = p._design()

        def capped(folder, suite, plan, tok, engine):
            folder.mkdir(parents=True, exist_ok=True)
            results = {}
            for _, k, cap, prompts in plan:
                for prompt in prompts:
                    results.setdefault((k, cap, prompt), dict(
                        n_in=10, emitted=cap, stop="cap", text="", serial=len(results),
                        batch=1, prefill_s=0.05, wall_s=0.1, peak_bytes=12,
                    ))
            return results

        root = self.out / "frozen"
        p._bind(root, dict(name="frozen", adapter=None))
        with (
            patch.object(p, "_results", side_effect=capped),
            patch.object(p.sandbox, "execute", side_effect=AssertionError("No VM")),
        ):
            p._endpoint(root, None, data, logic, Mock())
            _, graph, pages = p._read(root)
            self.assertEqual(len(graph), 80)
            self.assertEqual(len(pages), 180)
            for row in pages:
                self.assertEqual(len(row["turns"]), 2)
                self.assertTrue(all(t["bucket"] == "runtime_or_budget" for t in row["turns"]))
            self.assertTrue(all(r["normal"]["bucket"] == "runtime_or_budget" for r in graph))
