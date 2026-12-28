"""Offline wrapper checks. No weights, generation, stores or Node required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from looplab import ptc_panels as p


class PanelTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def test_resume_rejects_orphans_and_changed_checkpoint(self):
        out = self.root / "run"
        p._bind(out, {"weights": "a", "options": {"cache": True}})
        p._bind(out, {"options": {"cache": True}, "weights": "a"})
        for mismatch in (
            {"weights": "b", "options": {"cache": True}},
            {"weights": "a", "options": {"cache": 1}},
        ):
            with self.assertRaisesRegex(ValueError, "provenance"):
                p._bind(out, mismatch)
        p._save(self.root / "orphan" / "baseline" / "batch-0001.json", {})
        with self.assertRaisesRegex(ValueError, "without provenance"):
            p._bind(self.root / "orphan", {"weights": "a"})

    def test_published_plans(self):
        data = list(p.logic_probe.cases())
        self.assertEqual(p.greedy.fingerprint(p.logic_probe.design(data)), p.LOGIC_PLAN)
        h = p.hateoas_v2
        pool = h.worlds()
        plan = [
            (
                f"{f}-{a}", 4, h.v1.LIMIT,
                [h.prompt(t, a) for (family, _, arm), t in pool.items()
                 if family == f and arm == a],
            )
            for f in h.FAMILIES for a in h.v1.ARMS
        ]
        info = p._manifest(plan, h.contract(), 9)
        p._check_manifest(info, p.FIRST_TURN)
        with self.assertRaisesRegex(ValueError, "plan"):
            p._check_manifest({**info, "batch": 8}, p.FIRST_TURN)

    def test_checked_controls_reused_only_for_same_runtime_and_plan(self):
        h = dict(reference=54, replays=54, null_pass=0,
                 contract=p.greedy.fingerprint(p.hateoas_v2.contract()))
        l = dict(reference=1, null_pass=0, timing=[{"solve": {"p95_us": 19}}])
        with (
            patch.object(p.hateoas_v2, "controls", return_value=h) as h_call,
            patch.object(p.logic_probe, "controls", return_value=l) as l_call,
        ):
            first = p._controls(self.root, "node", [0], ["a"])
            self.assertEqual(first, p._controls(self.root, "node", [0], ["a"]))
            for node, prompts in (("new", ["a"]), ("node", ["b"])):
                with self.assertRaisesRegex(ValueError, "controls"):
                    p._controls(self.root, node, [0], prompts)
            h_call.assert_called_once()
            l_call.assert_called_once_with([0])

    def test_sandbox_worker_failures_distinct_from_program_errors(self):
        p._check_workers([{}, {"error": {"kind": "TimeoutExceeded"}}])
        for kind in ("WallTimeout", "WorkerFailure", "ProtocolError"):
            with self.assertRaisesRegex(RuntimeError, kind):
                p._check_workers([{"error": {"kind": kind}}])

    def test_logic_requires_identical_canonical_replay(self):
        with (
            patch.object(p.greedy, "generate") as generate,
            patch.object(p.logic_probe, "grade", side_effect=[{"n": 1}, {"n": 0}]),
            patch.object(p.logic_probe, "publish_audit") as publish,
        ):
            with self.assertRaisesRegex(ValueError, "replay"):
                p._logic(Mock(), self.root, [], [])
            self.assertEqual(generate.call_args.kwargs["batch"], 10)
            publish.assert_not_called()

    def test_wrapper_dispatch_and_summary(self):
        engine = Mock()
        out, store = self.root / "eval", self.root / "store"
        plan = [("synthetic", 2, 4, ["example"])]
        with (
            patch.object(p.locale, "getpreferredencoding", return_value="utf-8"),
            patch.object(p.build, "check"),
            patch.object(p.index, "connect"),
            patch.object(p.panel, "examples", return_value=[]),
            patch.object(p.baseline, "design", return_value=(plan, [])),
            patch.object(p.baseline, "manifest", return_value={}),
            patch.object(p, "_check_manifest"),
            patch.object(p.sandbox, "runtime", return_value=__file__),
            patch.object(p, "_controls", return_value={"hateoas": {}, "logic": {}}),
            patch.object(p.greedy, "generate") as generate,
            patch.object(p, "_baseline", return_value={"n": 1}),
            patch.object(p, "_hateoas", return_value={"n": 2}),
            patch.object(p, "_logic", return_value=({"n": 3}, {"n": 4})),
        ):
            result = p.run(engine, out, store, {"checkpoint": "A"})
            self.assertEqual(result, json.loads((out / "summary.json").read_bytes()))
            self.assertEqual(set(result), {"baseline", "hateoas", "logic", "invariant"})
            with self.assertRaisesRegex(ValueError, "provenance"):
                p.run(engine, out, store, {"checkpoint": "B"})
            generate.assert_called_once_with(engine, out / "baseline", plan, {}, batch=16)
