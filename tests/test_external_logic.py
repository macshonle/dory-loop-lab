"""Synthetic, CPU-only A5 checks. No downloaded model, database or prior run."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from looplab.ptc import external_logic as audit


def capped(n):
    return {"text": "", "emitted": n, "stop": "cap"}


def decode_worlds():
    cases = [
        {
            "split": split,
            "name": f"{split} name {i}",
            "relation": "color",
            "qid": f"{split}-{i}",
            "pid": "P1",
            "original_text": "red",
            "edited_text": "green",
            "edited": "A" if split == "counterfactual" else None,
        }
        for split in ("popqa_tail", "post_cutoff", "counterfactual")
        for i in range(12)
    ]
    items = audit.decode_panel.select(cases)
    outputs = {
        (mode, r["prompt"]): {**capped(2048), "closed": False}
        if mode == "thinking"
        else capped(r["cap"])
        for r in items
        for mode in audit.decode_panel.MODES
    }
    return cases, items, outputs


class MatchedPanels(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_graph_replay_and_orders(self):
        data = audit.logic_v2.cases()
        outputs = {
            (arm, audit.logic_v2.prompt(r, arm)): capped(cap)
            for arm, cap in audit.logic_v2.CAPS.items()
            for r in data
        }
        key = (audit.PROGRAM, audit.logic_v2.prompt(data[0], audit.PROGRAM))
        outputs[key] = {
            "text": audit.logic_v2.reference(data[0]),
            "stop": "eos",
            "emitted": 50,
        }
        first = audit.grade_graph(self.root, outputs)
        self.assertEqual(audit.grade_graph(self.root, outputs), first)
        cell = first["summary"]["cells"][-1]
        self.assertEqual(cell["correct"]["both"], 1)
        self.assertEqual(cell["paired"]["both"][audit.COT], [80, 1, 0, 1])
        outputs[key] = capped(192)
        with self.assertRaisesRegex(ValueError, "replay"):
            audit.grade_graph(self.root, outputs)
        outputs.pop(key)
        with self.assertRaisesRegex(ValueError, "240"):
            audit.grade_graph(self.root, outputs)
        self.assertEqual(audit.digest(self.root / "trials.jsonl"), first["trials"])

    def test_decode_uses_same_prompt_key_and_whole_draws(self):
        cases, items, outputs = decode_worlds()
        query = next(r for r in items if r["family"] == "logic")
        key = ("sample3", query["prompt"])
        outputs[key] = {
            "text": audit.logic_v2.reference(query["identity"]),
            "stop": "eos",
            "emitted": 80,
        }
        expected = audit.greedy.fingerprint(audit.decode_panel.plans(items))
        with patch.object(audit, "DECODE_PLAN", expected):
            record = audit.grade_decode(self.root, items, outputs, cases, None, None)
            counts = record["summary"]["all"]["counts"]
            self.assertEqual(counts["pass@4"]["passed"], 1)
            self.assertEqual(counts["sample1"]["passed"], 0)
            self.assertEqual(counts["pass@4"]["caps"], 159)
            self.assertEqual(counts["thinking"]["closed"], 0)
            with self.assertRaisesRegex(ValueError, "prompt drift"):
                audit.grade_decode(
                    self.root, list(reversed(items)), outputs, cases, None, None
                )
            bad = ("thinking", query["prompt"])
            for mutation in ({"text": "return 1;"}, {"closed": 0}, {"emitted": 2047}):
                with self.assertRaisesRegex(ValueError, "boundary"):
                    audit.grade_decode(
                        self.root,
                        items,
                        {**outputs, bad: {**outputs[bad], **mutation}},
                        cases,
                        None,
                        None,
                    )

    def test_identity_and_hash_guards(self):
        trials = [{"id": i, "family": "join", "hop": 3} for i in range(10)]
        refs = self.root / "archived"
        pin = audit._save(refs, trials, {})["trials"]
        audit._save(self.root, list(reversed(trials)), {})
        rows = list(audit._aligned(self.root, refs, pin, self.root, "hop"))
        self.assertTrue(all(a == b == c for a, b, c in rows))
        for name, changed in [
            ("Stratum", [{**r, "hop": 4} for r in trials]),
            ("Duplicate", [*trials, trials[0]]),
            ("Missing", trials[:-1]),
        ]:
            dest = self.root / name
            audit._save(dest, changed, {})
            with self.assertRaisesRegex(ValueError, name):
                list(audit._aligned(self.root, refs, pin, dest, "hop"))
        (refs / "trials.jsonl").write_text(json.dumps(trials[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "receipts"):
            audit._load(refs, pin)

    def test_tables_count_changes_in_order_and_clustered_signs(self):
        models = [self.root / f"model-{k}" for k in range(3)]
        for i, folder in enumerate(models):
            rows = []
            for j, r in enumerate(audit.logic_v2.cases()):
                row = {k: r[k] for k in ("id", "family", "hop")}
                for arm in (audit.SHORT, audit.COT, *audit.ORDERS):
                    passed = (
                        i == 2 and arm in audit.ORDERS and (arm == "normal" or j < 4)
                    )
                    row[arm] = {
                        "bucket": "pass" if passed else "wrong_answer",
                        "stop": "eos",
                    }
                rows.append(row)
            result = audit._save(folder, rows, {})
            if i == 1:
                archive_hash = result["trials"]
        with (
            patch.object(audit.logic_v2, "OUT", models[1]),
            patch.object(audit, "GRAPH_K4", archive_hash),
        ):
            text = audit.graph_tables(models[2], models[0])
        self.assertIn("| Qwen | 80 | 4 | 4 | 0/76,", text)
        self.assertIn(
            "| 4/80 (5.0%) | 4/0, 0.125 | 4/0, 0.125 | 1/0, 1 | 1/0, 1 |", text
        )

    def test_decode_tables_aggregate_only(self):
        models = [self.root / f"model-{k}" for k in range(3)]
        _, items, _ = decode_worlds()
        draw = {"passed": False, "stop": "eos", "closed": True}
        for i, folder in enumerate(models):
            rows = []
            for j, item in enumerate(items):
                row = {k: item[k] for k in ("id", "family", "cluster")}
                row.update(
                    greedy=draw,
                    thinking=draw,
                    samples=[draw] * 3 + [{**draw, "passed": i == 2 and j < 20}],
                )
                rows.append(row)
            result = audit._save(folder, rows, {})
            if i == 1:
                archive_hash = result["trials"]
        with (
            patch.object(audit.decode_panel, "ROOT", models[1]),
            patch.object(audit, "DECODE_K4", archive_hash),
        ):
            text = audit.decode_tables(models[2], models[0])
        self.assertIn(
            "20/40 (50.0%) | 20/0, 1.90735e-06 | 20/0, 1.90735e-06 | 1/0, 1", text
        )
        self.assertIn("| 0 / 0 / 0 / 20 |", text)
        self.assertTrue(all(r["id"] not in text for r in items))

    def test_dory_contrast_signs_net_change_within_family(self):
        rows = [
            {"template": f, ("K2", "arm"): k2, ("K4", "arm"): k4}
            for f, k2, k4 in [("x", 1, 0), ("x", 0, 1), ("y", 0, 1), ("y", 0, 1)]
        ]
        self.assertEqual(
            list(audit.budget_tests(rows, ["arm"]))[-1],
            "| arm | 3/1, 0.625 | 1/0, 1 |",
        )
