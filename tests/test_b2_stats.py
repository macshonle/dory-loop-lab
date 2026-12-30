"""CPU-only B2 integrity, matched-item and reporting checks."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from looplab import b2_stats as stats
from tests.test_aim_pairs import fixture
from tests.test_ctx_stats import graphs, outcome, with_costs


def fake(name):
    flags, supplied, summary = fixture()
    rows = graphs(flags)
    if name in ("ce", "D421"):
        # Five order-specific faults in a single hop group.
        for flag, row in zip(flags["logic"][-5:], rows[-5:], strict=True):
            flag.update(normal="runtime_or_budget", equals_sites=1, equals_fault_normal=True,
                        passed=False)
            row.update(normal=outcome("runtime_or_budget", False), equals_sites=1,
                       equals_fault_normal=True)
        summary["logic"]["passed"] -= 5
    info, data = stats.stage.program_data(flags, supplied, summary)
    info.update(joins=stats.b1.taxonomy(rows, flags["logic"]),
                generation=stats.b1.generation(with_costs(summary)))
    data.update(backend="cpu-fixture", manifest="fixture", text={"bare": [2.]*32, "bos": [3.]*32})
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "logic.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        stats._join_flags(folder, info, data)
    return info, data


class ConsolidationStatsTests(TestCase):
    def test_teacher_uses_example_free_panel_and_pinned_adapter(self):
        decoder = dict(name="teacher", owner_example=False, deterministic=True)
        with patch.object(stats, "read", return_value=dict(decoder=decoder)), patch.object(
            stats, "digest", return_value="checkpoint"
        ), patch.object(stats.b1, "endpoint") as original:
            path = Path("teacher")
            stats._panel(path, "teacher", Path("adapter"))
            original.assert_called_once_with("o", path, dict(archive=None, checkpoint="checkpoint"))
            decoder["owner_example"] = True
            with self.assertRaisesRegex(ValueError, "prompt"):
                stats._panel(path, "teacher", Path("adapter"))

    def test_parity_rejects_single_document_and_flag_changes(self):
        info = dict(ptc=54, join=37, joins=dict(strict=37), a1=84,
                    equals=dict(equals_fault_normal=0, equals_fault_reversed=0))
        original = dict(text=dict(bare=[2.]*32, bos=[3.]*32), backend="test", manifest="v1")
        rerun = dict(deepcopy(original), flags_sha256="same")
        with patch.object(stats, "endpoint", return_value=(info, rerun)), patch.object(
            stats.b1, "endpoint", return_value=(info, original)
        ), patch.object(stats, "digest", return_value="same"):
            self.assertEqual(stats.parity("teacher")["bos"], 0.)
            rerun["text"]["bare"][:2] = [1., 3.]
            with self.assertRaisesRegex(ValueError, "document"):
                stats.parity("teacher")
            rerun["text"]["bare"][:2] = [2., 2.]
            rerun["flags_sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "decisions"):
                stats.parity("teacher")

    def test_paired_faults_order_and_export(self):
        with patch.object(stats, "parity", return_value={}), patch.object(
            stats, "endpoint", side_effect=fake
        ), patch.object(stats, "B2", Path("absent")):
            report = stats.analyze("o", "ctx")
        self.assertEqual(report["endpoints"]["ce"]["equals"]["fault_either"], 5)
        result = report["pairs"]["O → D 1e-4 vs D CE"]
        for outcome_name in ("strict", "no_fault"):
            item = result[outcome_name]["item"]
            self.assertEqual(item, dict(n=40, wins=5, losses=0, ties=35, p=.0625))
            by_hop = result[outcome_name]["family_hop"]
            self.assertEqual(by_hop, dict(n=4, wins=1, losses=0, ties=3, p=1.))
        output = "\n".join(stats.tables(json.loads(json.dumps(report, allow_nan=False))))
        self.assertIn("D + snapshot vs S0 snapshot", output)
        self.assertIn("5/0 (0.0625)", output)
        self.assertIn("Fault either order", output)
        for raw in ("private", "property-", "runs/", "flags.json"):
            self.assertNotIn(raw, output)

    def test_selected_and_matched_rates(self):
        pairs = list(stats.contrasts(stats.LABELS, "olow", "ctxhigh"))
        self.assertEqual(len(set(pairs)), len(pairs))
        for pair in (("olow", "ctxhigh"), ("o", "ctx"), ("stack", "olow"), ("stack", "s0"),
                     ("snapstack", "snapshot"), ("olow", "ce"), ("ctxhigh", "J421")):
            self.assertIn(pair, pairs)
        with self.assertRaisesRegex(ValueError, "Missing selected"):
            list(stats.contrasts(["o", "ctx"], "olow", "ctx"))

    def test_parent_overlap_counts_every_item_once(self):
        def parent(values):
            return dict(primary={k: dict(enumerate(values))
                                 for k in ("strict", "ptc", "heldout", "store", "switches")})
        d, state, stack = (parent(v) for v in ([1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 1, 1]))
        groups = stats.stack_overlap(d, state, stack)["strict"]
        self.assertEqual(groups, dict(both=dict(n=1, passed=1), d=dict(n=1, passed=0),
                                      state=dict(n=1, passed=1), neither=dict(n=1, passed=1)))
        del stack["primary"]["store"][0]
        with self.assertRaisesRegex(ValueError, "identities"):
            stats.stack_overlap(d, state, stack)

    def test_report_cannot_change_stack_parent(self):
        rates = ("o", "ctx")
        scores = dict(kl=.01, rate=1e-4, retained=True)
        ledger = {n: dict(name=n, candidates={n: scores}) for n in rates}
        report = dict(selected={n: n for n in rates}, endpoints={
            n: dict(checkpoint=n, retained=True) for n in (*rates, "s0", "snapshot")})
        files = {stats.B2 / "selection.json": ledger}
        for n in rates:
            files[stats.B2 / "fits" / n / "summary.json"] = dict(
                config=dict(rate=1e-4), valid={n: .01})
        for stack, s in (("stack", "s0"), ("snapstack", "snapshot")):
            parents = dict(d="o", d_sha256="o", s0=s, s0_sha256=s)
            files[stats.B2 / "fits" / stack / "summary.json"] = dict(
                config=dict(parents=parents, steps=0))
        with patch.object(stats, "read", side_effect=files.__getitem__):
            stats.verify_selection(report)
            parents["d_sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "parent"):
                stats.verify_selection(report)
            report["selected"]["ctx"] = "ctxlow"
            with self.assertRaisesRegex(ValueError, "selection"):
                stats.verify_selection(report)
