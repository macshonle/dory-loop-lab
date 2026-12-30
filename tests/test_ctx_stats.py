"""Synthetic B1 checks. No model, trial journals or local training packs required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from looplab import ctx_stats as stats
from tests.test_aim_pairs import fixture


def outcome(bucket="pass", ok=True, owner=True, events=(), stop="eos"):
    trial = dict(ok=ok, score=dict(join_call=owner), events=events)
    return dict(bucket=bucket, trial=trial, stop=stop)


def graphs(flags):
    return [
        dict(r, normal=outcome(), reversed=outcome())
        for r in flags["logic"]
    ]


def with_costs(summary):
    for key, n in (("ptc", 136), ("logic", 80), ("a1", 84)):
        summary[key]["costs"] = [dict(generations=n, k=4, input=n * 40, output=n * 10, caps=1,
                                      prefill_s=1., decode_s=3., wall_s=4., peak_bytes=n * 2**20)]
    return summary


class ContextStatsTests(TestCase):
    def test_dual_grade_and_provenance(self):
        flags, a1, summary = fixture()
        with TemporaryDirectory() as directory:
            folder = Path(directory)

            def write(file, data):
                path = folder / file
                if file.endswith(".jsonl"):
                    path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf8")
                else:
                    path.write_text(json.dumps(data), encoding="utf8")
                return stats.digest(path)

            decoder = dict(name="teacher", owner_example=True, deterministic=True,
                           torch="fake", cuda="fake", graph=True, micro=4)
            stamp = dict(revision=stats.SPEC["revision"], passes=4, decoder=decoder, adapter=None,
                         panels=stats.ctx_eval.PLANS[True], archive=None,
                         sources={"ptc_decode.cu": "fake", "gdp.cu": "fake"})
            text = dict(checkpoint=None, revision=stats.SPEC["revision"], passes=4,
                        manifest="valid", bare=[1.] * 32, bos=[1.] * 32)
            done = {"provenance.json": write("provenance.json", stamp),
                    "text.json": write("text.json", text)}
            hashes = dict(a1=write("a1.jsonl", a1), logic=write("logic.jsonl", graphs(flags)),
                          ptc=write("ptc.jsonl", []), spacing=write("spacing.jsonl", []),
                          done=write("done.json", done), flags=write("flags.json", flags))
            with_costs(summary).update(sha256=hashes, passes=4, adapter=None)
            write("summary.json", summary)
            write("replay-1.json", summary)
            self.assertEqual(stats.endpoint("teacher", folder)[0]["joins"]["strict"], 40)
            with self.assertRaisesRegex(ValueError, "prompt"):
                stats.endpoint("frozen", folder)
            write("replay-1.json", dict(summary, passes=1))
            with self.assertRaisesRegex(ValueError, "grade"):
                stats.endpoint("teacher", folder)

    def test_generation_uses_distinct_prompts(self):
        summary = with_costs(fixture()[2])
        self.assertEqual(stats.generation(summary), dict(
            generations=300, input=12000, output=3000, caps=3,
            prefill_s=3., decode_s=9., wall_s=12., peak_bytes=136 * 2**20))
        summary["ptc"]["costs"][0]["generations"] = 172
        with self.assertRaisesRegex(ValueError, "generation"):
            stats.generation(summary)

    def test_join_taxonomy(self):
        classify = stats.join_bucket
        self.assertEqual(classify(outcome(), False), "owner_right")
        self.assertEqual(classify(outcome("wrong_answer"), False), "owner_wrong")
        self.assertEqual(classify(outcome(owner=False), False), "other")
        self.assertEqual(classify(outcome("runtime_or_budget", False), False), "non_return")
        self.assertEqual(classify(outcome("runtime_or_budget", False), True), "equals")
        self.assertEqual(classify(outcome("runtime_or_budget", False, False, stop="cap"), False),
                         "cap")
        self.assertEqual(classify(outcome("extract_or_syntax", False, False), False), "syntax")
        for args in ([["foo"], "owner"], [{"start": ["foo"], "unknown": 1}]):
            events = [dict(name="__graph_run_rules", args=args)]
            self.assertEqual(classify(outcome("schema_or_grounding", False, False, events), False),
                             "array")

    def test_strict_requires_owner_in_both_orders(self):
        flags, _, _ = fixture()
        rows = graphs(flags)
        rows[-1]["reversed"] = outcome(owner=False)
        count = stats.taxonomy(rows, flags["logic"])
        self.assertEqual(count["normal"]["owner_right"], 40)
        self.assertEqual(count["reversed"]["other"], 1)
        self.assertEqual(count["strict"], 39)
        rows[-2]["normal"]["bucket"] = "wrong_answer"
        with self.assertRaisesRegex(ValueError, "decisions"):
            stats.taxonomy(rows, flags["logic"])
        with self.assertRaisesRegex(ValueError, "trials"):
            stats.taxonomy(rows[::-1], flags["logic"])

    def test_text_bootstrap_preserves_document_pairs(self):
        x = np.arange(32, dtype=float)
        ref = dict(manifest="A", text={"bare": x, "bos": x + 2})
        arm = dict(manifest="A", text={"bare": x * .99, "bos": x + 3})
        delta = stats.drift(arm, ref)
        self.assertEqual(delta["bos"]["ci95"], [1., 1.])
        i = np.random.default_rng(421).integers(32, size=(20000, 32))
        expected = np.percentile((-.01 * x[i]).mean(1), [2.5, 97.5])
        np.testing.assert_allclose(expected, delta["bare"]["ci95"])
        self.assertAlmostEqual(delta["bare"]["mean"], -.155)
        with self.assertRaisesRegex(ValueError, "manifest"):
            stats.drift(dict(arm, manifest="B"), ref)

    def test_all_contrasts_and_selection(self):
        pairs = list(stats.contrasts(stats.LABELS, "s0low", "so"))
        for student in ("snapshot", "s0", *stats.OPTIONAL, "ce", "o", "so"):
            self.assertIn((student, "teacher"), pairs)
            self.assertIn((student, "frozen"), pairs)
            self.assertIn((student, "S0"), pairs)
            self.assertIn((student, "J421"), pairs)
        for pair in (("snapshot", "s0low"), ("s0low", "ce"), ("so", "S0"), ("so", "J421")):
            self.assertIn(pair, pairs)
        self.assertEqual(len(pairs), len(set(pairs)))
        for primary, best in (("ce", "s0"), ("s0", "teacher"), ("s0", "unknown")):
            with self.assertRaises(ValueError):
                list(stats.contrasts(stats.LABELS, primary, best))

    def test_full_tables_and_exact_direction(self):
        def fake(name, *_):
            flags, supplied, summary = fixture()
            rows = graphs(flags)
            if name in ("ce", "frozen"):
                # Five changed joins in one depth cell, with zero reversals.
                for flag, row in zip(flags["logic"][-5:], rows[-5:], strict=True):
                    flag.update(normal="wrong_answer", passed=False)
                    row["normal"] = outcome("wrong_answer")
                summary["logic"]["passed"] -= 5
            info, data = stats.stage.program_data(flags, supplied, summary)
            info["joins"] = stats.taxonomy(rows, flags["logic"])
            info["generation"] = stats.generation(with_costs(summary))
            data.update(backend="fixture", manifest="v1", text={"bare": [2.] * 32, "bos": [3.] * 32})
            return info, data

        archive = {"k4": {"endpoints": dict.fromkeys(stats.ARCHIVED)}}
        with patch.object(stats, "read", return_value=archive), patch.object(
            stats, "endpoint", side_effect=fake
        ):
            report = stats.analyze("s0", "so")
        join = report["pairs"]["S0 KL 1e-4 vs S0 CE"]["join"]
        self.assertEqual(join["item"], dict(n=40, wins=5, losses=0, ties=35, p=.0625))
        self.assertEqual(join["family_hop"], dict(n=4, wins=1, losses=0, ties=3, p=1.))
        report = json.loads(json.dumps(report, allow_nan=False))
        output = "\n".join(stats.tables(report))
        self.assertIn("SO KL vs Stage A J421", output)
        self.assertIn("5/0 (0.0625)", output)
        for raw in ("private", "property-0", "runs/", "original"):
            self.assertNotIn(raw, output)
