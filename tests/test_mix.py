"""Offline, synthetic checks for four-way screening and frozen pins."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from looplab import mix


def row(i):
    return np.arange(65, dtype="<i4") + i * 100


def fixtures():
    return {
        d: [(j == 0, j, f"{d}-{j}", 0, row(10 * i + j)) for j in range(6)]
        for i, d in enumerate(mix.DOMAINS)
    }


class TestMix(unittest.TestCase):
    def test_balanced_prefix_and_global_overlap(self):
        groups = fixtures()
        # 8 tokens shared with a different domain, 13 with the benchmark.
        groups["math"][1][-1][:8] = row(30)[-8:]
        groups["prose"][1][-1][-13:] = row(60)[5:18]
        groups["code"][1][-1][:7] = row(10)[:7]
        groups["tools"][1][-1][-12:] = row(60)[5:17]
        banned = mix.grams([row(60)], 13)
        (train, t), (valid, v), counts = mix.choose(groups, banned, 16, 1)
        self.assertEqual(counts["prose_benchmark"], 1)
        self.assertEqual([s["domain"] for s in t], list(mix.DOMAINS) * 4)
        self.assertEqual([s["domain"] for s in v], list(mix.DOMAINS))
        self.assertFalse({s["doc"] for s in t} & {"math-1", "prose-1"})
        with patch.object(mix, "TRAIN", 16), patch.object(mix, "VALID", 1):
            mix.audit(
                {"train": train, "valid": valid}, {"train": t, "valid": v}, banned
            )
            train[-1, -8:] = valid[0, :8]
            with self.assertRaisesRegex(ValueError, "8-token"):
                mix.audit(
                    {"train": train, "valid": valid}, {"train": t, "valid": v}, banned
                )
            train[-1, -8:] = row(60)[:8]
            t[0]["doc"] = v[0]["doc"]
            with self.assertRaisesRegex(ValueError, "document"):
                mix.audit(
                    {"train": train, "valid": valid}, {"train": t, "valid": v}, banned
                )

    def test_shortage_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "validation"):
            mix.choose(fixtures(), mix.grams([row(10)], 13), 4, 1)
        with self.assertRaisesRegex(ValueError, "training"):
            mix.choose(fixtures(), set(), 24, 1)

    def test_thresholds_cross_stream_and_unique_dialogue(self):
        groups = fixtures()
        groups["tools"][1][-1][-12:] = row(60)[1:13]
        groups["code"][1][-1][:7] = row(10)[:7]
        groups["tools"].append((False, 1, "tools-1", 99, row(41)))
        (_, meta), _, _ = mix.choose(groups, mix.grams([row(60)], 13), 20, 1)
        self.assertEqual(len({x["doc"] for x in meta}), 20)
        with self.assertRaisesRegex(ValueError, "training"):
            mix.choose(
                groups, set(), 20, 1, {False: mix.grams([row(2)], 8), True: set()}
            )
        with self.assertRaisesRegex(ValueError, "validation"):
            mix.choose(
                groups, set(), 20, 1, {True: mix.grams([row(20)], 8), False: set()}
            )

    def test_pins_and_raw_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "manifest.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                mix.check(out)
            (out / "wiki.parquet").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Unexpected source"):
                mix.sources(out, True)

    def test_math_and_tool_preparation(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "math"
            path.write_text('{"question":"sum?","answer":"<<3+4=7>>7"}\n')
            self.assertEqual(list(mix.gsm(path)), [("sum?", "7")])
            (path.parent / "toolace.json").write_text(
                '[{"system":"exclude","conversations":[{"from":"user","value":"a"},'
                '{"from":"assistant","value":"[fn()]"}]},{"conversations":[]}]'
            )
            self.assertEqual(
                next(mix.tools(path.parent))[-1], "user: a\nassistant: [fn()]"
            )
