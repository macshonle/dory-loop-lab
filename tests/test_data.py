"""Exercise the data CLI offline with a small synthetic tokenizer."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import tokenizers

from looplab import data


def write_lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def doc(i):
    return " ".join([f"w{i}"] * 80)


class DataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        tok = tokenizers.Tokenizer(
            tokenizers.models.WordLevel(
                {"unk": 0, **{f"w{i}": i + 1 for i in range(512)}}, unk_token="unk"
            )
        )
        tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
        dest = self.path / "tokenizer.json"
        tok.save(str(dest))
        pin = patch.object(data, "TOKENIZER_SHA", data.file_hash(dest))
        pin.start()
        self.addCleanup(pin.stop)

    def cli(self, mode, out, *flags):
        with redirect_stdout(io.StringIO()):
            data.main([mode, "--model", str(self.path), "--out", str(out), *flags])
        return json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    def test_pilot_pins_and_row_selection(self):
        rows = self.path / "rows.json"
        texts = [doc(i) for i in range(100)]
        rows.write_text(
            json.dumps(
                {
                    "rows": [
                        {"row_idx": i, "row": {"text": t}} for i, t in enumerate(texts)
                    ]
                }
            ),
            encoding="utf-8",
        )
        out = self.path / "pilot"
        with self.assertRaisesRegex(ValueError, "content changed"):
            self.cli("pilot", out, "--rows", str(rows))
        expected = np.repeat(np.arange(1, 101, dtype="<i4")[:, None], 65, axis=1)
        arrays = {"train": expected[:32], "valid": expected[80:]}
        hashes = {k: sha256(v.tobytes()).hexdigest() for k, v in arrays.items()}
        canonical = json.dumps(texts, separators=(",", ":"))
        with patch.object(data, "TEXTS_SHA", data.digest(canonical)):
            with self.assertRaisesRegex(ValueError, "differs from the Mac"):
                self.cli("pilot", out, "--rows", str(rows))
            with patch.object(data, "PILOT_SHA", hashes):
                meta = self.cli("pilot", out, "--rows", str(rows))
        for name, a in arrays.items():
            path = out / f"{name}.npy"
            actual = np.load(path, allow_pickle=False)
            self.assertEqual(actual.dtype, np.dtype("<i4"))
            np.testing.assert_array_equal(actual, a)
            self.assertEqual(meta["splits"][name]["sha256"], data.file_hash(path))
            self.assertEqual(meta["splits"][name]["targets"], len(a) * 64)

    def test_nested_build_with_screening(self):
        first = self.path / "first.jsonl"
        second = self.path / "second.jsonl"
        exclude = self.path / "exclude.jsonl"
        long = " ".join(f"term{i}" for i in range(14))
        write_lines(exclude, [{"text": "Question, about penguins?"}, {"text": long}])
        write_lines(
            first,
            [
                {"text": doc(0), "url": "http://www.example.org/a/"},
                {"text": "  " + doc(0).upper()},
                {"text": doc(1), "url": "https://example.org/a?ref=demo"},
                {"text": "Question about PENGUINS! " + doc(2)},
                {"text": doc(3) + " " + long.split(" ", 1)[1]},
                {"text": "too short"},
                {"text": "unused " * 20},
                {"text": "different " * 20},
            ],
        )
        write_lines(second, ({"text": doc(i)} for i in range(4, 512)))
        small, big = self.path / "small", self.path / "big"
        flags = [
            "--jsonl",
            str(first),
            "--jsonl",
            str(second),
            "--exclude",
            str(exclude),
            "--length",
            "8",
            "--valid-targets",
            "16",
            "--train-targets",
        ]
        m1 = self.cli("build", small, *flags, "64")
        m2 = self.cli("build", big, *flags, "1024")
        self.assertEqual(m2["rejected"]["duplicate_document_or_url"], 2)
        self.assertEqual(m2["rejected"]["benchmark_overlap"], 2)
        self.assertEqual(m2["rejected"]["duplicate_window"], 1)
        self.assertEqual(m2["rejected"]["short"], 1)
        self.assertNotIn(str(self.path), json.dumps(m2))
        self.assertNotIn(doc(0), json.dumps(m2))
        self.assertEqual(m1["accepted"]["valid"], m2["accepted"]["valid"])
        self.assertEqual(m1["accepted"]["train"], m2["accepted"]["train"][:8])
        self.assertEqual(m1["splits"]["valid"], m2["splits"]["valid"])
        train = np.load(big / "train.npy", allow_pickle=False)
        valid = np.load(big / "valid.npy", allow_pickle=False)
        np.testing.assert_array_equal(
            train[:8], np.load(small / "train.npy", allow_pickle=False)
        )
        self.assertEqual(train.shape, (128, 9))
        self.assertTrue(set(train[:, 0]).isdisjoint(valid[:, 0]))
        offsets = {r["offset"] for r in m2["accepted"]["train"]}
        self.assertIn(0, offsets)
        self.assertGreater(len(offsets), 5)
        self.assertLessEqual(max(offsets), 71)

    def test_budgets_and_short_source_fail_without_output(self):
        source = self.path / "data.jsonl"
        write_lines(source, [{"text": doc(0)}])
        out = self.path / "out"
        args = ["--jsonl", str(source), "--train-targets"]
        with self.assertRaisesRegex(ValueError, "multiples"):
            self.cli("build", out, *args, "65")
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            self.cli("build", out, *args, "64")
        self.assertFalse(out.exists())

    def test_fineweb_arguments_offline(self):
        shard = "sample/10BT/part.parquet"
        item = SimpleNamespace(rfilename=shard, lfs=SimpleNamespace(sha256="abc"))
        hub, datasets = Mock(), Mock()
        hub.__version__ = datasets.__version__ = "fixture"
        hub.HfApi.return_value.dataset_info.return_value = SimpleNamespace(
            sha=data.REVISION, siblings=[item]
        )
        datasets.load_dataset.return_value.shuffle.return_value = [{"text": doc(0)}]
        with patch.dict(sys.modules, {"datasets": datasets, "huggingface_hub": hub}):
            stream, source = data.source_rows(SimpleNamespace(jsonl=None, seed=71))
        self.assertEqual(list(stream), [(0, 1, {"text": doc(0)})])
        self.assertEqual(source["shard_sha256_from_hub"], {shard: "abc"})
        datasets.load_dataset.assert_called_once_with(
            data.FINEWEB,
            "sample-10BT",
            revision=data.REVISION,
            split="train",
            streaming=True,
        )
        datasets.load_dataset.return_value.shuffle.assert_called_once_with(
            seed=71, buffer_size=4096
        )
