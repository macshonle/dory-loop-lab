"""Offline teacher-forcing checks with a tiny character tokenizer."""

import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import tokenizers

from looplab import ptc_data
from looplab.fetch import digest
from looplab.ptc import pack_masks


def tokenizer():
    vocab = {chr(i): i for i in range(128) if i != 11}
    vocab[pack_masks.END] = 11
    tok = tokenizers.Tokenizer(tokenizers.models.BPE(vocab, []))
    tok.decoder = tokenizers.decoders.Fuse()
    tok.add_special_tokens([pack_masks.END])
    return tok


def row(tok, value=42, extra=0):
    parts = [
        ("prompt", "run" + " " * extra),
        ("distractor", "ignore"),
        ("history", "failed" + pack_masks.END),
        ("observation", "blocked"),
        ("prompt", "<|im_start|>assistant\n<think></think>"),
    ]
    trial = {
        "ok": True,
        "value": value,
        "events": [{"name": "read", "args": [], "response": {"ok": True}}],
        "score": {"passed": True, "minefields": [], "milestones": {"read": True}},
    }
    return pack_masks.record(
        parts, f"return {value};", trial, tok, {"family": "partial"}
    )


class ProgramTests(unittest.TestCase):
    def test_bos_context_and_shift(self):
        tok = tokenizer()
        raw = row(tok)
        p = ptc_data._program(raw, tok)
        start = raw["loss_mask"].index(1)
        self.assertEqual(p.family, "partial")
        self.assertEqual(p.ids, (1, *raw["input_ids"][:start], *map(ord, "return 42;")))
        self.assertEqual(p.positions, tuple(range(start, len(p.ids))))
        self.assertEqual(p.labels, (*map(ord, "return 42;"), 11))
        self.assertFalse(any(raw["retrieved_mask"][i] for i in p.positions))
        with self.assertRaises(FrozenInstanceError):
            p.ids = ()

    def test_reconstruct_masks_even_after_program(self):
        tok = tokenizer()
        for mask in ("retrieved_mask", "loss_mask"):
            for i in (4, -1):
                with self.subTest(mask=mask, i=i):
                    raw = row(tok)
                    raw[mask][i] ^= 1
                    with self.assertRaisesRegex(ValueError, "masks"):
                        ptc_data._program(raw, tok)

    def test_cap_applies_to_model_input_without_receipts(self):
        tok = tokenizer()
        extra = 1024 - len(ptc_data._program(row(tok), tok).ids)
        raw = row(tok, extra=extra)
        self.assertGreater(len(raw["input_ids"]), 1024)
        self.assertEqual(len(ptc_data._program(raw, tok).ids), 1024)
        with self.assertRaisesRegex(ValueError, "length"):
            ptc_data._program(row(tok, extra=extra + 1), tok)

    def test_only_screen_budgets(self):
        self.assertEqual(ptc_data.STEPS, {16000: 176, 64000: 703})
        with self.assertRaisesRegex(ValueError, "supervised"):
            ptc_data.load(Path(), Path(), 64001)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = self.folder = Path(temp.name)
        tok = tokenizer()
        tok.save(str(folder / "tokenizer.json"))
        (folder / "LICENSES.md").write_bytes(b"fixture")
        meta = {
            "tokenizers": tokenizers.__version__,
            "tokenizer_sha256": digest(folder / "tokenizer.json"),
            "licenses_sha256": digest(folder / "LICENSES.md"),
            "splits": {},
        }
        for split, values in (("train", [41, 42, 43]), ("valid", [44, 45])):
            path = folder / f"{split}.jsonl"
            records = [json.dumps(row(tok, v)).encode() + b"\n" for v in values]
            path.write_bytes(b"".join(records))
            meta["splits"][split] = {
                "sha256": digest(path),
                "rows": len(values),
                "supervised": 11 * len(values),
            }
        meta["splits"]["train"]["prefixes"] = {
            "15": {"row": 2, "targets_in_last": 4},
            "30": {"row": 3, "targets_in_last": 8},
        }
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps(meta), encoding="utf8")
        self.enterContext(patch.object(ptc_data, "MANIFEST", digest(manifest)))
        self.enterContext(patch.object(ptc_data, "STEPS", {15: 2, 30: 3}))

    def test_exact_nested_prefix_and_unmodified_validation(self):
        small, valid = ptc_data.load(self.folder, self.folder, 15)
        big, valid2 = ptc_data.load(self.folder, self.folder, 30)
        self.assertEqual(valid, valid2)
        self.assertEqual([p.labels[-1] for p in valid], [11, 11])
        self.assertEqual([len(p.labels) for p in small], [11, 4])
        self.assertEqual([len(p.labels) for p in big], [11, 11, 8])
        self.assertEqual(small[0], big[0])
        self.assertEqual(small[1].labels, big[1].labels[:4])
        self.assertEqual(small[1].positions, big[1].positions[:4])
        self.assertEqual(small[1].ids, big[1].ids[: big[1].positions[3] + 1])
        self.assertEqual(small[1].ids[-1], ord("t"))
        self.assertEqual(small[1].labels[-1], ord("u"))

    def test_every_file_is_pinned(self):
        for path in self.folder.iterdir():
            with self.subTest(file=path.name):
                data = path.read_bytes()
                path.write_bytes(data + b" ")
                try:
                    with self.assertRaisesRegex(ValueError, path.name):
                        ptc_data.load(self.folder, self.folder, 15)
                finally:
                    path.write_bytes(data)
