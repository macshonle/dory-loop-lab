"""Synthetic fixtures for shared document selection and held-out labels."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from looplab import aim_extra as extra


class OffsetTokenizer:
    def __init__(self, offset, width):
        self.offset, self.width = offset, width

    def encode(self, text, add_special_tokens):
        if add_special_tokens:
            raise ValueError("No synthetic token in the source row")
        return SimpleNamespace(ids=list(range(self.offset, self.offset + self.width)))


class ExtraPanelTests(unittest.TestCase):
    def test_intersection_preserves_both_tokenizer_origins_and_prefixes(self):
        docs = {7: "synthetic text"}
        digest = extra.data.digest(docs[7])
        d = dict(text_sha256=digest, valid_index=5, offset=4, original_offset=4)
        q = dict(text_sha256=digest, curve_index=5, row=7, dory_offset=4,
                 offset=6, shifted_for_length=0)
        meta = ([d], [q])
        original = dict(dory=[np.arange(4, 517)], qwen=[np.arange(16, 529)])
        toks = (OffsetTokenizer(0, 1029), OffsetTokenizer(10, 1031))
        found = extra._candidates(docs, toks, original, meta)
        np.testing.assert_array_equal(found["dory"][0], np.arange(4, 1029))
        np.testing.assert_array_equal(found["qwen"][0], np.arange(16, 1041))
        for name in extra.NAMES:
            shorter = (toks[0], OffsetTokenizer(10, 1030))
            self.assertFalse(extra._candidates(docs, shorter, original, meta)[name])
            shifted = ([d], [dict(q, shifted_for_length=1)])
            self.assertFalse(extra._candidates(docs, toks, original, shifted)[name])
        original["qwen"][0][-1] += 1
        with self.assertRaisesRegex(ValueError, "prefix"):
            extra._candidates(docs, toks, original, meta)

    def test_no_suffix_or_boundary_leakage(self):
        rows = {i: np.arange(1025) + 2000*i for i in range(4)}
        train = [rows[0][509:517], rows[1][-8:], rows[3][-7:]]
        qa = [rows[2][-13:], rows[3][-12:]]
        self.assertEqual(extra._conflicts(rows, train, qa), {0, 1, 2})

    @torch.no_grad()
    def test_bos_alignment_and_cached_parity(self):
        class Synthetic:
            layers = []

            def __init__(self):
                self.seen = []
                self.lm_head = torch.nn.Linear(2, 2, bias=False)
                self.lm_head.weight.copy_(torch.eye(2))

            def __call__(self, ids, *, passes, intervention, hidden, checkpoint=False):
                self.seen.append(ids.tolist()[0])
                logits = torch.zeros(1, ids.size(1), 2)
                logits[0, :513, 0] = 1.
                logits[0, 513:, 1] = 2.
                return logits

        model = Synthetic()
        tokens = np.zeros((1, 1025), dtype=np.int64)
        tokens[0, 513:] = 1
        prefix, scores = extra._dory(model, None, tokens)
        self.assertAlmostEqual(prefix[0], np.log1p(np.exp(-1)), places=6)
        self.assertAlmostEqual(scores[0], np.log1p(np.exp(-2)), places=6)
        self.assertEqual(model.seen[:2], [[1, *tokens[0, :512]]] * 2)
        self.assertEqual(model.seen[-1], [1, *tokens[0, :-1]])

    def test_exclude_curve_fits(self):
        from unittest.mock import patch
        from pathlib import Path

        with patch.object(extra, "_read", return_value={"config": {"task": "curve"}, "targets": 64000}):
            with self.assertRaisesRegex(ValueError, "matched-context"):
                extra._checkpoint("qwen", None, Path("fake/last.pt"))
