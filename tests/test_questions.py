"""Offline checks of sampling, labeling and the Dory answer boundary."""

import io
import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

from looplab.questions import download, exclusion_rows, prepare, prompt, select


class FakeTokenizer:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError
        return SimpleNamespace(ids=[ord(c) for c in text if c != " "])


class TestQuestions(unittest.TestCase):
    @patch("looplab.questions.urlopen")
    def test_alternate_source_and_hash(self, get):
        url = "https://yonatanbisk.com/piqa/data/valid.jsonl"
        pin = sha256(b"ok").hexdigest()
        get.side_effect = [OSError("503"), io.BytesIO(b"ok"), io.BytesIO(b"bad")]
        self.assertEqual(download("piqa.jsonl", url, pin), b"ok")
        self.assertIn("githubusercontent", get.call_args.args[0])
        with self.assertRaisesRegex(ValueError, "checksum"):
            download("piqa.jsonl", url, pin)

    def test_arc_sampling_and_numeric_labels(self):
        rows = [
            {
                "id": str(i),
                "question": " Q ",
                "choices": {"label": [1, 2, 3], "text": [" x", "y ", "z"]},
                "answerKey": "2",
            }
            for i in range(128)
        ]
        items = list(select("arc_easy", rows))
        self.assertEqual(items, list(select("arc_easy", rows[::-1])))
        self.assertEqual(len(items), 96)
        self.assertEqual(items[0]["choices"], ["x", "y", "z"])
        self.assertEqual(items[0]["gold"], 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(select("arc_easy", rows + rows))

    def test_boolq_and_piqa(self):
        boolq = next(
            select(
                "boolq",
                [{"question": "test", "passage": "some passage", "answer": True}],
            )
        )
        piqa = next(
            select("piqa", [{"goal": "go", "sol1": " x", "sol2": "y ", "label": 0}])
        )
        self.assertEqual(boolq["choices"], ["No", "Yes"])
        self.assertEqual(boolq["gold"], 1)
        self.assertEqual(piqa["choices"], ["x", "y"])
        self.assertEqual(
            list(exclusion_rows([boolq])), [{"text": "some passage"}, {"text": "test?"}]
        )
        text = prompt(boolq)
        self.assertIn("Passage: some passage\n\nQuestion: test?\nA. No\nB. Yes", text)
        self.assertTrue(text.endswith("<think></think>\nAnswer:"))
        records = prepare([boolq, piqa], FakeTokenizer())
        self.assertEqual([r["id"] for r in records], ["piqa:0", "boolq:0"])
        self.assertEqual(records[0]["letters"], [65, 66])
        self.assertEqual(records[0]["gold"], 0)

    def test_answer_boundary_check(self):
        class Merging(FakeTokenizer):
            def encode(self, text, **kwargs):
                return super().encode(text.replace("Answer: A", "Merged"), **kwargs)

        piqa = next(
            select("piqa", [{"goal": "go", "sol1": "x", "sol2": "y", "label": 1}])
        )
        with self.assertRaisesRegex(ValueError, "boundary"):
            prepare([piqa], Merging())
