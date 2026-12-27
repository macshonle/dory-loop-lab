"""Check all planned episodes using a second reading of their printed fields."""

import unittest
from collections import Counter
from types import SimpleNamespace

from looplab import adaptation_tasks as pilot
from looplab import meta_tasks as tasks


def oracle(name, body, seed):
    fields = dict(part.split("=") for part in body.split() if "=" in part)
    if name == "field":
        return ("orange", "yellow", "black", "gray").index(fields["Color"])
    if name == "threshold":
        x = int(fields["Weight"]) - 100 * (seed + 1)
        if not 0 <= x < 100:
            raise ValueError("Weight outside episode range")
        return sum(x >= threshold for threshold in (25, 50, 75))
    if name == "order":
        values = [int(fields[k]) for k in "ABCD"]
        return next(i for i, x in enumerate(values) if sum(v < x for v in values) == 1)
    if name == "filter":
        return int(fields["Active"] + fields["Verified"], 2)
    if name == "repeat":
        colors = [fields[k] for k in "XYZ"]
        return next(
            i
            for i, c in enumerate(("red", "blue", "gold", "green"))
            if colors.count(c) == 2
        )
    if name == "remainder":
        return int(fields["Number"]) & 3
    if name == "maximum":
        values = [int(fields[k]) for k in "WXYZ"]
        return values.index(max(values))
    if name == "count":
        return sum(fields[k] == "1" for k in "XYZ")
    raise ValueError(name)


class TestMetaTasks(unittest.TestCase):
    def test_panel(self):
        seen = {
            p for name in pilot.TASKS for split in pilot.records(name) for p, _ in split
        }
        for name in tasks.TASKS + tasks.META_TASKS:
            train = name in tasks.META_TASKS
            books = set()
            for seed in range(12 if train else 4):
                book = tasks.codebook(name, seed)
                self.assertEqual(sorted(book), list(range(4)))
                self.assertNotIn(book, books)
                books.add(book)
                if train:
                    i = 4 * seed + tasks.META_TASKS.index(name)
                    episode = tasks.meta_records(i)
                    self.assertEqual(episode, tasks.meta_records(i))
                else:
                    episode = tasks.records(name, seed)
                    self.assertEqual(episode, tasks.records(name, seed))
                self.assertEqual(
                    tuple(map(len, episode)), (8, 8) if train else (64, 24)
                )
                for split in episode:
                    for i in range(0, len(split), 4):
                        counts = Counter(y for _, y in split[i : i + 4])
                        self.assertEqual(counts, {k: 1 for k in range(4)})
                    for text, y in split:
                        self.assertNotIn(text, seen)
                        seen.add(text)
                        instruction, body, end = text.splitlines()
                        self.assertEqual(
                            instruction, "Code the record as A, B, C or D."
                        )
                        self.assertEqual(end, "Code:")
                        self.assertEqual(y, book[oracle(name, body, seed)])
        self.assertEqual(len(seen), 352 + 16 * 88 + 48 * 16)

    def test_encoding_and_overlap(self):
        class Tokenizer:
            def encode(self, text, *, add_special_tokens):
                if add_special_tokens:
                    raise ValueError("Unexpected special tokens")
                return SimpleNamespace(ids=[ord(c) for c in text if c != " "])

        tokenizer = Tokenizer()
        splits = pilot.records("field")
        self.assertEqual(
            tasks.tokenize(splits, tokenizer), pilot.tokenize("field", tokenizer)
        )
        train, query, ids, _ = tasks.tokenize(tasks.meta_records(0), tokenizer)
        self.assertEqual((len(train), len(query)), (8, 8))
        self.assertEqual(ids, list(map(ord, "ABCD")))
        self.assertTrue(all(x[0] == 1 and x[-1] == ord(":") for x, _ in train + query))
        with self.assertRaises(ValueError):
            tasks.tokenize(([("x:", 0)], [("x :", 2)]), tokenizer)

    def test_indices(self):
        for bad in (-1, True, "2", 0.25):
            with self.assertRaises(ValueError):
                tasks.records("filter", bad)
            with self.assertRaises(ValueError):
                tasks.meta_records(bad)
        with self.assertRaises(ValueError):
            tasks.records("typo", 0)
