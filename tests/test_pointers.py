"""Offline checks for the frozen Dory pointer-chain benchmark."""

import hashlib
import unittest
from collections import Counter

import numpy as np

from looplab import pointers


class TestPointers(unittest.TestCase):
    def test_panel_identity(self):
        # Matched independently against upstream E02 plus the Dory 2.0 template.
        text = "\n".join(r["prompt"] for r in pointers.items())
        self.assertEqual(
            hashlib.sha256(text.encode()).hexdigest(),
            "fd0b6909cf52a27fcde0fd2c3e7d145232a6ef2cb55194fe0de7e64cd46c3012",
        )
        for row in pointers.items():
            turns = row["prompt"].split("<|im_start|>user\n")[1:]
            self.assertEqual(len(turns), 3)
            for i, part in enumerate(turns):
                self.assertEqual(part.index("From ") < part.index("Table A"), i != 1)
            self.assertTrue(turns[-1].endswith("<think></think>Answer:"))

    def test_independent_eos(self):
        outputs = [[], []]
        self.assertFalse(pointers.collect(outputs, [2, 13]))
        self.assertTrue(pointers.collect(outputs, [14, 11]))
        self.assertEqual(outputs, [[2], [13, 11]])

    def test_replay_chains(self):
        panel = pointers.items()
        self.assertEqual(panel, pointers.items())
        self.assertEqual(Counter(x["hop"] for x in panel), {3: 50, 4: 50})
        self.assertEqual(len({x["id"] for x in panel}), 100)
        self.assertEqual(len({x["prompt"] for x in panel}), 100)
        for hop in (3, 4):
            gold = Counter(x["gold"] for x in panel if x["hop"] == hop)
            self.assertEqual(gold, dict.fromkeys("ABCDE", 10))
        for x in panel:
            with self.subTest(item=x["id"]):
                self.assertEqual(len(x["tables"]), x["hop"])
                path = [x["chain"][0]]
                for rows in x["tables"]:
                    self.assertEqual(len(rows), 20)
                    self.assertEqual(len(dict(rows)), 20)
                    path.append(dict(rows)[path[-1]])
                self.assertEqual(path, x["chain"])
                options = x["options"]
                self.assertEqual(set(options), set("ABCDE"))
                self.assertEqual(len(set(options.values())), 5)
                self.assertEqual(options[x["gold"]], path[-1])
                self.assertTrue(x["prompt"].endswith("Answer:"))

    def test_query_precedes_printed_tables(self):
        for item in pointers.items():
            turns = item["prompt"].split("<|im_start|>user\n")
            self.assertEqual(len(turns), 4)
            for demo in turns[1:3]:
                self.assertRegex(demo, r"Answer: [A-E]<\|im_end\|>\s*$")
            task = turns[-1].split("<|im_end|>")[0]
            question, *tables = task.split("\nTable ")
            self.assertEqual(len(tables), item["hop"])
            value = item["chain"][0]
            self.assertIn(f"From {value} in A", question)
            for table, expected in zip(tables, item["tables"], strict=True):
                rows = table.splitlines()[1:6]
                pairs = [tuple(s.split(": ")) for row in rows for s in row.split("; ")]
                self.assertEqual(pairs, list(map(tuple, expected)))
                value = dict(pairs)[value]
            choices = task.splitlines()[-1].split(": ", 1)[-1].split("  ")
            self.assertEqual(len(choices), 5)
            self.assertIn(f"{item['gold']}. {value}", choices)

    def test_forced_combines_probability_mass(self):
        mapping = {c: [i, i + 5] for i, c in enumerate("ABCDE")}
        # A has the strongest single token. E has more mass across variants.
        # The unrelated last token can dominate generation but is never a choice.
        scores = np.array([0, -5, -4, -3, -0.5, -7, -6, -5, -4, -0.5, 20])
        for shift in (0, 10000, -10000):
            self.assertEqual(pointers.forced(scores + shift, mapping), "E")
        scores[9] = -10
        self.assertEqual(pointers.forced(scores, mapping), "A")
        scores[0] = np.inf
        with self.assertRaises(ValueError):
            pointers.forced(scores, mapping)

    def test_parse_answers_and_refusals(self):
        for text, result in [
            (" A.", ("A", False, False)),
            ("B", ("B", False, False)),
            ("A\nC", ("A", False, False)),
            ("F", (None, False, False)),
            ("A <think>", (None, False, False)),
            ("", (None, True, False)),
            ("Answer: B", (None, True, False)),
            ("I cannot answer.", (None, True, True)),
            ("Sorry, I cannot determine the answer.", (None, True, True)),
        ]:
            with self.subTest(text=text):
                self.assertEqual(pointers.parse(text), result)


def panel_rows():
    """Create different error sets for the two readouts and the two depths."""
    rows = []
    for x in pointers.items():
        gold = x["gold"]
        wrong = "B" if gold == "A" else "A"
        for k in range(1, 5):
            rows.append(
                {
                    "id": x["id"],
                    "hop": x["hop"],
                    "gold": gold,
                    "k": k,
                    "forced": wrong,
                    "generated": wrong,
                    "refused": False,
                    "explicit": False,
                }
            )
    return rows


class TestPointerSummary(unittest.TestCase):
    def test_paired_flips_by_id(self):
        rows = panel_rows()
        for k in (2, 4):
            group = [r for r in rows if r["hop"] == 3 and r["k"] == k]
            for i in [0, 1] if k == 2 else [1, 2, 3]:
                group[i]["forced"] = group[i]["gold"]
            for i in [0, 1] if k == 2 else [2]:
                group[i]["generated"] = group[i]["gold"]
            if k == 4:
                group[0].update(generated=None, refused=True, explicit=True)
                group[1].update(generated=None, refused=True)
        np.random.default_rng(421).shuffle(rows)
        result = pointers.summarize(rows)
        self.assertEqual(result[3]["flips"], {"forced": [2, 1], "generated": [1, 2]})
        self.assertEqual(
            result[3][4],
            {"n": 50, "forced": 3, "generated": 1, "refused": 2, "explicit": 1},
        )
        for k in range(1, 5):
            self.assertEqual(
                result[4][k],
                {"n": 50, "forced": 0, "generated": 0, "refused": 0, "explicit": 0},
            )

    def test_reject_broken_pairs(self):
        rows = panel_rows()
        wrong_gold = rows[0]["forced"]
        for bad in (
            rows[:-1],
            rows + [rows[0]],
            [rows[1], *rows[1:]],
            [dict(rows[0], gold=wrong_gold), *rows[1:]],
            [dict(rows[0], k=5), *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                pointers.summarize(bad)
