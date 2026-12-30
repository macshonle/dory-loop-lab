"""Synthetic cases always run. The release audit runs when the download exists."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from looplab.store import tail

INPUTS = Path(__file__).resolve().parents[1] / "data" / "store-inputs"


def item(**changes):
    return {
        "id": "172",
        "subj": "Sample Artist",
        "obj": "Blue Town",
        "prop": "place of birth",
        "s_uri": "http://www.wikidata.org/entity/Q11",
        "o_uri": "http://www.wikidata.org/entity/Q22",
        "s_pop": "99",
        "subj_id": "900",
        "prop_id": "901",
        "obj_id": "902",
        "o_aliases": json.dumps(["Town of Blue"]),
        "possible_answers": json.dumps(["Blue Town", "Town of Blue"]),
        "question": "Never include this in the store.",
        **changes,
    }


class TailTests(unittest.TestCase):
    def read(self, *rows):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with (root / tail.SOURCE).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(item()), delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
            return list(tail.facts(root))

    def test_uris_property_and_metadata(self):
        result = self.read(item(), item(id="173"))
        self.assertEqual(
            result,
            [
                (
                    "Q11",
                    "Sample Artist",
                    "P19",
                    "place of birth",
                    "Q22",
                    "Blue Town",
                    {"split": "popqa_tail", "s_pop": 99, "popqa_id": 172},
                ),
            ],
        )
        self.assertEqual(self.read(item(s_pop="100")), [])
        self.assertEqual(self.read(item(s_pop="0")), [])
        self.assertEqual(self.read(item(subj=" ")), [])
        self.assertEqual(len(self.read(item(), item(prop="country"))), 2)
        self.assertEqual(self.read(item(prop="capital"))[0][2], "P36")
        self.assertEqual(self.read(item(prop="capital of"))[0][2], "P1376")

    def test_ambiguity_is_checked_against_the_full_snapshot(self):
        other = item(
            s_pop="1000", obj="Yellow Town", o_uri="http://www.wikidata.org/entity/Q33"
        )
        self.assertEqual(self.read(item(), other), [])
        collision = item(
            s_pop="2000",
            subj=" blue  TOWN ",
            s_uri="http://www.wikidata.org/entity/Q33",
        )
        self.assertEqual(self.read(item(), collision), [])
        extra = item(
            possible_answers=json.dumps(["Blue Town", "Town of Blue", "Red Town"])
        )
        self.assertEqual(self.read(extra), [])

    def test_unknown_input_rejected(self):
        for data in (
            item(prop="owns"),
            item(o_uri="Q22"),
            item(s_uri="https://other/entity/Q11"),
            item(possible_answers='"not a list"'),
            item(o_aliases="[1]"),
        ):
            with self.subTest(row=data), self.assertRaises(ValueError):
                self.read(data)

    @unittest.skipUnless(
        (INPUTS / tail.SOURCE).exists(), "PopQA release not downloaded"
    )
    def test_pinned_release(self):
        for path, (_, digest, _) in tail.PINS.items():
            self.assertEqual(
                hashlib.sha256((INPUTS / path).read_bytes()).hexdigest(), digest
            )
        rows = list(tail.facts(INPUTS))
        self.assertEqual(len(rows), 1043)
        self.assertEqual(len({(r[0], r[2]) for r in rows}), len(rows))
        self.assertEqual(len({r[0] for r in rows}), 1035)
        self.assertEqual(len({r[4] for r in rows}), 569)
        properties = {r[2] for r in rows}
        self.assertEqual(len(properties), 14)
        for key in properties:
            labels = {r[5].casefold() for r in rows if r[2] == key}
            self.assertGreaterEqual(len(labels), 2 if key == "P140" else 5)
        self.assertTrue(all(0 < row[6]["s_pop"] < 100 for row in rows))
