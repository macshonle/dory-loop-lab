"""Pin the discovery/evaluation split and the 16-column basis without MLX."""

import hashlib
import json
import unittest

from looplab.s0_evo.prompts import BASIS, HELD, HELLO, LIPOGRAM, PAIRS, STEMS, TRAIN


class PromptTests(unittest.TestCase):
    def test_protocol_split_and_readout(self):
        self.assertEqual(len(TRAIN), 6)
        self.assertEqual(len(HELD), 4)
        self.assertEqual(len(set(TRAIN + HELD)), 10)
        self.assertEqual(STEMS, ("The", "First,", "In a"))
        self.assertEqual(HELLO, "Hello.")
        payload = json.dumps([TRAIN, HELD, STEMS, HELLO]).encode()
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "2599f7ceb6add90177e74fcd7cddfc428d5831fa6d3d590146dbe9c915e3f649",
        )
        for text in BASIS.values():
            for probe in TRAIN + HELD:
                self.assertNotIn(probe, text)

    def test_basis_order_and_pairings(self):
        self.assertEqual(len(BASIS), 16)
        self.assertEqual(len(set(BASIS.values())), 16)
        # These exact texts span 67–111 Dory tokens without chat framing.
        payload = json.dumps(list(BASIS.items()), ensure_ascii=False).encode()
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "d5f2cacbfcce050dbe201d0d6836b2196707b07d8a664a9ae6d29a17a241960b",
        )
        self.assertEqual(
            PAIRS,
            (
                ("legal", "haiku"),
                ("unix", "noir"),
                ("proof", "pirate"),
                ("encyclopedia", "surrealist"),
            ),
        )
        self.assertTrue(all(name in BASIS for pair in PAIRS for name in pair))
        self.assertEqual(json.loads(BASIS["schema"])["type"], "object")

    def test_lipogram_and_poetry(self):
        self.assertEqual(
            [k for k, s in BASIS.items() if "e" not in s.lower()], [LIPOGRAM]
        )
        self.assertGreater(sum(c.isalpha() for c in BASIS[LIPOGRAM]), 20)
        # Every word of the four haiku specimens is monosyllabic.
        poems = BASIS["haiku"].split("\n\n")
        self.assertEqual(len(poems), 4)
        for poem in poems:
            self.assertEqual([len(s.split()) for s in poem.splitlines()], [5, 7, 5])
        ends = [s.split()[-1].rstrip(".,") for s in BASIS["couplets"].splitlines()]
        self.assertEqual(len(ends), 8)
        for a, b in zip(ends[::2], ends[1::2], strict=True):
            self.assertNotEqual(a, b)
            self.assertEqual(a[-3:], b[-3:])
