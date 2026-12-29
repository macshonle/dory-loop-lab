import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from looplab.s0_evo import genome, search
from looplab.s0_evo.prompts import HELD, TRAIN


def candidate(i, score, entropy_ok=True):
    return {"id": i, "metrics": {"fitness": score, "entropy_ok": entropy_ok}}


class SearchTest(unittest.TestCase):
    def test_strict_floor_and_ties(self):
        pool = [candidate(i, 2) for i in range(4)]
        children = [candidate(4, 2), candidate(5, 3, False), candidate(6, 2.5)]
        self.assertEqual(
            [r["id"] for r in search.select("diverge", pool, children)], [6, 0, 1, 2]
        )
        self.assertEqual(search.select("rhyme", pool, children)[0]["id"], 5)

    def test_resume_no_held_requests(self):
        class Fake:
            def __init__(self):
                self.nll_cache = {}
                self.calls = []

            def evaluate(self, questions, states):
                self.calls.append(tuple(questions))
                self.nll_cache[((1,), (len(self.calls),))] = 0.5
                return [
                    ({"texts": ["cold rain at noon"] * 6, "nll": [0.5] * 6}, ref)
                    for _ in states
                ]

        ref = np.full((6, 4), 0.25, dtype=np.float32)
        net = Fake()
        blank = np.zeros((4, 11, 1, 1, 1), np.float32)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(search, "ROOT", Path(tmp)),
            patch.object(genome, "natural", return_value=np.ones(11)),
            patch.object(genome, "states", return_value=blank),
        ):
            spec = ("without", "lipogram", 42, 1)
            args = (None, spec, ref, [], "abc")
            search.run_arm(net, *args)
            self.assertEqual(net.calls, [TRAIN] * 8)
            self.assertFalse(set(HELD) & set(TRAIN))
            resumed = Fake()
            search.run_arm(resumed, *args)
            self.assertEqual(resumed.calls, [])
            self.assertEqual(net.nll_cache, resumed.nll_cache)
            data = search.load(Path(tmp) / "search/without/winner.json")
            self.assertEqual(data["id"], 0)
            genes = np.load(Path(tmp) / "search/without/gen-01/genes.npy")
            self.assertFalse(genes[:, :, search.EXCLUDE].any())
