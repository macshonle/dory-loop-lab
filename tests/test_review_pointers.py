"""CPU-only checks for the separate, augmented four-hop report."""

from collections import Counter
import hashlib
import unittest
from unittest.mock import Mock, patch

import numpy as np

from looplab import review_pointers as q


class TestSupplement(unittest.TestCase):
    def test_generator_control_and_distinct_balanced_prompts(self):
        old = [r for r in q.p.items() if r["hop"] == 4]
        prefix = old[0]["prompt"].removesuffix(q.p.turn(old[0]))
        control = list(q._draw(202612071, prefix))
        self.assertEqual([r["prompt"] for r in control], [r["prompt"] for r in old])
        new = q.supplement()
        self.assertEqual(len(new), 50)
        self.assertEqual(len({r["prompt"] for r in old + new}), 100)
        self.assertEqual(Counter(r["gold"] for r in old + new), dict.fromkeys("ABCDE", 20))
        text = "\n".join(r["prompt"] for r in new)
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),
                         "df96ddcb2064c92ed645c5c707616648b6051ba5d54c05a91237545e2683c45e")
        for r in new:
            self.assertTrue(r["prompt"].startswith(prefix))
            chain = [r["chain"][0]]
            for table in r["tables"]:
                chain.append(dict(table)[chain[-1]])
            self.assertEqual(chain, r["chain"])
            self.assertEqual(r["options"][r["gold"]], chain[-1])
        with self.assertRaises(ValueError):
            q._pin_prompts([(r, []) for r in new], q.EXTRA)

    def test_k4_batching_scoring_and_pairing(self):
        def run(k, seq):
            self.assertEqual(k, 4)
            self.assertLessEqual(len(seq), 5)
            self.assertEqual(len({len(s) for s in seq}), 1)
            return np.tile([5, 4, 3, 2, 1], (len(seq), 1)), [[42, 2]] * len(seq)

        pairs = [(r, [1] * (1 + i % 3)) for i, r in enumerate(q.supplement())]
        spec = dict(eos=[2, 11], batch=5, choices={c: [i] for i, c in enumerate("ABCDE")})
        tok = Mock()
        tok.decode.return_value = " B"
        with patch.object(q.p, "torch_runner", return_value=run) as runner:
            rows = {r["id"]: r for r in q._new(pairs, tok, spec, None)}
            runner.assert_called_once_with(q.DEFAULT, "cuda", None, eos=(2, 11), fused=True)
        self.assertEqual(len(rows), 50)
        for row in rows.values():
            q.p.check_answer(row)
            self.assertEqual((row["forced"], row["generated"]), ("A", "B"))
        adapted = {i: dict(r, generated=r["gold"], text=r["gold"]) for i, r in rows.items()}
        result = q._paired(rows, adapted)
        self.assertEqual(result["flips"], {"forced": [0, 0], "generated": [40, 0]})
        adapted.pop(next(iter(adapted)))
        with self.assertRaises(ValueError):
            q._paired(rows, adapted)
