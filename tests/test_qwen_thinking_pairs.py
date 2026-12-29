import unittest

from looplab.qwen_thinking_pairs import K4, k4_pairs


class PairsTests(unittest.TestCase):
    def test_stratum_bounds_and_flags(self):
        rows = [dict(id=f"{family}-{i}", family=family, passed=family == "logic" and i < 8)
                for family in K4 for i in range(10)]
        self.assertEqual([x[:2] for x in k4_pairs(rows)], [(0, 5), (1, 6)])
        flags = {r["id"]: i % 10 < K4[r["family"]] for i, r in enumerate(rows)}
        self.assertEqual(k4_pairs(rows, flags), [(0, 5, 0.0625)])
        flags["store-0"] = False
        with self.assertRaises(ValueError):
            k4_pairs(rows, flags)
        for r in rows:
            r["passed"] = r["family"] == "logic"
        self.assertEqual(k4_pairs(rows)[0][:2], (1, 4))
        self.assertEqual(len(k4_pairs(rows)), 1)
