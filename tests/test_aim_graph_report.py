import unittest
from itertools import product

from looplab.ptc import aim_graph_report as report


class AimScores(unittest.TestCase):
    @staticmethod
    def panel(scores):
        return {
            i: {
                "hop": 3 + i // 2,
                "family": "join",
                "original": x,
                "strict": x,
                "array": False,
                "owner": x,
                "order_flip": False,
                "cap": False,
                "repair": False,
            }
            for i, x in enumerate(scores)
        }

    def test_signs_and_cluster_ties(self):
        a = self.panel([0, 1, 0, 0, 0, 0, 0, 0])
        b = self.panel([1, 0, 1, 1, 1, 1, 1, 1])
        items, hops, families = report.contrast(a, b)
        self.assertEqual(items, [8, 7, 1, 18 / 256])
        self.assertEqual(hops, [4, 3, 0, 0.25])
        self.assertEqual(families, [1, 1, 0, 1])
        b[0]["hop"] = 5
        with self.assertRaises(ValueError):
            report.contrast(a, b)

    def test_both_means_intersection(self):
        a = self.panel([1, 0, 0, 1])
        b = self.panel([0, 0, 1, 1])
        a[1]["cap"] = True
        b[1]["repair"] = True
        joint = report.combine(a, b)
        self.assertEqual(report.count(joint), 1)
        self.assertTrue(joint[1]["cap"] and joint[1]["repair"])
        with self.assertRaises(ValueError):
            report.combine(a, {})

    def test_constant_cap_measures_the_entire_output(self):
        n = report.g.LIMIT
        r = {"tokens": [0] * n, "stop": "cap", "emitted": n}
        self.assertEqual(report.constant_cap(r), 0)
        self.assertIsNone(report.constant_cap(dict(r, stop="eos")))
        self.assertIsNone(report.constant_cap(dict(r, tokens=[0] * (n - 1))))
        r["tokens"][0] = 1
        self.assertIsNone(report.constant_cap(r))

    def test_reach_only_pass_is_not_a_strict_join(self):
        reach = {
            "name": "__graph_query_reach",
            "args": [{"start": "root"}],
            "response": {"ok": True, "value": ["leaf"]},
        }
        owner = {
            "name": "__graph_run_rules",
            "args": [{"start": "root", "relation": "owner"}],
            "response": {"ok": True, "value": ["blue"]},
        }

        def attempt(e):
            return {"trial": {"events": e, "ok": True}, "bucket": "pass", "stop": "eos"}

        c = {"start": "root", "family": "join", "hop": 4}
        rec = {"normal": attempt([owner]), "reversed": attempt([reach])}
        self.assertTrue(report.endpoint(c, rec)["original"])
        self.assertFalse(report.endpoint(c, rec)["strict"])
        rec["reversed"] = attempt([owner])
        self.assertTrue(report.endpoint(c, rec)["strict"])
        rec["normal"]["bucket"] = "wrong_answer"
        self.assertTrue(report.endpoint(c, rec)["order_flip"])
        self.assertFalse(report.endpoint(c, rec)["strict"])

    def test_every_cell_renders_and_counts_graphs_once(self):
        data = {}
        for v, o, arm, f, t in product(
            report.g.VARIANTS,
            (*report.PANELS, "archive"),
            (*report.g.ARMS, "archived", "written"),
            ("reach", "join"),
            (True, False),
        ):
            data[v, o, arm, f, t] = {
                (f, i): {**r, "hop": 3 + i // 10, "family": f}
                for i, r in self.panel([1] * 40).items()
            }
        self.assertEqual(
            len(report.graph(data, "K2", "original", "Program", "all")), 80
        )
        for table in (
            report.budgets(data),
            report.totals(data),
            report.clarification(data),
        ):
            rows = list(table)
            self.assertTrue(any("0/0, 1" in r for r in rows))
            self.assertFalse(any("nan" in r for r in rows))
