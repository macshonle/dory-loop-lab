import unittest

import numpy as np
import torch

from looplab import review_context, review_nll, review_qwen


class ContextTest(unittest.TestCase):
    def test_document_intervals(self):
        # Opposite changes across seeds cancel within each paired document.
        x = np.array([[[1., 2.]], [[-1., -2.]], [[0., 0.]]])
        stats = review_nll.intervals(x, ["band"])["band"]
        self.assertEqual(stats, dict(n=2, mean=0., ci95=[0., 0.]))

    def test_settings(self):
        for task in review_context.REGIMES:
            for arm in ("s0", "D", "s0-D"):
                cfg = review_context.settings(task, arm, 421, None)
                self.assertTrue(cfg.no_eot_boundary)
                self.assertEqual(cfg.budget, 64000)
                self.assertEqual(cfg.lr_s0, None if arm == "D" else 1e-5)
                self.assertEqual(cfg.lr_d, None if arm == "s0" else 3e-4)
        with self.assertRaises(ValueError):
            review_context.settings("ptc", "s0", 421, None)

    def test_adjacencies(self):
        r = torch.arange(513).reshape(1, -1)
        review_context.check_rows([r] * 125)
        with self.assertRaises(ValueError):
            review_context.check_rows([r[:, 1:]] * 125)


class SpacingTest(unittest.TestCase):
    def test_same_separator_only(self):
        for prefix in ("wdt:P23", 'wdt:" + prop.pid + "', "wdt:' + hub.pid + '"):
            s = prefix + "?value ."
            fixed = prefix + " ?value ."
            self.assertEqual(review_qwen.patch(s), fixed)
            self.assertEqual(review_qwen.patch(fixed), fixed)
        for other in ("wdt:P23?value2", "wdt:P1?id", "B?value", "prop.pid + '?value"):
            self.assertEqual(review_qwen.patch(other), other)

    def test_audit_only_one_byte(self):
        def row(args, passed):
            event = dict(name="query", args=[args], response=dict(ok=passed))
            return dict(stop="eos", script_sha256=args, trial=dict(events=[event]),
                        bucket="pass" if passed else "schema_or_grounding", family="store")
        original = [row("wdt:P1?value", False)]
        fixed = [row("wdt:P1 ?value", True)]
        self.assertEqual(review_qwen.audit(original, fixed)["gained"], 1)
        with self.assertRaises(ValueError):
            review_qwen.audit(original, [row("wdt:P2 ?value", True)])
