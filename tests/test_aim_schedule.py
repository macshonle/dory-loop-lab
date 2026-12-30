import unittest

from looplab import aim_schedule as plan, aim_execution


class Rates(unittest.TestCase):
    def test_endpoint_extension(self):
        for position, extra in ((0, "3e-6"), (2, None), (4, "3e-3")):
            sweep = {k: dict(score=abs(i-position)) for i, k in enumerate(plan.RATES)}
            self.assertEqual(plan.select(sweep), (plan.RATES[position], extra))
            if extra:
                sweep[extra] = dict(score=-1)
                self.assertEqual(plan.select(sweep), (extra, None))

    def test_protocol(self):
        for depth in ("k1", "k4"):
            for arm in ("s0-D", "offset-D", "s0-offset"):
                result = plan.rates(depth, arm, "3e-5", "ptc")
                self.assertEqual(result, {k.lower(): "3e-5" if k == "offset" else "1e-4"
                                          for k in arm.split("-")})
        for task in ("long", "reset"):
            self.assertEqual(plan.rates("k4", "offset-D", "3e-5", task),
                             {"d": "1e-3", "offset": "3e-5"})
            self.assertEqual(plan.rates("qwen", "s0-offset", "3e-5", task),
                             {"s0": "1e-5", "offset": "3e-5"})

    def test_retention(self):
        self.assertEqual(aim_execution.dory_screen("3e-5"), ["3e-5", "1e-5", "3e-6"])
        self.assertEqual(aim_execution.dory_screen("1e-5"), ["1e-5", "3e-6"])
        self.assertTrue(aim_execution.safe({"a": -0.4, "b": 0.05}, 75))
        self.assertFalse(aim_execution.safe({"a": 0.0501, "b": -0.1}, 84))
        self.assertFalse(aim_execution.safe({"a": 0., "b": 0.}, 74))
