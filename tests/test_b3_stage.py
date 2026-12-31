"""B3 retention gate, allowed extensions and ranking inputs."""

import unittest

from looplab import b3_fit as fit, b3_stage as stage


def point(name, kl=.01, bare=0., bos=0., a1=84):
    return stage.candidate(name, kl, dict(bare=bare, bos=bos), a1)


class JointSelectionTests(unittest.TestCase):
    def test_gates_and_priority(self):
        half = fit.FROZEN_KL / 2
        for family in ("od", "j"):
            primary = point(family, half, .05, .05, 75)
            self.assertEqual(stage.extension(primary), "")
            self.assertEqual(stage.select(family, {family: primary})["name"], family)
            self.assertEqual(stage.extension(point(family, half+1e-10)), "high")
            for failed in (dict(bare=.051), dict(bos=.051), dict(a1=74)):
                x = point(family, half+.01, **failed)
                self.assertEqual(stage.extension(x), "low")
                results = {family: x, family+"low": point(family+"low", .1)}
                winner = stage.select(family, results)
                self.assertTrue(winner["retained"])
                self.assertEqual(winner["name"], family+"low")

    def test_lower_kl_if_retained_and_no_execution_scores(self):
        x = {"j": point("j", .09), "jhigh": point("jhigh", .08)}
        self.assertEqual(stage.select("j", x)["name"], "jhigh")
        x["jhigh"] = point("jhigh", .001, bos=.051)
        self.assertEqual(stage.select("j", x)["name"], "j")
        for bad in (dict(join=40), dict(ptc=172), dict(retained=True), dict(rates={"d": .1})):
            with self.assertRaisesRegex(ValueError, "extraneous"):
                stage.select("j", dict(x, jhigh={**x["jhigh"], **bad}))
        x["j"] = point("j", .01, a1=74)
        with self.assertRaisesRegex(ValueError, "extension"):
            stage.select("j", x)
        failed = stage.select("j", {"j": x["j"], "jlow": point("jlow", .02, bare=.06)})
        self.assertFalse(failed["retained"])

    def test_rate_pairs_are_fixed(self):
        self.assertEqual({k: v[1] for k, v in fit.FITS.items()}, {
            "od": dict(offset=3e-6, d=1e-4), "odlow": dict(offset=3e-6, d=3e-5),
            "odhigh": dict(offset=1e-5, d=1e-4), "j": dict(s0=1e-4, d=1e-4),
            "jlow": dict(s0=3e-5, d=3e-5), "jhigh": dict(s0=1e-4, d=3e-4),
        })
        with self.assertRaises(ValueError):
            point("od", float("nan"))
