"""No model, accelerators, external resources, or random draws required."""

import json
import math
import unittest

import numpy as np

from looplab.s0_evo import fitness as f


def simple(texts, kind="lipogram", nll=None):
    probs = np.full((len(texts), 3), 1 / 3, dtype=np.float32)
    return f.score(kind, texts, nll or [1.0] * len(texts), probs, probs)


class DistributionTests(unittest.TestCase):
    def test_jsd_is_symmetric_bounded_and_averaged_per_prompt(self):
        p = [[1, 0], [0.5, 0.5]]
        q = [[0, 1], [0.5, 0.5]]
        self.assertEqual(f.jsd(p, p), 0)
        self.assertEqual(f.jsd(p, q), f.jsd(q, p))
        self.assertAlmostEqual(f.jsd(p, q), math.log(2) / 2)
        self.assertAlmostEqual(f.jsd([1, 0], [0, 1]), math.log(2))
        self.assertAlmostEqual(f.entropy(p), math.log(2) / 2)
        with self.assertRaises(ValueError):
            f.jsd(p, q[:1])
        for bad in ([0, 0], [1, -1], [0, float("nan")], [0.25, 0.25]):
            with self.assertRaises(ValueError):
                f.jsd([0, 1], bad)

    def test_floor_blocks_a_large_divergence(self):
        # Binary entropy never reaches .7 nats.
        p = [0.5, 0.5, 0.0]
        q = [0.0, 0.0, 1.0]
        texts = ["No birds land here."]
        low = f.score("diverge", texts, [1.0], p, q, [q])
        self.assertAlmostEqual(low["reward"], math.log(2))
        self.assertFalse(low["entropy_ok"])
        self.assertLess(low["fitness"], 0)
        high = f.score("diverge", texts, [1.0], [0.4, 0.5, 0.1], q)
        self.assertTrue(high["entropy_ok"])
        self.assertEqual(high["entropy_penalty"], 0)
        self.assertGreater(high["fitness"], 0)
        self.assertEqual(f.score("haiku", texts, [1.0], p, q)["entropy_penalty"], 0)

    def test_repulsion_is_the_mean_behavioral_jsd(self):
        p = [1 / 3] * 3 + [0.0] * 3
        q = [0.0] * 3 + [1 / 3] * 3
        args = ("diverge", ["Quiet birds soar above."], [0.2], p, p)
        no_prior = f.score(*args)
        same = f.score(*args, previous=[p])
        both = f.score(*args, previous=[p, q])
        self.assertEqual(same, no_prior)
        self.assertAlmostEqual(both["repulsion"], math.log(2) / 2)
        self.assertAlmostEqual(both["fitness"], 0.25 * math.log(2) / 2)

    def test_stability_is_strict(self):
        winner = [0.9, 0.1]
        zero = [0.1, 0.9]
        near = f.stability([0.8, 0.2], winner, zero)
        self.assertTrue(near["stable"])
        self.assertLess(near["to_winner"], near["to_zero"])
        self.assertFalse(f.stability(zero, winner, zero)["stable"])
        self.assertFalse(f.stability([0.5, 0.5], winner, zero)["stable"])


class LanguageTests(unittest.TestCase):
    def test_lipogram_and_length_guard(self):
        self.assertEqual(simple(["a" * 19])["lipogram"], 0)
        self.assertEqual(simple(["a" * 20])["lipograms"], 1)
        self.assertEqual(simple(["a" * 18 + "eE!!"])["lipogram"], 0.9)
        self.assertEqual(simple(["e" * 20])["lipograms"], 0)
        self.assertEqual(simple(["!!!"])["empty_penalty"], 1)
        self.assertLess(simple([""], "diverge")["fitness"], 0)

    def test_shared_guards(self):
        a = "Tiny birds fly past my window."
        b = "White clouds cross a hill."
        self.assertEqual(simple([a, b])["collapse"], 0.0)
        for kind in ("lipogram", "haiku", "rhyme", "diverge"):
            result = simple([a] * 6, kind)
            self.assertEqual(result["collapse"], 1.0)
            self.assertLessEqual(result["fitness"], 0.0)
            repeated = simple(["the sky is blue " * 4], kind)
            self.assertGreater(repeated["repetition"], 0.5)
            self.assertGreater(repeated["distinct2_penalty"], 0)
            self.assertEqual(simple([a, b], kind, [0.0, 5.0])["fluency_penalty"], 1.0)
        self.assertAlmostEqual(simple([a, a, b])["collapse"], 1 / 3)
        self.assertEqual(simple([a, a.upper()])["collapse"], 1.0)

    def test_meter(self):
        poem = "Clouds drift past the moon\nStars fall through the dark blue sky\nOne ship drifts at dawn"
        exact = simple([poem], "haiku")
        self.assertEqual(exact["haiku"], 1.0)
        self.assertEqual(exact["haikus"], 1)
        self.assertLess(simple([poem + "\nA fourth line"], "haiku")["haiku"], 1.0)
        self.assertLess(simple([poem.replace("\n", " ")], "haiku")["haiku"], 1.0)
        self.assertEqual(f.syllables("little"), 2)

    def test_rhymes_reject_trivial_echoes(self):
        for pair in (
            ("moon", "spoon"),
            ("light", "night"),
            ("blue", "true"),
            ("lake", "cake"),
            ("cats", "bats"),
            ("ringing", "singing"),
        ):
            self.assertEqual(f.rhyme_pair(*pair), 1)
        for pair in (
            ("Moon", "moon"),
            ("cats", "dogs"),
            ("jumped", "walked"),
            ("flying", "walking"),
        ):
            self.assertEqual(f.rhyme_pair(*pair), -1)
        self.assertEqual(f.rhyme_pair("spoon", "hat"), 0)
        text = "The cats chase light.\nThe bats take flight!"
        self.assertEqual(simple([text], "rhyme")["rhymes"], 1)
        self.assertLess(simple(["Dark light!\nBright light."], "rhyme")["fitness"], 0)

    def test_replay_serializes_and_validates_alignment(self):
        texts = ["A small bird sings a song.", "The mist lifts soon."]
        self.assertEqual(
            json.loads(json.dumps(simple(texts), allow_nan=False)), simple(texts)
        )
        with self.assertRaises(ValueError):
            simple(texts, nll=[1.0])
        with self.assertRaises(ValueError):
            simple(texts, nll=[1.0, float("inf")])
