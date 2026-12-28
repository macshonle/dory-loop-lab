import tempfile
import unittest
from pathlib import Path

from looplab.ptc import confirm
from looplab.ptc import store_control as control
from looplab.ptc import store_scores as scores


class TestConfirm(unittest.TestCase):
    def test_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = (out, [__file__], ["initial"], {"batch": 4})
            stamp = confirm.seal(*args, freeze=True)
            self.assertEqual(confirm.seal(*args), stamp)
            with self.assertRaises(FileExistsError):
                confirm.seal(*args, freeze=True)
            with self.assertRaises(ValueError):
                confirm.seal(out, [__file__], ["altered"], args[-1])

    def test_exact(self):
        self.assertEqual(confirm.exact(0, 0), 1)
        self.assertEqual(confirm.exact(0, 4), 0.125)
        self.assertEqual(confirm.exact(5, 1), 14 / 64)
        rows = [{"a": True, "b": False}, {"a": False, "b": True}]
        self.assertEqual(confirm.paired(rows, "a", "b", lambda r: 0), [1, 0, 0, 1])


class TestControl(unittest.TestCase):
    def test_blind_to_options(self):
        row = {
            "edited": "A",
            "name": "Toy",
            "relation": "hue",
            "original_text": "Blue",
            "edited_text": "Red",
            "options": {"A": "secret"},
        }
        pairs, plan = control.design([row, dict(row, edited=None)])
        self.assertEqual(len(pairs), 3)
        for arm, k, cap, strings in plan:
            self.assertEqual((k, cap), (4, 256))
            self.assertNotIn("secret", str(strings))
            self.assertNotIn("Blue", strings[1])
            self.assertNotIn("Red", strings[0])

    def test_exact_label(self):
        def score(i, text, stop="eos"):
            return scores.supplied(
                control.ARMS[i], {"text": text, "stop": stop}, "Blue"
            )[0]

        self.assertTrue(score(0, "Blue"))
        self.assertFalse(score(0, "Blue\n"))
        self.assertFalse(score(0, "blue"))
        self.assertTrue(score(1, 'return "Blue";'))
        self.assertFalse(score(1, 'return "Blue";', "cap"))
        self.assertFalse(score(1, 'return ["Blue"];'))
        self.assertFalse(score(1, "Blue"))

    def test_paired_switch(self):
        row = dict(
            qid=1,
            pid=2,
            world="original",
            split="counterfactual",
            **dict.fromkeys(scores.LADDER, True),
        )
        other = dict(row, world="edited", auto=False)
        self.assertFalse(scores.switches([other, row])[0]["auto"])
        with self.assertRaises(ValueError):
            scores.switches([row, row])
