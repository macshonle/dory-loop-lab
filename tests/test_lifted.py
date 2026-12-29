"""Offline contract checks for the higher-cap, same-prompt run."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from looplab.ptc import lifted as l
from looplab.ptc import protocol


class Fake:
    def __init__(self):
        self.count = 0

    def respond(self, arm, texts, cap):
        self.count += 1
        return [{"emitted": 2, "stop": "eos"} for _ in texts], {"wall_s": 1}


class LiftedTests(unittest.TestCase):
    def setUp(self):
        self.texts = [protocol.render([], str(n)) for n in range(11)]
        self.plans = {
            "a2": [
                (arm, 4, old, self.texts)
                for arm, old in (
                    ("direct_8", 8),
                    ("direct_cot_192", 192),
                    ("logic_ptc_192", 192),
                )
            ],
            "a4": [
                (arm, 4, 2048 if arm == "thinking" else 256, self.texts[:10])
                for arm in l.decode_panel.MODES
            ],
        }

    def test_budgets_and_native(self):
        self.assertEqual(tuple(l.JOBS), ("a2", "a1", "a4"))
        for v in l.ALL:
            groups = list(l.requests(self.plans, "a2", v))
            self.assertEqual(
                [b[1] for b in groups],
                ([8, 8, 1024, 1024] if v in l.BASE else []) + [1024, 1024],
            )
            self.assertTrue(all(a == b for _, _, a, b in groups) == (v != "Qwen"))
        for v in l.JOBS["a4"]:
            groups = list(l.requests(self.plans, "a4", v))
            self.assertEqual(
                [b[1] for b in groups], [1024, 8192, 1024, 1024, 1024, 1024]
            )
            self.assertTrue(all(s.endswith("<think>\n") for s in groups[1][-1]))
        with self.assertRaises(ValueError):
            list(l.requests(self.plans, "a4", "K1"))

    def test_journal_resume_and_drift(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(l, "ROOT", Path(tmp)):
            fake = Fake()
            args = (self.plans, "pin", "a2", "K4@2")
            data = l.journal(*args, fake)
            self.assertEqual(len(data), 11)
            self.assertEqual(l.journal(*args), data)
            folder = Path(tmp) / "a2" / "K4@2"
            (folder / "done.json").unlink()
            path = folder / "batch-002.json"
            path.unlink()
            self.assertEqual(l.journal(*args, fake), data)
            self.assertEqual(fake.count, 3)
            bad = json.loads(path.read_text())
            bad["rows"][0]["emitted"] += 1
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                l.journal(*args, fake)

    def test_repetition(self):
        self.assertEqual(l.repetition(list(range(129))), 0)
        self.assertGreater(l.repetition([1, 2, 3, 4] * 32), 0.95)
        with self.assertRaises(ValueError):
            l.repetition([0] * 127)
