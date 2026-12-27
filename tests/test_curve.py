import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from looplab import curve


def row(i):
    return np.arange(65, dtype="<i4") + i * 100


class CurveTest(unittest.TestCase):
    def test_exact_spans_at_nonzero_offsets(self):
        train = [row(i) for i in range(1, 6)]
        valid = [row(6)]
        qa = [row(7)]
        train[0][-8:] = valid[0][4:12]
        train[1][3:16] = qa[0][-13:]
        train[2][-7:] = valid[0][:7]
        self.assertEqual(curve.keep(train, valid, qa, 2), [2, 3])
        with self.assertRaisesRegex(ValueError, "Not enough"):
            curve.keep(train, valid, qa, 4)
        with self.assertRaisesRegex(ValueError, "QA prompt"):
            curve.keep(train, valid, valid, 1)

    def test_short_stem(self):
        sample = [
            {
                "task": "piqa",
                "question": "Example",
                "choices": ["one two three four", "five six seven"],
            }
        ]
        got = [r["text"] for r in curve.fragments(sample)]
        self.assertNotIn("Example", got)
        self.assertIn("Example one two three four", got)
        self.assertIn("Example one two three four five six seven", got)

    def test_reordered_rows_or_changed_tokens_fail(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            arrays = {"train": np.stack([row(1), row(2)]), "valid": row(3)[None]}
            meta = {
                "tokenizer_sha256": curve.data.TOKENIZER_SHA,
                "length": 64,
                "exclude_sha256": [curve.SCREEN],
                "source": {"revision": curve.data.REVISION},
                "seed": 71,
                "recipe": "dory-curve-v1",
                "accepted": {},
                "splits": {},
            }
            pins = {}
            for k, a in arrays.items():
                f = folder / (k + ".npy")
                np.save(f, a)
                meta["splits"][k] = {"sha256": curve.digest(f)}
                origins = [{"offset": i} for i in range(len(a))]
                meta["accepted"][k] = origins
                pins[k] = curve.fingerprint(a, origins)
            path = folder / "manifest.json"
            with patch.object(curve, "PIN", pins):
                path.write_text(json.dumps(meta))
                check = curve.check(folder)
                self.assertEqual(check["train"]["targets"], 128)
                meta["accepted"]["train"].reverse()
                path.write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, "provenance"):
                    curve.check(folder)
                np.save(folder / "train.npy", arrays["train"][::-1])
                with self.assertRaisesRegex(ValueError, "Changed"):
                    curve.check(folder)
