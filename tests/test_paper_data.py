import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from looplab import paper_data as paper


def fixture():
    docs = [np.arange(520, dtype="<i4") + i * 1000 for i in range(6)]
    offsets = [0, 8, 3, 6, 7, 1]
    records = [
        {"tokens": len(doc), "text_sha256": f"text{i}", "offset": offset}
        for i, (doc, offset) in enumerate(zip(docs, offsets, strict=True))
    ]
    train = [x[s : s + 65].copy() for x, s in zip(docs, offsets, strict=True)]
    eligible = paper.candidates(records)
    rows = [[j, f"url{i}", docs[i]] for j, (i, _) in enumerate(eligible)]
    return rows, eligible, train


class PaperDataTest(unittest.TestCase):
    def test_preserves_original_offsets_order_and_targets(self):
        rows, eligible, train = fixture()
        x, origins = paper.select(rows, eligible, train, [], [], [], 4)
        self.assertEqual([r["train_index"] for r in origins], [0, 2, 3, 4])
        self.assertEqual(x.shape, (4, 513))
        self.assertEqual(x.dtype, np.dtype("<i4"))
        np.testing.assert_array_equal(x[-1], rows[3][2][7:])
        chunks = np.stack([x[:, i : i + 65] for i in range(0, 512, 64)], axis=1)
        np.testing.assert_array_equal(chunks[:, :, 1:].reshape(4, -1), x[:, 1:])
        tail = {"tokens": 600, "offset": 0}
        self.assertEqual(len(paper.candidates([tail] * 1001)), 1000)

    def test_full_continuation_exclusions(self):
        rows, eligible, train = fixture()
        valid = [rows[0][2][505:513], rows[1][2][400:407]]
        qa = [rows[2][2][120:133], rows[3][2][-12:]]
        _, origins = paper.select(rows, eligible, train, valid, [], qa, 2)
        self.assertEqual([r["train_index"] for r in origins], [2, 4])
        with self.assertRaisesRegex(ValueError, "Not enough"):
            paper.select(rows, eligible, train, valid, [], qa, 4)

    def test_identity_and_cache_checks(self):
        rows, eligible, train = fixture()
        held = [{"url_sha256": "url0", "text_sha256": "held"}]
        with self.assertRaisesRegex(ValueError, "distinct"):
            paper.select(rows, eligible, train, [], held, [], 2)
        with self.assertRaisesRegex(ValueError, "Changed"):
            paper.select(rows[::-1], eligible, train, [], [], [], 2)
        eligible[1][1]["offset"] += 1
        with self.assertRaisesRegex(ValueError, "Changed"):
            paper.select(rows, eligible, train, [], [], [], 2)
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "ids.json"
            cache.write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "documents"):
                paper.documents(cache, None, [])

    def test_manifest_and_array_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pins, accepted = {}, {}
            for name, n in (("train", 125), ("valid", 32)):
                x = np.arange(n * 513, dtype="<i4").reshape(n, 513)
                np.save(folder / f"{name}.npy", x)
                accepted[name] = list(range(n))
                pins[name] = paper.curve.fingerprint(x, accepted[name])
            with patch.object(paper, "PIN", pins):
                file = folder / "manifest.json"
                meta = paper.manifest(folder, accepted)
                file.write_text(json.dumps(meta), encoding="utf8")
                with patch.object(paper, "MANIFEST", paper.digest(file)):
                    self.assertEqual(paper.check(folder)["train"]["targets"], 64000)
                    np.save(folder / "valid.npy", x[::-1])
                    with self.assertRaisesRegex(ValueError, "Changed valid"):
                        paper.check(folder)
                    np.save(folder / "valid.npy", x)
                    meta["length"] = 64
                    file.write_text(json.dumps(meta), encoding="utf8")
                    with self.assertRaisesRegex(ValueError, "manifest"):
                        paper.check(folder)
