import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from looplab import qwen_data as q


def encoding(starts):
    return SimpleNamespace(
        offsets=[(i, i + 1) for i in starts],
        ids=list(range(10, 10 + len(starts))),
    )


class QwenDataTests(unittest.TestCase):
    def test_align_characters_instead_of_token_indices(self):
        original = encoding([0, 4, 9, 12, 14])
        target = encoding([0, 2, 3, 7, 8, 10, 11, 13, 14])
        record = dict(offset=2, text_sha256="abc")
        ids, info = q.window(original, target, record, [12, 13, 14])
        self.assertEqual(ids, [14, 15, 16])
        self.assertEqual(info["offset"], 4)  # ties favor earlier boundary
        self.assertEqual(info["character"], 8)
        self.assertEqual(info["dory_character"], 9)
        self.assertEqual(info["shifted_for_length"], 0)
        ids, info = q.window(original, encoding([0, 8, 9, 9, 12, 14]), record, [12, 13, 14])
        self.assertEqual(ids, [12, 13, 14])  # first ID at same character
        self.assertEqual(info["character"], 9)

    def test_short_suffix_shifts_left_without_padding(self):
        original = encoding([0, 3, 6, 9, 10])
        record = dict(offset=2, text_sha256="abc")
        ids, info = q.window(original, encoding([0, 4, 6, 8]), record, [12, 13, 14])
        self.assertEqual(ids, [11, 12, 13])
        self.assertEqual(info["shifted_for_length"], 1)
        with self.assertRaisesRegex(ValueError, "fill window"):
            q.window(original, encoding([0, 4]), record, [12, 13, 14])
        with self.assertRaisesRegex(ValueError, "Source window"):
            q.window(original, original, record, [12, 13, 15])

    def test_cache_checks_sha_text_order_and_distinct_urls(self):
        records = {
            "train": [{"row": 3, "text_sha256": q.data.digest("train")}],
            "valid": [{"row": 1, "text_sha256": q.data.digest("valid")}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "documents.json"

            def write(rows):
                cache.write_text(json.dumps(rows), encoding="utf8")
                return patch.object(q, "DOCUMENTS", q.digest(cache))

            a, b = [1, "url1", "valid"], [3, "url2", "train"]
            with write([a, b]):
                self.assertEqual(q.documents(cache, records), {1: "valid", 3: "train"})
                cache.write_bytes(b"[]")
                with self.assertRaisesRegex(ValueError, "replay"):
                    q.documents(cache, records)
            for rows in ([b, a], [a, [3, "url2", "other"]], [a, [3, "url1", "train"]]):
                with write(rows), self.assertRaisesRegex(ValueError, "ordering"):
                    q.documents(cache, records)

    def test_offline_inputs_labels_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "panel"
            train = np.arange(2 * 513, dtype="<i4").reshape(2, -1)
            valid = train[:1] + 2000
            q._write(dest, 512, dict(train=train, valid=valid), dict(train=[0, 1], valid=[2]))
            path = dest / "manifest.json"
            with patch.dict(q.PIN, {512: q.digest(path)}):
                stats = q.check(dest)
                self.assertEqual(stats["train"]["targets"], 1024)
                chunks = np.stack([train[:, i : i + 65] for i in range(0, 512, 64)], axis=1)
                labels = chunks[:, :, 1:].reshape(2, 512)
                self.assertEqual(
                    stats["train"]["label_bytes_sha256"], q.sha256(labels.tobytes()).hexdigest()
                )
                np.save(dest / "valid.npy", valid[:, ::-1])
                with self.assertRaisesRegex(ValueError, "Changed valid"):
                    q.check(dest)
                path.write_bytes(path.read_bytes() + b" ")
                with self.assertRaisesRegex(ValueError, "manifest"):
                    q.check(dest)
