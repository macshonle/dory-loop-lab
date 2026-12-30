import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from looplab import decay_data as decay


def sample(spec):
    rows, records, valid = [], [], []
    for i, (size, offset) in enumerate(spec):
        ids = np.arange(size, dtype="<i4") + i * 1000
        rows.append([i, f"url{i}", ids])
        records.append({"offset": offset, "tokens": size, "text_sha256": f"doc{i}"})
        valid.append(ids[offset : offset + 65].copy())
    return rows, records, valid


class DecayTest(unittest.TestCase):
    def test_nested_offsets_and_order(self):
        rows, records, valid = sample(
            [(520, 25), (512, 0), (600, 6), (718, 219), (600, 0)]
        )
        x, origins = decay.select(rows[::-1], records, valid, [], [], 3)
        self.assertEqual([r["valid_index"] for r in origins], [2, 4, 3])
        self.assertEqual(x.shape, (3, 513))
        self.assertEqual(x.dtype, np.dtype("<i4"))
        self.assertTrue(x.flags.c_contiguous)
        np.testing.assert_array_equal(x[0, :257], rows[2][2][6:263])
        np.testing.assert_array_equal(x[2], rows[3][2][205:])
        np.testing.assert_array_equal(x[2, 14:79], valid[3])
        with self.assertRaisesRegex(ValueError, "Not enough"):
            decay.select(rows, records, valid, [], [], 5)

    def test_screen_whole_window_and_exact_boundaries(self):
        rows, records, valid = sample([(513, 0)] * 4)
        train = [rows[0][2][-8:], rows[1][2][-7:]]
        qa = [rows[2][2][360:373], rows[3][2][-12:]]
        _, origins = decay.select(rows, records, valid, train, qa, 2)
        self.assertEqual([r["valid_index"] for r in origins], [1, 3])

    def test_document_integrity(self):
        rows, records, valid = sample([(560, 31)] * 2)
        rows[1][1] = rows[0][1]
        with self.assertRaisesRegex(ValueError, "distinct"):
            decay.select(rows, records, valid, [], [], 1)
        rows[1][1] = "other"
        records[1]["text_sha256"] = records[0]["text_sha256"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            decay.select(rows, records, valid, [], [], 1)
        valid[0][-1] += 1
        with self.assertRaisesRegex(ValueError, "Original validation window"):
            decay.select(rows, records, valid, [], [], 1)
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "ids.json"
            cache.write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "Changed validation documents"):
                decay.documents(cache, None, records)

    def test_pinned_tokens(self):
        x = np.arange(32 * 513, dtype="<i4").reshape(32, 513)
        with (
            patch.object(decay, "PIN", sha256(x.tobytes()).hexdigest()),
            patch.object(decay, "PREFIX", sha256(x[:, :257].tobytes()).hexdigest()),
        ):
            decay.verify(x)
            for changed in [x.astype(">i4"), x[:, :257], x[::-1]]:
                with self.assertRaises(ValueError):
                    decay.verify(changed)
            x[-1, -1] += 1
            with self.assertRaises(ValueError):
                decay.verify(x)


if __name__ == "__main__":
    unittest.main()
