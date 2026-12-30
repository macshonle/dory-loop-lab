"""Offline fixtures for extending the Stage A panel without splicing documents."""

import unittest

import numpy as np

from looplab import b2b_panel as panel


def fixture():
    origins, valid, documents = [], [], {}
    for i, (length, offset) in enumerate(((2200, 249), (2048, 0), (2300, 101), (2049, 1536))):
        ids = np.arange(length) + 3000 * i
        documents[10-i] = (f"url{i}", ids.tolist())
        origins.append(dict(valid_index=10-i, offset=offset, url_sha256=f"url{i}"))
        valid.append(ids[offset:offset+513])
    return origins, np.stack(valid), documents


class HorizonPanelTest(unittest.TestCase):
    def test_keep_order_and_all_512_original_labels(self):
        origins, valid, docs = fixture()
        rows, audit = panel.extend(origins, valid, docs)
        self.assertEqual(rows.shape, (3, 2049))
        self.assertEqual(rows.dtype, np.dtype("<i4"))
        self.assertEqual(audit, dict(indices=[0, 2, 3], shifts=[98, 0, 1536],
                                     short=1, exactly_2048=1))
        for row, index, shift in zip(rows, audit["indices"], audit["shifts"], strict=True):
            np.testing.assert_array_equal(row[shift:shift+513], valid[index])
            origin = origins[index]
            start = origin["offset"] - shift
            ids = docs[origin["valid_index"]][1]
            np.testing.assert_array_equal(row, ids[start:start+2049])

    def test_check_sources_before_length_filter(self):
        origins, valid, docs = fixture()
        with self.assertRaisesRegex(ValueError, "No Stage A"):
            panel.extend(origins[1:2], valid[1:2], docs)
        valid[1, -1] += 1
        with self.assertRaisesRegex(ValueError, "source or window"):
            panel.extend(origins, valid, docs)
        origins[0]["url_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "row 0"):
            panel.extend(origins, valid, docs)

    def test_check_every_new_token_without_spanning_records(self):
        rows, _ = panel.extend(*fixture())
        refs = [rows[0, :8], rows[0, :8], rows[1, -8:], rows[2, :7], rows[2, 7:13]]
        self.assertEqual(panel.overlaps(rows, refs, 8), [1, 1, 0])
        self.assertEqual(panel.overlaps(rows, refs, 13), [0, 0, 0])
