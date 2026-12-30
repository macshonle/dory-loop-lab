"""Offline Stage B1 data and exclusion checks."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from looplab import ctx_pack, curve, ptc_data
from looplab.ptc import pack_tasks


class PackTests(unittest.TestCase):
    def test_labels_are_already_shifted(self):
        row = ptc_data.Program("join", (1, 22, 33, 44, 55), (3, 4), (55, 66))
        ids, labels = ctx_pack._aligned(row)
        self.assertEqual(ids, [1, 22, 33, 44, 55])
        self.assertEqual(labels, [-100, -100, -100, 55, 66])

    def test_full_teacher_transcript_checks_last_label_even_after_cut(self):
        row = ptc_data.Program("join", (1, 22, 33, 44, 55), (3, 4), (55, 66))
        teacher = [1, 22, *([7] * ctx_pack.SHIFT), 33, 44, 55]
        text = "<|im_start|>system\npolicy<|im_end|>\n<|im_start|>user\nquery"
        tok = Mock()
        ids = tok.encode.return_value.ids = [*teacher[1:], 66, 77, 88]
        with patch.object(ctx_pack.ctx_prompt, "teacher_ids", return_value=teacher):
            self.assertEqual(ctx_pack._check_teacher(tok, text, row), len(teacher))
            ids[-3] = 0
            with self.assertRaisesRegex(ValueError, "targets"):
                ctx_pack._check_teacher(tok, text, row)
            ids[2] = 0
            with self.assertRaisesRegex(ValueError, "prefix"):
                ctx_pack._check_teacher(tok, text, row)

    def test_regenerate_graph_and_reject_overlap(self):
        g = pack_tasks.graph("reach", 0, 240000)
        row = dict(family="reach", index=0, seed=g["seed"], text=g["question"],
                   subject=g["start"], sources=sorted(ctx_pack._nodes(g)))
        ctx_pack._check_graph(row, set(), set())
        for seeds, nodes in (({g["seed"]}, set()), (set(), {row["sources"][-1]})):
            with self.assertRaisesRegex(ValueError, "LOGIC-V2"):
                ctx_pack._check_graph(row, seeds, nodes)
        for change in (dict(sources=[row["subject"]]), dict(text="other"), dict(subject="other")):
            with self.assertRaisesRegex(ValueError, "identity"):
                ctx_pack._check_graph({**row, **change}, set(), set())

    def test_detect_question_independent_of_system_prefix(self):
        questions = {"Which team?", "Which package?"}
        ctx_pack._check_questions("Which route?", questions)
        with self.assertRaisesRegex(ValueError, "Held-out"):
            ctx_pack._check_questions("system\nuser\nWhich team?\nRetrieved context", questions)

    def test_drift_span_anywhere_in_transcript(self):
        reserved = set(curve.pieces(np.arange(513), 8))
        ctx_pack._check_text([999, *range(7), 999], reserved)
        with self.assertRaisesRegex(ValueError, "Drift"):
            ctx_pack._check_text([999, *range(505, 513), 999], reserved)

    def test_anchor_rotation_and_label_shift(self):
        docs = np.arange(125 * 513).reshape(125, 513)
        with patch.object(ctx_pack, "_documents", return_value=(docs, set())):
            rows = ctx_pack.anchor_rows(1000)
        self.assertEqual(rows[0], (list(range(64)), list(range(1, 65))))
        self.assertEqual(rows[1][0], docs[1, :64].tolist())
        self.assertEqual(rows[125][0], docs[0, 64:128].tolist())
        self.assertEqual(rows[-1][1], docs[-1, -64:].tolist())
        for n in (0, 1001, True):
            with self.assertRaises(ValueError):
                ctx_pack.anchor_rows(n)
