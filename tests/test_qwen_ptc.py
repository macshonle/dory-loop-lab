"""Small CPU fixtures for native Qwen prompts, retrieval masks and exact budgets."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from looplab import qwen_ptc as q


class Characters:
    """One ID per Unicode character, except the indivisible Qwen turn end."""

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        ids, offsets = [], []
        i = 0
        while i < len(text):
            stop = text.startswith(q.END, i)
            n = len(q.END) if stop else 1
            ids.append(q.EOS[1] if stop else ord(text[i]))
            offsets.append((i, i + n))
            i += n
        return SimpleNamespace(ids=ids, offsets=offsets)

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(q.END if i == q.EOS[1] else chr(i) for i in ids)


class Native:
    """Distinguish a completed history turn from the final generation prompt."""

    def render(self, *, messages, enable_thinking, add_generation_prompt):
        assert enable_thinking is False
        parts = []
        for i, msg in enumerate(messages):
            if msg["role"] == "assistant" and i == len(messages) - 1:
                start = q.QWEN
            else:
                start = q.START + msg["role"] + "\n"
            parts.append(start + msg["content"].strip() + q.END + "\n")
        return "".join(parts) + (q.QWEN if add_generation_prompt else "")


def source():
    pieces = [
        ("prompt", q.START + "system\nRules\n"),
        ("page", "tools"),
        ("prompt", q.END + "\n" + q.START + "user\nTask"),
        ("distractor", " unrelated"),
        ("prompt", q.END + "\n" + q.DORY),
        ("history", "error()" + q.END + "\n"),
        ("prompt", q.START + "user\nRetry\n"),
        ("observation", "blocked\n"),
        ("page", "current"),
        ("prompt", q.END + "\n" + q.DORY),
        ("program", "return π;" + q.END),
        ("host", "\ncall"),
        ("observation", "\nreceipt"),
        ("result", "\nresult"),
    ]
    spans, text = [], ""
    for kind, chunk in pieces:
        spans.append(dict(kind=kind, start=len(text), end=len(text) + len(chunk)))
        text += chunk
    return dict(family="partial", text=text, segments=spans)


class QwenProgramTests(unittest.TestCase):
    def setUp(self):
        self.chat = q.Chat.__new__(q.Chat)
        self.chat.template = Native()
        self.chat.tokenizer = Characters()

    def test_cue_and_message_validation(self):
        user = q.START + "user\nquestion" + q.END + "\n"
        self.assertEqual(self.chat.render("question"), user + q.QWEN)
        self.assertEqual(self.chat.render(user + q.DORY + "Answer:\n"),
                         user + q.QWEN + "Answer:\n")
        for bad in (user, user + q.DORY + "extra", user + q.QWEN,
                    user.replace("question", " question") + q.DORY):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.chat.render(bad)

    def test_historical_and_retrieved_content_is_masked(self):
        row = self.chat.transcript(source())
        text = row["text"]
        self.assertIn(q.ASSISTANT + "error()" + q.END, text)
        self.assertEqual(text.count(q.QWEN), 1)
        for mask, expected in [
            ("loss_mask", "return π;" + q.END),
            ("retrieved_mask", "tools unrelatedblocked\ncurrent\nreceipt\nresult"),
        ]:
            ids = [i for i, use in zip(row["input_ids"], row[mask], strict=True) if use]
            self.assertEqual(self.chat.tokenizer.decode(ids, skip_special_tokens=False), expected)
        self.assertFalse(any(a and b for a, b in zip(row["loss_mask"], row["retrieved_mask"])))

    def test_no_added_bos_and_input_ends_before_label(self):
        row = self.chat.transcript(source())
        p = q._program(row)
        self.assertEqual(p.ids[0], ord("<"))
        self.assertEqual(p.ids[p.positions[0]], ord("\n"))
        self.assertEqual(p.positions[-1], len(p.ids) - 1)
        self.assertEqual(p.labels[-1], q.EOS[1])
        self.assertEqual(tuple(p.ids[i + 1] for i in p.positions[:-1]), p.labels[:-1])
        self.assertTrue(self.chat.tokenizer.decode(
            p.ids, skip_special_tokens=False
        ).endswith(q.QWEN + "return π;"))

    def test_budget_clips_final_input_and_target_without_new_eos(self):
        p = q._program(self.chat.transcript(source()))
        self.assertEqual(q._prefix([p, p], len(p.labels)), [p])
        first, last = q._prefix([p, p], len(p.labels) + 2)
        self.assertEqual(first, p)
        self.assertEqual(last.labels, (ord("r"), ord("e")))
        self.assertEqual(last.positions, p.positions[:2])
        self.assertEqual(last.ids, p.ids[:p.positions[1] + 1])
        with self.assertRaises(ValueError):
            q._prefix([p], len(p.labels) + 1)
        with self.assertRaises(ValueError):
            q.load(budget=64001)

    def test_reject_mask_overlap_and_bad_boundaries(self):
        row = self.chat.transcript(source())
        active = row["loss_mask"].index(1)
        row["retrieved_mask"][active] = 1
        with self.assertRaises(ValueError):
            q._program(row)
        row["retrieved_mask"][active] = 0
        row["loss_mask"][active + 1] = 0
        with self.assertRaises(ValueError):
            q._program(row)
        with self.assertRaisesRegex(ValueError, "boundary"):
            q._encode([("prompt", "user<|"), ("program", "im_end|>")], Characters())

    def test_modified_manifest_rejected_before_reading_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "manifest.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Wrong SHA-256"):
                q.load(folder)
