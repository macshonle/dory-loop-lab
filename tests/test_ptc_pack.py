"""Check target boundaries and actual recovery programs without any model weights."""

import copy
import re
import shutil
import unittest
from itertools import islice
from types import SimpleNamespace

from looplab.ptc import pack, pack_masks, pack_pages, sandbox

NODE = (
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists()
)
END = pack_masks.END


class Toy:
    """Single code points and a distinct chat stop marker."""

    def token_to_id(self, text):
        return 11 if text == END else ord(text) + 100

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("BOS belongs to the consumer")
        parts = list(re.finditer(re.escape(END) + r"|.", text, re.DOTALL))
        return SimpleNamespace(
            ids=[self.token_to_id(p.group()) for p in parts],
            offsets=[p.span() for p in parts],
        )

    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens:
            raise AssertionError("Dropped stop marker")
        return "".join(END if i == 11 else chr(i - 100) for i in ids)


class PackTests(unittest.TestCase):
    def test_mixed_stream_and_partition(self):
        train, valid = [
            list(islice(pack.schedule(split), 1100)) for split in ("train", "valid")
        ]
        self.assertEqual(train, list(islice(pack.schedule("train"), 1100)))
        self.assertNotEqual(train, valid)
        self.assertEqual(len({s["seed"] for s in train + valid}), 2200)
        for group in (train, valid):
            for i in range(0, len(group), 11):
                self.assertCountEqual(
                    (s["family"] for s in group[i : i + 11]),
                    (*pack.FAMILIES, *pack.GRAPH),
                )
        for name in ("subjects", "seeds", "prompts", "sources", "targets"):
            with self.assertRaisesRegex(ValueError, "overlap"):
                pack.check_disjoint({name: {"a"}}, {name: {"a", "b"}})

    def test_exact_masks_and_rejection(self):
        prompt = [
            ("prompt", "hello"),
            ("distractor", "café"),
            ("prompt", "<|im_start|>assistant\n<think></think>"),
        ]
        result = {
            "value": 42,
            "ok": True,
            "events": [
                {"name": "read", "args": [], "response": {"ok": True, "value": 42}}
            ],
            "score": {"passed": True, "milestones": {"answer": True}, "minefields": []},
        }
        row = pack_masks.record(prompt, "return 42;", result, Toy(), {})
        self.assertEqual(sum(row["loss_mask"]), 11)
        self.assertEqual(row["retrieved_mask"][:9], [0] * 5 + [1] * 4)
        self.assertEqual(pack_masks.validate(row, Toy())[1], "return 42;" + END)
        for key in ("input_ids", "retrieved_mask", "loss_mask"):
            altered = copy.deepcopy(row)
            altered[key][6] += 1
            with self.assertRaises(ValueError):
                pack_masks.validate(altered, Toy())
        row["events"][0]["args"] = [1]
        with self.assertRaises(ValueError):
            pack_masks.validate(row, Toy())
        result["score"]["minefields"].append("unsafe")
        with self.assertRaises(ValueError):
            pack_masks.record(prompt, "return 42;", result, Toy(), {})

    def test_boundary_fail_closed(self):
        class Crossing(Toy):
            def encode(self, text, **kwargs):
                result = super().encode(text, **kwargs)
                start = text.index("return")
                result.offsets[start] = (start - 1, start + 1)
                return result

        parts = [
            ("prompt", "<|im_start|>assistant\n<think></think>"),
            ("program", "return 1;" + END),
        ]
        with self.assertRaisesRegex(ValueError, "straddles"):
            pack_masks.encode(parts, Crossing())

    @unittest.skipUnless(NODE, "Install the locked PTC runtime")
    def test_live_history_is_zero_loss(self):
        for seed in range(200001, 200004):
            prefix, code, trial, meta = pack_pages.example("partial", seed, "train")
            self.assertEqual(meta["turn"], 2)
            self.assertTrue(meta["prior_events"][-1]["response"]["value"]["blocked"])
            self.assertEqual(trial["events"][-1]["name"], "publish")
            self.assertEqual(trial["events"][0]["name"], "whyBlocked")
            row = pack_masks.record(prefix, code, trial, Toy(), meta)
            prompt, target = pack_masks.validate(row, Toy())
            self.assertIn("stale-", prompt)
            self.assertNotIn("stale-", target)
            active = [
                t for t, y in zip(row["input_ids"], row["loss_mask"], strict=True) if y
            ]
            self.assertEqual(
                Toy().decode(active, skip_special_tokens=False), code + END
            )
            self.assertEqual(active.count(11), 1)
            self.assertFalse(
                any(
                    a and b
                    for a, b in zip(
                        row["loss_mask"], row["retrieved_mask"], strict=True
                    )
                )
            )

    @unittest.skipUnless(NODE, "Install the locked PTC runtime")
    def test_fresh_planner_and_graph_prompts(self):
        for spec in islice(pack.schedule("valid"), 11):
            if spec["family"] in pack.LOOKUPS:
                continue
            row = pack.generate(spec, None, Toy())
            question, _ = pack_masks.validate(row, Toy())
            self.assertEqual(row["reward"], 1)
            if spec["family"] == "planner":
                self.assertIn("Hall-", question)
                self.assertNotRegex(question, r"Aster|Birch|Cedar")
            if spec["family"] == "join":
                self.assertEqual(row["orders"], 2)
                self.assertEqual(row["events"][0]["args"][0]["start"], row["subject"])
