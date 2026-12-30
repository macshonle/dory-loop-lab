"""Offline checks for the teacher contrast, grade identity and text alignment."""

import unittest
from unittest.mock import patch

import torch

from looplab import ctx_eval as ev, ctx_prompt
from looplab.ptc import logic_v2


class ContextEvaluationTests(unittest.TestCase):
    def test_aim1_join_example(self):
        prompts = [logic_v2.prompt(case, "logic_ptc_192") for case in logic_v2.cases()
                   if case["family"] == "join"]
        self.assertEqual(len(prompts), 40)
        # Hash of the original-order example condition from ccfd0e0.
        teacher = list(map(ctx_prompt.with_example, prompts))
        self.assertEqual(ev.greedy.fingerprint(teacher),
                         "f48c1b9d696e388a5054bfd116704340f63cb482e41faed70e88d80ff2e5899a")
        for source, result in zip(prompts, teacher, strict=True):
            self.assertNotIn(ctx_prompt.OWNER, source)
            self.assertEqual(result.replace("\n" + ctx_prompt.OWNER, ""), source)

    def test_all_panels_and_grader_requests(self):
        text = "<|im_start|>system\npolicy<|im_end|>\n<|im_start|>user\nquestion"
        plans = {k: ([(k, 4, 192, [text])], batch) for k, batch in
                 (("logic", 10), ("a1", 16), ("baseline", 16))}
        transformed = ctx_prompt.with_example(text)
        expected = {k: ([(k, 4, 192, [transformed])], v[1]) for k, v in plans.items()}
        pins = {False: ev.greedy.fingerprint(plans), True: ev.greedy.fingerprint(expected)}
        data = {"baseline": [("key", text)]}
        with patch.object(ev.stage, "design", return_value=(plans, data)), patch.object(
            ev, "PLANS", pins
        ):
            self.assertEqual(ev.design([], False), (plans, data))
            out, lookup = ev.design([], True)
            self.assertEqual(out, expected)
            self.assertEqual(lookup["baseline"], [("key", transformed)])
            pins[True] = "changed"
            with self.assertRaises(ValueError):
                ev.design([], True)

    def test_teacher_label_alignment(self):
        class Echo:
            def __call__(self, ids, *, passes, hidden):
                self.seen = ids.tolist()[0], passes, hidden
                return ids.unsqueeze(-1)

            @staticmethod
            def lm_head(h):
                return h

        model = Echo()
        prefix = torch.tensor([[19, 20, 21]])
        doc = torch.arange(100, 613)[None]
        for bos in (False, True):
            logits = ev._teacher_logits(model, prefix, doc, bos)
            wanted = [19, 20, 21] + ([1] if bos else []) + list(range(100, 612))
            self.assertEqual(model.seen, (wanted, 4, True))
            self.assertTrue(torch.equal(logits.squeeze(-1) + 1, doc[:, 1:]))

    def test_no_mislabelled_grade(self):
        stamp = dict(archive=None, adapter=None, passes=4,
                     decoder=dict(name="teacher", owner_example=True, deterministic=True))
        ev._check_endpoint("teacher", stamp)
        with self.assertRaises(ValueError):
            ev._check_endpoint("frozen", stamp)
        for change in (dict(adapter="weights"), dict(archive="frozen"), dict(passes=1),
                       dict(decoder=dict(stamp["decoder"], owner_example=False))):
            with self.assertRaises(ValueError):
                ev._check_endpoint("teacher", dict(stamp, **change))
        student = dict(stamp, adapter="weights",
                       decoder=dict(stamp["decoder"], name="snapshot", owner_example=False))
        ev._check_endpoint("snapshot", student)
        with self.assertRaises(ValueError):
            ev._check_endpoint("snapshot", dict(student, adapter=None))
