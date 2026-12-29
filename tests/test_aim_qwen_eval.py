"""Offline fixtures for Qwen Stage A program and drift diagnostics."""

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from looplab import aim_qwen_eval as q


class AimQwenEvalTests(unittest.TestCase):
    def test_program_subset_preserves_source_batches_and_requires_legacy_seal(self):
        batches = [(k, [k] * n) for k, n in zip(
            q.GROUPS, (64, 56, 16, 80, 84), strict=True
        )]
        with patch.object(q.ev, "Plan") as factory:
            plan = factory.return_value
            plan.seal.return_value = q.review_qwen.SEAL
            plan.batches = [*batches, ("forced", []), ("supplied_freeform", [])]
            self.assertEqual(q._plan(None).batches, batches)
            plan.seal.return_value = "changed"
            with self.assertRaisesRegex(ValueError, "seal"):
                q._plan(None)

    def test_flags_preserve_scripts_and_world_orders(self):
        orig = dict(family="store", split="post_cutoff", qid="Q1", pid="P1",
                    world="original", bucket="schema_or_grounding", script_sha256="a", stop="eos")
        edited = dict(orig, bucket="pass", script_sha256="b")
        error = dict(kind="ExecutionFailure",
                     message="TypeError: The called value is not a function.\n at <program>:3:1")
        case = dict(
            id="x", family="join", hop=3, stop="eos",
            normal=dict(bucket="pass", trial=dict(score=dict(grounded=True))),
            reversed=dict(bucket="runtime_or_budget", trial=dict(error=error)),
        )
        official = dict(ptc=[orig], logic=[case], a1=[dict(passed=True, trial={})])
        plan = SimpleNamespace(keys={"logic": ["prompt"]})
        with patch.object(q.review_d422, "_sites", return_value=[[[3, 1]]]):
            flags = q._flags(plan, {"prompt": {"text": "choices[k].equals(t)"}}, official, [edited])
        self.assertFalse(flags["ptc"][0]["passed"])
        self.assertTrue(flags["ptc"][0]["spacing_passed"])
        self.assertTrue(flags["ptc"][0]["spacing_edited"])
        self.assertIsNone(flags["ptc"][0]["seed"])
        self.assertFalse(flags["logic"][0]["passed"])
        self.assertTrue(flags["logic"][0]["grounded_normal"])
        self.assertTrue(flags["logic"][0]["equals_fault_reversed"])
        self.assertEqual(flags["a1"], [dict(passed=True)])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            q._summary(flags, {})

    def test_archived_a1_must_reproduce_all_program_receipts(self):
        original = dict(
            qid="Q1", pid="P1", world="original", split="post_cutoff", supplied_program=True,
            supplied_program_trial=dict(ok=True), stop=dict(supplied_program="eos"),
        )
        raw = dict(ptc=[], logic=[], a1=[original])
        trial = dict(qid="Q1", pid="P1", world="original", split="post_cutoff",
                     passed=True, trial=dict(ok=True), stop="eos")
        official = dict(ptc=[], logic=[], a1=[trial])
        q._check_archive(raw, official)
        trial["trial"]["ok"] = False
        with self.assertRaisesRegex(ValueError, "official"):
            q._check_archive(raw, official)

    def test_drift_pairs_identical_manifest_and_checkpoint(self):
        common = dict(checkpoint="adapter", long={"all": [1] * 32}, metrics={"all": [2] * 32})
        bare = dict(revision=q.REV, data=dict(long="panel"), results={"D-421": common})
        eot = dict(revision=q.REV, data="panel", results={"D-421": copy.deepcopy(common)}, eot=248044)
        with patch.object(q.ev, "_read", side_effect=[bare, eot]):
            bands = q._archived_text("D", "adapter", "panel")
        self.assertEqual(bands["bare"]["all"], [1] * 32)
        self.assertEqual(bands["eot"]["all"], [2] * 32)
        eot["results"]["D-421"]["checkpoint"] = None
        with patch.object(q.ev, "_read", side_effect=[bare, eot]), self.assertRaises(ValueError):
            q._archived_text("D", "adapter", "panel")
