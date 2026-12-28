"""Synthetic datastore names and real procedural panels. No store files or VM."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from looplab.ptc import logic_panel, workflows
from looplab.ptc.pack_audit import Exclusions
from looplab.ptc.pipeline import Pipeline
from looplab.ptc.planner import Planner


def row(**overrides):
    return {
        "split": "train",
        "seed": 200000,
        "family": "workflow",
        "template": "sponsor",
        "subject": "buyer-w",
        "sources": ["directory"],
        "text": "return 1;",
        "segments": [{"kind": "program", "start": 0, "end": 9}],
        "events": [
            {"name": "lookup", "args": [0], "response": {"ok": True, "value": "fresh"}}
        ],
        "input_ids": [0, 1, 9, 421, 902, 1206, 10422],
        "loss_mask": [1] * 7,
        "retrieved_mask": [0] * 7,
        **overrides,
    }


class TestPackAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        terms = {
            "subjects": {"Q21345678"},
            "subject_labels": {"Åsa O’Connor"},
            "options": {"Q81234567", "Q40000001"},
            "option_labels": {"First choice", "Changed value"},
            "reserved_qids": {"Q88800077"},
            "usgs": {"us7777abc", "12.3456° N, 98.7654° W", "2026-01-03T22:33:44.145Z"},
        }
        with patch("looplab.ptc.pack_audit._store_terms", return_value=terms):
            cls.audit = Exclusions(Path("unused"))

    def reject(self, **fields):
        with self.assertRaises(ValueError):
            self.audit.check(row(**fields))

    def test_metadata_and_seed_ranges(self):
        self.audit.check(json.loads(json.dumps(row())))
        self.audit.check(row(seed=599999, split="valid"))
        for seed in (True, "200000", 902, 1201, 10420, 420, 0, 199999, 300000, 500000):
            self.reject(seed=seed)
        for split in ("heldout", "dev", "valid"):
            self.reject(split=split)
        for name in (
            "escalate",
            "dispatch",
            "manual_join",
            "graph_join",
            "two_hops",
            "unknown",
        ):
            self.reject(template=name)
        self.reject(family="entity", template="sponsor")
        self.reject(family="fake", template="fake")
        self.reject(sources=[None])
        self.reject(subject="")
        self.reject(text="")
        self.reject(segments=[{"start": 3, "end": 1000}])
        for seed in (420, 10423, 210, 5210, 905, 902, 933, 1208, 5):
            self.reject(metadata={"public_seed": seed})
            self.reject(metadata={"raw": f"seed={seed}"})
        self.reject(metadata={"seeds": [200003, 1208]})

    def test_labels_all_fields_and_escaped_identifiers(self):
        for leak in (
            "wd:q21345678",
            "Q00021345678",
            "Q-81234567",
            "Q４００００００１",
            r"wd:\u005121345678",
            r"\x5121345678",
            "Q88800077",
            "A\u030asa  O'Connor",
            "asa O’connor",
            "CHANGED\u200b_VaLue",
            "first\nchoice",
            "us7777ABC",
            "12.3456° N, 98.7654° W",
            "2026-01-03T22:33:44.145Z",
        ):
            with self.subTest(leak=leak):
                self.reject(text="return " + leak)
                self.reject(sources=["safe", leak])
                self.reject(subject=leak)
                self.reject(events=[{"response": {"value": [leak]}}])
                self.reject(extra={leak: "harmless"})
        self.reject(text="noQ21345678tail", segments=[{"start": 2, "end": 11}])
        self.audit.check(row(text="wd:q213456789; prefixQ21345678; first choices"))

    def test_historical_world_identity_and_rules(self):
        for name in workflows.TEMPLATES["heldout"]:
            self.reject(extra=workflows.RULES[name])
            self.reject(history=name.upper())
        for name in ("two_hops", "graph_join", "manual_join"):
            self.reject(extra=name)
        self.reject(
            prior_events=[
                {"args": [workflows.generate(10420, "heldout", "dispatch").batch]}
            ]
        )
        self.reject(text=next(iter(Planner(902, "flat")._slots)))
        self.reject(sources=[Pipeline(933, "page").project])
        self.reject(sources=[Pipeline(1208, "page")._ref("check", 1)])
        for case in logic_panel.cases():
            self.reject(metadata={"id": case["id"]})
            self.reject(metadata={"distractor": case["start"].casefold()})
            if case["owner"]:
                self.reject(events=[{"value": case["owner"][0][1]}])
        self.audit.check(row(text="prefix" + case["start"] + "suffix"))

    def test_summary_is_stable_aggregate_only(self):
        summary = self.audit.summary()
        self.assertEqual(summary["logic_words"]["count"], 2400)
        self.assertEqual(summary["hateoas_seeds"]["count"], 43)
        self.assertEqual(summary["logic_worlds"]["count"], 80)
        for values in summary.values():
            self.assertEqual(set(values), {"count", "sha256"})
            self.assertRegex(values["sha256"], r"^[a-f0-9]{64}$")
        for token in ("Q21345678", "Changed value", "us7777abc", "escalate"):
            self.assertNotIn(token, json.dumps(summary))
        self.assertEqual(summary, json.loads(json.dumps(self.audit.summary())))
