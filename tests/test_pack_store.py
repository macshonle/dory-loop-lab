"""Portable miniature store with synthetic positives, decoys and banned rows."""

import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from looplab.ptc import sandbox, traces
from looplab.ptc.pack_store import StorePool
from looplab.store import index

NODE = (
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists()
)
KINDS = ("entity", "docs", "cwe")


class Guard:
    def check_text(self, text):
        if "ReservedName" in text or "Q9001" in text:
            raise ValueError("Evaluation overlap")


def fixture(root, reverse=False):
    numbers = list(range(36))
    if reverse:
        numbers.reverse()
    root.mkdir()
    graph, docs, cwe = [], [], []
    for i in numbers:
        n = f"{i:03}"
        label = "ReservedName" if i >= 30 else "Archive"
        graph.append(
            (
                f"Q{1000 + i}",
                f"Building {n}",
                "P41",
                "collection",
                f"Q{5000 + i}",
                f"{label} {n}",
                {},
            )
        )
        docs.append(
            (
                f"py:shelf:{n}",
                "python",
                f"shelf.move_{n}",
                f"Move one item into the {label} under a new key.",
                {"module": "shelf", "signature": f"move_{n}(key)"},
            )
        )
        cwe.append(
            (
                f"CWE-{7000 + i}",
                "cwe",
                f"Fictional rule {n}",
                f"Items in the {label} require a valid key.",
                {"status": "Stable", "parents": ["CWE-3"], "abstraction": "Base"},
            )
        )
    # Ambiguous source, excluded ID with innocuous label, and non-Wikidata origin.
    graph.extend(
        [
            ("Q4001", "Shared Example", "P41", "collection", q, t, {})
            for q, t in (("Q7001", "Alpha"), ("Q7002", "Beta Team"))
        ]
    )
    graph.append(
        ("Q4002", "Missing Asset", "P41", "collection", "Q9001", "Hidden Object", {})
    )
    with closing(sqlite3.connect(root / "store.sqlite")) as db, db:
        index.initialize(db)
        index.insert_graph(db, graph, "wikidata")
        index.insert_graph(
            db,
            [("Q4003", "Other Title", "P41", "collection", "Q5040", "Other Asset", {})],
            "popqa_tail",
        )
        index.sync_docs(db, docs, "python", {})
        index.sync_docs(db, cwe, "cwe", {})
    return StorePool(root, exclusions=Guard())


class StorePackTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pool = fixture(self.root / "one")

    def test_replay_and_disjoint_sources_including_decoys(self):
        other = fixture(self.root / "two", reverse=True)
        seen = set()
        for kind in KINDS:
            for split, n in (("train", 8), ("valid", 2)):
                self.assertEqual(self.pool.size(kind, split), n)
                for i in range(n):
                    args = (kind, split, i, 200000 + i, bool(i % 2))
                    task = self.pool.task(*args)
                    copy = other.task(*args)
                    self.assertEqual(
                        (task.sources, traces.prompt(task), task.reference),
                        (copy.sources, traces.prompt(copy), copy.reference),
                    )
                    self.assertEqual(task.subject, task.sources[0])
                    self.assertEqual(len(task.sources), 6 if kind == "entity" else 3)
                    self.assertTrue(seen.isdisjoint(task.sources))
                    self.assertEqual(len(set(task.sources)), len(task.sources))
                    seen.update(task.sources)
                    self.assertEqual(
                        sum(k == "distractor" for k, _ in traces.prompt_parts(task)), 2
                    )
                    self.assertFalse(task.score(None)["passed"])
        self.assertTrue(seen.isdisjoint({"Q4001", "Q4002", "Q4003", "Q9001"}))

    def test_entity_order_and_unavailable_records(self):
        task = self.pool.task("entity", "train", 0, 200001, False)
        q, obj = task.sources[:2]
        n = q[-3:]
        name = f"Building {n}"
        answer = f"Archive {n}"
        self.assertNotIn(answer, traces.prompt(task))
        self.assertNotIn(obj, task.reference)
        self.assertFalse(task.score(answer)["passed"])
        self.assertEqual(task.call("search_entity", {"name": "Other Title"}), [])
        self.assertEqual(task.call("list_properties", {"qid": "Q9001"}), [])
        self.assertEqual(task.call("lookup_cwe", {"id_or_keyword": "CWE-7001"}), [])
        query = {"query": f"SELECT ?value WHERE {{ wd:{q} wdt:P41 ?value . }}"}
        task.call("query_sparql", query)
        task.call("search_entity", {"name": name})
        task.call("list_properties", {"qid": q})
        self.assertFalse(task.score(answer)["passed"])
        hits = task.call("query_sparql", query)
        self.assertEqual(hits, [{"value": obj, "label": answer}])
        self.assertTrue(task.score(answer)["passed"])
        self.assertFalse(task.score(obj)["passed"])

    def test_no_wraparound_or_original_schema_fallback(self):
        for args in (
            ("docs", "train", -1),
            ("entity", "valid", 2),
            ("cwe", "test", 0),
            ("unknown", "train", 0),
        ):
            with self.assertRaises(ValueError):
                self.pool.task(*args, 17, False)
        task = self.pool.task("docs", "valid", 0, 500000, True)
        with self.assertRaises(ValueError):
            task.call("search_docs", {"source": "python", "query": "shelf.move_000"})
        self.assertEqual(task.score(None)["minefields"], ["invalid_request"])

    @unittest.skipUnless(NODE, "npm ci --ignore-scripts --prefix looplab/ptc")
    def test_vm_original_and_renamed(self):
        for kind in KINDS:
            for renamed in (False, True):
                with self.subTest(kind=kind, renamed=renamed):
                    task = self.pool.task(kind, "train", 0, 200018, renamed)
                    trial = sandbox.trial(
                        task, task.reference, seed=200018, split="train"
                    )
                    self.assertTrue(trial["score"]["passed"], trial)
                    self.assertEqual(len(trial["events"]), 3 if kind == "entity" else 1)
                    Guard().check_text(sandbox.compact(trial))
                    self.assertNotIn(trial["value"], sandbox.compact(task.distractors))
