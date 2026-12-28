"""No model, no downloaded data and no network needed for the store tests."""

import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from looplab.ptc import sandbox
from looplab.store import build, graph, index, panel, probe, tools

NODE = (
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists()
)


def load(db):
    index.initialize(db)
    with db:
        for j, origin in enumerate(("popqa_tail", "post_cutoff")):
            rows = [
                (
                    f"Q{100 * j + i}",
                    f"Region {j} {i}",
                    f"P{1 + j}",
                    f"hub {j}",
                    f"Q{500 + 100 * j + i}",
                    f"Station {j} {i}",
                    {},
                )
                for i in range(1, 11)
            ]
            index.insert_graph(db, rows, origin)
        index.sync_docs(
            db,
            [
                (
                    "key",
                    "python",
                    "garden.bloom",
                    "select color",
                    {"signature": "bloom(name)"},
                )
            ],
            "python",
            {},
        )
        index.sync_docs(db, [("CWE-42", "cwe", "Rule", "blossom", {})], "cwe", {})
        panel.select(db, 5, 5)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        load(self.db)
        self.store = index.Store(self.db)

    def test_bm25_and_exact_lookups(self):
        self.assertEqual(self.store.search_entity("Region 0 1")[0]["qid"], "Q1")
        self.assertEqual(self.store.search_property("hub 0")[0]["pid"], "P1")
        self.assertEqual(
            panel.read_edge(self.store, "Region 0 1", "hub 0")["value"], "Q501"
        )
        self.assertEqual(self.store.lookup_cwe("42"), self.store.lookup_cwe("blossom"))
        self.assertEqual(
            self.store.search_docs("garden.bloom", "python")[0]["metadata"][
                "signature"
            ],
            "bloom(name)",
        )
        self.assertFalse(self.store.search_docs("blossom", "python"))

    def test_bounded_search(self):
        for q in ("", '" " *', "t " * 25, 1):
            with self.assertRaises(ValueError):
                self.store.search_entity(q)
        self.assertEqual(self.store.search_docs('bloom" OR "select', "python"), [])
        with self.assertRaises(ValueError):
            self.store.call("search_property", {"name": "hub"})
        with self.assertRaises(ValueError):
            self.store.query_sparql(
                "SELECT ?value WHERE { wd:Q1 wdt:P1 ?value } LIMIT 9"
            )
        with self.assertRaises(ValueError):
            self.store.list_properties("Q1; SELECT")

    def test_incremental_replacement_and_rollback(self):
        rows = [
            ("key", "python", "garden.bloom", "pick hue", {}),
            ("b", "python", "garden.seed", "plant", {}),
        ]
        with self.db:
            self.assertEqual(
                index.sync_docs(self.db, rows, "python", {"v": 2})["upserted"], 2
            )
        self.assertFalse(self.store.search_docs("color", "python"))
        self.assertEqual(self.store.search_docs("pick", "python")[0]["id"], "key")
        with self.db:
            self.assertEqual(
                index.sync_docs(self.db, rows[:1], "python", {"v": 3}),
                {"removed": 1, "upserted": 0},
            )
        self.assertFalse(self.store.search_docs("plant", "python"))
        stable = build.distill(self.db)
        with self.assertRaises(ValueError), self.db:
            index.sync_docs(self.db, [("CWE-42", "python", "t", "b", {})], "python", {})
        self.assertEqual(stable, build.distill(self.db))
        with self.db:
            self.assertEqual(
                index.sync_docs(self.db, rows[:1], "python", {"v": 3})["upserted"], 0
            )
        self.assertTrue(self.store.lookup_cwe("CWE-42"))

    def test_paired_edits_and_control_integrity(self):
        with closing(sqlite3.connect(":memory:")) as edited:
            self.db.backup(edited)
            with edited:
                self.assertEqual(panel.edit(edited), 5)
            self.assertEqual(
                build.distill(self.db, controls_only=True),
                build.distill(edited, controls_only=True),
            )
            self.assertNotEqual(build.distill(self.db), build.distill(edited))
            rows = list(panel.examples(self.db, edited))
            self.assertEqual(len({r["qid"] for r in rows}), 15)
            for r in rows:
                self.assertEqual(len(set(r["options"].values())), 5)
                self.assertEqual(
                    r["split"] == "counterfactual",
                    r["edited_text"] != r["original_text"],
                )
                self.assertEqual(
                    probe.prompt(r, "original").replace(
                        r["original_text"], r["edited_text"], 1
                    ),
                    probe.prompt(r, "edited"),
                )
            with self.assertRaises(ValueError), edited:
                panel.edit(edited)
            with edited:
                edited.execute("DELETE FROM edge WHERE origin='post_cutoff'")
            with self.assertRaises(ValueError):
                list(panel.examples(self.db, edited))

    def test_read_only_rebuild(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "local index.sqlite"
            with closing(sqlite3.connect(file)) as db:
                load(db)
            with closing(index.connect(file)) as other:
                self.assertEqual(build.distill(other), build.distill(self.db))
                with self.assertRaises(sqlite3.OperationalError):
                    other.execute("DELETE FROM edge")

    def test_inputs_and_truncated_graph_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / graph.SOURCE
            line = dict(
                zip(
                    ("s_id", "s_label", "r_id", "r_label", "e_id", "e_label"),
                    ("Q1", "s", "P1", "p", "Q2", "v"),
                    strict=True,
                )
            )
            path.write_bytes(json.dumps(line).encode() + b'\n{"s_label":"\xc3')
            self.assertEqual(len(list(graph.facts(root))), 1)
            with patch.dict(
                build.PINS,
                {graph.SOURCE: ("url", build.digest(path), "license")},
                clear=True,
            ):
                build.sources(root)
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    build.sources(root)

    def test_switch_requires_both_answers(self):
        rows = []
        for first, second in [("A", "A"), ("C", "B"), ("A", "B")]:
            rows.append(
                {
                    "gold": "A",
                    "edited": "B",
                    "split": "counterfactual",
                    "closed": {"choice": "A"},
                    "original": {"choice": first},
                    "change": {"choice": second},
                }
            )
        result = probe.aggregate(rows)["counterfactual"]
        self.assertEqual(
            [
                result[k]
                for k in ("follow_edit", "kept_original", "correct_switch", "losses")
            ],
            [2, 1, 1, 1],
        )

    @unittest.skipUnless(NODE, "npm ci --ignore-scripts --prefix looplab/ptc")
    def test_real_vm_store_bridge(self):
        result = tools.attempt(self.db, tools.reference("Region 0 1", "hub 0"))
        self.assertEqual(result["value"], "Station 0 1")
        script = """
        const q=(await search_entity({name:"Region 0 1"}))[0].qid;
        const p=(await list_properties({qid:q}))[0].pid;
        const linked=await query_sparql({query:"SELECT ?value WHERE { wd:"+q+" wdt:"+p+" ?value } LIMIT 1"});
        const docs=await search_docs({source:"python",query:"garden.bloom"});
        const rules=await lookup_cwe({id_or_keyword:"42"});
        return [linked[0].label,docs[0].title,rules[0].id];
        """
        result = sandbox.execute(
            script, self.store.tools, self.store.call, seed=421, split="heldout"
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["value"], ["Station 0 1", "garden.bloom", "CWE-42"])
        self.assertEqual(len(result["events"]), 5)
