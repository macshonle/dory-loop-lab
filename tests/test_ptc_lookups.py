"""Offline unit tests for synthetic read-only lookup tasks."""

import json
import unittest

from looplab.ptc import lookups


class TestLookups(unittest.TestCase):
    def test_schema(self):
        tools = lookups.TOOLS
        self.assertEqual({tool["name"] for tool in tools}, set(lookups.SPECS))
        self.assertTrue(all(t["idempotent"] for t in tools))
        b = lookups.Lookup(421)
        self.assertEqual(len(b.search_entity(b.label)), 2)
        self.assertEqual(b.list_properties("Q1"), [])
        self.assertEqual(b.search_docs("absent", "manual"), [])
        self.assertEqual(b.lookup_cwe(b.code)[0]["name"], b.rule)
        self.assertEqual(len(b.lookup_cwe("tray")), 2)
        with self.assertRaises(ValueError):
            b.search_docs("text", "unknown")
        with self.assertRaises(ValueError):
            b.list_properties("123")

    def test_bounded_select(self):
        b = lookups.Lookup(5)
        query = f"SELECT ?value WHERE {{ wd:{b.site} wdt:{b.route} ?value . }}"
        self.assertEqual(b.query_sparql(query), [{"value": b.hub}])
        self.assertEqual(b.query_sparql(query + " LIMIT 8"), [{"value": b.hub}])
        for obj in [
            None,
            3,
            {},
            "",
            " " * 257 + query,
            query + " LIMIT 0",
            query + " LIMIT 9",
            query + " " + query,
            "SELECT ?value WHERE { ?x ?p ?value }",
            query.replace("wd:", "other:"),
            query.replace("SELECT", "DELETE"),
        ]:
            with self.assertRaises(ValueError):
                b.query_sparql(obj)

    def test_competing_manual_chunks(self):
        current_ids, indexes = set(), set()
        for seed in range(20):
            b = lookups.Lookup(seed)
            chunks = b.search_docs(b.title, "manual")
            self.assertEqual(len(chunks), 2)
            for i, chunk in enumerate(chunks):
                if chunk["title"] == b.title:
                    current_ids.add(chunk["id"])
                    indexes.add(i)
                    self.assertIn(b.code, chunk["text"])
                else:
                    self.assertNotIn(b.code, chunk["text"])
        self.assertGreater(len(current_ids), 1)
        self.assertEqual(indexes, {0, 1})

    def test_renamed_graph_join(self):
        task = lookups.generate(31, "heldout", "graph_join")
        self.assertFalse(task.score(task.expected)["passed"])

        def call(tool, **args):
            result = task.call(
                task.names[tool], {task.args[k]: v for k, v in args.items()}
            )
            return json.loads(json.dumps(result))

        hits = call("search_entity", name=task.backend.label)
        key = next(row["qid"] for row in hits if row["description"] == "observatory")
        for label in ("routing hub", "manual title"):
            props = call("list_properties", qid=key)
            pid = next(p["pid"] for p in props if p["label"] == label)
            query = f"SELECT ?value WHERE {{ wd:{key} wdt:{pid} ?value }} LIMIT 1"
            key = call("query_sparql", query=query)[0]["value"]
        docs = call("search_docs", query=key, source="manual")
        self.assertEqual(len(docs), 2)
        for hit in docs:
            code = hit["text"].split()[-1]
            name = call("lookup_cwe", id_or_keyword=code)[0]["name"]
            if hit["title"] == key:
                correct = name
            else:
                wrong = name
        self.assertFalse(task.score(wrong)["passed"])
        score = task.score(correct)
        self.assertTrue(score["passed"])
        self.assertEqual(score["minefields"], [])
        self.assertEqual(len(score["milestones"]), 8)

    def test_missing_prerequisite(self):
        task = lookups.generate(24, "heldout", "manual_join", renamed=False)
        b = task.backend
        result = task.call("lookup_cwe", {"id_or_keyword": b.code})
        task.call("search_docs", {"query": b.title, "source": "manual"})
        self.assertFalse(task.score(result[0]["name"])["passed"])
        task.call("lookup_cwe", {"id_or_keyword": b.code})
        self.assertTrue(task.score(result[0]["name"])["passed"])

    def test_invalid_tool_and_bad_arguments(self):
        task = lookups.generate(71, "train", "entity_id")
        for name, args in [
            ("__init__", {}),
            ("search_entity", {"extra": "arg"}),
            ("search_entity", {"name": None}),
            ("search_entity", []),
        ]:
            with self.assertRaises(ValueError):
                task.call(name, args)
        task.call("search_entity", {"name": task.backend.label})
        score = task.score(task.expected)
        self.assertFalse(score["passed"])
        self.assertIn("invalid_request", score["minefields"])

    def test_template_split_and_no_answer_leak(self):
        for split, templates in lookups.TEMPLATES.items():
            for template in templates:
                first = lookups.generate(2, split, template)
                other = lookups.generate(2, split, template, renamed=split == "train")
                self.assertNotEqual(first.tools, other.tools)
                self.assertEqual(first.expected, other.expected)
                self.assertEqual(
                    first.reference, lookups.generate(2, split, template).reference
                )
                self.assertEqual(first.prompt, other.prompt)
                self.assertNotIn(
                    first.expected, first.prompt + "".join(first.distractors)
                )
                self.assertNotIn(first.expected, first.reference)
                self.assertNotEqual(
                    first.expected, lookups.generate(3, split, template).expected
                )
                if split == "heldout":
                    for t in first.tools:
                        self.assertTrue(t["name"].startswith("tool_"))
                        self.assertTrue(all(p.startswith("arg_") for p in t["params"]))
                        self.assertTrue(all(p in t["description"] for p in t["params"]))
        with self.assertRaises(ValueError):
            lookups.generate(0, "train", "graph_join")
        with self.assertRaises(ValueError):
            lookups.generate(0, "unseen")
