"""Reconstruct the graph from the question and solve it in the forward direction."""

import ast
import re
import unittest
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from looplab.ptc.logic_panel import cases, oracle


def pointer_words():
    # Inspect only the two vocabulary literals. Importing pointers.py needs NumPy.
    path = Path(__file__).resolve().parents[1] / "looplab/pointers.py"
    words = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) in {"COMPACT", "COMPACT_DEMOS"} for t in node.targets
        ):
            words.update(node.value.func.value.value.casefold().split())
    return words


def read_question(text):
    head, heading, *lines, choices = text.splitlines()
    query = re.fullmatch(
        r"From ([A-Z]{3}) follow ([3-6]) dependency edges"
        r"(\. Which package do you reach\?| and then one ownership edge\. Which team do you reach\?)",
        head,
    )
    if not query or heading != "Dependencies (package → dependency)":
        raise ValueError("Missing or ambiguous question")
    dep, owner = [], []
    group = dep
    for line in lines:
        if line == "Ownership (package → team)":
            group = owner
        else:
            group.extend(pair.split("→") for pair in line.split())
    options = dict(option.split(". ") for option in choices.split("  "))
    return {
        "family": "join" if "team" in query[3] else "reach",
        "hop": int(query[2]),
        "start": query[1],
        "dep": dep,
        "owner": owner,
        "options": options,
    }


class LogicPanelTests(unittest.TestCase):
    def test_replay_and_balance(self):
        panel = cases()
        self.assertEqual(panel, cases())
        self.assertEqual(len(panel), 80)
        self.assertEqual(len({case["id"] for case in panel}), 80)
        counts = Counter((r["family"], r["hop"], r["gold"]) for r in panel)
        self.assertEqual(
            counts,
            {
                (f, h, k): 2
                for f in ("reach", "join")
                for h in range(3, 7)
                for k in "ABCDE"
            },
        )
        panel[0]["dep"].clear()
        self.assertTrue(cases()[0]["dep"])

    def test_disjoint_vocabulary_and_no_endpoint_marker(self):
        vocab = pointer_words()
        self.assertGreaterEqual(len(vocab), 160)
        used = set()
        for case in cases():
            names = {v for edge in case["dep"] + case["owner"] for v in edge}
            self.assertTrue(used.isdisjoint(names))
            used.update(names)
            self.assertEqual(list(case["options"]), list("ABCDE"))
            for name in names:
                self.assertRegex(name, "^[FGHJKLMNPQRSTVWXZ]{3}$")
                self.assertNotIn(name.casefold(), vocab)
            # Every candidate has one edge mention and one option mention.
            # Nothing in the text singles out the correct endpoint.
            words = Counter(re.findall(r"\b[A-Z]{3}\b", case["question"]))
            for option in case["options"].values():
                self.assertEqual(words[option], 2)
        self.assertEqual(len(used), 2400)

    def test_all_rendered_paths_and_positive_reachability(self):
        for case in cases():
            public = read_question(case["question"])
            self.assertEqual(public, {key: case[key] for key in public})
            dep, owner, h = public["dep"], public["owner"], public["hop"]
            self.assertEqual(len(dep), 5 * h)
            self.assertEqual(len(owner), 5 if public["family"] == "join" else 0)
            roots = {s for s, _ in dep} - {t for _, t in dep}
            self.assertEqual(len(roots), 5)
            self.assertIn(public["start"], roots)
            seen, endpoints = set(), set()
            choices = set(public["options"].values())
            for root in roots:
                frontier = {root}
                path = {root}
                # Compute the full reachable set, independently of the
                # generator's reverse-parent validation and specified depth.
                while frontier:
                    frontier = {t for s, t in dep if s in frontier}
                    self.assertTrue(frontier.isdisjoint(path))
                    self.assertLessEqual(len(frontier), 1)
                    path.update(frontier)
                self.assertEqual(len(path), h + 1)
                self.assertTrue(seen.isdisjoint(path))
                seen.update(path)
                if owner:
                    hits = {t for s, t in owner if s in path - {root}}
                    self.assertTrue(
                        {s for s, _ in owner}.isdisjoint({s for s, _ in dep})
                    )
                else:
                    hits = choices & (path - {root})
                self.assertEqual(len(hits), 1)
                endpoints.update(hits)
                if root == public["start"]:
                    self.assertEqual(hits, {public["options"][case["gold"]]})
            self.assertEqual(endpoints, choices)
            self.assertEqual(oracle(public), case["gold"])

    def test_ordering_cues_vary_within_each_cell(self):
        positions = defaultdict(set)
        for case in cases():
            cell = case["family"], case["hop"]
            answer = case["options"][case["gold"]]
            rows = case["owner"] or case["dep"]
            visible = [t for _, t in rows if t in case["options"].values()]
            positions[cell, "edge order"].add(visible.index(answer))
            positions[cell, "name order"].add(sorted(visible).index(answer))
            positions[cell, "start position"].add(
                [s for s, _ in case["dep"]].index(case["start"])
            )
        for key, ranks in positions.items():
            self.assertGreater(len(ranks), 1, key)

    def test_oracle_rejects_structural_errors_and_ignores_gold(self):
        row = cases()[-1]
        self.assertEqual(oracle({**row, "gold": "invalid"}), row["gold"])
        for field in ["owner", "dep"]:
            broken = deepcopy(row)
            broken[field][0] = broken[field][1]
            with self.assertRaises(ValueError):
                oracle(broken)
        with self.assertRaises(ValueError):
            oracle({**row, "start": row["dep"][0][1]})
        with self.assertRaises(ValueError):
            oracle({**row, "owner": []})
