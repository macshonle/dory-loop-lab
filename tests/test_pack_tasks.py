"""Deterministic synthetic pack checks. No database, weights or reference files."""

import json
import shutil
import unittest
from collections import Counter
from itertools import product

from looplab.ptc import logic_panel, logic_probe, sandbox, traces
from looplab.ptc.pack_tasks import graph, workflow

NODE = (
    shutil.which("node")
    and (sandbox.ROOT / "node_modules/psychoscript/package.json").exists()
)


class PackFixtureTest(unittest.TestCase):
    def test_new_batch_is_required_by_the_server(self):
        first, second = workflow(0, 200_000), workflow(1, 200_001)
        self.assertNotEqual(first.subject, second.subject)
        with self.assertRaises(ValueError):
            second.call("list_invoices", {"batch": first.subject, "cursor": "start"})
        self.assertIn(
            "items",
            second.call("list_invoices", {"batch": second.subject, "cursor": "start"}),
        )

    def test_workflow_design_replay_and_training_only_fields(self):
        used = set()
        for base in (220_000, 520_000):
            cells = Counter()
            for i in range(16):
                seed = base + 5 * i
                task = workflow(i, seed)
                other = workflow(i, seed)
                self.assertEqual(task.seed, seed)
                self.assertEqual(task.template, ("overdue", "sponsor")[i // 2 % 2])
                self.assertEqual(task.after_commit, bool(seed % 2))
                cells[task.template, task.after_commit, task.renamed] += 1
                self.assertEqual(traces.prompt(task), traces.prompt(other))
                self.assertEqual(task.reference, other.reference)
                self.assertEqual(task.pages, other.pages)
                self.assertEqual(task.accounts, other.accounts)
                self.assertNotIn(task.subject, used)
                used.add(task.subject)
                self.assertIn(task.subject, task.prompt)
                self.assertIn(task.subject, task.reference)
                self.assertNotRegex(
                    traces.prompt(task) + task.reference,
                    r"\b(escalate|dispatch|backup|load)\b",
                )
                self.assertTrue(
                    all(
                        "backup" not in a and "load" not in a
                        for a in task.accounts.values()
                    )
                )
                self.assertFalse(task.score(None)["passed"])
            self.assertEqual(
                cells,
                Counter(
                    {
                        k: 2
                        for k in product(
                            ("overdue", "sponsor"), (True, False), (True, False)
                        )
                    }
                ),
            )

    def test_balanced_fresh_graphs_and_independent_forward_oracle(self):
        used = set()
        for base, family in product((230_000, 530_000), ("reach", "join")):
            cells = Counter()
            for i in range(50):
                seed = base + 5 * i
                row = graph(family, i, seed)
                self.assertEqual(row, graph(family, i, seed))
                self.assertEqual(row["seed"], seed)
                hop, gold = row["hop"], row["gold"]
                cells[hop, gold] += 1
                self.assertIn(row["question"], logic_probe.prompt(row, "logic"))
                dep, owner = dict(row["dep"]), dict(row["owner"])
                self.assertEqual(len(dep), 5 * hop)
                self.assertEqual(len(owner), 5 if family == "join" else 0)
                roots = set(dep) - set(dep.values())
                self.assertEqual(len(roots), 5)
                self.assertIn(row["start"], roots)
                names, ends = set(), set()
                for root in roots:
                    current = root
                    names.add(root)
                    for _ in range(hop):
                        current = dep[current]
                        names.add(current)
                    self.assertNotIn(current, dep)
                    if owner:
                        current = owner[current]
                        names.add(current)
                    ends.add(current)
                    if root == row["start"]:
                        self.assertEqual(current, row["options"][gold])
                self.assertEqual(ends, set(row["options"].values()))
                self.assertEqual(len(names), 5 * (hop + 1) + len(owner))
                self.assertTrue(used.isdisjoint(names))
                used.update(names)
                for value in names:
                    self.assertRegex(value, r"^[F-OR-Z][0-9]{6,}$")
                    self.assertNotRegex(value, rf"[{logic_panel.ALPHABET}]{{3}}")
                    self.assertIn(value, row["question"])
                if hop >= 3:
                    self.assertEqual(logic_panel.oracle(row), gold)
            self.assertEqual(
                cells, Counter({k: 2 for k in product(range(2, 7), "ABCDE")})
            )

    def test_bad_inputs(self):
        for index, seed in (
            (-1, 200_000),
            (True, 200_000),
            (0, 199_999),
            (0, 2**32),
            (0, False),
        ):
            with self.assertRaises(ValueError):
                workflow(index, seed)
            with self.assertRaises(ValueError):
                graph("join", index, seed)
        with self.assertRaises(ValueError):
            graph("other", 0, 200_000)


@unittest.skipUnless(NODE, "Install the pinned Psychoscript interpreter first")
class PackVMTest(unittest.TestCase):
    def test_ticket_pagination_checks_and_recovery(self):
        for i in range(8):
            seed = 240_000 + 5 * i
            task = workflow(i, seed)
            trial = sandbox.trial(task, task.reference, seed=seed, split="train")
            self.assertTrue(trial["score"]["passed"], trial["score"])
            self.assertEqual(trial["score"]["retries"], int(not task.after_commit))
            events = trial["events"]
            pages = [ev for ev in events if ev["name"] == task.names["list_invoices"]]
            self.assertEqual(len(pages), 2)
            self.assertEqual(
                pages[0]["response"]["value"]["next"],
                pages[1]["args"][0][task.args["cursor"]],
            )
            writes = [
                j
                for j, ev in enumerate(events)
                if ev["name"] == task.names["open_ticket"]
            ]
            j = writes[0]
            self.assertEqual(events[j]["response"]["value"], {"result": "timeout"})
            for ev in (events[j - 1], events[j + 1]):
                self.assertEqual(ev["name"], task.names["ticket_status"])
                self.assertEqual(ev["args"], events[j]["args"])
            self.assertEqual(
                events[j + 1]["response"]["value"]["open"], task.after_commit
            )
            if not task.after_commit:
                self.assertEqual(writes[1], j + 2)
                self.assertEqual(events[j + 2]["args"], events[j]["args"])
            self.assertNotRegex(json.dumps(events), r'"(load|backup)"')

    def test_logic_references_at_every_depth(self):
        for family in ("reach", "join"):
            hops = set()
            for i in range(5):
                row = graph(family, i, 250_000 + 5 * i)
                hops.add(row["hop"])
                trial = logic_probe.invariant(
                    row, {"text": logic_probe.reference(row), "stop": "eos"}
                )
                self.assertTrue(trial["pass_invariant"])
                if family == "join":
                    self.assertTrue(
                        trial["original"]["root"] and trial["reversed"]["root"]
                    )
                else:
                    self.assertIsNone(trial["reversed"])
            self.assertEqual(hops, set(range(2, 7)))


if __name__ == "__main__":
    unittest.main()
