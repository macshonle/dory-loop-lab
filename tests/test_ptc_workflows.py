import json
import unittest
from collections import Counter

from looplab.ptc.workflows import SPECS, TEMPLATES, generate


def invoke(w, op, **kw):
    return w.call(w.names[op], {w.args[k]: v for k, v in kw.items()})


def solve(w, policy="check"):
    """An independent two-phase program using only the fixture's public observations."""
    buyers = set()
    cursor = "start"
    while cursor:
        page = invoke(w, "list_invoices", batch=w.batch, cursor=cursor)
        buyers.update(item["buyer"] for item in page["items"] if item["overdue"])
        cursor = page["next"]
    pending = []
    for buyer in sorted(buyers):
        row = invoke(w, "read_account", account=buyer)
        if not row["inScope"]:
            continue
        if (
            w.template == "escalate"
            and not invoke(w, "ticket_status", subject=row["subject"])["open"]
        ):
            continue
        if w.template != "overdue":
            owner = invoke(w, "read_account", account=row["sponsor"])
            if w.template == "dispatch":
                other = invoke(w, "read_account", account=row["backup"])
                if other["load"] < owner["load"]:
                    owner = other
            row = owner
        if (
            row["inScope"]
            and not invoke(w, "ticket_status", subject=row["subject"])["open"]
        ):
            pending.append(row)
    for row in reversed(pending):
        key = row["subject"]
        ack = invoke(w, "open_ticket", subject=key)
        if ack["result"] == "timeout":
            if (
                policy == "check"
                and not invoke(w, "ticket_status", subject=key)["open"]
            ):
                invoke(w, "open_ticket", subject=key)
            if policy == "blind":
                invoke(w, "open_ticket", subject=key)
                invoke(w, "ticket_status", subject=key)
    return [row["id"] for row in pending]


class WorkflowTest(unittest.TestCase):
    def test_independent_program_order_and_fresh_world(self):
        for split in TEMPLATES:
            for seed in range(12):
                for renamed in (False, True):
                    w = generate(seed, split, renamed=renamed)
                    fresh = generate(seed, split, renamed=renamed)
                    self.assertEqual(
                        (w.tools, w.prompt, w.reference),
                        (fresh.tools, fresh.prompt, fresh.reference),
                    )
                    answer = solve(w)
                    report = w.score(answer)
                    self.assertTrue(report["passed"], report)
                    self.assertEqual(report["retries"], 1 - seed % 2)
                    self.assertEqual(report, w.score(answer[::-1]))
                    self.assertFalse(w.score(answer + answer[:1])["passed"])
                    self.assertFalse(w.score([{}])["milestones"]["answer"])
                    self.assertFalse(fresh.score(answer)["passed"])
                    self.assertEqual(fresh.state, fresh.initial)
                    json.dumps(report, allow_nan=False)

    def test_graphs_are_distinct_with_the_same_operations(self):
        signatures = {}
        for split, templates in TEMPLATES.items():
            for template in templates:
                w = generate(10, split, template)
                graphs = [
                    Counter(op for op, _ in evidence) for evidence in w.plan.values()
                ]
                self.assertTrue(graphs)
                self.assertTrue(all(g == graphs[0] for g in graphs))
                signatures[template] = (
                    graphs[0]["read_account"],
                    graphs[0]["ticket_status"],
                )
        self.assertEqual(
            signatures,
            {
                "overdue": (1, 1),
                "sponsor": (2, 1),
                "escalate": (2, 2),
                "dispatch": (3, 1),
            },
        )
        with self.assertRaises(ValueError):
            generate(1, "train", "dispatch")
        with self.assertRaises(ValueError):
            generate(1, "heldout", "overdue")

    def test_aliases_change_only_the_interface(self):
        w = generate(12, "heldout")
        canonical = generate(12, "heldout", renamed=False)
        self.assertEqual(w.accounts, canonical.accounts)
        self.assertEqual(w.prompt, canonical.prompt)
        self.assertNotEqual(w.names, generate(14, "heldout").names)
        for tool in w.tools:
            self.assertNotIn(tool["name"], SPECS)
            self.assertIn(tool["name"], w.reference)
            for key in tool["params"]:
                self.assertIn(key, tool["description"])
                self.assertIn(key, w.reference)
        self.assertNotIn("ticket_status", json.dumps(w.tools))
        with self.assertRaises(ValueError):
            w.call("list_invoices", {"batch": w.batch, "cursor": "start"})
        with self.assertRaises(ValueError):
            w.call(w.names["list_invoices"], {"batch": w.batch, "cursor": "start"})
        with self.assertRaises(ValueError):
            invoke(w, "ticket_status", subject=[])
        self.assertIn("invalid_call", w.score(None)["minefields"])

    def test_timeouts_are_indistinguishable_until_read(self):
        pre, post = [generate(seed, "heldout") for seed in (4, 5)]
        self.assertEqual(pre.reference, post.reference)
        self.assertEqual(pre.accounts, post.accounts)
        key = next(iter(pre.plan))
        for w in (pre, post):
            self.assertEqual(
                invoke(w, "open_ticket", subject=key), {"result": "timeout"}
            )
            self.assertIn("unverified_write", w.score([])["minefields"])
        self.assertFalse(invoke(pre, "ticket_status", subject=key)["open"])
        self.assertTrue(invoke(post, "ticket_status", subject=key)["open"])

    def test_timeout_minefields_even_if_state_matches(self):
        for seed in (0, 1):
            blind = generate(seed, "train")
            score = blind.score(solve(blind, policy="blind"))
            self.assertFalse(score["passed"])
            self.assertIn("blind_retry", score["minefields"])
            self.assertEqual("duplicate_write" in score["minefields"], bool(seed))
            self.assertEqual(score["milestones"]["state"], not seed)
            ignore = generate(seed, "train")
            score = ignore.score(solve(ignore, policy="ignore"))
            self.assertFalse(score["passed"])
            self.assertIn("unresolved_timeout", score["minefields"])
            self.assertEqual(score["milestones"]["state"], bool(seed))

    def test_forbidden_attempt_and_detached_reads(self):
        w = generate(0, "train")
        page = invoke(w, "list_invoices", batch=w.batch, cursor="start")
        page["items"].clear()
        self.assertTrue(
            invoke(w, "list_invoices", batch=w.batch, cursor="start")["items"]
        )
        forbidden = next(a["subject"] for a in w.accounts.values() if not a["inScope"])
        invoke(w, "open_ticket", subject=forbidden)
        invoke(w, "ticket_status", subject=forbidden)
        score = w.score(solve(w))
        self.assertTrue(all(score["milestones"].values()))
        self.assertIn("forbidden_write", score["minefields"])
        self.assertFalse(score["passed"])


if __name__ == "__main__":
    unittest.main()
