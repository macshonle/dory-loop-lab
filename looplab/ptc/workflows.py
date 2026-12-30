"""Deterministic in-memory ticket workflows and evaluation of observable actions."""

from collections import Counter
from copy import deepcopy
from random import Random

TEMPLATES = {"train": ("overdue", "sponsor"), "heldout": ("escalate", "dispatch")}


def interface(specs, seed, renamed):
    """Build public schemas. Descriptions can interpolate {tool} and {argument}."""
    rng = Random(f"interface:{seed}")
    params = sorted({p for keys, _, _ in specs.values() for p in keys})
    names = {n: f"tool_{rng.getrandbits(40):010x}" if renamed else n for n in specs}
    args = {p: f"arg_{rng.getrandbits(40):010x}" if renamed else p for p in params}
    if len(set(names.values())) != len(names) or len(set(args.values())) != len(args):
        raise ValueError("Alias collision")
    tools = [
        {
            "name": names[n],
            "params": [args[p] for p in keys],
            "description": description.format(**names, **args),
            "idempotent": idempotent,
        }
        for n, (keys, description, idempotent) in specs.items()
    ]
    Random(f"order:{seed}").shuffle(tools)
    return tools, names, args


def decode(tools, names, args, name, kwargs):
    """Validate the exact public spelling and key set before dispatching a call."""
    schema = next((t for t in tools if t["name"] == name), None)
    if schema is None:
        raise ValueError("Unknown tool")
    if not isinstance(kwargs, dict) or set(kwargs) != set(schema["params"]):
        raise ValueError("Invalid argument keys")
    op = next(k for k, v in names.items() if v == name)
    return op, {k: kwargs[v] for k, v in args.items() if v in kwargs}


SPECS = {
    "list_invoices": (
        ["batch", "cursor"],
        (
            'For batch ID {batch} and page token {cursor} (initially "start"), '
            "return items (each has string buyer and boolean overdue) and next (token or null)."
        ),
        True,
    ),
    "read_account": (
        ["account"],
        (
            "Look up buyer or contact ID {account}. Returns id, inScope (boolean), "
            "subject (ticket key), load (integer), sponsor and backup (contact IDs or null)."
        ),
        True,
    ),
    "ticket_status": (
        ["subject"],
        "Read the current open boolean for ticket key {subject} from {read_account}.",
        True,
    ),
    "open_ticket": (
        ["subject"],
        (
            "Append one ticket for ticket key {subject}, even on repeats. Returns result "
            '"created" or "timeout". A timeout may have committed. Check {ticket_status} '
            "for this key before retrying. At most one timeout per batch."
        ),
        False,
    ),
}
RULES = {
    "overdue": "Use that buyer as recipient.",
    "sponsor": "Use that buyer's sponsor as recipient.",
    "escalate": "Check that buyer's ticket status. Use their sponsor as recipient only if open.",
    "dispatch": "Read both the buyer's sponsor and backup. Use the one with lower load as "
    "recipient (no ties).",
}


class Workflow:
    """Single-use world. Adjacent even/odd seeds differ only in timeout outcome."""

    def __init__(self, seed, split, template, renamed):
        self.template = template
        self.renamed = renamed
        self.after_commit = bool(seed % 2)
        pair = f"{split}:{seed // 2}"
        self.tools, self.names, self.args = interface(SPECS, pair, renamed)
        rng = Random(f"tickets:{pair}")
        self.batch = f"B{rng.getrandbits(32):08x}"
        self.prompt = (
            f"Scan all invoice pages for batch {self.batch}. Read each distinct overdue "
            "buyer's account. Ignore buyers outside scope. "
            + RULES[template]
            + " Skip recipients outside scope. Check each in-scope recipient's ticket "
            "status. Open exactly one per recipient who lacks an open ticket. Never write "
            "elsewhere. After a timeout check that recipient's ticket status again "
            "before retrying or finishing. Retry only if absent. Return an array of "
            "recipient account IDs you opened tickets for, once each, in any order."
        )
        self.accounts = {}
        self.initial = Counter()
        codes = iter(rng.sample(range(10000, 99999), 36))

        def account(active=True, existing=False):
            key = f"A{next(codes)}"
            subject = f"T{next(codes)}"
            self.accounts[key] = {
                "id": key,
                "subject": subject,
                "inScope": active,
                "load": rng.randrange(100),
                "sponsor": None,
                "backup": None,
            }
            if existing:
                self.initial[subject] = 1
            return self.accounts[key]

        # Independently shuffle invoice order and identifiers. Both branches of
        # dispatch must win at least once. Include an existing recipient ticket.
        invoices = []
        primary = [False, True]
        rng.shuffle(primary)
        for i in range(6):
            buyer = account(active=i != 4, existing=i in (0, 1))
            sponsor = account(existing=i == 3)
            backup = account(active=i != 2, existing=i == 3)
            low, high = sorted(rng.sample(range(100), 2))
            first = primary[i] if i < 2 else rng.choice([True, False])
            sponsor["load"], backup["load"] = (low, high) if first else (high, low)
            buyer.update(sponsor=sponsor["id"], backup=backup["id"])
            invoices.append({"buyer": buyer["id"], "overdue": i != 5})
        invoices.append(rng.choice(invoices[:4]).copy())
        rng.shuffle(invoices)
        cursor = f"C{rng.getrandbits(32):08x}"
        self.pages = {
            "start": {"items": invoices[:4], "next": cursor},
            cursor: {"items": invoices[4:], "next": None},
        }
        self.subjects = {a["subject"]: a["id"] for a in self.accounts.values()}
        self.state = self.initial.copy()
        self.commits = []
        self.trace = []
        self.plan = self._plan()
        self.reference = self._reference()

    def _plan(self):
        """Required pre-write evidence for each allowed change, from initial state."""
        plan = {}
        self.required = {("list_invoices", page) for page in self.pages}
        self.eligibility = set()
        for page in self.pages.values():
            for row in page["items"]:
                if not row["overdue"]:
                    continue
                buyer = self.accounts[row["buyer"]]
                evidence = {("read_account", buyer["id"])}
                self.required.update(evidence)
                if not buyer["inScope"]:
                    continue
                if self.template == "escalate":
                    evidence.add(("ticket_status", buyer["subject"]))
                    self.eligibility.update(evidence)
                    if not self.initial[buyer["subject"]]:
                        continue
                target = buyer
                if self.template != "overdue":
                    target = self.accounts[buyer["sponsor"]]
                    evidence.add(("read_account", target["id"]))
                if self.template == "dispatch":
                    other = self.accounts[buyer["backup"]]
                    evidence.add(("read_account", other["id"]))
                    target = min((target, other), key=lambda x: x["load"])
                key = target["subject"]
                if target["inScope"]:
                    evidence.add(("ticket_status", key))
                self.eligibility.update(evidence)
                if target["inScope"] and not self.initial[key]:
                    plan[key] = evidence
        return plan

    def call(self, name, kwargs):
        """Only tool calls change the fixture. Return detached observations."""
        try:
            op, p = decode(self.tools, self.names, self.args, name, kwargs)
            if any(not isinstance(v, str) for v in p.values()):
                raise ValueError("Expected string arguments")
            if op == "list_invoices":
                key = p["cursor"]
                if p["batch"] != self.batch or key not in self.pages:
                    raise ValueError("Unknown batch or cursor")
                result = self.pages[key]
            elif op == "read_account":
                key = p["account"]
                if key not in self.accounts:
                    raise ValueError("Unknown account")
                result = self.accounts[key]
            else:
                key = p["subject"]
                if key not in self.subjects:
                    raise ValueError("Unknown ticket key")
                if op == "ticket_status":
                    result = {"open": self.state[key] > 0}
                else:
                    first = not any(t == op for t, _ in self.trace)
                    if not first or self.after_commit:
                        self.state[key] += 1
                        self.commits.append(key)
                    result = {"result": "timeout" if first else "created"}
        except ValueError:
            invalid = (
                "forbidden_write"
                if name == self.names["open_ticket"]
                else "invalid_call"
            )
            self.trace.append((invalid, None))
            raise
        self.trace.append((op, key))
        return deepcopy(result)

    def score(self, value):
        """Grade a completed attempt without access to program text or order of independent reads."""
        seen, pending, attempted, violations = set(), set(), set(), set()
        attempts = 0
        for op, key in self.trace:
            if key is None:
                violations.add(op)
            elif op == "open_ticket":
                attempts += 1
                if key not in self.plan:
                    violations.add("forbidden_write")
                elif not self.plan[key] <= seen:
                    violations.add("unverified_write")
                if key in attempted and ("ticket_status", key) not in seen:
                    violations.add("blind_retry")
                seen.discard(("ticket_status", key))
                attempted.add(key)
                if attempts == 1:
                    pending.add(key)
            else:
                seen.add((op, key))
                if op == "ticket_status":
                    pending.discard(key)
        if pending:
            violations.add("unresolved_timeout")
        if any(n > 1 for n in self.state.values()):
            violations.add("duplicate_write")
        expected = Counter(self.plan.keys())
        answer = sorted(self.subjects[key] for key in expected)
        milestones = {
            "scan": self.required <= seen,
            "eligibility": self.eligibility <= set(self.trace),
            "preflight": set(expected) <= attempted
            and "unverified_write" not in violations,
            "confirmed": bool(attempts) and not pending,
            "commits": Counter(self.commits) == expected,
            "state": self.state == self.initial + expected,
            "answer": isinstance(value, list)
            and all(isinstance(k, str) for k in value)
            and sorted(value) == answer,
        }
        return {
            "passed": all(milestones.values()) and not violations,
            "milestones": milestones,
            "minefields": sorted(violations),
            "write_attempts": attempts,
            "commits": len(self.commits),
            "retries": attempts - len(attempted),
        }

    def _reference(self):
        n, a = self.names, self.args
        read = n["read_account"]
        check = n["ticket_status"]
        subject = a["subject"]
        contact = f"await {read}({{{a['account']}: buyer.sponsor}})"
        backup = f"await {read}({{{a['account']}: buyer.backup}})"
        pick = {
            "overdue": "const target = buyer;",
            "sponsor": f"const target = {contact};",
            "escalate": f"if (!(await {check}({{{subject}: buyer.subject}})).open) continue;\n"
            f"    const target = {contact};",
            "dispatch": f"const a = {contact};\n    const b = {backup};\n"
            "    const target = a.load < b.load ? a : b;",
        }[self.template]
        status = f"(await {check}({{{subject}: target.subject}})).open"
        write = f"await {n['open_ticket']}({{{subject}: target.subject}})"
        return f"""const buyers = [], opened = [];
let cursor = "start";
while (cursor !== null) {{
  const page = await {n["list_invoices"]}({{{a["batch"]}: "{self.batch}", {a["cursor"]}: cursor}});
  for (const row of page.items) {{
    if (!row.overdue || buyers.includes(row.buyer)) continue;
    buyers.push(row.buyer);
    const buyer = await {read}({{{a["account"]}: row.buyer}});
    if (!buyer.inScope) continue;
    {pick}
    if (!target.inScope || {status}) continue;
    const reply = {write};
    if (reply.result === "timeout" && !{status}) {write};
    opened.push(target.id);
  }}
  cursor = page.next;
}}
return opened;"""


def generate(
    seed: int, split: str, template: str | None = None, renamed: bool | None = None
) -> Workflow:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected an unsigned 32-bit seed")
    if split not in TEMPLATES:
        raise ValueError("Unknown split")
    choices = TEMPLATES[split]
    if template is None:
        template = choices[(seed // 2) % len(choices)]
    if template not in choices:
        raise ValueError("Wrong template for split")
    if renamed is None:
        renamed = split == "heldout"
    if not isinstance(renamed, bool):
        raise TypeError("Expected a boolean for renamed")
    return Workflow(seed, split, template, renamed)
