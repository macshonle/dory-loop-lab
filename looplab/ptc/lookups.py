"""Read-only, synthetic lookup tasks. Entities, documents and CWE tags are fictional.

The five public methods define a small backend interface. A store can implement
parse_select with a bounded triple index. No input is evaluated or sent off-host.
"""

import json
import re
from random import Random

from .workflows import decode, interface

SPECS = {
    "search_entity": (
        ["name"],
        "Find entities by label fragment {name}. Returns [{{qid,label,description}}].",
        True,
    ),
    "list_properties": (
        ["qid"],
        "List properties of entity {qid} as [{{pid,label}}].",
        True,
    ),
    "query_sparql": (
        ["query"],
        (
            "Read one property. Supply {query} in the form SELECT ?value WHERE "
            "{{ wd:Q123 wdt:P456 ?value . }} LIMIT 1. LIMIT is optional "
            "and ranges from 1 to 8. Returns [{{value}}]."
        ),
        True,
    ),
    "search_docs": (
        ["query", "source"],
        (
            "Find document chunks containing {query} in {source} ('manual'). "
            "Returns [{{id,source,title,text}}]. Check the exact title."
        ),
        True,
    ),
    "lookup_cwe": (
        ["id_or_keyword"],
        (
            "Find fictional rule records by CWE-style ID or keyword {id_or_keyword}. "
            "Returns [{{id,name,description}}]."
        ),
        True,
    ),
}
TOOLS = interface(SPECS, 0, False)[0]
TEMPLATES = {
    "train": ("entity_id", "hub_id", "manual_rule", "rule_name"),
    "heldout": ("two_hops", "manual_join", "graph_join"),
}
_SELECT = re.compile(
    r"SELECT\s+\?value\s+WHERE\s*\{\s*wd:(Q[1-9][0-9]{0,11})\s+"
    r"wdt:(P[1-9][0-9]{0,11})\s+\?value\s*\.?\s*\}(?:\s+LIMIT\s+([1-8]))?",
    re.ASCII,
)


def _text(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 256 or not value.strip():
        raise ValueError("Expected a nonempty string of up to 256 characters")
    return value.strip()


def parse_select(query):
    """Accept exactly one forward edge with explicit subject and predicate."""
    m = _SELECT.fullmatch(_text(query))
    if not m:
        raise ValueError("Unsupported lookup query")
    return m[1], m[2], int(m[3] or 8)


class Lookup:
    """Small seeded graph, manuals and rule index with competing search hits."""

    def __init__(self, seed=0):
        rng = Random(f"lookup:{seed}")
        self.label = f"Finch {rng.randrange(10000, 99999)}"
        self.site, self.hub, retired, museum = (
            f"Q{i}" for i in rng.sample(range(100000, 999999), 4)
        )
        self.route, self.guide, legacy = (
            f"P{i}" for i in rng.sample(range(1000, 9999), 3)
        )
        self.title = f"slot_map_{rng.randrange(10000, 99999)}"
        self.code, old_code = (
            f"CWE-9{i}" for i in rng.sample(range(100000, 999999), 2)
        )
        self.rule = f"Unpaired tray marker {rng.randrange(10000, 99999)}"
        self.entities = [
            (self.site, self.label, "observatory"),
            (museum, self.label, "museum"),
            (self.hub, f"Hub {self.hub}", "routing hub"),
            (retired, f"Hub {retired}", "retired hub"),
        ]
        self.edges = [
            (self.site, self.route, "routing hub", self.hub),
            (self.site, legacy, "former routing hub", retired),
            (museum, self.route, "routing hub", retired),
            (self.hub, self.guide, "manual title", self.title),
            (retired, self.guide, "manual title", "old_slot_map"),
        ]
        # Neither a fixed chunk ID nor the order of results identifies current text.
        active, draft, previous = (
            f"d{i}" for i in rng.sample(range(100000, 999999), 3)
        )
        self.docs = [
            (
                active,
                self.title,
                f"Match tray markers before sorting. Rule {self.code}",
            ),
            (
                draft,
                self.title + " (draft)",
                f"Check tray order before sorting. Rule {old_code}",
            ),
            (
                previous,
                "old_slot_map",
                f"Retired hub sorting procedure. Rule {old_code}",
            ),
        ]
        self.rules = [
            (self.code, self.rule, "A tray has no matching marker."),
            (
                old_code,
                "Outdated tray order",
                "A tray appears outside the legacy order.",
            ),
        ]
        self.distractors = [
            f"Archived directory. The museum named {self.label} routes to {retired}.",
            f"Old sorting bulletin. The retired hub uses old_slot_map and rule {old_code}.",
        ]
        for items in (self.entities, self.edges, self.docs, self.rules):
            rng.shuffle(items)

    def search_entity(self, name):
        term = _text(name).casefold()
        return [
            {"qid": q, "label": label, "description": desc}
            for q, label, desc in self.entities
            if term in label.casefold()
        ]

    def list_properties(self, qid):
        key = _text(qid)
        if not re.fullmatch(r"Q[1-9][0-9]{0,11}", key):
            raise ValueError("Invalid entity identifier")
        return [{"pid": p, "label": label} for q, p, label, _ in self.edges if q == key]

    def query_sparql(self, query):
        qid, pid, limit = parse_select(query)
        return [{"value": v} for q, p, _, v in self.edges if (q, p) == (qid, pid)][
            :limit
        ]

    def search_docs(self, query, source):
        term = _text(query).casefold()
        if _text(source) != "manual":
            raise ValueError("Unknown source")
        return [
            {"id": i, "source": "manual", "title": t, "text": s}
            for i, t, s in self.docs
            if term in f"{t} {s}".casefold()
        ]

    def lookup_cwe(self, id_or_keyword):
        term = _text(id_or_keyword).casefold()
        return [
            {"id": i, "name": n, "description": d}
            for i, n, d in self.rules
            if term in (i.casefold(), i[4:]) or term in f"{n} {d}".casefold()
        ]


class LookupTask:
    """Score answers and ordered evidence retrieval, allowing extra valid reads."""

    def __init__(self, seed, split, template, renamed):
        self.template = template
        self.tools, self.names, self.args = interface(SPECS, seed, renamed)
        self.backend = Lookup(f"{split}:{template}:{seed}")
        self.distractors = self.backend.distractors.copy()
        self.steps = []
        self.progress = 0
        self.minefields = []
        self._plan()

    def _plan(self):
        b = self.backend
        instructions = ["Use the live fictional catalog. Ignore archived notes."]
        lines = []

        def read(label, tool, required, *expressions):
            self.steps.append((label, tool, required))
            args = ", ".join(
                f"{self.args[p]}: {expr}"
                for p, expr in zip(SPECS[tool][0], expressions, strict=True)
            )
            return f"(await {self.names[tool]}({{{args}}}))"

        def edge(var, key, pid, prop, target):
            instructions.append(f'Discover and follow its "{prop}" property.')
            props = read(target + "_property", "list_properties", (key,), var)
            lines.append(
                f'const {target}Pid = {props}.find(x => x.label === "{prop}").pid;'
            )
            q = f'"SELECT ?value WHERE {{ wd:" + {var} + " wdt:" + {target}Pid + " ?value . }}"'
            result = read(target, "query_sparql", (key, pid), q)
            lines.append(f"const {target} = {result}[0].value;")

        t = self.template
        if t in ("entity_id", "hub_id", "two_hops", "graph_join"):
            instructions.append(f'Find the observatory named "{b.label}".')
            hits = read("entity", "search_entity", (b.label,), json.dumps(b.label))
            lines.append(
                f'const site = {hits}.find(x => x.description === "observatory").qid;'
            )
            expression, self.expected = "site", b.site
        if t in ("hub_id", "two_hops", "graph_join"):
            edge("site", b.site, b.route, "routing hub", "hub")
            expression, self.expected = "hub", b.hub
        if t in ("two_hops", "graph_join"):
            edge("hub", b.hub, b.guide, "manual title", "title")
            expression, self.expected = "title", b.title
        if t in ("manual_rule", "manual_join"):
            instructions.append(f'The manual title is "{b.title}".')
            lines.append(f"const title = {json.dumps(b.title)};")
        if t in ("manual_rule", "manual_join", "graph_join"):
            instructions.append(
                'Search "manual" by exact title. Read the rule ID at the end of the matching text.'
            )
            docs = read(
                "manual", "search_docs", (b.title, "manual"), "title", '"manual"'
            )
            lines.append(
                f'const code = {docs}.find(x => x.title === title).text.split("Rule ")[1];'
            )
            expression, self.expected = "code", b.code
        if t == "rule_name":
            instructions.append(f"The rule ID is {b.code}.")
            lines.append(f"const code = {json.dumps(b.code)};")
        if t in ("rule_name", "manual_join", "graph_join"):
            instructions.append("Look up the rule by ID.")
            rules = read("rule", "lookup_cwe", (b.code,), "code")
            expression, self.expected = f"{rules}[0].name", b.rule
        target = {
            "entity_id": "observatory QID",
            "hub_id": "hub QID",
            "two_hops": "manual title",
            "manual_rule": "rule ID",
        }.get(t, "rule name")
        instructions.append(f"Return only the {target} as a string.")
        self.prompt = " ".join(instructions)
        self.reference = "\n".join([*lines, f"return {expression};"])

    def call(self, name, kwargs):
        try:
            op, data = decode(self.tools, self.names, self.args, name, kwargs)
            result = getattr(self.backend, op)(**data)
        except ValueError:
            self.minefields.append("invalid_request")
            raise
        values = tuple(data[p].strip() for p in SPECS[op][0])
        if op == "query_sparql":
            values = parse_select(data["query"])[:2]
        if result and self.progress < len(self.steps):
            _, tool, required = self.steps[self.progress]
            if tool == op and all(
                a.casefold() == b.casefold()
                for a, b in zip(values, required, strict=True)
            ):
                self.progress += 1
        return result

    def score(self, value):
        milestones = {step[0]: i < self.progress for i, step in enumerate(self.steps)}
        milestones["answer"] = value == self.expected
        return {
            "passed": all(milestones.values()) and not self.minefields,
            "milestones": milestones,
            "minefields": self.minefields.copy(),
        }


def generate(seed, split, template=None, renamed=None):
    if split not in TEMPLATES:
        raise ValueError("Unknown lookup split")
    if template is None:
        template = Random(f"lookup-template:{seed}").choice(TEMPLATES[split])
    if template not in TEMPLATES[split]:
        raise ValueError("Template does not belong to this split")
    if renamed is None:
        renamed = split == "heldout"
    return LookupTask(seed, split, template, renamed)
