"""Disjoint three-record SQLite views of the pinned training sources.

Each task exposes a target and two related documents or facts. Only those
rows ever enter the tool backend. The source connection closes before any
guest code runs. Keep the store's LICENSES.md with generated corpora.
"""

import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from ..store import index as store
from .lookups import parse_select
from .pack_audit import Exclusions
from .sandbox import compact
from .traces import prompt
from .workflows import decode, interface


@dataclass(frozen=True)
class _Record:
    group: str
    ids: tuple
    title: str
    answer: str
    row: tuple
    context: dict


def _entities(db):
    # Recheck single-valuedness before subsetting. A label or value absent
    # from this view cannot make an ambiguous source edge look unique.
    query = """
        SELECT e.qid,s.label,e.pid,p.label,e.object,t.label FROM edge e
        JOIN entity s ON s.qid=e.qid JOIN entity t ON t.qid=e.object
        JOIN property p ON p.pid=e.pid
        WHERE e.origin='wikidata' AND s.origin='wikidata' AND t.origin='wikidata'
          AND length(s.label) BETWEEN 5 AND 35 AND length(t.label) BETWEEN 5 AND 35
          AND length(p.label) <= 30 AND e.qid <> e.object
          AND (SELECT count(*) FROM edge x WHERE x.qid=e.qid AND x.pid=e.pid)=1
          AND s.label IN (SELECT label FROM entity GROUP BY label HAVING count(*)=1)
        ORDER BY e.qid,e.pid,e.object
    """
    for q, s, p, relation, obj, label in db.execute(query):
        if label.casefold() in s.casefold() or not re.search(r"[^\W_]", s):
            continue
        chunk = {"subject": s, "relation": relation, "object": label}
        yield _Record(p, (q, obj), s, label, (q, s, p, relation, obj, label, {}), chunk)


def _documents(db, kind):
    source = "python" if kind == "docs" else "cwe"
    query = """
        SELECT id,title,body,meta FROM document d
        WHERE source=? AND length(body) BETWEEN 24 AND 280 AND length(title)<=100
          AND (SELECT count(*) FROM document x WHERE x.source=d.source
               AND x.title=d.title COLLATE NOCASE)=1
        ORDER BY id
    """
    for key, title, body, raw in db.execute(query, (source,)):
        meta = json.loads(raw)
        if re.search(r"\b(?:CWE[- ]?\d+|Q\d+|py:Doc/)", body, re.IGNORECASE):
            continue
        if source == "python":
            answer = meta["signature"]
            group = meta["module"]
            if not group or "." not in title or "(" not in answer or len(answer) > 95:
                continue
        else:
            if meta["status"] == "Deprecated":
                continue
            group = next(iter(meta["parents"]), meta["abstraction"])
            answer = title
            # lookup_cwe returns no parent links. Omit them from the index
            # as well so a different public read cannot expose other IDs.
            meta = {}
        chunk = {"id": key, "title": title, "text": body[:150]}
        yield _Record(
            group, (key,), title, answer, (key, source, title, body, meta), chunk
        )


def _rank(key):
    return sha256(compact(key).encode()).digest()


def _bundles(records, guard):
    groups = defaultdict(list)
    for item in records:
        text = compact(item.row)
        if "<|" in text or "<think>" in text or "</think>" in text:
            continue
        try:
            guard.check_text(text)
            guard.check_text(compact(item.context))
        except ValueError:
            continue
        groups[item.group].append(item)

    # Keep a source in at most one bundle, even as an object or distractor.
    used = set()
    labels = set()
    result = []
    for group in sorted(groups, key=_rank):
        pending = []
        for record in sorted(groups[group], key=lambda r: _rank(r.ids)):
            terms = {record.title.casefold(), record.answer.casefold()}
            if labels & terms or not used.isdisjoint(record.ids):
                continue
            if any(
                t in compact(other.context).casefold()
                for other in pending
                for t in terms
            ):
                continue
            if any(
                other.answer.casefold() in compact(record.context).casefold()
                for other in pending
            ):
                continue
            pending.append(record)
            used.update(record.ids)
            labels.update(terms)
            if len(pending) == 3:
                result.append(tuple(pending))
                pending = []
    return sorted(result, key=lambda bundle: _rank(bundle[0].ids))


class StorePool:
    def __init__(self, root: Path, *, exclusions=None):
        self.guard = Exclusions(root) if exclusions is None else exclusions
        self._rows = {}
        with closing(store.connect(root / "store.sqlite")) as db:
            for kind in ("entity", "docs", "cwe"):
                data = _entities(db) if kind == "entity" else _documents(db, kind)
                groups = _bundles(data, self.guard)
                self._rows[kind, "train"] = [g for i, g in enumerate(groups) if i % 8]
                self._rows[kind, "valid"] = groups[::8]

    def size(self, kind, split):
        return len(self._rows[kind, split])

    def task(self, kind, split, index, seed, renamed):
        if (
            (kind, split) not in self._rows
            or type(index) is not int
            or not 0 <= index < self.size(kind, split)
            or type(seed) is not int
            or not 0 <= seed < 2**32
            or type(renamed) is not bool
        ):
            raise ValueError("Invalid store task or exhausted split")
        group = self._rows[kind, split][index]
        task = _Task(kind, group, seed, renamed, self.guard)
        self.guard.check_text(prompt(task) + task.reference)
        return task


class _Task:
    def __init__(self, kind, group, seed, renamed, guard):
        self.guard = guard
        self._kind = kind
        self._rows = [r.row for r in group]
        target = group[0]
        self.subject = target.ids[0]
        self.sources = [key for r in group for key in r.ids]
        self.distractors = [r.context.copy() for r in group[1:]]
        self._expected = target.answer
        self._progress = 0
        self._errors = set()
        self.tools, self.names, self.args = interface(store.STORE_SPECS, seed, renamed)
        n, a = self.names, self.args
        title = compact(target.title)
        if kind == "entity":
            q, s, p, r, o, _, _ = target.row
            self.prompt = (
                f"Find the {r} of {s} in the catalog. Return only the exact label."
            )
            self.reference = f"""const subject = {title};
const node = (await {n["search_entity"]}({{{a["name"]}:subject}})).find(e=>e.label===subject);
const prop = (await {n["list_properties"]}({{{a["qid"]}:node.qid}})).find(e=>e.label==={compact(r)});
const query = "SELECT ?value WHERE {{ wd:"+node.qid+" wdt:"+prop.pid+" ?value . }} LIMIT 2";
return (await {n["query_sparql"]}({{{a["query"]}:query}}))[0].label;"""
            self._steps = [
                ("search_entity", {"name": s}, "qid", q),
                ("list_properties", {"qid": q}, "pid", p),
                ("query_sparql", (q, p), "value", o),
            ]
        elif kind == "docs":
            self.prompt = f"Find the Python documentation for {target.title}. Return only its metadata signature string."
            self.reference = f"""const title = {title};
const rows = await {n["search_docs"]}({{{a["query"]}:title,{a["source"]}:"python"}});
return rows.find(r=>r.title===title).metadata.signature;"""
            self._steps = [
                (
                    "search_docs",
                    {"query": target.title, "source": "python"},
                    "id",
                    self.subject,
                )
            ]
        else:
            self.prompt = f"Look up {self.subject} in the CWE catalog. Return only its exact name."
            self.reference = f"""const key = {compact(self.subject)};
const rows = await {n["lookup_cwe"]}({{{a["id_or_keyword"]}:key}});
return rows.find(r=>r.id===key).name;"""
            self._steps = [
                ("lookup_cwe", {"id_or_keyword": self.subject}, "id", self.subject)
            ]

    def call(self, name, kwargs):
        try:
            op, args = decode(self.tools, self.names, self.args, name, kwargs)
            with closing(sqlite3.connect(":memory:")) as db:
                store.initialize(db)
                if self._kind == "entity":
                    store.insert_graph(db, self._rows, "wikidata")
                else:
                    store.sync_docs(db, self._rows, self._rows[0][1], {})
                result = store.Store(db).call(op, args)
            self.guard.check_text(compact(result))
        except (TypeError, KeyError, ValueError):
            self._errors.add("invalid_request")
            raise ValueError("Invalid tool request") from None
        if self._progress < len(self._steps):
            action, required, field, value = self._steps[self._progress]
            observed = parse_select(args["query"])[:2] if op == "query_sparql" else args
            if (
                op == action
                and observed == required
                and any(r[field] == value for r in result)
            ):
                self._progress += 1
        return result

    def score(self, value):
        steps = {step[0]: i < self._progress for i, step in enumerate(self._steps)}
        steps["answer"] = value == self._expected
        return {
            "milestones": steps,
            "minefields": sorted(self._errors),
            "passed": all(steps.values()) and not self._errors,
        }
