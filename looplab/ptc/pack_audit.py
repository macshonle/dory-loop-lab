"""Exact exclusion checks over the final JSON rows, including tool receipts."""

import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from ..store import build, index
from . import logic_panel, lookups, workflows
from .affordance_stats import PANEL
from .baseline import fixtures
from .pipeline import Pipeline
from .planner import Planner
from .sandbox import compact

SEEDS = {"train": range(200_000, 300_000), "valid": range(500_000, 600_000)}
FAMILIES = frozenset(("entity", "docs", "cwe", "reach", "join", *PANEL))
STORE_DIGEST = "7d6d20597b975b38f19a6c0527fde7430e7d4b124d1a29f95f4feb87cd7e2aaf"
_WORD = re.compile(r"[^\W_]+")
_ESCAPE = re.compile(
    r"\\(?:u\{([0-9a-fA-F]{1,6})\}|u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2})|[nrtbf])"
)


def _unescape(match):
    hexcode = next((g for g in match.groups() if g), None)
    if hexcode is None:
        return " "
    if int(hexcode, 16) > 0x10FFFF:
        raise ValueError("Invalid escaped character")
    return chr(int(hexcode, 16))


def _words(text):
    if "\\" in text:
        text = _ESCAPE.sub(_unescape, text)
    if not text.isascii():
        text = "".join(
            c
            for c in unicodedata.normalize("NFKD", text)
            if unicodedata.category(c) not in ("Mn", "Cf")
        )
    return _WORD.findall(text.casefold())


def _store_terms(root):
    # build.check checks digests, panel sizes, every displayed answer and
    # the intervention against the second database before we collect terms.
    if build.check(root)["logical_sha256"] != STORE_DIGEST:
        raise ValueError("Expected the original store-v1 evaluation panel")
    groups = defaultdict(set)
    with closing(index.connect(root / "store.sqlite")) as db:
        labels = dict(db.execute("SELECT qid,label FROM entity"))
        for qid, opts in db.execute("SELECT qid,options FROM panel"):
            options = json.loads(opts)
            if set(options) != set("ABCDE") or len(set(options.values())) != 5:
                raise ValueError("Invalid evaluation options")
            groups["subjects"].add(qid)
            groups["subject_labels"].add(labels[qid])
            # Both the original and edited values belong to this option set.
            groups["options"].update(options.values())
            groups["option_labels"].update(labels[v] for v in options.values())
        for qid, pid, obj, origin, meta in db.execute(
            "SELECT qid,pid,object,origin,meta FROM edge WHERE origin IN ('popqa_tail','post_cutoff')"
        ):
            groups["reserved_qids"].update((qid, obj))
            if origin == "post_cutoff":
                info = json.loads(meta)
                groups["usgs"].update(
                    (
                        pid,
                        info["event_id"],
                        info["timestamp"],
                        info["issued"],
                        info["sha256"],
                    )
                )
                groups["usgs"].add(info["timestamp"][:19].replace("T", " "))
                groups["usgs"].add(info["timestamp"][:19])
    if len(groups["subjects"]) != 64 or not groups["usgs"]:
        raise ValueError("Incomplete reference store")
    return groups


def _fixture_terms():
    terms = defaultdict(set)
    terms["templates"].update(lookups.TEMPLATES["heldout"])
    terms["templates"].update(workflows.TEMPLATES["heldout"])
    terms["workflow_rules"].update(
        workflows.RULES[t] for t in workflows.TEMPLATES["heldout"]
    )
    terms["workflow_rules"].update(
        ("buyer.backup", "a.load < b.load", "subject: buyer.subject")
    )
    for identity, task in fixtures():
        seed = identity["seed"]
        terms["ptc_seeds"].add(str(seed))
        terms["ptc_aliases"].update(task.names.values() if identity["renamed"] else ())
        terms["ptc_aliases"].update(task.args.values() if identity["renamed"] else ())
        if identity["family"] == "workflow":
            terms["workflow_vm_seeds"].add(str(seed // 2))
            terms["workflow_batches"].add(task.batch)
        else:
            b = task.backend
            terms["lookup_worlds"].update((b.title, b.label, b.rule))
            for rows in (b.docs, b.entities, b.rules):
                terms["lookup_worlds"].update(row[0] for row in rows)
    # Reserve the full planner/pipeline seed selection range, including
    # candidates skipped while balancing room and ordinal in the first panel.
    calendars = set(range(900, 934)) | set(PANEL["planner"])
    workspaces = calendars | set(PANEL["pipeline"]) | set(PANEL["partial"])
    terms["hateoas_seeds"].update(map(str, workspaces))
    for seed in calendars:
        terms["planner_slots"].update(Planner(seed, "flat")._slots)
    for seed in workspaces:
        p = Pipeline(seed, "flat")
        terms["pipeline_refs"].update(
            p._ref(k) for k in ("project", "source", "manifest", "check")
        )
        terms["pipeline_refs"].update((p._ref("receipt", 1), p._ref("check", 1)))
    for case in logic_panel.cases():
        terms["logic_worlds"].add(case["id"])
        terms["logic_seeds"].add(str(int(case["id"].rsplit("-", 1)[1])))
        for a, b in case["dep"] + case["owner"]:
            terms["logic_words"].update((a, b))
    terms["logic_demo"].update(("Oak", "Lake", "Pine", "logic-panel-v1"))
    if len(terms["logic_words"]) != 2400 or len(terms["logic_worlds"]) != 80:
        raise ValueError("Incomplete evaluation vocabulary")
    return terms


class Exclusions:
    """Reject known evaluation identifiers or text in any serialized field."""

    def __init__(self, root: Path):
        terms = {**_store_terms(root), **_fixture_terms()}
        self._index = defaultdict(list)
        self._seeds = set()
        self._summary = {}
        for group, values in sorted(terms.items()):
            if not values:
                raise ValueError("Empty exclusion group")
            self._summary[group] = {
                "count": len(values),
                "sha256": hashlib.sha256(compact(sorted(values)).encode()).hexdigest(),
            }
            if group.endswith("_seeds"):
                self._seeds.update(map(int, values))
                continue
            for value in sorted(values):
                first, *rest = _words(value)
                self._index[first].append((rest, group))

    def summary(self):
        return {k: dict(v) for k, v in self._summary.items()}

    def check_text(self, text):
        """Screen candidates cheaply. Repeat on complete serialized records."""
        if not isinstance(text, str):
            raise ValueError("Expected text")  # noqa: TRY004 - consistent audit failures
        words = _words(text)
        for i, word in enumerate(words):
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if (
                word.endswith(("seed", "seeds"))
                and nxt.isdecimal()
                and int(nxt) in self._seeds
            ):
                raise ValueError("Evaluation seed in text")
            if (
                word in ("q", "p")
                and nxt.isdecimal()
                and word + nxt.lstrip("0") in self._index
            ):
                raise ValueError("Evaluation identifier")
            if (
                word.startswith(("q0", "p0"))
                and word[0] + word[1:].lstrip("0") in self._index
            ):
                raise ValueError("Evaluation identifier")
            for tail, group in self._index.get(word, ()):
                if words[i + 1 : i + 1 + len(tail)] == tail:
                    raise ValueError(f"Evaluation overlap in {group}")

    def _walk(self, item):
        if isinstance(item, str):
            self.check_text(item)
        elif isinstance(item, dict):
            for key, value in item.items():
                self.check_text(key)
                if key.casefold().endswith(("seed", "seeds")):
                    for n in value if isinstance(value, list) else [value]:
                        if type(n) is not int or n in self._seeds:
                            raise ValueError("Invalid or historical seed")
                self._walk(value)
        elif isinstance(item, list):
            for child in item:
                self._walk(child)
        elif (
            item is not None
            and type(item) not in (int, bool)
            and (type(item) is not float or not math.isfinite(item))
        ):
            raise ValueError("Invalid JSON value")

    def check(self, row):
        if not isinstance(row, dict):
            raise ValueError("Expected a serialized record")  # noqa: TRY004 - consistent audit failures
        split, family, template = (row.get(k) for k in ("split", "family", "template"))
        if (
            not isinstance(split, str)
            or split not in SEEDS
            or type(row.get("seed")) is not int
            or row["seed"] not in SEEDS[split]
        ):
            raise ValueError("Unknown split or out-of-range seed")
        if not isinstance(family, str) or not (
            (family in FAMILIES and family == template)
            or (family == "workflow" and template in workflows.TEMPLATES["train"])
        ):
            raise ValueError("Reserved or unknown template")
        if not all(
            isinstance(row.get(k), str) and row[k].strip() for k in ("subject", "text")
        ):
            raise ValueError("Missing subject or transcript")
        if not all(
            isinstance(row.get(k), list) for k in ("sources", "events", "segments")
        ) or not all(isinstance(s, str) and s.strip() for s in row["sources"]):
            raise ValueError("Invalid record metadata")
        self._walk(row)
        for span in row["segments"]:
            if not isinstance(span, dict) or not (
                type(span.get("start")) is type(span.get("end")) is int
                and 0 <= span["start"] < span["end"] <= len(row["text"])
            ):
                raise ValueError("Invalid segment bounds")
            # Check both the joined transcript and the individual source pieces.
            self.check_text(row["text"][span["start"] : span["end"]])
