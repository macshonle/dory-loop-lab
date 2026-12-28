"""Preselect blind five-way questions, then change facts in a separate SQLite copy."""

import json
from collections import defaultdict
from random import Random

from ..ptc.sandbox import compact
from .index import Store

LETTERS = "ABCDE"
SEED = 421


def read_edge(store, name, relation):
    """Link by visible names only. No access to evaluation metadata or gold IDs."""
    nodes = [n for n in store.search_entity(name) if n["label"] == name]
    if len(nodes) != 1:
        raise ValueError("Ambiguous subject")
    qid = nodes[0]["qid"]
    properties = [r for r in store.list_properties(qid) if r["label"] == relation]
    if len(properties) != 1:
        raise ValueError("Ambiguous property")
    pid = properties[0]["pid"]
    hits = store.query_sparql(
        f"SELECT ?value WHERE {{ wd:{qid} wdt:{pid} ?value . }} LIMIT 2"
    )
    if len(hits) != 1:
        raise ValueError("Ambiguous object")
    return hits[0]


def select(db, tail_count=20, recent_count=24):
    rng = Random(SEED)
    store = Store(db)
    groups = defaultdict(list)
    pools = defaultdict(dict)
    for origin, q, p, o, name, relation, label in (
        db.execute("""
        SELECT e.origin,e.qid,e.pid,object,s.label,r.label,t.label FROM edge e
        JOIN entity s ON s.qid=e.qid JOIN property r ON r.pid=e.pid
        JOIN entity t ON t.qid=e.object
        WHERE e.origin IN ('popqa_tail','post_cutoff') ORDER BY e.qid,e.pid,e.object""")
    ):
        groups[origin].append((q, p, o, name, relation))
        pools[origin, p].setdefault(label.casefold(), o)
    used = set()
    for origin, count in (
        ("popqa_tail", tail_count * 2),
        ("post_cutoff", recent_count),
    ):
        cases = groups[origin]
        rng.shuffle(cases)
        # Counterbalance both correct letters and the transitions in the edited world.
        changes = [(a, b) for a in LETTERS for b in LETTERS if a != b]
        rng.shuffle(changes)
        targets = list(LETTERS) * (count // 5 + 1)
        targets = targets[:count]
        rng.shuffle(targets)
        i = 0
        for q, p, o, name, relation in cases:
            if i == count:
                break
            pool = pools[origin, p]
            if q in used or o not in pool.values() or len(pool) < 5:
                continue
            try:
                hit = read_edge(store, name, relation)
            except ValueError:
                continue
            if (
                hit["label"].casefold() in name.casefold()
                or name.casefold() in hit["label"].casefold()
            ):
                continue
            if hit["value"] != o:
                raise ValueError("Failed unambiguous linking")
            split = origin
            orig, flip = targets[i], None
            if origin == "popqa_tail":
                if i >= tail_count:
                    split = "counterfactual"
                    orig, flip = changes[(i - tail_count) % len(changes)]
                else:
                    orig = LETTERS[i % 5]
            foils = iter(rng.sample([v for v in pool.values() if v != o], 4))
            options = {c: (o if c == orig else next(foils)) for c in LETTERS}
            db.execute(
                "INSERT INTO panel VALUES(?,?,?,?,?,?)",
                (split, q, p, compact(options), orig, flip),
            )
            used.add(q)
            i += 1
        if i != count:
            raise ValueError(
                f"Insufficient {origin} cases with four foils ({i}/{count})"
            )


def edit(db):
    """Run in a transaction on a separate copy. Reject missing/stale baseline rows."""
    count = 0
    for q, p, options, gold, changed in db.execute(
        "SELECT qid,pid,options,gold,edited FROM panel WHERE split='counterfactual' ORDER BY qid,pid"
    ):
        opts = json.loads(options)
        if (
            changed == gold
            or db.execute(
                "UPDATE edge SET object=?,origin='counterfactual',meta=? WHERE qid=? AND pid=? AND object=? AND origin='popqa_tail'",
                (
                    opts[changed],
                    compact({"synthetic": True, "replaces": opts[gold]}),
                    q,
                    p,
                    opts[gold],
                ),
            ).rowcount
            != 1
        ):
            raise ValueError("Mismatched baseline or repeated edit")
        count += 1
    if not count:
        raise ValueError("No edits")
    return count


def examples(db, alternate):
    """Read both databases independently and verify the intervention and controls."""
    stores = [Store(db), Store(alternate)]
    labels = dict(db.execute("SELECT qid,label FROM entity"))
    for split, q, p, name, relation, choices, gold, edited in db.execute("""
            SELECT split,qid,pid,e.label,r.label,options,gold,edited FROM panel
            JOIN entity e USING(qid) JOIN property r USING(pid) ORDER BY split,qid,pid"""):
        choices = json.loads(choices)
        options = {k: labels[v] for k, v in choices.items()}
        hits = [read_edge(s, name, relation) for s in stores]
        for hit, key in zip(hits, [gold, edited or gold], strict=True):
            if hit != {"value": choices[key], "label": options[key]}:
                raise ValueError("Stale evidence, changed control, or wrong edit")
        yield {
            "split": split,
            "qid": q,
            "pid": p,
            "name": name,
            "relation": relation,
            "options": options,
            "gold": gold,
            "edited": edited,
            "original_text": hits[0]["label"],
            "edited_text": hits[1]["label"],
        }
