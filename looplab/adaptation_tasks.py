"""Deterministic, balanced record tasks for the first frozen-attention transfer pilot.

Only the prompt is given at test time. Labels are intentionally absent from the
prompt. Keep this development generator separate from future confirmation tasks.
"""

import hashlib
import json
import random
from collections import Counter

TASKS = ("field", "threshold", "order", "filter")
LABELS = "ABCD"
COLORS = ("blue", "green", "red", "white")
NAMES = ("fox", "cat", "dog", "owl", "bear", "lion", "wolf", "fish")
PLACES = ("east", "west", "north", "south", "hill", "lake", "park", "port")
BUDGETS = (0, 1, 4, 16, 64)


def label(task, fields):
    """Reference interpreter. Classes are zero-based letter indices."""
    if task == "field":
        return (2, 0, 3, 1)[COLORS.index(fields[1])]
    if task == "threshold":
        return (fields[0] - 10) // 22
    if task == "order":
        return fields.index(sorted(fields)[-2])
    if task == "filter":
        return {(1, 0): 0, (0, 0): 1, (1, 1): 2, (0, 1): 3}[fields[:2]]
    raise ValueError(task)


def prompt(task, fields):
    if task == "field":
        record = "Animal={} Color={} Site={}".format(*fields)
    elif task == "threshold":
        record = "Weight={} kg".format(*fields)
    elif task == "order":
        record = "A={} B={} C={} D={}".format(*fields)
    elif task == "filter":
        record = "Active={} Verified={} Ticket={}".format(*fields)
    else:
        raise ValueError(task)
    return "Code the record as A, B, C or D.\n" + record + "\nCode:"


def records(task):
    """Return 64 support and 24 query rows. Prefixes of length 4*n are balanced."""
    rng = random.Random(63017 + 1009 * TASKS.index(task))
    pools = [[] for _ in LABELS]

    def add(fields):
        pools[label(task, fields)].append(fields)

    if task == "field":
        for color in COLORS:
            for animal in NAMES:
                for place in PLACES:
                    add((animal, color, place))
    elif task == "threshold":
        for mass in range(10, 98):
            add((mass,))
    elif task == "order":
        unique = set()
        while min(map(len, pools)) < 32:
            fields = tuple(rng.sample(range(10, 100), 4))
            if fields not in unique:
                add(fields)
                unique.add(fields)
    else:
        tickets = rng.sample(range(100, 1000), 88)
        for active in (0, 1):
            for verified in (0, 1):
                for _ in range(22):
                    add((active, verified, tickets.pop()))
    for candidates in pools:
        rng.shuffle(candidates)
    rows = []
    for _ in range(22):
        block = [candidates.pop() for candidates in pools]
        rng.shuffle(block)
        rows.extend((prompt(task, f), label(task, f)) for f in block)
    assert len({p for p, _ in rows}) == len(rows) == 88
    for part in (rows[:4], rows[:16], rows[:64], rows[64:]):
        assert Counter(k for _, k in part) == {k: len(part) // 4 for k in range(4)}
    return rows[:64], rows[64:]


def tokenize(task, tokenizer):
    """Encode BOS + the entire record. Answers follow the colon with one space."""
    choices = [tokenizer.encode(" " + k, add_special_tokens=False).ids for k in LABELS]
    assert all(len(t) == 1 for t in choices)
    ids = [t[0] for t in choices]
    assert len(set(ids)) == 4
    support, query = records(task)
    rows = []
    for p, k in support + query:
        x = tokenizer.encode(p, add_special_tokens=False).ids
        full = tokenizer.encode(p + " " + LABELS[k], add_special_tokens=False).ids
        assert full == x + [ids[k]]
        rows.append(([1, *x], k))
    assert len({tuple(x) for x, _ in rows}) == len(rows)
    digest = hashlib.sha256(
        json.dumps([ids, rows], separators=(",", ":")).encode()
    ).hexdigest()
    return rows[:64], rows[64:], ids, digest
