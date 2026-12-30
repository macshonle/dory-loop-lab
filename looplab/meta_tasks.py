"""Balanced, disjoint record episodes for the Dory adaptation experiments."""

import hashlib
import json
import random
from itertools import permutations

from .adaptation_tasks import LABELS, TASKS, prompt

META_TASKS = ("repeat", "remainder", "maximum", "count")
COLORS = ("orange", "yellow", "black", "gray")
ANIMALS = ("fox", "cat", "dog", "bird", "horse", "lion", "fish", "rabbit")
SYMBOLS = ("red", "blue", "gold", "green")


def _index(n):
    if type(n) is not int or n < 0:
        raise ValueError("Episode indices must be nonnegative integers")


def codebook(task, seed):
    """Permute latent classes independently of records, cycling after 22–23 rules."""
    _index(seed)
    family = (TASKS + META_TASKS).index(task)
    exclude = {(0, 1, 2, 3)}
    if task == "filter":
        exclude.add((1, 3, 0, 2))  # Previous pilot in lexicographic flag order.
    if task == "field":
        exclude.add((2, 0, 3, 1))
    options = [p for p in permutations(range(4)) if p not in exclude]
    random.Random(736133 + family).shuffle(options)
    return options[seed % len(options)]


def _episode(pools, task, seed, rng, blocks, ntrain):
    book = codebook(task, seed)
    rows = []
    for pool in pools:
        rng.shuffle(pool)
    for _ in range(blocks):
        block = [(pool.pop(), book[k]) for k, pool in enumerate(pools)]
        rng.shuffle(block)
        rows.extend(block)
    assert len({p for p, _ in rows}) == 4 * blocks
    return rows[:ntrain], rows[ntrain:]


def _ranks(rng, base, rank, n):
    """Build n distinct four-tuples per possible position of a given rank."""
    for pos in range(4):
        used = set()
        while len(used) < n:
            values = sorted(rng.sample(range(base, base + 100), 4))
            chosen = values.pop(rank)
            rng.shuffle(values)
            values.insert(pos, chosen)
            row = tuple(values)
            if row not in used:
                used.add(row)
                yield pos, row


def records(task, seed):
    """64 support and 24 query records for one evaluation task."""
    _index(seed)
    rng = random.Random(900100 + 4 * seed + TASKS.index(task))
    pools = [[] for _ in LABELS]
    base = 100 * (seed + 1)
    if task == "field":
        for k, color in enumerate(COLORS):
            for animal in ANIMALS:
                for site in range(10 * (seed + 1), 10 * (seed + 1) + 8):
                    pools[k].append(prompt(task, (animal, color, site)))
    elif task == "threshold":
        for offset in range(100):
            pools[offset // 25].append(prompt(task, (base + offset,)))
    elif task == "order":
        for k, row in _ranks(rng, base, 1, 22):
            pools[k].append(prompt(task, row))
    else:
        tickets = rng.sample(range(900 + base, 1000 + base), 88)
        for k in range(4):
            for _ in range(22):
                pools[k].append(prompt(task, (*divmod(k, 2), tickets.pop())))
    return _episode(pools, task, seed, rng, 22, 64)


def meta_records(i):
    """8 support and 8 query records, rotating four separate training templates."""
    _index(i)
    seed, family = divmod(i, len(META_TASKS))
    task = META_TASKS[family]
    rng = random.Random(600400 + i)
    pools = [[] for _ in LABELS]
    base = 100 * (seed + 1)

    def add(k, body):
        pools[k].append("Code the record as A, B, C or D.\n" + body + "\nCode:")

    if task == "repeat":
        for k, symbol in enumerate(SYMBOLS):
            for other in SYMBOLS:
                if symbol == other:
                    continue
                for j in range(3):
                    fields = [symbol, symbol]
                    fields.insert(j, other)
                    add(k, "Set={} X={} Y={} Z={}".format(seed, *fields))
    elif task == "remainder":
        for number in range(base, base + 100):
            add(number % 4, f"Number={number}")
    elif task == "maximum":
        for k, row in _ranks(rng, base, -1, 4):
            add(k, "W={} X={} Y={} Z={}".format(*row))
    else:
        tickets = rng.sample(range(base, base + 100), 16)
        for k in range(4):
            for _ in range(4):
                flags = [1] * k + [0] * (3 - k)
                rng.shuffle(flags)
                add(k, "X={} Y={} Z={} ID={}".format(*flags, tickets.pop()))
    return _episode(pools, task, seed, rng, 4, 8)


def tokenize(splits, tokenizer):
    """Return BOS-prefixed inputs, answer IDs and the original pilot's digest."""
    support, query = splits
    choices = [tokenizer.encode(" " + k, add_special_tokens=False).ids for k in LABELS]
    if any(len(c) != 1 for c in choices) or len({c[0] for c in choices}) != 4:
        raise ValueError("Expected four distinct single-token answers")
    ids = [c[0] for c in choices]
    rows = []
    for text, label in support + query:
        x = tokenizer.encode(text, add_special_tokens=False).ids
        full = tokenizer.encode(
            text + " " + LABELS[label], add_special_tokens=False
        ).ids
        if full != x + [ids[label]]:
            raise ValueError("Answer changed the prompt encoding")
        rows.append(([1, *x], label))
    if len({tuple(x) for x, _ in rows}) != len(rows):
        raise ValueError("Repeated token sequence in episode")
    digest = hashlib.sha256(
        json.dumps([ids, rows], separators=(",", ":")).encode()
    ).hexdigest()
    return rows[: len(support)], rows[len(support) :], ids, digest
