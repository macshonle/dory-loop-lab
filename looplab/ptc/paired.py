"""Matched comparisons on completed PTC attempts, independent of execution order."""

from collections import Counter, defaultdict
from itertools import product

from .grading import BUCKETS

K = (2, 4)
SHOTS = (0, 1)
CONDITION = ("family", "split", "renamed", "world")
SPLITS = {
    "knowledge": ("train", "heldout"),
    "workflow": ("train", "heldout"),
    "store": ("popqa_tail", "post_cutoff", "counterfactual"),
}


def _index(rows):
    """Require all design cells for each observed item, rejecting duplicate trials."""
    items = defaultdict(dict)
    seeds = defaultdict(lambda: defaultdict(set))
    store_splits = {}
    for r in rows:
        family, split = r.get("family"), r.get("split")
        k, shot, world = r.get("k"), r.get("shot"), r.get("world")
        renamed = r.get("renamed")
        if (
            split not in SPLITS.get(family, ())
            or type(k) is not int
            or k not in K
            or type(shot) is not int
            or shot not in SHOTS
            or r.get("bucket") not in BUCKETS
            or not isinstance(r.get("grounded"), bool)
            or not isinstance(r.get("answer_correct"), bool)
        ):
            raise ValueError("Invalid trial condition or outcome")
        if family == "store":
            item = r.get("qid"), r.get("pid")
            if renamed is not None or not all(isinstance(v, str) and v for v in item):
                raise ValueError("Invalid store identity")
            if store_splits.setdefault(item, split) != split:
                raise ValueError("Store question reused across splits")
            if r["bucket"] == "pass" and not (r["grounded"] and r["answer_correct"]):
                raise ValueError("Store pass without a grounded, correct answer")
        else:
            template, seed = r.get("template"), r.get("seed")
            if (
                not isinstance(template, str)
                or not template
                or type(seed) is not int
                or seed < 0
                or not isinstance(renamed, bool)
            ):
                raise ValueError("Invalid fixture identity")
            item = template, seed
            seeds[family, split][template].add(seed)
        cells = items[family, split, item]
        key = renamed, world, k, shot
        if key in cells:
            raise ValueError("Duplicate trial")
        cells[key] = r
    if not items:
        raise ValueError("No trials to summarize")
    for (family, split, _), cells in items.items():
        schemas = (None,) if family == "store" else (False, True)
        worlds = ("original", "edited") if split == "counterfactual" else ("original",)
        if cells.keys() != set(product(schemas, worlds, K, SHOTS)):
            raise ValueError("Missing or unexpected paired trial")
    for templates in seeds.values():
        if len({frozenset(s) for s in templates.values()}) != 1:
            raise ValueError("Incomplete seed coverage across templates")
    return items


def _pair(counts, a, b, left, right):
    """Wins and losses are always from the perspective of the second arm."""
    old, new = a["bucket"] == "pass", b["bucket"] == "pass"
    counts["n"] += 1
    counts[left] += old
    counts[right] += new
    counts["wins"] += not old and new
    counts["losses"] += old and not new
    counts["both"] += old and new
    counts["neither"] += not old and not new


def _counterfactual(counts, a, b):
    _pair(counts, a, b, "original", "edited")
    x, y = a.get("returned"), b.get("returned")
    strings = all(isinstance(v, str) and v.strip() for v in (x, y))
    flip = strings and x != y
    grounded = a["grounded"] and b["grounded"]
    counts["both_answer_correct"] += a["answer_correct"] and b["answer_correct"]
    counts["both_grounded"] += grounded
    counts["paired_strings"] += strings
    counts["flips"] += flip
    counts["grounded_flips"] += grounded and flip


def _table(columns, groups, *, buckets=False):
    rows = []
    for key, counts in sorted(groups.items()):
        row = dict(zip(columns, key, strict=True))
        if buckets:
            row["n"] = counts.total()
            row.update({b: counts[b] for b in BUCKETS})
        else:
            row.update(counts)
        rows.append(row)
    return rows


def summarize(rows):
    """Validate Cartesian pairs and report counts. Totals count both store worlds.

    Pair on the exact same fixture or store question while changing a single
    factor. An arbitrary string flip is weaker than a correct switch (both
    answers correct) or a verified switch (both trials pass).
    """
    condition, budget = defaultdict(Counter), defaultdict(Counter)
    loops, shots = defaultdict(Counter), defaultdict(Counter)
    renaming, changes = defaultdict(Counter), defaultdict(Counter)
    for (family, split, _), cells in _index(rows).items():
        for (renamed, world, k, shot), row in cells.items():
            group = family, split, renamed, world
            condition[*group, k, shot][row["bucket"]] += 1
            budget[k, shot][row["bucket"]] += 1
            if k == 2:
                other = cells[renamed, world, 4, shot]
                _pair(loops[*group, shot], row, other, "pass2", "pass4")
            if shot == 0:
                other = cells[renamed, world, k, 1]
                _pair(shots[*group, k], row, other, "pass0", "pass1")
            if renamed is False:
                other = cells[True, world, k, shot]
                _pair(
                    renaming[family, split, k, shot], row, other, "original", "renamed"
                )
            if split == "counterfactual" and world == "original":
                _counterfactual(changes[k, shot], row, cells[None, "edited", k, shot])
    return {
        "by_condition": _table((*CONDITION, "k", "shot"), condition, buckets=True),
        "by_budget": _table(("k", "shot"), budget, buckets=True),
        "loops": _table((*CONDITION, "shot"), loops),
        "shots": _table((*CONDITION, "k"), shots),
        "renaming": _table(("family", "split", "k", "shot"), renaming),
        "counterfactual": _table(("k", "shot"), changes),
    }
