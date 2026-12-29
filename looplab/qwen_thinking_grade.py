"""CPU-only A4 grading and censored budget curves for frozen Qwen thinking."""

from collections import Counter

from .ptc import decode_panel, decode_scores
from .ptc.grading import BUCKETS

BUDGETS = (2048, 4096, 8192, 16384, 32768)


def repetition(tokens):
    """Sprint 07 repeated fraction among 125 overlapping tail 4-grams."""
    tail = tokens[-128:]
    if len(tail) != 128:
        raise ValueError("Expected a full capped tail")
    return 1.0 - len({tuple(tail[i:i + 4]) for i in range(125)}) / 125


def _check_panel(rows):
    if (len({r["id"] for r in rows}) != 40
            or Counter(r["family"] for r in rows) != dict.fromkeys(decode_panel.FAMILIES, 10)):
        raise ValueError("Expected 40 distinct A4 tasks, ten per stratum")


def _grade_one(item, row, by_id, db, edited, tokenizer):
    if row["id"] != item["id"] or row["family"] != item["family"]:
        raise ValueError("A4 trial order or identity mismatch")
    tokens, stop, emitted = row["tokens"], row["stop"], row["emitted"]
    if (stop not in ("cap", "eos") or type(emitted) is not int
            or not 1 <= emitted <= BUDGETS[-1] or emitted != len(tokens) + (stop == "eos")
            or (stop == "cap" and emitted != BUDGETS[-1])):
        raise ValueError("Inconsistent generation stop or length")

    def finish(ids):
        text = tokenizer.decode(ids, skip_special_tokens=False)
        return decode_panel.finish({"text": text})

    # Only the public answer after a unique boundary can reach the sandbox.
    gen = dict(finish(tokens), stop=stop, emitted=emitted)
    result = decode_scores.evaluate(item, gen, by_id, db, edited)
    if result["passed"] and (stop != "eos" or not gen["closed"]):
        raise ValueError("Invalid pass on unfinished generation")
    virtual = {}
    for budget in BUDGETS:
        complete = stop == "eos" and emitted <= budget
        prefix = tokens[:budget]
        # A later duplicate closing tag can invalidate an earlier valid closure.
        closed = gen["closed"] if len(prefix) == len(tokens) else finish(prefix)["closed"]
        virtual[str(budget)] = dict(
            passed=complete and result["passed"], capped=not complete, closed=closed,
            repetitive=not complete and repetition(prefix) >= 0.5,
        )
    return {
        **{k: item[k] for k in ("id", "family", "cluster")},
        **{k: row[k] for k in ("input", "wall_s", "prefill_s", "peak_bytes", "reserved_bytes")},
        "thinking": result, "virtual": virtual,
    }


def grade(items, rows, cases, db, edited, tokenizer):
    """One attempt per saved draw in each required world, even at a cap."""
    _check_panel(items)
    by_id = {(r["qid"], r["pid"]): r for r in cases}
    return [
        _grade_one(item, row, by_id, db, edited, tokenizer)
        for item, row in zip(items, rows, strict=True)
    ]


def _group(group):
    curves = {}
    for budget in map(str, BUDGETS):
        prefix = [r["virtual"][budget] for r in group]
        curves[budget] = dict(
            passed=sum(p["passed"] for p in prefix),
            caps=sum(p["capped"] for p in prefix),
            closed=sum(p["closed"] for p in prefix),
            repetitive=sum(p["repetitive"] for p in prefix),
        )
    buckets = Counter(b for r in group for b, _ in r["thinking"]["attempts"])
    if buckets.keys() - set(BUCKETS):
        raise ValueError("Unknown A4 grading bucket")
    return {
        "n": len(group), **curves[str(BUDGETS[-1])], "virtual": curves,
        "world_buckets": {b: buckets[b] for b in BUCKETS},
        "output": sum(r["thinking"]["emitted"] for r in group),
        **{k: sum(r[k] for r in group) for k in ("input", "wall_s", "prefill_s")},
        **{k: max(r[k] for r in group) for k in ("peak_bytes", "reserved_bytes")},
    }


def summarize(trials):
    """Passes count tasks. Bucket counts retain both worlds of paired tasks."""
    _check_panel(trials)
    groups = {f: [r for r in trials if r["family"] == f] for f in decode_panel.FAMILIES}
    return {name: _group(rows) for name, rows in {**groups, "all": trials}.items()}
