"""Replay every draw in fresh worlds. No retries within a single draw."""

from . import baseline_scores, decode_stats, logic_v2, measure, sandbox
from .decode_panel import MODES, ROOT, THINK_CAP, thinking


def evaluate(item, gen, cases, db, edited):
    ident = item["identity"]
    if item["family"] == "logic":
        attempts = [
            logic_v2.evaluate(ident, "logic_ptc_192", gen, reverse=reverse)
            for reverse in (False, True)
        ]
    else:
        attempts = []
        for _, task, seed, split in baseline_scores.instances(ident, cases, db, edited):
            bucket, trace, _ = measure.run(
                task, gen, family=ident["family"], seed=seed, split=split
            )
            attempts.append((bucket, trace))
    expected = 2 if item["family"] in ("logic", "counterfactual") else 1
    if len(attempts) != expected:
        raise ValueError("Unexpected world count")
    return {
        "passed": all(b == "pass" for b, _ in attempts),
        "stop": gen["stop"],
        "closed": gen.get("closed", True),
        "emitted": gen["emitted"],
        "attempts": attempts,
    }


def score_item(item, results, cases, db, edited):
    outcomes = []
    for mode in MODES:
        key = (
            (4, THINK_CAP, thinking(item["prompt"]))
            if mode == "thinking"
            else (4, item["cap"], item["prompt"])
        )
        gen = results[mode][key]
        if (mode == "thinking") != ("closed" in gen):
            raise ValueError("Thinking boundary status missing or unexpected")
        outcomes.append(evaluate(item, gen, cases, db, edited))
    return {
        "id": item["id"],
        "family": item["family"],
        "cluster": item["cluster"],
        "greedy": outcomes[0],
        "thinking": outcomes[1],
        "samples": outcomes[2:],
    }


def grade(items, results, cases, db, edited):
    by_id = {(r["qid"], r["pid"]): r for r in cases}
    rows = []
    for item in items:
        rows.append(score_item(item, results, by_id, db, edited))
    summary = decode_stats.summarize(rows)
    raw = "".join(sandbox.compact(row) + "\n" for row in rows).encode()
    path = ROOT / "trials.jsonl"
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Decoded trial replay mismatch")
    path.write_bytes(raw)
    (ROOT / "summary.json").write_text(sandbox.compact(summary) + "\n")
    (ROOT / "tables.md").write_text(decode_stats.tables(summary))
