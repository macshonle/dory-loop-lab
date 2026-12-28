"""Paired K4 graph scoring. One generated program, two fresh executions per world."""

from operator import itemgetter

from ..fetch import digest
from . import confirm, measure
from .grading import BUCKETS
from .logic_probe import group
from .logic_v2 import CAPS, evaluate
from .sandbox import compact

SHORT, COT, PROGRAM = "direct_8", "direct_cot_192", "logic_ptc_192"
ORDERS = ("normal", "reversed")
SCORES = (SHORT, COT, *ORDERS, "both")


def _check(data, plan, results):
    if not data or len({row["id"] for row in data}) != len(data):
        raise ValueError("Empty or duplicate graph panel")
    if len(plan) != len(CAPS) or {p[0] for p in plan} != CAPS.keys():
        raise ValueError("Expected exactly three arms")
    if any(
        row["hop"] not in range(3, 7) or row["family"] not in ("reach", "join")
        for row in data
    ):
        raise ValueError("Unknown graph stratum")
    keys = set()
    for arm, k, cap, prompts in plan:
        if k != 4 or cap != CAPS[arm]:
            raise ValueError("Unexpected K or generation budget")
        for case, text in zip(data, prompts, strict=True):
            if case["question"] not in text:
                raise ValueError("Graph pairing changed")
            key = k, cap, text
            if (
                key in keys
                or key not in results
                or results[key]["stop"] not in ("eos", "cap")
            ):
                raise ValueError("Missing, repeated or invalid completion")
            keys.add(key)
    if keys != results.keys():
        raise ValueError("Unexpected generations")


def _comparisons(rows, key=None):
    return {
        target: {base: confirm.paired(rows, base, target, key) for base in (SHORT, COT)}
        for target in (*ORDERS, "both")
    }


def summarize(trials):
    passes = []
    for row in trials:
        scores = {arm: row[arm]["bucket"] == "pass" for arm in SCORES[:-1]}
        passes.append(
            {
                "family": row["family"],
                "hop": row["hop"],
                **scores,
                "both": scores["normal"] and scores["reversed"],
            }
        )
    cells = []
    for family, hop, part in group(passes):
        if part:
            cells.append(
                {
                    "family": family,
                    "hop": hop,
                    "n": len(part),
                    "correct": {a: sum(r[a] for r in part) for a in SCORES},
                    "paired": _comparisons(part),
                    "order": confirm.paired(part, *ORDERS),
                }
            )
    return {
        "cells": cells,
        "clustered": {
            "Family": _comparisons(passes, itemgetter("family")),
            "Family by depth": _comparisons(passes, itemgetter("family", "hop")),
        },
        "buckets": {
            arm: measure.counters(row[arm] for row in trials) for arm in SCORES[:-1]
        },
    }


def _comparison(pair):
    _, wins, losses, p = pair
    return f"{wins}/{losses}, {p:.6g}"


def tables(summary):
    yield "## Accuracy and paired tests at K4"
    yield ""
    yield (
        "Each count is out of N. The primary logic score requires the same generated "
        "program to pass in both orders. W/L counts gains and losses for that score "
        "against each direct baseline, followed by the two-sided exact McNemar p-value. "
        "Caps remain in N. Tests are unadjusted."
    )
    yield ""
    yield "| Family | Hops | N | Direct 8 | Direct CoT 192 | Normal | Reversed | Both | vs 8 W/L, p | vs CoT W/L, p |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for cell in summary["cells"]:
        counts = " | ".join(str(cell["correct"][key]) for key in SCORES)
        tests = cell["paired"]["both"]
        yield (
            f"| {cell['family'].title()} | {cell['hop'] or 'All'} | {cell['n']} | {counts} | "
            f"{_comparison(tests[SHORT])} | {_comparison(tests[COT])} |"
        )
    yield ""
    yield "### Order and grouping sensitivity"
    yield ""
    overall = summary["cells"][-1]
    yield (
        "Normal to reversed W/L and p are "
        + _comparison(overall["order"])
        + ". The clustered rows use an exact two-sided sign test on net wins per group. "
        "Tied groups drop out of the test. Only two task families contribute."
    )
    yield ""
    yield "| Logic criterion | Unit | N | vs 8 W/L, p | vs CoT W/L, p |"
    yield "|---|---|---:|---:|---:|"
    for unit, comparisons in {
        "World": overall["paired"],
        **summary["clustered"],
    }.items():
        for target in ORDERS if unit == "World" else ("both",):
            a, b = (comparisons[target][key] for key in (SHORT, COT))
            yield f"| {target.title()} | {unit} | {a[0]} | {_comparison(a)} | {_comparison(b)} |"
    yield ""
    yield "## Generation costs and truncation"
    yield ""
    yield (
        "Tokens are means per generation and include EOS when emitted. Prefill and decode "
        "are total driver seconds including padding. Amortized generation excludes loading, "
        "tokenization and CPU grading. Replay adds no model calls."
    )
    yield ""
    yield "| K4 arm | Prompt | Emitted | Caps / N | Rate | Prefill s | Decode s | ms/item |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for cost in summary["costs"]:
        n = cost["generations"]
        yield (
            f"| `{cost['group']}` | {cost['input'] / n:.1f} | {cost['output'] / n:.1f} | "
            f"{cost['caps']}/{n} | {cost['caps'] / n:.2%} | {cost['prefill_s']:.1f} | "
            f"{cost['decode_s']:.1f} | {cost['ms_per_script']:.0f} |"
        )
    yield ""
    yield "## Primary outcomes by execution"
    yield ""
    yield "| K4 condition | Extraction / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong value | Pass |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for arm, buckets in summary["buckets"].items():
        yield "| `" + arm + "` | " + " | ".join(str(buckets[k]) for k in BUCKETS) + " |"


def grade(data, plan, results, folder):
    _check(data, plan, results)
    trials = []
    for i, case in enumerate(data):
        row = {k: case[k] for k in ("id", "family", "hop")}
        for arm, k, cap, prompts in plan:
            gen = results[k, cap, prompts[i]]
            for label in ORDERS if arm == PROGRAM else (arm,):
                bucket, trial = evaluate(case, arm, gen, reverse=label == "reversed")
                if bucket not in BUCKETS or (gen["stop"] == "cap" and bucket == "pass"):
                    raise ValueError("Invalid graph outcome")
                row[label] = {"bucket": bucket, "trial": trial, "stop": gen["stop"]}
        trials.append(row)
    summary = {**summarize(trials), "costs": measure.costs(plan, results)}
    path = folder / "trials.jsonl"
    # Receipts are deterministic. Keep generation timings in the cost table only.
    raw = "".join(compact(row) + "\n" for row in trials).encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Execution replay changed")
    else:
        path.write_bytes(raw)
    summary["trials"] = digest(path)
    (folder / "summary.json").write_text(compact(summary) + "\n")
    (folder / "tables.md").write_text("\n".join(tables(summary)) + "\n")
    return summary
