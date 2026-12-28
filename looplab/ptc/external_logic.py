"""CPU-only A5 graph and decoding comparisons on the sealed Sprint 05 items."""

import json
from operator import itemgetter

from ..fetch import digest
from . import (
    confirm,
    decode_panel,
    decode_scores,
    decode_stats,
    greedy,
    logic_probe,
    logic_v2,
    logic_v2_scores,
    sandbox,
)
from .logic_v2_scores import COT, ORDERS, PROGRAM, SHORT

# The canonical Dory prompts identify items across native chat wrappers.
# LOGIC-V2.md and DEPTH-PTC-AUDIT.md pin the requests and K4 receipts.
GRAPH_PLAN = "c571fc8ae9fa42cdfb9efd70aac500662f9c392f05c0dfb41692ce1248c358b1"
GRAPH_K4 = "344f39f03a38b6c9b57391e504fcaa9772e67ddd4146bd77f4b7d575f9e3e538"
DECODE_PLAN = "005132704e6bfc75fb452e7d7ca0d803f481e84e23d3df82b137a69604e1ddff"
DECODE_K4 = "80ccbc8c2472d9e76f9499b1fd9c0538fc0426daefd7e6db4415c8a2264898b2"
MODELS = ("K2", "K4", "Qwen")


def _validate(outputs, expected):
    if len(expected) != 240 or outputs.keys() != expected.keys():
        raise ValueError("Expected exactly 240 matching completions")
    for key, cap in expected.items():
        row = outputs[key]
        if (
            row["stop"] not in ("eos", "cap")
            or type(row["emitted"]) is not int
            or not 1 <= row["emitted"] <= cap
            or (row["stop"] == "cap" and row["emitted"] != cap)
            or (key[0] == "thinking") != ("closed" in row)
            or type(row.get("closed", True)) is not bool
            or (row.get("closed") is False and row["text"])
        ):
            raise ValueError("Inconsistent decoding budget or thinking boundary")


def _save(root, trials, summary):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "trials.jsonl"
    raw = "".join(sandbox.compact(row) + "\n" for row in trials).encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Trial replay changed")
    else:
        path.write_bytes(raw)
    record = {"trials": digest(path), "summary": summary}
    (root / "summary.json").write_text(sandbox.compact(record) + "\n")
    return record


def grade_graph(root, outputs):
    """Run each program twice, with the original and reversed query responses."""
    data = logic_v2.cases()
    plan = [
        (arm, 4, cap, [logic_v2.prompt(row, arm) for row in data])
        for arm, cap in logic_v2.CAPS.items()
    ]
    if greedy.fingerprint(plan) != GRAPH_PLAN:
        raise ValueError("Graph prompt drift")
    _validate(
        outputs, {(arm, p): cap for arm, _, cap, prompts in plan for p in prompts}
    )
    trials = []
    for i, case in enumerate(data):
        row = {k: case[k] for k in ("id", "family", "hop")}
        for arm, _, _, prompts in plan:
            gen = outputs[arm, prompts[i]]
            for label in ORDERS if arm == PROGRAM else (arm,):
                bucket, trial = logic_v2.evaluate(
                    case, arm, gen, reverse=label == "reversed"
                )
                row[label] = {"bucket": bucket, "trial": trial, "stop": gen["stop"]}
        trials.append(row)
    return _save(root, trials, logic_v2_scores.summarize(trials))


def grade_decode(root, items, outputs, cases, db, edited):
    """An item must pass all its worlds within the same draw."""
    if greedy.fingerprint(decode_panel.plans(items)) != DECODE_PLAN:
        raise ValueError("Decoding prompt drift")
    _validate(
        outputs,
        {
            (mode, r["prompt"]): decode_panel.THINK_CAP
            if mode == "thinking"
            else r["cap"]
            for r in items
            for mode in decode_panel.MODES
        },
    )
    by_id = {(r["qid"], r["pid"]): r for r in cases}
    trials = []
    for item in items:
        greedy_draw, thought, *samples = [
            decode_scores.evaluate(
                item, outputs[mode, item["prompt"]], by_id, db, edited
            )
            for mode in decode_panel.MODES
        ]
        trials.append(
            {
                "id": item["id"],
                "family": item["family"],
                "cluster": item["cluster"],
                "greedy": greedy_draw,
                "thinking": thought,
                "samples": samples,
            }
        )
    return _save(root, trials, decode_stats.summarize(trials))


def _load(root, pin=None):
    path = root / "trials.jsonl"
    if digest(path) != (
        pin or json.loads((root / "summary.json").read_text())["trials"]
    ):
        raise ValueError("Changed trial receipts")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    indexed = {r["id"]: r for r in rows}
    if len(rows) != len(indexed):
        raise ValueError("Duplicate item")
    return indexed


def _aligned(k2, archived, pin, qwen, field):
    data = [_load(k2), _load(archived, pin), _load(qwen)]
    if not data[0].keys() == data[1].keys() == data[2].keys():
        raise ValueError("Missing paired items")
    for key in data[1]:
        rows = [d[key] for d in data]
        if len({(r["family"], r[field]) for r in rows}) != 1:
            raise ValueError("Stratum changed")
        yield rows


def _test(rows, left, right, key=None):
    _, wins, losses, p = confirm.paired(rows, left, right, key)
    return f"{wins}/{losses}, {p:.6g}"


def _rate(n, total):
    return f"{n}/{total} ({n / total:.1%})"


def _cross(rows, methods):
    """Scores are keyed by model and method, with groups shared across models."""
    yield "| Method | Dory K2 | Dory K4 | Qwen | vs K2 | vs K4 | vs K2 grouped | vs K4 grouped |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for method in methods:
        counts = [_rate(sum(r[m, method] for r in rows), len(rows)) for m in MODELS]
        tests = [
            _test(rows, (m, method), ("Qwen", method), group)
            for group in (None, itemgetter("template"))
            for m in MODELS[:2]
        ]
        yield "| " + " | ".join([method, *counts, *tests]) + " |"


def budget_tests(rows, methods):
    """Secondary contrasts within Dory on the same paired observations."""
    yield "Within Dory, wins favor K4 over K2. Grouping uses the same units as the cross-model test."
    yield ""
    yield "| Method | K4 W/L, p | Grouped W/L, p |"
    yield "|---|---:|---:|"
    for method in methods:
        left, right = ("K2", method), ("K4", method)
        grouped = _test(rows, left, right, itemgetter("template"))
        yield f"| {method} | {_test(rows, left, right)} | {grouped} |"


def graph_tables(qwen_root, k2_root):
    """Return Markdown with paired tests and order sensitivity by graph family."""
    rows = []
    for trials in _aligned(k2_root, logic_v2.OUT, GRAPH_K4, qwen_root, "hop"):
        base = trials[1]
        row = {"family": base["family"], "hop": base["hop"], "template": base["family"]}
        for model, trial in zip(MODELS, trials, strict=True):
            for score in (SHORT, COT, *ORDERS):
                row[model, score] = trial[score]["bucket"] == "pass"
                row[model, score, "cap"] = trial[score]["stop"] == "cap"
            row[model, "logic"] = all(row[model, order] for order in ORDERS)
        rows.append(row)
    lines = [
        "### Graph answers by dependency depth",
        "",
        "A uniform letter guess matches 1/5 (20%) in every cell. A constant program without a qualifying read has 0% verified success. One generated program must pass in both result orders. Qwen wins appear first in each cross-model W/L pair, followed by the unadjusted two-sided exact McNemar p-value. Grouped signs use each of two task families once.",
        "",
        *_cross(rows, (SHORT, COT, "logic")),
        "",
        *budget_tests(rows, (SHORT, COT, "logic")),
        "",
        "Each score triple counts direct 8 / direct reasoning 192 / verified logic 192 out of N. The last two columns give Qwen logic wins and losses against each Qwen direct arm and the exact p-value.",
        "",
        "| Family | Hops | N | Dory K2 | Dory K4 | Qwen | Logic vs 8 | Logic vs reasoning |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family, hop, part in logic_probe.group(rows):
        counts = [
            " / ".join(str(sum(r[m, a] for r in part)) for a in (SHORT, COT, "logic"))
            for m in MODELS
        ]
        tests = [_test(part, ("Qwen", a), ("Qwen", "logic")) for a in (SHORT, COT)]
        cells = [family.title(), str(hop or "All"), str(len(part)), *counts, *tests]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "For Qwen logic versus direct 8 and direct reasoning, the exact signs by family are "
            + " and ".join(
                _test(rows, ("Qwen", a), ("Qwen", "logic"), itemgetter("template"))
                for a in (SHORT, COT)
            )
            + ".",
            "",
            "Reversed W/L counts changes when reversing both reach and owner lists for the same program. A cap fails both replays and counts once per generation.",
            "",
            "| Model | Normal | Reversed | Both | Reversed W/L, p | Direct 8 caps | Reasoning caps | Logic caps |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in MODELS:
        counts = [str(sum(r[m, a] for r in rows)) for a in (*ORDERS, "logic")]
        caps = [
            _rate(sum(r[m, a, "cap"] for r in rows), len(rows))
            for a in (SHORT, COT, "normal")
        ]
        lines.append(
            "| "
            + " | ".join(
                [m, *counts, _test(rows, (m, "normal"), (m, "reversed")), *caps]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Caps by family are shown as direct 8 / reasoning / logic. The paired tests compare the indicated Qwen arm with the same K4 arm. No capped item is removed.",
            "",
            "| Family | N | K2 caps | K4 caps | Qwen caps | Reasoning W/L, p | Logic W/L, p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for family in sorted({r["family"] for r in rows}):
        part = [r for r in rows if r["family"] == family]
        caps = [
            " / ".join(
                str(sum(r[m, a, "cap"] for r in part)) for a in (SHORT, COT, "normal")
            )
            for m in MODELS
        ]
        tests = [_test(part, ("K4", a), ("Qwen", a)) for a in (COT, "logic")]
        cells = [family.title(), str(len(part)), *caps, *tests]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _caps(draws, start, end):
    return _rate(
        sum(d["stop"] == "cap" for g in draws for d in g[start:end]),
        len(draws) * (end - start),
    )


def decode_tables(qwen_root, k2_root):
    """Return Markdown for the four 10-item strata and the matched 40-item cohort."""
    rows = []
    for trials in _aligned(k2_root, decode_panel.ROOT, DECODE_K4, qwen_root, "cluster"):
        family = trials[1]["family"]
        template = (
            "catalog" if family in ("store", "counterfactual") else trials[1]["cluster"]
        )
        row = {"family": family, "template": template}
        for model, t in zip(MODELS, trials, strict=True):
            row[model, "greedy"] = t["greedy"]["passed"]
            row[model, "thinking"] = t["thinking"]["passed"]
            row[model, "sample1"] = t["samples"][0]["passed"]
            row[model, "pass@4"] = any(d["passed"] for d in t["samples"])
            row[model, "draws"] = [t["greedy"], t["thinking"], *t["samples"]]
        rows.append(row)
    lines = [
        "### Decoding on the same 40 prompts",
        "",
        "Each draw must solve the entire task, including both snapshots of an edited subject or both result orders of a join. Sample 1 is the first of four draws. Oracle pass@4 credits a success in any of those draws and requires a verifier. The join label has a 20% uniform guess rate. Other answers have no uniform choice baseline. A blind no-call return has 0% verified chance throughout.",
        "",
        "W/L favors Qwen against the indicated Dory budget. The following number is the unadjusted two-sided exact paired p-value. Grouped tests sign the net changes in six templates, pooling both catalog strata, keeping four workflow templates separate and treating joins as one group.",
        "",
        *_cross(rows, decode_stats.METHODS),
        "",
        *budget_tests(rows, decode_stats.METHODS),
        "",
        "Each score cell gives greedy / thinking / sample 1 / oracle pass@4. The two rightmost tests compare Qwen strategies to Qwen greedy.",
        "",
        "| Stratum | N | Dory K2 | Dory K4 | Qwen | Thinking W/L, p | Pass@4 W/L, p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family in (*decode_panel.FAMILIES, "all"):
        part = [r for r in rows if family == "all" or r["family"] == family]
        scores = [
            " / ".join(str(sum(r[m, a] for r in part)) for a in decode_stats.METHODS)
            for m in MODELS
        ]
        tests = [
            _test(part, ("Qwen", "greedy"), ("Qwen", a)) for a in ("thinking", "pass@4")
        ]
        lines.append(
            "| " + " | ".join([family.title(), str(len(part)), *scores, *tests]) + " |"
        )
    lines.extend(
        [
            "",
            "Qwen sample 1 versus greedy gives "
            + _test(rows, ("Qwen", "greedy"), ("Qwen", "sample1"))
            + ". The grouped signs against greedy for thinking, sample 1 and pass@4 are "
            + ", ".join(
                _test(rows, ("Qwen", "greedy"), ("Qwen", a), itemgetter("template"))
                for a in decode_stats.METHODS[1:]
            )
            + ", respectively.",
            "",
            "Caps use generation denominators. A closed thinking span alone does not imply a completed program. Draw counts show how much the realized sampled scores vary.",
            "",
            "| Model | Greedy caps | Thinking caps | Thinking closed | Sample 1 caps | All sample caps | Passes per draw, out of 40 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in MODELS:
        draws = [r[m, "draws"] for r in rows]

        closed = _rate(sum(g[1]["closed"] for g in draws), len(rows))
        scores = " / ".join(
            str(sum(g[i]["passed"] for g in draws)) for i in range(2, 6)
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    m,
                    _caps(draws, 0, 1),
                    _caps(draws, 1, 2),
                    closed,
                    _caps(draws, 2, 3),
                    _caps(draws, 2, 6),
                    scores,
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Thinking-mode cells count capped generations / closed thinking spans. A cap can occur after a span closes.",
            "",
            "| Stratum | N | K2 | K4 | Qwen |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for family in decode_panel.FAMILIES:
        part = [r for r in rows if r["family"] == family]
        cells = [family.title(), str(len(part))]
        for m in MODELS:
            thinking = [r[m, "draws"][1] for r in part]
            caps = sum(d["stop"] == "cap" for d in thinking)
            closed = sum(d["closed"] for d in thinking)
            cells.append(f"{caps} / {closed}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
