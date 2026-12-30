"""Ordered and subset-averaged A4 pass@k, paired tests and measured generation cost."""

from collections import Counter
from math import comb
from operator import itemgetter

from . import confirm, decode_panel, decode_stats, lifted
from .depth_archive import test_cell
from .lifted_depth import _header, _match, _rate, _row

MODELS = lifted.JOBS["a4"]
METHODS = {
    "greedy": ("greedy",),
    "thinking": ("thinking",),
    **{f"pass@{n}": decode_panel.MODES[2 : 2 + n] for n in (1, 2, 4)},
}


def estimate(wins, k):
    """Expected success from k of the four draws, without replacement."""
    if k not in (1, 2, 4) or not 0 <= wins <= 4:
        raise ValueError("Invalid draw counts")
    return 1 - comb(4 - wins, k) / comb(4, k)


def observations(data, outputs, items):
    """Link each ordered draw to its own timing and pre-discard closure flags."""
    result = []
    tasks = {r["id"]: r for r in items}
    if len(tasks) != 40:
        raise ValueError("Missing stratified tasks")
    for group in _match(data, MODELS, itemgetter("id"), 40):
        task = tasks[group["K2"]["id"]]
        family = task["family"]
        row = {
            "family": family,
            "template": "catalog"
            if family in ("store", "counterfactual")
            else task["cluster"],
        }
        for model, t in group.items():
            decode_stats._validate(t)
            if (t["family"], t["cluster"]) != (family, task["cluster"]):
                raise ValueError("Wrong stratum")
            draws = [t["greedy"], t["thinking"], *t["samples"]]
            for a, d in zip(decode_panel.MODES, draws, strict=True):
                gen = outputs[model][a, task["prompt"]]
                if (
                    any(gen[k] != d[k] for k in ("emitted", "stop"))
                    or gen.get("closed", True) != d["closed"]
                ):
                    raise ValueError("Mismatched receipt")
                if a == "thinking" and (
                    len(gen["closure"]) != 3 or gen["closure"][-1] != d["closed"]
                ):
                    raise ValueError("Inconsistent closure")
                row[model, "draw", a] = {**gen, "passed": d["passed"]}
            row[model, "wins"] = sum(d["passed"] for d in t["samples"])
            for method, modes in METHODS.items():
                row[model, method] = any(row[model, "draw", a]["passed"] for a in modes)
        result.append(row)
    if Counter(r["family"] for r in result) != dict.fromkeys(decode_panel.FAMILIES, 10):
        raise ValueError("Expected four equal strata")
    return result


def cost(rows, model, method):
    """Charge the full time of every requested draw. Each family fills one batch."""
    draws = [r[model, "draw", a] for r in rows for a in METHODS[method]]
    batches = {}
    for d in draws:
        key = d["serial"]
        if batches.setdefault(key, (d["batch"], d["wall_s"])) != (
            d["batch"],
            d["wall_s"],
        ):
            raise ValueError("Inconsistent batch timing")
    if Counter(d["serial"] for d in draws) != {k: b for k, (b, _) in batches.items()}:
        raise ValueError("Partial batch in cost table")
    return {
        "n": len(draws),
        "passed": sum(r[model, method] for r in rows),
        "caps": sum(d["stop"] == "cap" for d in draws),
        "closure": sum(d["closed"] for d in draws) if method == "thinking" else None,
        "input": sum(d["n_in"] for d in draws),
        "output": sum(d["emitted"] for d in draws),
        "seconds": sum(s for b, s in batches.values()),
    }


def comparisons(rows):
    yield "### Paired decoding comparisons"
    yield ""
    yield "W/L favors the second policy. Item tests use 40 paired tasks. Signs group by six templates, pooling both store strata and all joins separately while retaining four workflow templates. All comparisons use the ordered draws."
    yield ""
    yield _header("First", "Second", "Passes", "Items W/L, p", "Templates W/L, p")
    pairs = [(("K2", "pass@2"), ("K4", "greedy"))]
    for m in MODELS:
        pairs.extend([((m, "greedy"), (m, s)) for s in METHODS if s != "greedy"])
        pairs.append(((m, "thinking"), (m, "pass@4")))
    for a, b in (("K2", "K4"), ("K4", "Qwen")):
        pairs.extend([((a, s), (b, s)) for s in METHODS])
    for a, b in pairs:
        tests = [
            test_cell(confirm.paired(rows, a, b, g))
            for g in (None, itemgetter("template"))
        ]
        yield _row(
            " ".join(a),
            " ".join(b),
            f"{sum(r[a] for r in rows)} → {sum(r[b] for r in rows)}",
            *tests,
        )


def tables(rows):
    lines = [
        "## A4 · Decoding cost and accuracy",
        "",
        "The first two K2 draws and K4 greedy each schedule four recurrent visits per aligned token. Actual sequence lengths, repeated prefill, padding and the non-recurrent layers change the total work. These are nominally matched recurrent budgets. The thinking and four-draw comparison measures two different allocations of compute.",
        "",
        "Scores use the first k draws in order, charging for all k even after a success. Each script must solve all its worlds. Oracle selection requires a verifier. Joins have five choices (20% uniform guessing), with verified evidence required. Other tasks have no uniform guess baseline. A no-call return earns zero.",
        "",
        "Input and output count model tokens across all attempts, including emitted EOS. Seconds sum batch wall time, including prefill, padding and waiting for the longest sequence. They exclude model loading, tokenization, I/O and grading. Counts do not subtract cached shared prefixes. Different tokenizers and background load limit timing comparisons.",
    ]
    for total in (True, False):
        if not total:
            lines.extend(["", "### Breakdown by stratum"])
        lines.extend(
            [
                "",
                _header(
                    "Stratum",
                    "Model",
                    "Policy",
                    "Correct",
                    "Caps",
                    "Closed",
                    "Input",
                    "Output",
                    "Total tokens",
                    "Wall s",
                ),
            ]
        )
        for family in ("all",) if total else decode_panel.FAMILIES:
            part = [r for r in rows if total or r["family"] == family]
            for model in MODELS:
                for method in METHODS:
                    c = cost(part, model, method)
                    i, o = c["input"], c["output"]
                    closed = (
                        _rate(c["closure"], c["n"]) if c["closure"] is not None else "—"
                    )
                    lines.append(
                        _row(
                            family.title(),
                            model,
                            method,
                            _rate(c["passed"], len(part)),
                            _rate(c["caps"], c["n"]),
                            closed,
                            f"{i:,}",
                            f"{o:,}",
                            f"{i + o:,}",
                            f"{c['seconds']:.2f}",
                        )
                    )
        if total:
            lines.extend(
                [
                    "",
                    "### Draw order sensitivity",
                    "",
                    "The estimate averages over every size-k subset of the same four draws. For c successful draws on an item it equals 1 − C(4−c,k) / C(4,k), averaged over the 40 items. Ordered results above correspond to the measured costs. Each sample has temperature 0.6 and top-p 0.95.",
                    "",
                    _header(
                        "Model",
                        "Passes per draw, each /40",
                        "Estimated pass@1",
                        "Estimated pass@2",
                        "Estimated pass@4",
                    ),
                ]
            )
            for m in MODELS:
                counts = " / ".join(
                    str(sum(r[m, "draw", a]["passed"] for r in rows))
                    for a in METHODS["pass@4"]
                )
                estimates = [
                    f"{sum(estimate(r[m, 'wins'], k) for r in rows) / len(rows):.2%}"
                    for k in (1, 2, 4)
                ]
                lines.append(_row(m, counts, *estimates))
            lines.extend(["", *comparisons(rows)])
    return "\n".join(lines) + "\n"
