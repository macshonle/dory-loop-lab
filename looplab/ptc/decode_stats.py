"""Paired decoding sensitivity on complete tasks. One outcome per script."""

from operator import itemgetter

from .confirm import paired

FAMILIES = ("store", "counterfactual", "workflow", "logic")
METHODS = ("greedy", "thinking", "sample1", "pass@4")


def _validate(row):
    if (
        any(
            not isinstance(row[k], str) or not row[k].strip()
            for k in ("id", "family", "cluster")
        )
        or row["family"] not in FAMILIES
    ):
        raise ValueError("Invalid task identity")
    samples = row["samples"]
    if not isinstance(samples, list) or len(samples) != 4:
        raise ValueError("Expected four ordered draws")
    for arm, draws in (
        ("greedy", [row["greedy"]]),
        ("thinking", [row["thinking"]]),
        ("samples", samples),
    ):
        for draw in draws:
            if (
                type(draw["passed"]) is not bool
                or draw["stop"] not in ("eos", "cap")
                or type(draw["closed"]) is not bool
                or type(draw["emitted"]) is not int
                or draw["emitted"] < 1
                or (arm != "thinking" and not draw["closed"])
                or (draw["passed"] and (draw["stop"] != "eos" or not draw["closed"]))
            ):
                raise ValueError("Invalid draw outcome")


def _group(rows):
    stats = {}
    scores = [
        {
            "cluster": r["cluster"],
            "template": "catalog"
            if r["family"] in ("counterfactual", "store")
            else r["cluster"],
        }
        for r in rows
    ]
    for method in METHODS:
        total = caps = closed = emitted = 0
        for row, score in zip(rows, scores, strict=True):
            if method in ("greedy", "thinking"):
                draws = [row[method]]
            else:
                draws = row["samples"][:1] if method == "sample1" else row["samples"]
            score[method] = any(d["passed"] for d in draws)
            total += len(draws)
            caps += sum(d["stop"] == "cap" for d in draws)
            closed += sum(d["closed"] for d in draws)
            emitted += sum(d["emitted"] for d in draws)
        stats[method] = {
            "passed": sum(s[method] for s in scores),
            "draws": total,
            "caps": caps,
            "closed": closed,
            "emitted": emitted,
        }
    return {
        "n": len(rows),
        "counts": stats,
        "paired": {
            method: {
                "item": paired(scores, "greedy", method),
                "cluster": paired(scores, "greedy", method, itemgetter("cluster")),
                "template": paired(scores, "greedy", method, itemgetter("template")),
            }
            for method in METHODS[1:]
        },
    }


def summarize(rows):
    """Aggregate the four strata without counting replays as extra draws."""
    groups = {family: [] for family in FAMILIES}
    ids = set()
    for row in rows:
        try:
            _validate(row)
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed paired task") from exc
        if row["id"] in ids:
            raise ValueError("Duplicate task")
        ids.add(row["id"])
        groups[row["family"]].append(row)
    if any(len(group) != 10 for group in groups.values()):
        raise ValueError("Expected ten items in each stratum")
    groups["all"] = [row for group in groups.values() for row in group]
    return {name: _group(group) for name, group in groups.items()}


def _rate(n, d):
    return f"{n}/{d} ({n / d:.1%})"


def _pair(values):
    _, w, l, p = values
    return f"{w}/{l}, {p:.6g}"


def tables(summary):
    lines = [
        "### K4 decoding sensitivity",
        "",
        "Each item counts once. One counterfactual program must succeed in both snapshots and one logic program must pass in both orders. Sample 1 uses the first draw. Oracle pass@4 credits any one complete success among four draws. It requires a verifier to identify that success. Combining partial successes from different scripts earns no credit.",
        "",
        "| Stratum | Greedy | Thinking | Sample 1 | Oracle pass@4 |",
        "|---|---:|---:|---:|---:|",
    ]
    for family, group in summary.items():
        rates = [_rate(group["counts"][m]["passed"], group["n"]) for m in METHODS]
        lines.append(f"| {family.title()} | " + " | ".join(rates) + " |")
    lines += [
        "",
        "### Paired changes against greedy K4",
        "",
        "Wins favor the indicated method. Item p-values use two-sided exact McNemar tests. Cluster p-values use two-sided exact signs of net changes per template group. Ties contribute to N and drop out of the tests. The comparisons are exploratory and unadjusted. Each uses one realized set of draws.",
        "",
        "The template test pools all catalog questions into one group. The final test instead groups catalog items by relation across the two store strata. Workflow templates and the set-join template are unchanged.",
        "",
        "| Stratum | Method | Items | Item W/L, p | Templates | Template W/L, p | Groups by relation | Group W/L, p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family, group in summary.items():
        for method, test in group["paired"].items():
            item, cluster, template = test["item"], test["cluster"], test["template"]
            lines.append(
                f"| {family.title()} | {method} | {item[0]} | {_pair(item)} | "
                f"{template[0]} | {_pair(template)} | {cluster[0]} | {_pair(cluster)} |"
            )
    lines += [
        "",
        "### K4 generation budgets",
        "",
        "Caps count failed generations, including any that closed their thinking span before the cap. Closure measures only whether thinking ended. Emitted tokens include EOS when present and exclude the prompt. Pass@4 charges all four generations, including sample 1. The sample 1 row is a subset. Differing token budgets and multiple attempts limit causal attribution to decoding alone.",
        "",
        "| Stratum | Method | Caps / draws | Thinking closed | Emitted | Emitted / item |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for family, group in summary.items():
        for method, d in group["counts"].items():
            closure = _rate(d["closed"], d["draws"]) if method == "thinking" else "—"
            lines.append(
                f"| {family.title()} | {method} | {_rate(d['caps'], d['draws'])} | "
                f"{closure} | {d['emitted']:,} | {d['emitted'] / group['n']:.1f} |"
            )
    return "\n".join(lines) + "\n"
