"""A3 paired estimands. Count a prompt once per exposed task, even if cached."""

from itertools import combinations
from operator import itemgetter

from . import affordance_stats as legacy
from . import confirm
from .hateoas import LIMIT
from .partial import STAGES

FAMILIES = ("planner", "pipeline", "partial")
ARMS = ("flat", "page_no_hints", "page_with_index")
N = 20


def _index(rows):
    by_task = {}
    try:
        for row in rows:
            family, seed, arm = row["family"], row["seed"], row["arm"]
            if family not in FAMILIES or arm not in ARMS or type(seed) is not int:
                raise ValueError("Invalid trial identity")
            task = by_task.setdefault((family, seed), {})
            if arm in task:
                raise ValueError("Duplicate arm for a task")
            if not isinstance(row["goal"], str) or not row["goal"].strip():
                raise ValueError("Missing public goal")
            if family == "partial" and row["stage"] not in STAGES:
                raise ValueError("Unknown workspace stage")
            turns = row["turns"]
            legacy._validate(turns, arm)
            for t in turns:
                if (
                    t["stop"] not in ("cap", "eos")
                    or not 1 <= t["emitted"] <= LIMIT
                    or not t["n_in"]
                    or (arm != "page_with_index" and t["why"])
                    or (
                        t["stop"] == "cap"
                        and (
                            t["emitted"] != LIMIT
                            or t["calls"]
                            or t["bucket"] != "runtime_or_budget"
                        )
                    )
                ):
                    raise ValueError("Invalid stop, token count or call")
            task[arm] = row

        for task in by_task.values():
            if set(task) != set(ARMS):
                raise ValueError("Missing treatment")
            if len({(r["goal"], r.get("stage")) for r in task.values()}) != 1:
                raise ValueError("Goal or initial stage differs across arms")
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed trial") from exc
    if any(sum(f == family for f, _ in by_task) != N for family in FAMILIES):
        raise ValueError("Each family requires 20 paired tasks")
    return [by_task[k] for k in sorted(by_task)]


def _totals(tasks, arm):
    trials = [task[arm]["turns"] for task in tasks]
    stats = legacy._group(trials, False)
    stats.update(
        first_in=sum(t[0]["n_in"] for t in trials),
        tokens=stats["n_in"] + stats["emitted"],
        first_caps=sum(t[0]["stop"] == "cap" for t in trials),
        caps=sum(t["stop"] == "cap" for trial in trials for t in trial),
        forced_blocked=sum(t[arm]["family"] == "partial" for t in tasks),
    )
    return stats


def _pairs(tasks, cluster=None):
    """Exact sign tests on task discordance or within-template net change."""
    out = []
    for left, right in combinations(ARMS, 2):
        pair = {"left": left, "right": right}
        for name, position in (("first", 0), ("pass", -1)):
            rows = [
                {
                    "cluster": task[left][cluster] if cluster else None,
                    **{
                        a: task[a]["turns"][position]["bucket"] == "pass"
                        for a in (left, right)
                    },
                }
                for task in tasks
            ]
            pair[name] = confirm.paired(
                rows, left, right, itemgetter("cluster") if cluster else None
            )
        out.append(pair)
    return out


def summarize(rows):
    tasks = _index(rows)
    groups = {f: [t for t in tasks if t["flat"]["family"] == f] for f in FAMILIES}
    groups["all"] = tasks
    return {
        "counts": {f: {a: _totals(ts, a) for a in ARMS} for f, ts in groups.items()},
        "paired": {f: _pairs(ts) for f, ts in groups.items()},
        "clusters": {
            "All by family": _pairs(tasks, "family"),
            "Planner by goal": _pairs(groups["planner"], "goal"),
            "Partial by stage": _pairs(groups["partial"], "stage"),
        },
    }


def _rate(n, total):
    return f"{n}/{total} ({n / total:.1%})" if total else "—"


def _contrast(result):
    _, w, l, p = result
    return f"{w}/{l}, {p:.6g}"


def tables(summary):
    groups = [
        (f.title(), a, summary["counts"][f][a])
        for f in (*FAMILIES, "all")
        for a in ARMS
    ]
    lines = [
        "## K4 accuracy and truncation",
        "",
        "By T2 includes T1 successes. Only T1 failures retry, so the recovery denominator varies. The dash means no retries. Caps count task exposures, including repeated prompts. A capped response fails before execution.",
        "",
        "| Family | Arm | T1 pass | By T2 | Recovered / retried | T1 caps | All caps / turns |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for f, arm, g in groups:
        n = g["n"]
        lines.append(
            f"| {f} | `{arm}` | {_rate(g['first'], n)} | {_rate(g['pass'], n)} | "
            f"{_rate(g['recovered'], g['failed_first'])} | {_rate(g['first_caps'], n)} | {_rate(g['caps'], g['turns'])} |"
        )
    lines.extend(
        [
            "",
            "## Token and call counts",
            "",
            "T1 measures the initial prompt alone. Full input and output totals charge all attempts, including failures, per task exposure. Output includes EOS when emitted. Tool counts span both turns and exclude the host's initial blocked request.",
            "",
            "| Family | Arm | T1 input | T1 mean | Full input | Output | Combined | Calls | Illegal | Blocked | `whyBlocked` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for f, arm, g in groups:
        lines.append(
            f"| {f} | `{arm}` | {g['first_in']:,} | {g['first_in'] / g['n']:.1f} | "
            f"{g['n_in']:,} | {g['emitted']:,} | {g['tokens']:,} | {g['calls']} | "
            f"{g['illegal']} | {g['blocked']} | {g['why']} |"
        )
    lines.extend(
        [
            "",
            "## Paired comparisons",
            "",
            "W/L compares the second arm to the first. The task rows use two-sided exact McNemar tests on discordant paired seeds. The cluster rows use two-sided exact sign tests on the net score change in each group. N includes ties, which drop out of the tests. The p-values are unadjusted. Repeated goals can share a generated program, so task-level tests can overstate independent replication.",
            "",
            "| Unit | Comparison | N | T1 W/L, p | By T2 W/L, p |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for group, pairs in (summary["paired"] | summary["clusters"]).items():
        for pair in pairs:
            lines.append(
                f"| {group.capitalize()} | `{pair['left']}` → `{pair['right']}` | {pair['first'][0]} | "
                f"{_contrast(pair['first'])} | {_contrast(pair['pass'])} |"
            )
    return "\n".join(lines) + "\n"
