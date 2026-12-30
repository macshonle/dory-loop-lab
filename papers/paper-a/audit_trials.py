"""Read the archived trial files and print only aggregate A1/A2/A4 diagnostics."""

import argparse
import json
import re
import subprocess
from collections import Counter
from hashlib import sha256
from math import comb
from pathlib import Path

REV = "9b09ec1d26d7fba23d45faa8a3d8d3ecfc1dd952"
ORDERS = ("normal", "reversed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_rows(root, panel, model, trials, journal, expected):
    path = root / panel.lower() / model
    data = (path / "trials.jsonl").read_bytes()
    require(
        sha256((path / "done.json").read_bytes()).hexdigest() == journal,
        f"Changed {panel} {model} journal",
    )
    first, second = [
        json.loads((path / f"replay-{i}.json").read_bytes()) for i in (1, 2)
    ]
    require(
        first == second and first["journal"] == journal and first["trials"] == expected,
        f"Check replay receipts for {panel} {model}",
    )
    require(sha256(data).hexdigest() == expected, f"Changed {panel} {model} trials")
    rows = [json.loads(line) for line in data.splitlines()]
    require(len(rows) == int(trials), f"Incomplete {panel} {model} trials")
    return rows


def raw_trials(root, panels):
    """Read only jobs identified by the pinned dual replay table."""
    report = subprocess.check_output(
        ["git", "show", f"{REV}:reports/LIFTED-CAPS-V1.md"],
        cwd=Path(__file__).resolve().parent,
        text=True,
    )
    data = {panel: {} for panel in panels}
    for line in report.split("## Dual replay audit")[1].splitlines():
        cells = [s.strip(" `") for s in line.strip("|").split("|")]
        if cells[0] in data:
            panel, model, _, trials, journal, expected = cells
            data[panel][model] = verified_rows(
                root, panel, model, trials, journal, expected
            )
    return data


def load_trials(root):
    data = raw_trials(root, ("A1", "A2", "A4"))
    require(len(data["A1"]) == 7, "Incomplete A1")
    for panel in ("A2", "A4"):
        jobs = data[panel]
        require(len(jobs) == {"A2": 7, "A4": 3}[panel], f"Incomplete {panel}")
        for model, rows in jobs.items():
            indexed = {r["id"]: r for r in rows}
            require(len(indexed) == len(rows), f"Duplicate {panel} task")
            jobs[model] = indexed
        require(
            all(job.keys() == jobs["K4"].keys() for job in jobs.values()),
            "Unpaired tasks",
        )
    return data


def tool_checks(root, jobs):
    print("## A1 literal returns and transfer\n")
    print(
        "Literal counts require a single return of a quoted string. "
        "We check each A1 batch digest against its verified manifest. "
        "Held-out totals combine both API naming conditions.\n"
    )
    print(
        "| Schedule | Literal returns / supplied | Held-out knowledge | Held-out workflows |"
    )
    print("|---|---:|---:|---:|")
    for model, rows in jobs.items():
        path = root / "a1" / model
        checks = json.loads((path / "done.json").read_bytes())["checks"]
        texts = []
        for i, expected in enumerate(checks, 1):
            raw = (path / f"batch-{i:03}.json").read_bytes()
            require(
                sha256(raw).hexdigest() == expected, f"Changed A1 batch {model} {i}"
            )
            batch = json.loads(raw)
            if batch["arm"] == "supplied_program":
                texts.extend(r["text"].strip() for r in batch["rows"])
        require(
            len(texts) == sum(r["panel"] == "supplied" for r in rows),
            f"Incomplete supplied scripts for {model}",
        )
        literal = sum(
            bool(re.fullmatch(r'return "(?:[^"\\]|\\.)*";', t)) for t in texts
        )
        counts = [f"{literal}/{len(texts)}" if texts else "—"]
        for family in ("knowledge", "workflow"):
            held = [
                r for r in rows if r["split"] == "heldout" and r["family"] == family
            ]
            counts.append(f"{sum(r['bucket'] == 'pass' for r in held)}/{len(held)}")
        print(f"| {model} | " + " | ".join(counts) + " |")

    print("\nK4 retrieval counts require each stage in all snapshots of a subject.\n")
    print("| Stratum | Subjects | Entity | Property | Verified |")
    print("|---|---:|---:|---:|---:|")
    for split, name in (
        ("popqa_tail", "PopQA"),
        ("counterfactual", "Edits"),
        ("post_cutoff", "USGS"),
    ):
        subjects = {}
        for row in jobs["K4"]:
            if row.get("family") == "store" and row["split"] == split:
                key = (row["qid"], row["pid"])
                subjects.setdefault(key, []).append(row)
        counts = []
        for field in ("entity", "property"):
            counts.append(
                sum(
                    all(r["trial"]["score"]["milestones"][field] for r in pair)
                    for pair in subjects.values()
                )
            )
        count = sum(
            all(r["bucket"] == "pass" for r in pair) for pair in subjects.values()
        )
        print(f"| {name} | {len(subjects)} | {counts[0]} | {counts[1]} | {count} |")
    print()


def passed(row):
    return all(row[o]["bucket"] == "pass" for o in ORDERS)


def flags(trial):
    if not trial["ok"]:
        return False, False, False
    score = trial["score"]
    return True, score["milestones"]["answer"], score["grounded"]


def graph_checks(graphs):
    print("## A2 evidence and execution\n")
    print(
        "The host compares the returned value with the gold letter in Graph.score "
        "(logic_probe.py). We count the answer milestone after a normal return "
        "and inspect the grounded flag separately. Both orders agree on these "
        "flags. Each scheduled script counts once, including capped attempts.\n"
    )
    print(
        "| Schedule | Attempts | Normal return | Right letter | Right without evidence |"
    )
    print("|---|---:|---:|---:|---:|")
    total = Counter()
    for model, rows in graphs.items():
        count = Counter()
        for row in rows.values():
            a, b = [flags(row[o]["trial"]) for o in ORDERS]
            require(a == b, "Different execution flags by order")
            returned, correct, grounded = a
            count.update(
                n=1,
                returned=returned,
                correct=correct,
                missing=correct and not grounded,
            )
        print(
            f"| {model} | {count['n']} | {count['returned']} | {count['correct']} | {count['missing']} |"
        )
        total.update(count)
    print(
        f"| All | {total['n']} | {total['returned']} | {total['correct']} | {total['missing']} |\n"
    )

    reach = [r for r in graphs["Qwen"].values() if r["family"] == "reach"]
    scores = [sum(passed(r) for r in reach if r["hop"] == h) for h in range(3, 7)]
    failures = [r for r in reach if r["hop"] == 5 and not passed(r)]
    extra = Counter()
    for r in failures:
        by_order = []
        for order in ORDERS:
            t = r[order]["trial"]
            (event,) = t["events"]
            (args,) = event["args"]
            require(
                event["name"] == "__graph_query_reach"
                and "start" in args
                and not event["response"]["ok"]
                and t["error"]["kind"] == "ToolError",
                "Unexpected reach failure",
            )
            fields = tuple(sorted(set(args) - {"start"}))
            require(
                fields in (("depth",), ("limit",), ("depth", "relation")),
                "Unknown fields",
            )
            by_order.append(fields)
        require(by_order[0] == by_order[1], "Different fields by order")
        extra[fields] += 1
    print(
        "Qwen reachability at 3 through 6 hops, each out of 10, scored "
        + ", ".join(map(str, scores))
        + ". "
        f"At 5 hops, all {len(failures)} misses had one rejected query_reach call in both orders. "
        "Only start is allowed. Extra arguments per script were "
        + ", ".join(f"{n} with {' and '.join(fields)}" for fields, n in extra.items())
        + ".\n"
    )

    gains = [
        i for i, r in graphs["K4"].items() if passed(r) and not passed(graphs["K2"][i])
    ]
    calls = Counter()
    for i in gains:
        require(graphs["K4"][i]["family"] == "join", "Unexpected gain outside joins")
        for model in ("K2", "K4"):
            pair = [join_outcome(graphs[model][i][o]["trial"]) for o in ORDERS]
            require(pair[0] == pair[1], "Different join diagnoses by order")
            calls[model, pair[0]] += 1
    print(
        f"On the {len(gains)} K4 join gains over K2, both orders agree. "
        f"K4 made {calls['K4', 'root']} successful owner queries from the original string root "
        "after query_reach. K2 passed the entire reach result array as start to "
        f"run_rules on {calls['K2', 'array']} items, triggering a tool error. "
        f"Another {calls['K2', 'parse']} failed parsing before any call.\n"
    )


def join_outcome(trial):
    if trial.get("error", {}).get("kind") == "ParseError" and not trial["events"]:
        return "parse"
    reach, rules = trial["events"]
    require(
        reach["name"] == "__graph_query_reach"
        and reach["response"]["ok"]
        and rules["name"] == "__graph_run_rules"
        and rules["args"][0]["relation"] == "owner",
        "Unexpected join calls",
    )
    start = rules["args"][0]["start"]
    if (
        trial["score"]["join_call"]
        and start == reach["args"][0]["start"]
        and isinstance(start, str)
    ):
        return "root"
    require(
        start == reach["response"]["value"]
        and isinstance(start, list)
        and not rules["response"]["ok"]
        and trial["error"]["kind"] == "ToolError",
        "Unexpected owner argument",
    )
    return "array"


def test(changes):
    wins = sum(d > 0 for d in changes)
    losses = sum(d < 0 for d in changes)
    n = wins + losses
    tail = sum(comb(n, j) for j in range(min(wins, losses) + 1))
    return f"{wins}/{losses}, {min(1, 2 * tail / 2**n):.10g}"


def decoding_checks(jobs):
    print("## A4 paired comparisons\n")
    print(
        "Wins favor the second policy. Sampled outcomes credit any success among "
        "the first k draws in recorded order. Two-sided exact tests use discordant "
        "tasks or the signs of net changes by template. Store strata share one "
        "template, joins share one, and the four workflow templates stay separate.\n"
    )
    print("| First | Second | Tasks | Passes | Items W/L, p | Templates W/L, p |")
    print("|---|---|---:|---|---|---|")
    for k in (1, 2, 0):
        first = "K2" if k else "Qwen"
        a, b, groups = [], [], Counter()
        for i, right in jobs["K4"].items():
            left = jobs[first][i]
            family = right["family"]
            if k:
                a.append(any(r["passed"] for r in left["samples"][: 2 * k]))
                b.append(any(r["passed"] for r in right["samples"][:k]))
            elif family != "logic":
                a.append(left["thinking"]["passed"])
                b.append(right["thinking"]["passed"])
            else:
                continue
            group = (
                "catalog" if family in ("store", "counterfactual") else right["cluster"]
            )
            groups[group] += b[-1] - a[-1]
        names = (
            f"K2 pass@{2 * k} | K4 pass@{k}"
            if k
            else "Qwen thinking, non-joins | K4 thinking, non-joins"
        )
        diff = [y - x for x, y in zip(a, b, strict=True)]
        print(
            f"| {names} | {len(a)} | {sum(a)} → {sum(b)} | {test(diff)} | {test(groups.values())} |"
        )
    joins = [i for i, r in jobs["K4"].items() if r["family"] == "logic"]
    wins = sum(jobs["K4"][i]["thinking"]["passed"] for i in joins)
    total = sum(r["thinking"]["passed"] for r in jobs["K4"].values())
    caps = sum(jobs["Qwen"][i]["thinking"]["stop"] == "cap" for i in joins)
    print(
        f"\nJoins account for {wins}/{total} K4 thinking successes. Qwen capped on {caps}/{len(joins)} joins."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        help="Read-only lifted-cap archive with a1, a2 and a4 directories",
    )
    root = parser.parse_args().archive
    jobs = load_trials(root)
    print("# Read-only audit of archived trials\n")
    print(
        f"The script checked both replay receipts and the journal and trial SHA-256 digests against LIFTED-CAPS-V1 at {REV}. "
        "These post hoc comparisons use existing grades and traces.\n"
    )
    tool_checks(root, jobs["A1"])
    graph_checks(jobs["A2"])
    decoding_checks(jobs["A4"])
