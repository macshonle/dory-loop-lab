"""No-forward diagnostics from stop receipts, closed-span flags and graded outcomes."""

import json
from collections import defaultdict

from . import decode_panel, external, external_logic, external_report, lifted, logic_v2
from .lifted_depth import MODELS, NATIVE, _header, _rate, _row
from .logic_v2_scores import COT, ORDERS, PROGRAM

PINS = {
    ("a2", "K2"): "24369b93e7f10fbe78ff9d477c132b916c07bd263b7a0b81d749d798cd1d4c5e",
    ("a2", "Qwen"): "4ba968bb0e01f3fde1285937602fdd5bc8a3c55d432f279141cacbbd129667c1",
    ("a4", "K2"): "8692b2a7dc3ba5cccc550ccc61c2f154365307e90954b33db3d6c77af1592177",
    ("a4", "Qwen"): "cf58242e7730479c59df1c3fd185680309c8ab470082fd06ac7d7310ea17c6a3",
}


def archive(section, model):
    if model == "K4":
        path, sha = {
            "a2": (logic_v2.OUT, external_logic.GRAPH_K4),
            "a4": (decode_panel.ROOT, external_logic.DECODE_K4),
        }[section]
    else:
        path = external.ROOT / lifted.STACK[model] / section
        if external_report.receipts(path) != PINS[section, model]:
            raise ValueError("Historical checksum drift")
        sha = None
    return external_logic._load(path, sha)


def seeds(model, outputs):
    """Compare each ordered batch seed against its archived value."""
    batches = {}
    for (arm, _), r in outputs.items():
        if (
            arm.startswith("sample")
            and batches.setdefault((arm, r["serial"]), r["seed"]) != r["seed"]
        ):
            raise ValueError("Different seeds within batch")
    if len(batches) != 16:
        raise ValueError("Missing draw")
    for i, ((arm, serial), seed) in enumerate(sorted(batches.items())):
        if model == "K4":
            path = decode_panel.ROOT / arm / f"batch-{i % 4 + 1:04d}.json"
        else:
            path = (
                external.ROOT
                / lifted.STACK[model]
                / "a4"
                / "journal"
                / f"batch-{serial:03d}.json"
            )
        if json.loads(path.read_text())["timing"]["seed"] != seed:
            raise ValueError("A4 sampling seed drift")


def virtual(row, passed, budget):
    """A cap cannot pass even at the largest cutoff. EOS at the bound counts."""
    complete = row["stop"] == "eos" and row["emitted"] <= budget
    return (bool(passed and complete), not complete)


def graph_hit(t, a):
    return all(t[k]["bucket"] == "pass" for k in (ORDERS if a == PROGRAM else (a,)))


def curves(data, outputs, items):
    lines = [
        "## Virtual generation budgets",
        "",
        "Each cutoff reuses the same decode. Success requires the archived grader to pass the completed answer and EOS to have arrived by that token, inclusive. Earlier budgets censor later completions. A closed thinking span can still lack the final answer. A2 direct 8 stays fixed and is omitted here.",
        "",
        "### Graph reasoning and verified programs",
        "",
        _header(
            "Model",
            "Arm",
            "Budget",
            "Pass /80",
            "Capped /80",
            "Join pass /40",
            "Join capped /40",
        ),
    ]
    checks = []
    tasks = {x["id"]: x for x in logic_v2.cases()}
    for m in MODELS:
        trials = data["a2"][m]
        old = archive("a2", m) if m in lifted.JOBS["a4"] else None
        if old and old.keys() != tasks.keys():
            raise ValueError("Historical graph mismatch")
        for a in (COT, PROGRAM) if m in NATIVE else (PROGRAM,):
            arm = "Reasoning" if a == COT else "Program"
            obs = {}
            for t in trials:
                x = tasks[t["id"]]
                gen = outputs["a2"][m][a, logic_v2.prompt(x, a)]
                obs[t["id"]] = (gen, graph_hit(t, a), x["family"] == "join")
            for b in lifted.GRAPH_CURVE:
                results = {i: virtual(g, p, b) for i, (g, p, _) in obs.items()}
                joins = [r for i, r in results.items() if obs[i][-1]]
                lines.append(
                    _row(
                        m,
                        arm,
                        b,
                        *[
                            _rate(sum(r[j] for r in group), len(group))
                            for group in (results.values(), joins)
                            for j in (0, 1)
                        ],
                    )
                )
                if old and b == 192:
                    prior = {
                        i: (
                            graph_hit(t, a),
                            t["normal" if a == PROGRAM else a]["stop"] == "cap",
                        )
                        for i, t in old.items()
                    }
                    checks.append(agreement(m, arm, prior, results))
    lines.extend(
        [
            "",
            "### A4 thinking",
            "",
            "Closure uses the original unique closing-tag rule applied to each prefix before discarding the private text.",
            "",
            _header("Model", "Budget", "Pass /40", "Capped /40", "Closed /40"),
        ]
    )
    lookup = {r["id"]: r["prompt"] for r in items}
    for m in lifted.JOBS["a4"]:
        old = archive("a4", m)
        inputs = outputs["a4"][m]
        seeds(m, inputs)
        for idx, b in enumerate(lifted.THINK_CURVE):
            results = {}
            for t in data["a4"][m]:
                g = inputs["thinking", lookup[t["id"]]]
                results[t["id"]] = (
                    *virtual(g, t["thinking"]["passed"], b),
                    g["closure"][idx],
                )
            lines.append(
                _row(
                    m,
                    b,
                    *[
                        _rate(sum(r[j] for r in results.values()), len(results))
                        for j in (0, 1, 2)
                    ],
                )
            )
            if b == 2048:
                prior = {
                    k: (
                        r["thinking"]["passed"],
                        r["thinking"]["stop"] == "cap",
                        r["thinking"]["closed"],
                    )
                    for k, r in old.items()
                }
                checks.append(agreement(m, "Thinking", prior, results))
    lines.extend(
        [
            "",
            "### Comparison with Sprints 05 and 06",
            "",
            "A2 uses 192 and A4 uses 2,048. Archive and virtual cells give passes / caps and, for thinking, closed spans. Agreement compares paired flags by task ID. The comparisons do not assume identical text. All 48 sampling batch seeds were checked independently against the earlier runs.",
            "",
            _header(
                "Model",
                "Arm",
                "N",
                "Archive",
                "Virtual",
                "Pass agreement",
                "Cap agreement",
                "Closure agreement",
            ),
            *checks,
        ]
    )
    return "\n".join(lines) + "\n"


def agreement(m, arm, old, new):
    if old.keys() != new.keys() or not old:
        raise ValueError("Unpaired archived tasks")
    k = len(next(iter(old.values())))
    counts = [
        " / ".join(str(sum(r[i] for r in data.values())) for i in range(k))
        for data in (old, new)
    ]
    matches = [sum(old[x][i] == new[x][i] for x in old) for i in range(k)]
    return _row(m, arm, len(old), *counts, *matches, *(["—"] if k == 2 else []))


def tails(outputs):
    lines = [
        "## Unfinished generations at the lifted caps",
        "",
        "The pre-inference rule classifies a tail as repetitive if at least half of its 125 overlapping four-token sequences have occurred earlier in the final 128 tokens. The other class means unfinished without that pattern. It can include incomplete programs or prose and does not prove useful reasoning. Neither class receives credit. The unit is one distinct decode, counting all four samples individually. Only arms with a remaining long cap appear.",
        "",
        _header(
            "Panel",
            "Configuration",
            "Arm",
            "Cap / attempts",
            "Repetitive",
            "Other unfinished",
        ),
    ]
    total = loops = 0
    for section, models in outputs.items():
        for m, gens in models.items():
            groups = defaultdict(list)
            for (arm, _), g in gens.items():
                if arm in lifted.SHORT:
                    continue
                group = (
                    "four draws"
                    if arm.startswith("sample")
                    else arm.removesuffix("_192")
                )
                groups[group].append(g)
            for arm, rows in groups.items():
                capped = [r for r in rows if r["stop"] == "cap"]
                if not capped:
                    continue
                n = sum(r["tail_repeat"] >= 0.5 for r in capped)
                lines.append(
                    _row(
                        section.upper(),
                        m,
                        arm,
                        _rate(len(capped), len(rows)),
                        n,
                        len(capped) - n,
                    )
                )
                total += len(capped)
                loops += n
    lines.extend(
        [
            "",
            f"Across {total} remaining caps, {loops} had repetitive tails and {total - loops} lacked the specified pattern.",
        ]
    )
    return "\n".join(lines) + "\n"
