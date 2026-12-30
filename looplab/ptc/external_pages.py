"""Replay the sealed A3 pages under an external decoding callback."""

import hashlib
import json
from operator import itemgetter
from pathlib import Path

from ..fetch import SPEC, digest
from . import (
    confirm,
    confirm_pages,
    confirm_stats,
    greedy,
    hateoas,
    hateoas_v2,
    page_panel,
)
from .sandbox import compact

# Published in reports/HATEOAS-CONFIRMATORY.md. The complete seal includes
# the original Dory revision and batch size, even for a new comparison arm.
SEAL = "a9c4f650c15e5fdb11228bb952e9d70f9a5edbac4abb04f26a856e6e167979fc"
K4_TRACES = "3f6edcfc3e20d790bb4d6315cd741b82dbc788444dd3a86f664e28e16893840d"
ARMS = dict(zip(confirm_pages.ARMS, ("Flat", "Page", "Index"), strict=True))
FAMILIES = (*confirm_stats.FAMILIES, "all")


def verify_panel(plan):
    """Reconstruct the pre-inference A3 seal, including the retry renderer."""
    content = {
        "templates": {
            Path(f).name: digest(f)
            for f in (confirm_pages.__file__, page_panel.__file__)
        },
        "plan": greedy.fingerprint(plan),
        "driver": digest(greedy.__file__),
        "model": SPEC["revision"],
        "settings": {
            "batch": page_panel.BATCH,
            "seeds": confirm_pages.seeds(),
            "turns": 2,
            "pack": page_panel.PACK_HASH,
            "handles": 600,
            "protocol": hateoas_v2.contract(),
        },
    }
    if hashlib.sha256((compact(content) + "\n").encode()).hexdigest() != SEAL:
        raise ValueError("Sprint 05 page seal mismatch")


def _record(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Page replay drift in {path.name}")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)


def evaluate(root, generate):
    """Keep each world's state across turns, then replay from fresh instances.

    generate(turn, plan) takes the Sprint 05 schedule and returns a dictionary
    keyed by (family-arm, unmodified Dory prompt). The driver handles the native
    chat envelope and the model-specific forward, independent of the source K.
    """
    root.mkdir(parents=True, exist_ok=True)
    pool = confirm_pages.worlds()
    logs = {key: [] for key in pool}
    turns = []
    for turn in (1, 2):
        requests, plan = page_panel.schedule(pool, logs)
        if turn == 1:
            verify_panel(plan)
        if not requests:
            break
        # Freeze the realized public inputs before generation, including the
        # second-turn observations produced by this particular model.
        plan_hash = greedy.fingerprint(plan)
        _record(root / f"page-plan-{turn}.sha256", (plan_hash + "\n").encode())
        outputs = generate(turn, plan)
        expected = {(name, p) for name, _, _, texts in plan for p in texts}
        if greedy.fingerprint(plan) != plan_hash or outputs.keys() != expected:
            raise ValueError("Changed plan or incomplete page generations")
        turns.append(
            {
                "plan": plan_hash,
                "exposures": len(requests),
                "unique": len(expected),
                "responses": greedy.fingerprint(
                    [
                        [
                            outputs[key][field]
                            for field in ("text", "n_in", "emitted", "stop")
                        ]
                        for key in sorted(expected)
                    ]
                ),
            }
        )
        for key, text in requests.items():
            family, seed, arm = key
            gen = outputs[f"{family}-{arm}", text]
            result = hateoas.execute(pool[key], seed, gen)
            logs[key].append({**result, "stop": gen["stop"]})

    rows = [
        {
            "family": f,
            "seed": s,
            "arm": a,
            "goal": world.prompt,
            "stage": getattr(world, "stage", None),
            "turns": logs[f, s, a],
        }
        for (f, s, a), world in pool.items()
    ]
    summary = confirm_stats.summarize(rows)
    path = root / "traces.jsonl"
    _record(path, "".join(compact(r) + "\n" for r in rows).encode())
    archive = {"seal": SEAL, "plans": turns, "traces": digest(path), "results": summary}
    _record(root / "summary.json", (compact(archive) + "\n").encode())
    return archive


def _load(root, *, historical=False):
    path = root / "traces.jsonl"
    record = json.loads((root / "summary.json").read_bytes())
    if not historical and record["seal"] != SEAL:
        raise ValueError("Unmatched page seal")
    if digest(path) != (K4_TRACES if historical else record["traces"]):
        raise ValueError("Page receipts changed")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if record["results"] != confirm_stats.summarize(rows):
        raise ValueError("Page summary mismatch")
    index = {
        (r["family"], r["seed"], r["arm"], r["goal"], r.get("stage")): r["turns"]
        for r in rows
    }
    return index, record["results"]


def _contrast(result):
    _, wins, losses, p = result
    return f"{wins}/{losses}, {p:.6g}"


def _row(cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def _pairs(models):
    for family, unit in [
        *((f, None) for f in FAMILIES),
        ("all", "family"),
        ("planner", "goal"),
        ("partial", "stage"),
    ]:
        label = family.title() if not unit else f"{family.title()} by {unit}"
        for arm, label_arm in ARMS.items():
            data = []
            for key in models["Qwen"]:
                f, _, a, goal, stage = key
                if a != arm or (family != "all" and f != family):
                    continue
                data.append(
                    {
                        "family": f,
                        "goal": goal,
                        "stage": stage,
                        **{
                            m: rows[key][-1]["bucket"] == "pass"
                            for m, rows in models.items()
                        },
                    }
                )
            group = itemgetter(unit) if unit else None
            tests = [confirm.paired(data, m, "Qwen", group) for m in ("K2", "K4")]
            yield _row([label, label_arm, tests[0][0], *map(_contrast, tests)])


def tables(qwen_root, k2_root):
    """Compare matched tasks and preserve retries as dependent observations."""
    models, summaries = {}, {}
    for model, root in (("K2", k2_root), ("K4", page_panel.OUT), ("Qwen", qwen_root)):
        models[model], summaries[model] = _load(root, historical=model == "K4")
        if models[model].keys() != models["K2"].keys():
            raise ValueError("Models used different page identities, goals or stages")
    lines = [
        "### Confirmatory page interfaces",
        "",
        (
            "Flat lists all endpoints. Page omits producer hints. Index adds structured block feedback and the callable index. "
            "Each model receives its own first-turn observation on retry. T1 is first-turn success and T2 is cumulative success. "
            "A constant guess with no actions has 0% verified chance. No uniform guess rate exists over programs."
        ),
        "",
        "| Family | Arm | N | K2 T1 → T2 | K4 T1 → T2 | Qwen T1 → T2 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    costs = []
    for f in FAMILIES:
        for a, arm in ARMS.items():
            cells = []
            for m, summary in summaries.items():
                g = summary["counts"][f][a]
                n = g["n"]
                cells.append(f"{g['first']} → {g['pass']}")
                costs.append(
                    _row(
                        [
                            f.title(),
                            arm,
                            m,
                            confirm_stats._rate(g["recovered"], g["failed_first"]),
                            confirm_stats._rate(g["caps"], g["turns"]),
                            f"{g['first_in']:,}",
                            f"{g['n_in']:,}",
                            f"{g['emitted']:,}",
                            f"{g['tokens']:,}",
                            g["calls"],
                            g["illegal"],
                            g["blocked"],
                            g["why"],
                        ]
                    )
                )
            lines.append(_row([f.title(), arm, n, *cells]))
    lines += [
        "",
        "#### Page costs and action counts",
        "",
        (
            "Recovery counts second-turn passes among retries. Caps include both turns at 320 tokens per attempt. "
            "Input and output totals charge each exposure even when the same public prompt shares a generation. "
            "T1 input counts initial prompts only. Total includes all input and output. Model tokenizers differ. "
            "The host's setup call is excluded from action counts."
        ),
        "",
        "| Family | Arm | Model | Recovery | Caps / turns | T1 input | All input | Output | Total | Calls | Illegal | Blocked | `whyBlocked` |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
        "#### Final paired differences between models",
        "",
        (
            "Each cell gives Qwen wins/losses and unadjusted two-sided exact McNemar p. "
            "Rows grouped by family, repeated planner goal or initial workspace stage use an exact sign test on net changes per group. "
            "Ties contribute to N and drop out of the tests. Twenty planners share nine initial goals."
        ),
        "",
        "| Unit | Arm | N | Qwen vs K2 | Qwen vs K4 |",
        "|---|---|---:|---:|---:|",
        *_pairs(models),
        "",
        "#### Changes within Qwen",
        "",
        "Wins favor the second interface. Both time points compare all paired tasks under the same test conventions.",
        "",
        "| Unit | Change | N | T1 W/L, p | By T2 W/L, p |",
        "|---|---|---:|---:|---:|",
    ]
    q = summaries["Qwen"]
    for name in (*FAMILIES, "All by family", "Planner by goal", "Partial by stage"):
        for pair in (q["paired"] | q["clusters"])[name]:
            lines.append(
                _row(
                    [
                        name.capitalize(),
                        f"{ARMS[pair['left']]} → {ARMS[pair['right']]}",
                        pair["first"][0],
                        _contrast(pair["first"]),
                        _contrast(pair["pass"]),
                    ]
                )
            )
    return "\n".join(lines) + "\n"
