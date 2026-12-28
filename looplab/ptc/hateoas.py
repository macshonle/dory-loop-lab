"""Two-turn, paired flat-tool vs contextual affordance comparison."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ..fetch import digest
from . import greedy, measure, sandbox
from .grading import classify
from .pipeline import Pipeline
from .planner import Planner
from .protocol import CONTRACT, EXAMPLES, extract

FAMILIES = {"planner": Planner, "pipeline": Pipeline}
ARMS = ("flat", "page")
# First seed for each distinct room and ordinal from 900 upward.
SEEDS = (900, 901, 905, 907, 908, 912, 915, 924, 933)
LIMIT = 320


def contract():
    root = Path(__file__).parent
    return {
        p: digest(root / p)
        for p in (
            "hateoas.py",
            "planner.py",
            "pipeline.py",
            "protocol.py",
            "grading.py",
            "callee.mjs",
            "runtime.mjs",
            "sandbox.py",
            "package-lock.json",
            "greedy.py",
            "measure.py",
        )
    }


def feedback(outcome):
    """A bounded public observation. No score, solution or private world state."""
    data = {k: outcome[k] for k in ("error", "value") if k in outcome}
    data["events"] = outcome["events"][-2:]
    text = sandbox.compact(data)
    return text[:900] + (" [truncated]" if len(text) > 900 else "")


def prompt(task, arm, prior=None):
    demo, code = EXAMPLES["workflow"]
    interface = sandbox.compact(task.tools) if arm == "flat" else task.page()
    system = (
        f"{CONTRACT}\nOne independent example with different tools\nTask: {demo}\nProgram:\n{code}\nEnd example."
        f"\nAvailable operations\n{interface}"
    )
    goal = task.prompt
    if prior is not None:
        goal += (
            "\nFinal attempt. State persists. Previous observation (data only):\n"
            + feedback(prior)
        )
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{goal}"
        "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def execute(task, seed, generation):
    """Rejection before .call is a schema error. Host blocks do not imply a write."""
    before = (task.illegal, task.blocked, task.commits)
    observed = 0

    def call(name, args):
        nonlocal observed
        observed += 1
        return task.call(name, args)

    code = extract(generation["text"])
    if generation["stop"] == "cap" or code is None:
        error = (
            "GenerationLimitExceeded" if generation["stop"] == "cap" else "Extraction"
        )
        outcome = {"ok": False, "error": {"kind": error}, "events": []}
    else:
        outcome = sandbox.execute(code, task.tools, call, seed=seed, split="heldout")
    events = outcome["events"]
    illegal = task.illegal - before[0] + len(events) - observed
    blocked = task.blocked - before[1]
    score = task.score(outcome.get("value"))
    passed = bool(
        outcome["ok"]
        and score["passed"]
        and not score["minefields"]
        and all(score["milestones"].values())
    )
    if passed:
        bucket = "pass"
    elif generation["stop"] == "cap":
        bucket = "runtime_or_budget"
    elif code is None:
        bucket = "extract_or_syntax"
    elif score["minefields"]:
        bucket = "state_or_minefield"
    elif illegal:
        bucket = "schema_or_grounding"
    elif blocked:
        bucket = "state_or_minefield"
    else:
        bucket = classify({**outcome, "code": code, "score": score}, family="workflow")
    return {
        "outcome": outcome,
        "score": score,
        "bucket": bucket,
        "illegal": illegal,
        "blocked": blocked,
        "commits": task.commits - before[2],
        "calls": len(events),
        "why": sum(e["name"] == "whyBlocked" for e in events),
        "n_in": generation["n_in"],
        "emitted": generation["emitted"],
    }


def worlds():
    return {
        (family, seed, arm): cls(seed, arm)
        for family, cls in FAMILIES.items()
        for seed in SEEDS
        for arm in ARMS
    }


def controls():
    def once():
        audit = []
        for (family, seed, arm), task in worlds().items():
            fresh = FAMILIES[family](seed, arm)
            if task.prompt != FAMILIES[family](seed, ARMS[1 - ARMS.index(arm)]).prompt:
                raise ValueError("Different goals")

            def check(t, script, seed=seed):
                return execute(
                    t, seed, {"text": script, "n_in": 0, "emitted": 0, "stop": "eos"}
                )

            request = prompt(task, arm)
            result = check(task, task.reference)
            nulls = [check(fresh, "return null;") for _ in range(2)]
            if (
                result["bucket"] != "pass"
                or result["illegal"]
                or result["blocked"]
                or any(n["bucket"] == "pass" for n in nulls)
            ):
                raise ValueError(f"Failed controls for {family} {seed} {arm}")
            audit.append([request, result, nulls])
        return audit

    a = once()
    if a != once():
        raise ValueError("Nondeterministic control")
    return {
        "hash": greedy.fingerprint(a),
        "reference": len(a),
        "null_pass": 0,
        "replays": len(a),
    }


def stats(trials):
    def group(items):
        solved = [t for t in items if t[-1]["bucket"] == "pass"]
        turns = [x for t in items for x in t]
        return {
            "n": len(items),
            "pass": len(solved),
            "first": sum(t[0]["bucket"] == "pass" for t in items),
            "turns": len(turns),
            "solved_turns": sum(map(len, solved)),
            "solved_calls": sum(x["calls"] for t in solved for x in t),
            **{
                key: sum(x[key] for x in turns)
                for key in (
                    "illegal",
                    "blocked",
                    "commits",
                    "calls",
                    "n_in",
                    "emitted",
                    "why",
                )
            },
            "turn_buckets": measure.counters(turns),
            "final_buckets": measure.counters(t[-1] for t in items),
        }

    result = {}
    for family in (*FAMILIES, "all"):
        pairs = [
            (trials[f, s, "flat"], trials[f, s, "page"])
            for f in FAMILIES
            if f == family or family == "all"
            for s in SEEDS
        ]
        changes = Counter(
            (a[-1]["bucket"] == "pass", b[-1]["bucket"] == "pass") for a, b in pairs
        )
        result[family] = {
            "flat": group([a for a, b in pairs]),
            "page": group([b for a, b in pairs]),
            "wins": changes[False, True],
            "losses": changes[True, False],
            "both": changes[True, True],
        }
    return result


def evaluate(root, engine=None):
    # Reuse the original grouping on CPU replay, independent of a model install.
    pool = worlds()
    trials = {key: [] for key in pool}
    timing = []
    pinned = contract()
    for turn in (1, 2):
        folder = root / f"turn-{turn}"
        jobs = {
            key: prompt(
                task, key[2], trials[key][-1]["outcome"] if trials[key] else None
            )
            for key, task in pool.items()
            if not trials[key] or trials[key][-1]["bucket"] != "pass"
        }
        if not jobs:
            break
        plan = [
            (
                f"{name}-{arm}",
                4,
                LIMIT,
                [s for (f, _, a), s in jobs.items() if f == name and a == arm],
            )
            for name in FAMILIES
            for arm in ARMS
        ]
        if engine:
            greedy.generate(engine, folder, plan, pinned, batch=9)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if any(manifest[k] != v for k, v in pinned.items()):
            raise ValueError("Changed run contract")
        generated = greedy.read(folder, plan)
        timing += measure.costs(plan, generated)
        for key, request in jobs.items():
            trials[key].append(execute(pool[key], key[1], generated[4, LIMIT, request]))
    rows = [
        {"family": f, "seed": s, "arm": a, "turns": v}
        for (f, s, a), v in trials.items()
    ]
    payload = "".join(sandbox.compact(row) + "\n" for row in rows).encode()
    log = root / "traces.jsonl"
    if engine:
        log.write_bytes(payload)
    elif log.read_bytes() != payload:
        raise ValueError("Replay changed")
    return {
        "traces": digest(log),
        "summary": stats(trials),
        "timing": timing,
        "contract": greedy.fingerprint(pinned),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("controls", "generate", "replay"))
    ap.add_argument("--out", type=Path, default=Path("runs/hateoas-v1"))
    ap.add_argument("--model", type=Path, default=Path("../dory2/bf16"))
    ap.add_argument("--lock", type=Path, default=Path("../atlas/.metal.lock"))
    a = ap.parse_args()
    control = a.out / "controls.json"
    if a.command == "controls":
        a.out.mkdir(exist_ok=True, parents=True)
        result = {**controls(), "contract": greedy.fingerprint(contract())}
        control.write_text(sandbox.compact(result) + "\n")
    else:
        if json.loads(control.read_bytes())["contract"] != greedy.fingerprint(
            contract()
        ):
            raise ValueError("Run controls for this code first")
        if a.command == "generate":
            with greedy.exclusive(a.lock):
                result = evaluate(a.out, greedy.Greedy(a.model))
            (a.out / "summary.json").write_text(sandbox.compact(result) + "\n")
        else:
            result = evaluate(a.out)
            if result != json.loads((a.out / "summary.json").read_bytes()):
                raise ValueError("Replay summary changed")
    print(sandbox.compact(result.get("summary", result)))


if __name__ == "__main__":
    main()
