"""Score autonomous programs once in each fresh fixture and paired SQLite world."""

import json
from collections import Counter
from pathlib import Path

from ..fetch import digest
from ..store.autonomous import StoreTask
from . import greedy, lookups, measure, workflows
from .protocol import LIMITS
from .sandbox import compact


def instances(identity, cases, db, edited):
    family = identity["family"]
    if family == "store":
        case = cases[identity["qid"], identity["pid"]]
        for world, conn in (("original", db), ("edited", edited)):
            if world == "edited" and not case["edited"]:
                continue
            yield (
                world,
                StoreTask(conn, case["name"], case["relation"], case[world + "_text"]),
                421,
                "heldout",
            )
    else:
        seed = identity["seed"]
        split = identity["split"]
        mod = workflows if family == "workflow" else lookups
        task = mod.generate(seed, split, identity["template"], identity["renamed"])
        yield "original", task, seed // 2 if family == "workflow" else seed, split


def score(identity, k, shot, generation, world, task, seed, split):
    bucket, trial, sec = measure.run(
        task, generation, family=identity["family"], seed=seed, split=split
    )
    score = trial.get("score", {})
    milestones = score.get("milestones", {})
    return {
        **identity,
        "world": world,
        "k": k,
        "shot": shot,
        "bucket": bucket,
        "returned": trial.get("value"),
        "answer_correct": bool(milestones.get("answer")),
        "grounded": bool(score.get("grounded", False)),
        "script_sha256": greedy.fingerprint(generation["text"]),
        "latency_s": sec,
        "calls": len(trial["events"]),
        "stop": generation["stop"],
        "trial": trial,
    }


def secondary(rows):
    result = {}
    for family in ("knowledge", "workflow", "store"):
        sample = [x for x in rows if x["family"] == family]
        result[family] = {
            "buckets": measure.counters(sample),
            "calls": sum(x["calls"] for x in sample),
            "caps": sum(x["stop"] == "cap" for x in sample),
            "hazards": dict(
                Counter(
                    v
                    for x in sample
                    for v in set(x["trial"].get("score", {}).get("minefields", ()))
                )
            ),
            "errors": dict(
                Counter(
                    x["trial"]["error"]["kind"] for x in sample if not x["trial"]["ok"]
                )
            ),
            "vm_and_grader_s": sum(x["latency_s"] for x in sample),
        }
    return result


def grade(folder, plan, requests, cases, db, edited, manifest):
    from .paired import summarize

    job = json.loads((folder / "manifest.json").read_bytes())
    if any(job[k] != v for k, v in manifest.items()) or job["greedy"] != digest(
        greedy.__file__
    ):
        raise ValueError("Generation contract changed")
    results = greedy.read(folder, plan)
    cases = {(c["qid"], c["pid"]): c for c in cases}
    rows = []
    log = folder / "trials.jsonl"
    tmp = log.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for identity, k, shot, prompt in requests:
            output = results[k, LIMITS[identity["family"]], prompt]
            for world, task, seed, split in instances(identity, cases, db, edited):
                row = score(identity, k, shot, output, world, task, seed, split)
                rows.append(row)
                print(compact(row), file=f, flush=True)
            if len(rows) % 50 == 0:
                print("graded", len(rows), flush=True)
    summary = summarize(rows)
    tmp.replace(log)
    summary.update(
        {
            "details": secondary(rows),
            "costs": measure.costs(plan, results),
            "manifest": digest(folder / "manifest.json"),
            "trials": digest(log),
            "grader": {
                f: digest(Path(__file__).with_name(f))
                for f in (
                    "grading.py",
                    "callee.mjs",
                    "measure.py",
                    "baseline_scores.py",
                    "paired.py",
                )
            },
        }
    )
    (folder / "summary.json").write_text(compact(summary) + "\n")
    print(compact(summary["by_budget"]))
