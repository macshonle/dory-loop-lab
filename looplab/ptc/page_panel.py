"""Seal A3 before inference, run paired stateful retries, then replay on CPU."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..fetch import digest
from . import confirm, greedy, hateoas, hateoas_v2, measure, sandbox
from . import confirm_pages as panel
from .pack_audit import SEEDS

PACK = Path("data/ptc-train-v1")
PACK_HASH = "c13ecded56c6843e314a9f8c06bceac88e1463611d692c96d21acf26384b649d"
OUT = Path("runs/pages-confirm-v1")
BATCH = 10


def disjoint():
    if digest(PACK / "manifest.json") != PACK_HASH:
        raise ValueError("Wrong PTC pack")
    manifest = json.loads((PACK / "manifest.json").read_text())
    fresh = [s for group in panel.seeds().values() for s in group]
    old = (
        set(range(900, 934))
        | set(range(1200, 1209))
        | set(range(420, 424))
        | set(range(10420, 10424))
    )
    if (
        len(set(fresh)) != 60
        or old.intersection(fresh)
        or any(s in r for s in fresh for r in SEEDS.values())
    ):
        raise ValueError("Seed overlap")
    handles = set()
    for family, seeds in panel.seeds().items():
        for seed in seeds:
            t = panel.task(family, seed, "flat")
            if family == "planner":
                handles.update(t._slots)
            else:
                handles.update(
                    t._ref(k) for k in ("project", "source", "manifest", "check")
                )
                handles.update((t._ref("receipt", 1), t._ref("check", 1)))
    if len(handles) != 600:
        raise ValueError("Duplicate handles")
    for split, spec in manifest["splits"].items():
        path = PACK / (split + ".jsonl")
        if digest(path) != spec["sha256"]:
            raise ValueError("Pack drift")
        text = path.read_text()
        if any(json.loads(s)["seed"] in fresh for s in text.splitlines()) or any(
            h in text for h in handles
        ):
            raise ValueError("Pack overlap")
    return len(handles)


def controls(key):
    f, seed, arm = key
    world = panel.task(*key)
    other = panel.task(*key)
    if world.prompt != panel.task(f, seed, "flat").prompt:
        raise ValueError("Goal mismatch")

    def run(t, code):
        return hateoas.execute(
            t, seed, {"text": code, "n_in": 0, "emitted": 0, "stop": "eos"}
        )

    script = (
        world.page_reference
        if f == "partial" and arm == "page_with_index"
        else world.reference
    )
    ref = run(world, script)
    nulls = [run(other, "return null;") for _ in range(2)]
    if (
        ref["bucket"] != "pass"
        or ref["illegal"]
        or ref["blocked"]
        or any(x["bucket"] == "pass" or not x["outcome"]["ok"] for x in nulls)
    ):
        raise ValueError("Bad controls")
    return greedy.fingerprint([key, ref, nulls])


def schedule(pool, logs):
    requests = {
        key: panel.render(
            world, key[2], logs[key][-1]["outcome"] if logs[key] else None
        )
        for key, world in pool.items()
        if not logs[key] or logs[key][-1]["bucket"] != "pass"
    }
    plan = [
        (
            f"{family}-{arm}",
            4,
            hateoas.LIMIT,
            [s for (f, _, a), s in requests.items() if f == family and a == arm],
        )
        for family in panel.TYPES
        for arm in panel.ARMS
    ]
    return requests, plan


def evaluate(pool, stamp, engine=None):
    logs = {k: [] for k in pool}
    costs = []
    for turn in (1, 2):
        req, plan = schedule(pool, logs)
        if not req:
            break
        folder = OUT / f"turn-{turn}"
        if engine is not None:
            greedy.generate(engine, folder, plan, stamp, batch=BATCH)
        results = confirm.dispatch("grade", folder, plan, stamp, BATCH)
        costs.append(measure.costs(plan, results))
        for key, text in req.items():
            generated = results[4, hateoas.LIMIT, text]
            trial = hateoas.execute(pool[key], key[1], generated)
            logs[key].append({**trial, "stop": generated["stop"]})
    rows = []
    for key, turns in logs.items():
        family, seed, arm = key
        rows.append(
            {
                "family": family,
                "seed": seed,
                "arm": arm,
                "goal": pool[key].prompt,
                "stage": getattr(pool[key], "stage", None),
                "turns": turns,
            }
        )
    raw = "".join(sandbox.compact(r) + "\n" for r in rows).encode()
    path = OUT / "traces.jsonl"
    if path.exists() or engine is None:
        if path.read_bytes() != raw:
            raise ValueError("Trace replay drift")
    else:
        path.write_bytes(raw)
    return rows, costs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "run", "grade"))
    args = ap.parse_args()
    checked = disjoint()
    pool = panel.worlds()
    _, plan = schedule(pool, {k: [] for k in pool})
    config = {
        "batch": BATCH,
        "seeds": panel.seeds(),
        "turns": 2,
        "pack": PACK_HASH,
        "handles": checked,
        "protocol": hateoas_v2.contract(),
    }
    freeze = args.action == "freeze"
    stamp = confirm.seal(OUT, [panel.__file__, __file__], plan, config, freeze=freeze)
    checks = OUT / "controls.json"
    if freeze:
        with ThreadPoolExecutor(max_workers=4) as workers:
            receipts = list(workers.map(controls, pool))
        result = {
            **stamp,
            "reference": len(receipts),
            "null_pass": 0,
            "receipts": greedy.fingerprint(receipts),
        }
        checks.write_text(sandbox.compact(result) + "\n")
        print(result)
        return
    audit = json.loads(checks.read_text())
    if (
        audit["reference"] != 180
        or audit["null_pass"] != 0
        or audit["seal"] != stamp["seal"]
    ):
        raise ValueError("Missing or mismatched checks")
    if args.action == "run":
        with greedy.exclusive(confirm.LOCK):
            evaluate(pool, stamp, greedy.Greedy(confirm.MODEL))
    else:
        from . import confirm_stats

        rows, costs = evaluate(pool, stamp)
        summary = confirm_stats.summarize(rows)
        (OUT / "tables.md").write_text(confirm_stats.tables(summary))
        (OUT / "summary.json").write_text(
            sandbox.compact({"results": summary, "costs": costs}) + "\n"
        )


if __name__ == "__main__":
    main()
