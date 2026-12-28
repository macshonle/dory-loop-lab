"""Frozen paired binding and blocked-workspace controls, with a CPU-only replay."""

import argparse
import json
from pathlib import Path

from ..fetch import SPEC, digest
from . import affordance_stats as stats
from . import greedy, measure, sandbox
from . import hateoas as v1
from .partial import Partial

FAMILIES = {**v1.FAMILIES, "partial": Partial}
PREVIOUS = "728c2714c1ae7a80302a3cf49d4ee36fd42ebcd666ec1f7f288a89e6b41854e3"
BINDING = (
    "\nAll operation names are reserved. Never use an operation name as a variable. "
    "Bind results to r0, r1, r2, ... only, e.g. const r0 = await toolName({argumentName: value}); "
    "Read fields as r0.fieldName. The final write returns an object. "
    "Return ONLY its receipt string, e.g. return r3.receipt; "
    "using the actual final result variable. Never return the object."
)


def contract():
    return {
        **v1.contract(),
        **{
            p: digest(Path(__file__).with_name(p))
            for p in ("hateoas_v2.py", "partial.py", "affordance_stats.py")
        },
    }


def prompt(task, arm, prior=None):
    text = v1.prompt(task, arm, prior)
    marker = "\nAvailable operations\n"
    text = text.replace(marker, BINDING + marker, 1)
    if isinstance(task, Partial):
        text = text.replace(
            task.prompt,
            task.prompt
            + "\nInitial blocked request (data only):\n"
            + v1.feedback(task.initial),
            1,
        )
    return text


def worlds():
    return {
        (f, s, a): cls(s, a)
        for f, cls in FAMILIES.items()
        for s in stats.PANEL[f]
        for a in v1.ARMS
    }


def controls():
    def once():
        audit = []
        pool = worlds()
        for (f, s, a), task in pool.items():
            if task.prompt != pool[f, s, v1.ARMS[1 - v1.ARMS.index(a)]].prompt:
                raise ValueError("Unpaired goal")
            program = (
                task.page_reference
                if f == "partial" and a == "page"
                else task.reference
            )
            request = prompt(task, a)
            fresh = FAMILIES[f](s, a)

            def run(t, code, seed=s):
                return v1.execute(
                    t, seed, {"text": code, "n_in": 0, "emitted": 0, "stop": "eos"}
                )

            ref = run(task, program)
            nulls = [run(fresh, "return null;") for _ in range(2)]
            if (
                ref["bucket"] != "pass"
                or ref["illegal"]
                or ref["blocked"]
                or (f == "partial" and a == "page" and not ref["why"])
                or any(n["bucket"] == "pass" for n in nulls)
            ):
                raise ValueError(f"Failed controls for {f} {s} {a}")
            audit.append([request, ref, nulls])
        return audit

    a = once()
    if a != once():
        raise ValueError("Nondeterministic controls")
    return {
        "hash": greedy.fingerprint(a),
        "reference": len(a),
        "null_pass": 0,
        "replays": len(a),
        "contract": greedy.fingerprint(contract()),
    }


def evaluate(root, engine=None):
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
                v1.LIMIT,
                [s for (f, _, a), s in jobs.items() if f == name and a == arm],
            )
            for name in FAMILIES
            for arm in v1.ARMS
        ]
        if engine is not None:
            greedy.generate(engine, folder, plan, pinned, batch=9)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if manifest != {
            **pinned,
            "model": SPEC["revision"],
            "greedy": pinned["greedy.py"],
            "batch": 9,
            "plan": greedy.fingerprint(plan),
        }:
            raise ValueError("Changed run contract")
        generated = greedy.read(folder, plan)
        timing += measure.costs(plan, generated)
        for key, request in jobs.items():
            trials[key].append(
                v1.execute(pool[key], key[1], generated[4, v1.LIMIT, request])
            )
    rows = []
    for (f, s, a), turns in trials.items():
        row = {"family": f, "seed": s, "arm": a, "turns": turns}
        if f == "partial":
            task = pool[f, s, a]
            row.update(setup=task.initial, stage=task.stage)
        rows.append(row)
    summary = stats.summarize(rows)
    payload = "".join(sandbox.compact(row) + "\n" for row in rows).encode()
    log = root / "traces.jsonl"
    if engine is not None:
        log.write_bytes(payload)
    elif log.read_bytes() != payload:
        raise ValueError("Replay changed")
    return {
        "traces": digest(log),
        "summary": summary,
        "timing": timing,
        "contract": greedy.fingerprint(pinned),
    }


def compare(root, baseline):
    def read(path, expected):
        if digest(path) != expected:
            raise ValueError("Changed trace file")
        return [json.loads(line) for line in path.read_bytes().splitlines()]

    before = read(baseline / "traces.jsonl", PREVIOUS)
    after = read(
        root / "traces.jsonl",
        json.loads((root / "summary.json").read_bytes())["traces"],
    )
    return {"baseline": stats.summarize(before), "paired": stats.compare(before, after)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("controls", "generate", "replay", "compare"))
    ap.add_argument("--out", type=Path, default=Path("runs/hateoas-v2"))
    ap.add_argument("--baseline", type=Path, default=Path("runs/hateoas-v1"))
    ap.add_argument("--model", type=Path, default=Path("../dory2/bf16"))
    ap.add_argument("--lock", type=Path, default=Path("../atlas/.metal.lock"))
    a = ap.parse_args()
    control = a.out / "controls.json"
    if a.command == "controls":
        a.out.mkdir(exist_ok=True, parents=True)
        result = controls()
        control.write_text(sandbox.compact(result) + "\n")
    else:
        if json.loads(control.read_bytes())["contract"] != greedy.fingerprint(
            contract()
        ):
            raise ValueError("Run controls for this code first")
        summary = a.out / "summary.json"
        if a.command == "generate":
            with greedy.exclusive(a.lock):
                result = evaluate(a.out, greedy.Greedy(a.model))
            summary.write_text(sandbox.compact(result) + "\n")
        elif a.command == "compare":
            result = compare(a.out, a.baseline)
            (a.out / "paired.json").write_text(sandbox.compact(result) + "\n")
        else:
            result = evaluate(a.out)
            if result != json.loads(summary.read_bytes()):
                raise ValueError("Replay summary changed")
    print(sandbox.compact(result.get("summary", result)))


if __name__ == "__main__":
    main()
