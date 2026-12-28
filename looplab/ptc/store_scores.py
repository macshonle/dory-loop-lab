"""Match supplied generations to both archived K4 arms by subject and world."""

import json
from itertools import combinations
from pathlib import Path

from ..fetch import SPEC, digest
from ..store import autonomous
from . import confirm, measure, protocol, sandbox
from .store_control import ARMS, OUT, STORE

LADDER = ("forced", *ARMS, "auto")


def supplied(arm, generation, label):
    if generation["stop"] != "eos":
        return False, {"ok": False, "failure": "cap"}
    if arm == ARMS[1]:
        code = protocol.extract(generation["text"])
        if code is None:
            return False, {"ok": False, "failure": "extract"}
        trial = sandbox.execute(code, [], None, seed=421, split="heldout")
    else:
        trial = {"ok": True, "value": generation["text"]}
    # Share the store grader exactly. No evidence trace is needed here.
    correct = autonomous.StoreTask(None, "", "", label).score(trial.get("value"))
    return trial["ok"] and correct["answer_correct"], trial


def archives():
    forced = Path("runs/store-probe-v1")
    auto = Path("runs/ptc-baseline-v1")
    for path, name, field in [
        (forced, "predictions.jsonl", "predictions"),
        (auto, "trials.jsonl", "trials"),
    ]:
        meta = json.loads((path / "summary.json").read_text())
        if digest(path / name) != meta[field]:
            raise ValueError("Mismatched archive")
    probe = json.loads((forced / "summary.json").read_text())
    job = json.loads((auto / "manifest.json").read_text())
    store = STORE / "manifest.json"
    if (
        probe["K"] != 4
        or probe["model"] != SPEC["revision"]
        or job["model"] != SPEC["revision"]
        or job["store"] != digest(store)
        or probe["store"] != json.loads(store.read_text())["sha256"]
        or digest(auto / "manifest.json") != meta["manifest"]
    ):
        raise ValueError("Unexpected model or data")
    choices = {}
    for line in (forced / "predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        choices[row["split"], row["qid"], row["pid"]] = row
    programs = {}
    for line in (auto / "trials.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["k"] == 4 and row["shot"] == 1 and row["family"] == "store":
            programs[row["split"], row["qid"], row["pid"], row["world"]] = row
    if (len(choices), len(programs)) != (64, 84):
        raise ValueError("Incomplete archives")
    return choices, programs


def switches(rows):
    by_id = {}
    for row in rows:
        if row["split"] == "counterfactual":
            pair = by_id.setdefault((row["qid"], row["pid"]), {})
            if row["world"] in pair:
                raise ValueError("Duplicate snapshot")
            pair[row["world"]] = row
    return [
        dict(
            qid=q,
            pid=p,
            **{a: pair["original"][a] and pair["edited"][a] for a in LADDER},
        )
        for (q, p), pair in by_id.items()
    ]


def summarize(rows):
    originals = [r for r in rows if r["world"] == "original"]
    groups = {"originals": originals, "worlds": rows, "switches": switches(rows)}
    groups.update(
        {
            s: [r for r in originals if r["split"] == s]
            for s in sorted({r["split"] for r in rows})
        }
    )
    groups["edited"] = [r for r in rows if r["world"] == "edited"]
    out = {"closed": confirm.paired(originals, "closed", "forced")}
    for group, part in groups.items():
        out[group] = {
            "n": len(part),
            "counts": [sum(r[a] for r in part) for a in LADDER],
            "pairs": {
                a + "/" + b: [
                    confirm.paired(part, a, b, lambda r, k=k: r[k])
                    for k in ("qid", "pid")
                ]
                for a, b in combinations(LADDER, 2)
            },
        }
    return out


def grade(pairs, plan, results):
    forced, auto = archives()
    trials = []
    for i, (case, world) in enumerate(pairs):
        identity = {k: case[k] for k in ("split", "qid", "pid")}
        key = tuple(identity.values())
        choice = forced[key]
        if any(choice[k] != case[k] for k in ("gold", "edited")):
            raise ValueError("Archived target mismatch")
        script = auto.pop((*key, world))
        answer = "gold" if world == "original" else "edited"
        option = "original" if world == "original" else "change"
        row = dict(
            **identity,
            world=world,
            closed=choice["closed"]["choice"] == case["gold"],
            forced=choice[option]["choice"] == case[answer],
            auto=script["bucket"] == "pass",
            auto_cap=script["stop"] == "cap",
        )
        label = case[world + "_text"]
        if row["auto"] != (script["returned"] == label):
            raise ValueError("Label-only and grounded scores differ")
        for arm, k, cap, prompts in plan:
            row[arm], row[arm + "_trial"] = supplied(
                arm, results[k, cap, prompts[i]], label
            )
        trials.append(row)
    if auto:
        raise ValueError("Unmatched archive rows")
    report = summarize(trials)
    report["costs"] = measure.costs(plan, results)
    report["auto_caps"] = sum(r["auto_cap"] for r in trials)
    (OUT / "trials.jsonl").write_text(
        "".join(sandbox.compact(r) + "\n" for r in trials)
    )
    (OUT / "summary.json").write_text(sandbox.compact(report) + "\n")
    for k, v in report.items():
        print(
            k,
            v
            if k in ("originals", "switches", "worlds", "costs", "closed", "auto_caps")
            else v["counts"],
        )
