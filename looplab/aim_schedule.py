"""Serial Stage A helpers. Use existing 16k rate selection before 64k fits.

The caller supplies a per-process runner (label, module, argv) and stores
private output under runs/. The long reset condition changes context only.
"""
import json
import math
from pathlib import Path
from statistics import mean

from .fetch import digest

ROOT = Path("runs/aim2")
SEEDS = (421, 422, 423)
RATES = ("1e-5", "3e-5", "1e-4", "3e-4", "1e-3")
SYSTEMS = ("k4", "qwen", "k1")
BASE = ("s0", "D", "s0-D")
NEW = ("offset", "s0-offset", "offset-D")


def read(p):
    return json.loads(p.read_bytes())


def save(name, data):
    p = ROOT / (name + ".json")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(p)


def gates():
    for prefix in ("dory", "qwen"):
        state = read(ROOT / f"{prefix}-gate.json")
        for f, expected in state["source"].items():
            if digest(Path(__file__).with_name(f)) != expected:
                raise ValueError(f"Changed training source {f}")
        if prefix == "dory":
            for k in ("1", "4"):
                results = state["depths"][k]
                if results["offset"]["params"] != 2162688:
                    raise ValueError("Dory offset count")
                for arm in NEW[1:]:
                    a, b, c = results[arm]["exact"]
                    if not all(len(x["offsets"]) == 11 and min(x["offsets"]) > 0 for x in (a, b)):
                        raise ValueError("Dory site gradient")
                    if len(c) != 64 or results[arm]["zero"] != results["s0"]["zero"]:
                        raise ValueError("Dory parity")
        else:
            if state["params"]["offset"] != 12582912 or not state["layout"]["exact"]:
                raise ValueError("Qwen state count or layout")
            for arm in NEW:
                a, b, c = state["arms"][arm]
                if a["logits"] != state["frozen"] or len(c["readout"]) != 64:
                    raise ValueError("Qwen parity")
                if not all(x["nonzero_offset"] == 24 for x in (a, b)):
                    raise ValueError("Qwen site gradient")


def select(sweep):
    """Return (winner, one permitted extension). Lower rate breaks an exact tie."""
    best = min(sweep, key=lambda x: (sweep[x]["score"], float(x)))
    edge = {RATES[0]: "3e-6", RATES[-1]: "3e-3"}
    return best, edge.get(best) if len(sweep) == len(RATES) else None


def rates(system, arm, offset, task):
    group = {}
    if "offset" in arm:
        group["offset"] = offset
    if "s0" in arm:
        group["s0"] = "1e-5" if system == "qwen" else "3e-4"
    if "D" in arm:
        if system == "qwen":
            group["d"] = "1e-4" if task == "ptc" else "3e-4"
        else:
            group["d"] = "3e-4" if arm == "s0-D" else "1e-3"
    if task == "ptc" and system != "qwen":
        for key in ("s0", "d"):
            if key in group:
                group[key] = "1e-4"
    return group


def fit(run, system, task, arm, seed, offset=None, budget=64000, overrides=None):
    if system not in SYSTEMS or arm not in (*BASE, *NEW, "frozen"):
        raise ValueError("Unknown arm")
    active = rates(system, arm, offset, task)
    if overrides:
        active.update(overrides)
    suffix = "-".join(active.values())
    label = f"{system}-{task}-{arm}-{seed}-{budget}" + ("-" + suffix if suffix else "")
    folder = ROOT / "fits" / label
    args = ["--task", task, "--arm", arm, "--seed", seed, "--budget", budget, "--out", folder]
    for name, rate in active.items():
        args += ["--lr-" + name, rate]
    if system == "qwen":
        run(label, "aim_qwen", ["train", *args])
    else:
        run(label, "aim_dory", ["--passes", system[1], *args])
    s = read(folder / "summary.json")
    c = s["config"]
    if (c["arm"], c["seed"], c["task"], c["budget"]) != (arm, seed, task, budget):
        raise ValueError(label)
    if system == "qwen":
        if c["boundary"] is not None or any(c["lr_" + k] != float(v) for k, v in active.items()):
            raise ValueError(label)
    elif c["passes"] != int(system[1]) or not c["bos"] or c["rates"] != {
        k: float(v) for k, v in active.items()
    }:
        raise ValueError(label)
    record = dict(path=folder.as_posix(), rates=active, seed=seed)
    if arm != "frozen":
        trace = s["trace"]
        if (not c["deterministic"] or len(trace) != c["steps"] or
                s["targets"] != budget or sum(t["labels"] for t in trace) != budget):
            raise ValueError("Budget or determinism")
        for i, t in enumerate(trace):
            factor = (1 + math.cos(math.pi * (i/(len(trace)-1)))) / 2
            if not math.isfinite(t["nll"]) or not 0 < t["norm"] < math.inf:
                raise ValueError("Invalid trace")
            for name, rate in active.items():
                if t["lr_" + name] != float(rate) * factor:
                    raise ValueError("Schedule mismatch")
        record.update(weights=s["weights"], params=s["params"], checkpoint=digest(folder / "last.pt"))
    val = s["valid"]
    if task == "ptc":
        if val["rows"] != 78 or val["targets"] != (7167 if system == "qwen" else 7068):
            raise ValueError("Invalid validation")
        record.update(score=val["nll"])
    else:
        if len(val["rest"]) != (128 if task == "curve" else 32):
            raise ValueError("Wrong text panel")
        record.update(score=mean(val["rest"]), last=mean(val["last32"]))
    print("CHECKED", label, record["score"], flush=True)
    return record


def repeat(run, system, task, arm, rate):
    items = [fit(run, system, task, arm, seed, rate) for seed in SEEDS]
    if "D" not in arm and len({x["weights"] for x in items}) != 1:
        raise ValueError("Identical starts differ across seeds")
    return items


def a1(run):
    gates()
    result = {}
    for system in SYSTEMS:
        item = result[system] = dict(sweep={})
        for rate in RATES:
            item["sweep"][rate] = fit(run, system, "curve", "offset", 421, rate, 16000)
        winner, extra = select(item["sweep"])
        if extra:
            item["sweep"][extra] = fit(run, system, "curve", "offset", 421, extra, 16000)
            winner, _ = select(item["sweep"])
        print("SELECTED", system, winner, flush=True)
        item["best"] = winner
        save("a1-part", result)
        item["offset"] = repeat(run, system, "curve", "offset", winner)
        if system == "k1":
            item["frozen"] = fit(run, system, "curve", "frozen", 421)
            for arm in BASE:
                item[arm] = repeat(run, system, "curve", arm, winner)
        save("a1-part", result)
    save("a1", result)


def a2(run):
    gates()
    a = read(ROOT / "a1.json")
    result = {}
    for system in ("k4", "qwen"):
        arms = (*BASE, *NEW) if system == "k4" else NEW
        block = result[system] = {}
        if system == "k4":
            block["frozen"] = fit(run, system, "long", "frozen", 421)
        for mode in ("long", "reset"):
            group = block[mode] = {}
            for arm in arms:
                group[arm] = repeat(run, system, mode, arm, a[system]["best"])
                save("a2-part", result)
    save("a2", result)
