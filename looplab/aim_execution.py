"""Stage A PTC plan. Use a serial GPU runner and a single CPU grading worker."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from .aim_schedule import NEW, ROOT, SEEDS, fit, gates, read, save
from .fetch import digest

DORY = {
    "Frozen": "frozen", "S0": "s0-64000-421", "D421": "D-64000-421",
    "D422": "D-64000-422", "J421": "s0-D-64000-421", "J422": "s0-D-64000-422",
}
QWEN = {
    "Frozen": ("b06/eval/frozen", None),
    "S0": ("b07/eval-1e-5/s0-421", "b07/fits/ptc-s0-1e-5-421-64000"),
    "D421": ("b06/eval/D-421", "b06/fits/ptc-D-1e-4-421-64000"),
    **{f"J{s}": (f"b08/eval-1e-5/s0-D-{s}", f"b08/fits/ptc-s0-D-1e-5-{s}-64000")
       for s in SEEDS[:2]},
}
ALIAS = {"s0": "S0", "D": "D", "s0-D": "J", "offset": "O", "s0-offset": "SO",
         "offset-D": "OD"}


def control(system, name):
    if system == "qwen":
        run, folder = QWEN[name]
        return Path("runs") / run, (Path("runs") / folder / "last.pt" if folder else None)
    if system == "k1":
        if name != "Frozen":
            raise ValueError("No archived K1 controls")
        return None, None
    run = DORY[name]
    base = "b08" if name == "D422" else "ptc04"
    return run, (Path("runs") / base / "fits" / run / "last.pt" if name != "Frozen" else None)


def grade(cpu, label, module, dest):
    for replay in (1, 2):
        cpu(f"grade{replay}-{label}", module, ["grade", replay, "--out", dest])
    meta = read(dest / "summary.json")
    if digest(dest / "flags.json") != meta.get("sha256", meta)["flags"]:
        raise ValueError("Changed grading flags")
    counts = {k: sum(r["passed"] for r in v) for k, v in read(dest / "flags.json").items()}
    if any(meta[k]["passed"] != v for k, v in counts.items()):
        raise ValueError("Grading summaries differ")
    print("GRADED", label, counts, flush=True)
    return counts


def endpoint(run, cpu, pool, system, name, record=None):
    dest = ROOT / "eval" / system / name
    label = f"{system}-{name}"
    qwen = system == "qwen"
    kind = "qwen" if qwen else "dory"
    module = f"aim_{kind}_eval"
    if record:
        archive, path = None, Path(record["path"]) / "last.pt"
    else:
        archive, path = control(system, name)
    flags = ["--updates", path] if path else []
    args = ["run", "--out", dest, *flags]
    if archive:
        args.extend(["--archive", archive])
    if not qwen:
        args.extend(["--passes", system[1]])
    (cpu if qwen and archive else run)("eval-" + label, module, args)
    text = read(dest / "text.json")
    if text["checkpoint"] != (digest(path) if path else None):
        raise ValueError("Drift checkpoint mismatch")
    reference = ROOT / "eval" / system / "Frozen" / "text.json"
    drifts = {k: mean(text[k]) - mean(read(reference)[k])
              for k in ("bare", "eot" if qwen else "bos")}
    item = dict(path=dest.as_posix(), fit=record, archive=str(archive) if archive else None,
                checkpoint=text["checkpoint"], drift=drifts)
    task = pool.submit(grade, cpu, label, module, dest)
    if system != "k1":
        reuse = system == "k4" and name in ("Frozen", "D422")
        folder = dest / "pointers"
        (cpu if reuse else run)("pointer-" + label, "aim_pointers",
                                [kind, "--out", folder, *flags, *(["--archive"] if reuse else [])])
        result = read(folder / "summary.json")
        if result["n"] != 100 or digest(folder / "trials.json") != result["trials"]:
            raise ValueError("Invalid pointer trial set")
    return item, task


def safe(drifts, a1):
    return max(drifts.values()) <= 0.05 and a1 >= 75


def dory_screen(winner):
    return [winner, *(v for v in ("1e-5", "3e-6") if float(v) < float(winner))]


def schedule(run, cpu):
    gates()
    a1 = read(ROOT / "a1.json")
    result = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        for system in ("k4", "qwen", "k1"):
            offset = a1[system]["best"]
            block = result[system] = dict(endpoints={}, selected=offset)
            endpoints = block["endpoints"]
            futures = {}

            def add(name, arm=None, seed=421, rate=None):
                if name in endpoints:
                    raise ValueError("Duplicate endpoint")
                rec = fit(run, system, "ptc", arm, seed, rate or offset) if arm else None
                info, pending = endpoint(run, cpu, pool, system, name, rec)
                endpoints[name] = info
                futures[name] = pending
                save("a3-part", result)
                for f in futures.values():
                    if f.done():
                        f.result()
                return info

            if system == "qwen":
                for name in QWEN:
                    add(name)
                # Compare at 1e-4 even if the sweep winner is lower. Select
                # solely by A1 and drift. Never select by PTC or LOGIC scores.
                candidates = sorted({offset, "3e-6", "1e-6", *a1[system]["sweep"]},
                                    key=float, reverse=True)
                tested = {}
                for rate in dict.fromkeys(["1e-4"] + [v for v in candidates if float(v) <= float(offset)]):
                    name = f"O421-{rate}"
                    info = add(name, "offset", 421, rate)
                    score = futures[name].result()["a1"]
                    tested[rate] = safe(info["drift"], score)
                    if tested[rate] and float(rate) <= float(offset) and (offset in tested):
                        break
                eligible = [v for v in tested if tested[v] and float(v) <= float(offset)]
                if not eligible:
                    raise ValueError("No Qwen offset rate passed retention")
                offset = max(eligible, key=float)
                block.update(selected=offset, screening=tested)
                save("a3-part", result)
                print("PTC SELECTED", system, block["selected"], flush=True)
                add("O422", "offset", 422)
                for seed in SEEDS[:2]:
                    add(f"OD{seed}", "offset-D", seed)
            else:
                for name in (DORY if system == "k4" else ("Frozen",)):
                    add(name)
                if system == "k1":
                    for arm in ("s0", "D", "s0-D"):
                        add(ALIAS[arm] + "421", arm)
                tested = {}
                for rate in dory_screen(offset):
                    name = f"O421-{rate}"
                    info = add(name, "offset", 421, rate)
                    tested[rate] = safe(info["drift"], futures[name].result()["a1"])
                    if tested[rate]:
                        break
                offset = rate
                block.update(selected=offset, screening=tested)
                save("a3-part", result)
                print("PTC SELECTED", system, offset, tested, flush=True)
                if system == "k4":
                    add("O422", "offset", 422)
                    for seed in SEEDS[:2]:
                        add(f"SO{seed}", "s0-offset", seed)
                for seed in (SEEDS[:2] if system == "k4" else (421,)):
                    add(f"OD{seed}", "offset-D", seed)
            for name, pending in futures.items():
                endpoints[name]["counts"] = pending.result()
            save("a3-part", result)
    save("a3", result)
