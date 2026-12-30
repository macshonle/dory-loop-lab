"""Run the two B2 LR screens, matched CE fit and frozen stacks on one GPU."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import mean

from . import aim_execution, aim_stage, b2_eval, b2_stats, ctx_eval
from .aim_schedule import read
from .b2_eval import ROOT
from .fetch import digest


def extension(bos, kl, frozen):
    """Single extension per teacher with BOS retention taking priority."""
    if bos > .05:
        return "low"
    if kl > .5 * frozen:
        return "high"
    return ""


def select(scores):
    """The only inputs are development KL, two drift means and the binary A1 gate."""
    eligible = {n: v for n, v in scores.items() if v["retained"]}
    # If every fit fails, preserve the failure and use the minimum KL fit only
    # for the requested diagnostic comparisons and stacks.
    candidates = eligible or scores
    name = min(candidates, key=lambda k: (candidates[k]["kl"], candidates[k]["rate"]))
    return dict(name=name, retained=bool(eligible), candidates=scores)


def grade(name):
    for i in (1, 2):
        aim_stage.cpu(f"b2-grade{i}-{name}", "b2_eval", ["grade", i, "--name", name])
    if name in ("teacher", "ce"):
        print("Parity", name, b2_stats.parity(name), flush=True)
    receipt = read(ROOT / "eval" / name / "summary.json")
    return receipt["a1"]["passed"]


def evaluate(run, name):
    run("b2-eval-" + name, "b2_eval", ["run", "--name", name])
    text = read(ROOT / "eval" / name / "text.json")
    if text["checkpoint"] != digest(b2_eval.checkpoint(name)):
        raise ValueError("Evaluation checkpoint mismatch")
    frozen = read(ctx_eval.ROOT / "eval/frozen/text.json")
    if text["manifest"] != frozen["manifest"]:
        raise ValueError("Changed drift documents")
    return {k: mean(text[k])-mean(frozen[k]) for k in ("bare", "bos")}


def sweep(run, pool):
    b2_stats.parity("teacher")
    tasks, scores = {}, {"o": {}, "ctx": {}}

    def fit(name):
        run("b2-fit-" + name, "b2_fit", [name])
        s = read(ROOT / "fits" / name / "summary.json")
        c = s["config"]
        if (c["trainer"] != digest(Path(__file__).with_name("b2_fit.py")) or c["name"] != name
                or s["targets"] != 64000 or len(s["trace"]) != 703 or s["valid"]["targets"] != 7068):
            raise ValueError("Incomplete B2 fit")
        drifts = evaluate(run, name)
        tasks[name] = pool.submit(grade, name)
        print("Validation", name, s["valid"], drifts, flush=True)
        if name == "ce":
            return
        teacher = c["teacher"]
        meta = read((ROOT if teacher == "o" else ctx_eval.ROOT) / "cache.json")
        if c["cache"] != meta["sha256"]:
            raise ValueError("Teacher cache mismatch")
        kl = s["valid"][teacher]
        scores[teacher][name] = dict(kl=kl, rate=c["rate"], drift=drifts)
        return extension(drifts["bos"], kl, meta["frozen"]["kl"])

    for teacher in ("o", "ctx"):
        suffix = fit(teacher)
        if suffix:
            fit(teacher + suffix)
    fit("ce")
    selected = {}
    for key, fits in scores.items():
        for name, item in fits.items():
            item["retained"] = aim_execution.safe(item["drift"], tasks[name].result())
        selected[key] = select(fits)
    print("Selected", selected, flush=True)
    record = ROOT / "selection.json"
    if record.exists() and read(record) != selected:
        raise ValueError("Previous B2 selection differs")
    record.write_text(json.dumps(selected, indent=2, allow_nan=False), encoding="utf8")
    parent = selected["o"]["name"]
    for name in ("stack", "snapstack"):
        aim_stage.cpu("b2-compose-" + name, "b2_adapter", [name, "--parent", parent])
        evaluate(run, name)
        tasks[name] = pool.submit(grade, name)
    for task in tasks.values():
        task.result()
    aim_stage.cpu("b2-stats", "b2_stats", ["--o", parent, "--ctx", selected["ctx"]["name"]])


def main(run=aim_stage.run):
    with ThreadPoolExecutor(max_workers=1) as pool:
        evaluate(run, "teacher")
        check = pool.submit(grade, "teacher")
        run("b2-cache", "b2_cache", [])
        check.result()
        sweep(run, pool)


if __name__ == "__main__":
    main()
