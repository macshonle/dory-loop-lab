"""One GPU job at a time, with a separate CPU queue for the two grading passes."""

from concurrent.futures import ThreadPoolExecutor
import json
import math
from statistics import mean

from . import aim_execution, aim_stage, b3_eval, b3_fit, ctx_state
from .aim_schedule import read
from .b3_fit import ROOT
from .fetch import digest
from .paper_confirm import _pin

FAMILIES = ("od", "j")


def candidate(name, kl, drift, a1):
    if (name not in b3_fit.FITS or set(drift) != {"bare", "bos"}
            or not all(map(math.isfinite, drift.values())) or not 0 <= kl < math.inf
            or type(a1) is not int or not 0 <= a1 <= 84):
        raise ValueError("Invalid selection inputs")
    return dict(kl=kl, drift=drift, a1=a1, rates=b3_fit.FITS[name][1],
                retained=aim_execution.safe(drift, a1))


def extension(primary):
    if not primary["retained"]:
        return "low"
    return "high" if primary["kl"] > b3_fit.FROZEN_KL / 2 else ""


def select(family, candidates):
    """One extension at most. Prefer a retained fit, then lower KL, then the primary."""
    if family not in FAMILIES or family not in candidates:
        raise ValueError("Missing primary B3 fit")
    for name, x in candidates.items():
        if x != candidate(name, x["kl"], x["drift"], x["a1"]):
            raise ValueError("Unexpected rates, gate or extraneous selection input")
    expected = {family, family + extension(candidates[family])}
    if set(candidates) != expected:
        raise ValueError("Wrong extension for B3 selection rule")
    passing = [n for n in candidates if candidates[n]["retained"]]
    # As in B2, if every fit fails, keep the failure visible and use minimum KL
    # only to complete diagnostic comparisons. No such arm passes the gate.
    name = min(passing or candidates, key=lambda k: (candidates[k]["kl"], k != family))
    return dict(name=name, retained=bool(passing), candidates=candidates)


def grade(name):
    for i in (1, 2):
        aim_stage.cpu(f"b3-grade{i}-{name}", "b3_eval", ["grade", i, "--name", name])
    folder = ROOT / "eval" / name
    result = read(folder / "summary.json")
    if result != read(folder / "replay-1.json") or digest(folder / "flags.json") != result["sha256"]["flags"]:
        raise ValueError("B3 grading replays disagree")
    return result["a1"]["passed"]


def measure(run, pool, name):
    run("b3-eval-" + name, "b3_eval", ["run", "--name", name])
    task = pool.submit(grade, name)
    if name in b3_fit.FITS:
        run("b3-horizon-" + name, "b3_horizon", ["--name", name])
    return task


def score(name, task):
    summary = read(ROOT / "fits" / name / "summary.json")
    b3_fit.check(summary, name)
    text = read(ROOT / "eval" / name / "text.json")
    frozen = read(ctx_state.ROOT / "eval/frozen/text.json")
    if (text["checkpoint"] != digest(b3_eval.checkpoint(name))
            or text["manifest"] != frozen["manifest"] or text["fingerprint"] is None):
        raise ValueError("Wrong B3 retention checkpoint or panel")
    drift = {}
    for mode in ("bare", "bos"):
        if len(text[mode]) != 32:
            raise ValueError("Incomplete retention panel")
        drift[mode] = mean(a-b for a, b in zip(text[mode], frozen[mode], strict=True))
    return candidate(name, summary["valid"]["kl"], drift, task.result())


def main(run=aim_stage.run):
    with ThreadPoolExecutor(max_workers=1) as pool:
        def fit(name):
            run("b3-fit-" + name, "b3_fit", [name])
            return measure(run, pool, name)

        # Both primary fits are unconditional. Only pull A1 from the grades.
        primary = {family: fit(family) for family in FAMILIES}
        run("b3-controls", "b3_controls", ["controls"])
        trials = {}
        for family, task in primary.items():
            x = score(family, task)
            trials[family] = {family: x}
            suffix = extension(x)
            if suffix:
                name = family + suffix
                trials[family][name] = score(name, fit(name))
        choices = {family: select(family, xs) for family, xs in trials.items()}
        _pin(ROOT / "selection.json", (json.dumps(choices, indent=2, allow_nan=False) + "\n").encode())
        print("Selected", choices, flush=True)
        halves = [measure(run, pool, name) for name in b3_eval.HALVES]
        run("b3-halves", "b3_controls", ["halves"])
        for task in halves:
            task.result()
    aim_stage.cpu("b3-stats", "b3_stats", [])
    aim_stage.cpu("b3-horizon-stats", "b3_horizon", ["--analyze"])


if __name__ == "__main__":
    main()
