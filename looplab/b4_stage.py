"""Aim 2 B4. A single serial GPU queue with two CPU replays per journal."""

from concurrent.futures import ThreadPoolExecutor
import json
import math

from . import aim_stage, b2_stats, b3_stats, b4_eval, b4_measure, ctx_stats
from .b4_fit import ROOT, SEEDS
from .ctx_state import read
from .fetch import digest
from .paper_confirm import _pin

REUSE = {
    "o421": ("o", "cb82ae15e565a38607dcb056c7255eff1c960d182f1f98d32b1b626f4b86331b", 37, 54, -.00458),
    "od421": ("od", "e83fe5264a088d79e31427e2e079348b809bea9be885409f8a66017d8f095ce5", 2, 60, -.00607),
}


def endpoint(name):
    """Return verified program scores, paired flags and the original short document losses."""
    frozen, ref = b3_stats.endpoint("frozen")
    if name == "frozen":
        info, data = frozen, ref
    elif name in REUSE:
        info, data = b3_stats.endpoint(REUSE[name][0])
    elif name in b4_eval.NAMES:
        folder = ROOT / "eval" / name
        stamp = read(folder / "provenance.json")
        b4_eval.verify(name, stamp)
        info, data = b2_stats._panel(folder, name, b4_eval.checkpoint(name))
        b2_stats._join_flags(folder, info, data)
        info.update({k: stamp["decoder"][k] for k in ("seed", "component", "parent", "fingerprint")})
    else:
        raise ValueError("Unknown B4 evaluation")
    if data["backend"] != ref["backend"] or info["generation"]["input"] != frozen["generation"]["input"]:
        raise ValueError("Changed K4 backend or input prompts")
    info["text"] = ctx_stats.drift(data, ref)
    if name in REUSE:
        if (info["checkpoint"], info["joins"]["strict"], info["ptc"],
                round(info["text"]["bos"]["mean"], 5)) != REUSE[name][1:]:
            raise ValueError("Unverified seed-421 archive")
    return info, data


def candidate(name):
    info, _ = endpoint(name)
    valid, _ = b4_measure.measure(name)
    return dict(strict=info["joins"]["strict"], bos=info["text"]["bos"]["mean"],
                kl=valid["kl"], checkpoint=info["checkpoint"])


def guardrail(row):
    return row["strict"] < 30 or row["bos"] > .010


def rank(row):
    """First respect the BOS budget, then maximize strict joins and minimize drift."""
    if (set(row) != {"strict", "bos", "kl", "checkpoint"} or type(row["strict"]) is not int
            or not 0 <= row["strict"] <= 40 or not math.isfinite(row["bos"])
            or not 0 <= row["kl"] < math.inf):
        raise ValueError("Invalid SO comparison inputs")
    return row["bos"] > .010, -row["strict"], row["bos"], row["kl"]


def select(pilots):
    if "so421" not in pilots:
        raise ValueError("Missing primary SO fit")
    order = ["so421"] + (["low421"] if guardrail(pilots["so421"]) else [])
    if set(pilots) != set(order):
        raise ValueError("Bounded SO check disagrees with guardrail")
    winner = min(order, key=lambda name: rank(pilots[name]))
    return dict(family=winner[:-3], pilots=order, candidates=pilots)


def verify_selection():
    choice = read(ROOT / "selection.json")
    if choice != select({n: candidate(n) for n in choice["pilots"]}):
        raise ValueError("SO pilot selection changed")
    return choice


def export_choice():
    family = verify_selection()["family"]
    names = [f"{family}{s}" for s in SEEDS]
    return min(names, key=lambda name: rank(candidate(name)))


def grade(name):
    for replay in (1, 2):
        aim_stage.cpu(f"b4-grade{replay}-{name}", "b4_eval", ["grade", replay, "--name", name])
    folder = ROOT / "eval" / name
    if digest(folder / "summary.json") != digest(folder / "replay-1.json"):
        raise ValueError("B4 CPU replays disagree")
    endpoint(name)


def main(run=aim_stage.run):
    for name in ("frozen", *REUSE):
        endpoint(name)
        b4_measure.measure(name)
    work = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        def fit(name):
            for t in work.values():
                if t.done():
                    t.result()
            run("b4-fit-" + name, "b4_fit", [name])
            for key in (name, *b4_eval.halves(name)):
                run("b4-eval-" + key, "b4_eval", ["run", "--name", key])
                work[key] = pool.submit(grade, key)
                run("b4-measure-" + key, "b4_measure", ["--name", key])

        def pilot(name):
            fit(name)
            work[name].result()
            point = candidate(name)
            print(name, point, flush=True)
            return point

        pilots = {"so421": pilot("so421")}
        if guardrail(pilots["so421"]):
            pilots["low421"] = pilot("low421")
        choice = select(pilots)
        _pin(ROOT / "selection.json", (json.dumps(choice, indent=2, allow_nan=False) + "\n").encode())
        print("Selected SO", choice, flush=True)
        for seed in SEEDS[1:]:
            for arm in ("o", "od", choice["family"]):
                fit(f"{arm}{seed}")
        for job in work.values():
            job.result()
    verify_selection()
    aim_stage.cpu("b4-stats", "b4_stats", [])
    run("b4-export", "b4_export", [])


if __name__ == "__main__":
    main()
