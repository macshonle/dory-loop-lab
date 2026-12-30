"""Serial K4 B1 fits and inference with one independent CPU replay queue."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from . import aim_stage, ctx_eval
from .aim_schedule import read
from .fetch import digest

ROOT = ctx_eval.ROOT


def grade(name):
    for i in (1, 2):
        aim_stage.cpu(f"b1-grade{i}-{name}", "ctx_eval", ["grade", i, "--name", name])
    s = read(ROOT / "eval" / name / "summary.json")
    print("Dual replay", name, {k: s[k]["passed"] for k in ("logic", "ptc", "a1")}, flush=True)


def evaluate(run, name):
    args = ["run", "--name", name]
    path = ROOT / "fits" / name / "last.pt"
    if name not in ctx_eval.CONTROLS:
        args += ["--updates", path]
    run("b1-eval-" + name, "ctx_eval", args)
    text = read(ROOT / "eval" / name / "text.json")
    if text["checkpoint"] != (None if name in ctx_eval.CONTROLS else digest(path)):
        raise ValueError("Wrong evaluation checkpoint")


def extension(bos, kl, frozen):
    """Use the lower rate for drift first, otherwise try higher for weak fitting."""
    if bos > .05:
        return "s0low"
    if kl > .5 * frozen:
        return "s0high"
    return None


def select(scores):
    # Only B4 validation KL selects the model. No test score enters ranking.
    return min(scores, key=lambda name: scores[name]["kl"])


def sweep(run, pool):
    frozen = read(ROOT / "eval/frozen/text.json")
    run("b1-cache", "ctx_cache", [])
    scores = {}
    tasks = []

    def fit(name, primary=None):
        args = [name] + (["--primary", primary] if primary else [])
        run("b1-fit-" + name, "ctx_fit", args)
        s = read(ROOT / "fits" / name / "summary.json")
        if (s["targets"] != 64000 or len(s["trace"]) != 703 or s["config"]["name"] != name
                or s["config"]["primary"] != primary or s["valid"]["targets"] != 7068
                or s["config"]["trainer"] != digest(Path(__file__).with_name("ctx_fit.py"))
                or s["config"]["cache"] != read(ROOT / "cache.json")["sha256"]):
            raise ValueError("Invalid fit")
        evaluate(run, name)
        tasks.append(pool.submit(grade, name))
        text = read(ROOT / "eval" / name / "text.json")
        scores[name] = dict(kl=s["valid"]["kl"], **{
            k: mean(text[k]) - mean(frozen[k]) for k in ("bare", "bos")})
        print("Measured", name, scores[name], flush=True)
        return scores[name]

    first = fit("s0")
    extra = extension(first["bos"], first["kl"], read(ROOT / "cache.json")["frozen"]["kl"])
    if extra:
        fit(extra)
    primary = select(scores)
    fit("ce", primary)
    if fit("o")["kl"] > 1.10 * scores[primary]["kl"]:
        fit("ohigh")
    fit("so", primary)
    if max(scores[primary][k] for k in ("bare", "bos")) > .05:
        fit("anchor", primary)
    for task in tasks:
        task.result()
    best = select({k: v for k, v in scores.items() if k != "ce"})
    print("Selected by validation KL", primary, best, flush=True)
    aim_stage.cpu("b1-stats", "ctx_stats", ["--primary", primary, "--best", best])


def main(run=aim_stage.run):
    with ThreadPoolExecutor(max_workers=1) as pool:
        run("b1-gate", "ctx_state", [])
        tasks = []
        for name in ("teacher", "snapshot", "frozen"):
            evaluate(run, name)
            tasks.append(pool.submit(grade, name))
        for task in tasks:
            task.result()
        sweep(run, pool)


if __name__ == "__main__":
    main()
