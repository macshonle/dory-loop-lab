"""Recheck the sealed S0 policy experiment and rebuild its public tables on CPU."""

from itertools import combinations

import numpy as np

from ..fetch import digest
from . import fitness, policy_probe, prepare, search
from . import policy_eval as ev
from . import reinforce as pg
from .notebook import NAMES, cell, header, row
from .prepare import ROOT, load


def archive():
    seal = pg.contract()
    winners = load(pg.DEST / "endpoints.json")
    plan = load(ev.DEST / "plan.json")
    if (
        plan["plan"] != seal
        or plan["code"] != digest(ev.__file__)
        or plan["endpoints"] != digest(pg.DEST / "endpoints.json")
    ):
        raise ValueError("Changed evaluation plan")
    for name, pin in load(ev.DEST / "done.json").items():
        if digest(ev.DEST / name) != pin:
            raise ValueError("Changed evaluation")
    records = {name: ev.verify(name, seal, winners) for name in pg.ORDER}
    data = {}
    basis = prepare.basis()
    for split in ev.SPLITS:
        path = ev.DEST / split
        zero = np.load(path / "zero.npy")
        base = load(path / "zero.json")
        refs = [np.load(path / f"prior-{key}.npy") for key in pg.gallery("mode4")]
        for name in pg.ORDER:
            k = pg.SPECS[name][0]
            prior = refs[: len(pg.gallery(name))]
            data[split, name, "zero"] = {
                "row": base["row"],
                "metrics": prepare.score(k, (base["row"], zero), zero, prior),
            }
            for method in ev.METHODS:
                f = path / f"{name}-{method}.json"
                r = load(f)
                p = np.load(f.with_suffix(".npy"))
                if search.stamp(p) != r["probs"] or len(p) != len(ev.SPLITS[split]):
                    raise ValueError("Mismatched panel")
                m = prepare.score(k, (r["row"], p), zero, prior)
                if any(abs(v - r["metrics"][key]) > 1e-9 for key, v in m.items()):
                    raise ValueError("Scores did not reproduce")
                if method == "pg" and r["state"] != search.stamp(
                    ev.selected(name, basis)
                ):
                    raise ValueError("Wrong policy checkpoint")
                if (
                    split != "train"
                    and r["state"] != data["train", name, method]["state"]
                ):
                    raise ValueError("Changed policy between splits")
                data[split, name, method] = r
    return records, data


def performance(data):
    yield "## Greedy comparison"
    yield ""
    yield "The initial column is the same best-of-16 state for both methods. GA is the generation-8 incumbent. PG is the fixed policy endpoint subject to the training entropy rule. Raw means e-avoidance, meter, line-ending rhyme or first-token JSD to zero. Fitness applies the same guards and any gallery bonus. The last column subtracts GA from PG on the guarded score. A win on a partial reward need not satisfy the constraint."
    for split, questions in ev.SPLITS.items():
        yield ""
        yield f"### {split.title()} · {len(questions)} questions"
        yield ""
        methods = ("zero", *ev.METHODS)
        yield header(
            "Arm",
            *(
                f"{x} {metric}"
                for metric in ("raw", "fitness")
                for x in ("Zero", "Initial", "GA", "PG")
            ),
            "PG − GA",
        )
        for name in pg.ORDER:
            scores = [data[split, name, m]["metrics"] for m in methods]
            diff = scores[-1]["fitness"] - scores[-2]["fitness"]
            yield row(
                NAMES[name],
                *(f"{r[key]:.6f}" for key in ("reward", "fitness") for r in scores),
                f"{diff:+.6f}",
            )
    yield ""
    yield "### Exact outcomes and guards"
    yield ""
    yield "Each cell lists GA / PG. The hit column counts e-free answers, exact 5–7–5 answers or matching adjacent line pairs for the language arms. For the four modes it indicates whether mean first-token entropy cleared 0.7 nats. NLL₀ and cross-prompt overlap are question-set means. Cap counts exclude EOS."
    yield ""
    yield header(
        "Split",
        "Arm",
        "Hits or H pass",
        "H",
        "NLL₀",
        "Repeated trigrams",
        "Overlap",
        "Cap",
    )
    for split in ev.SPLITS:
        for name in pg.ORDER:
            k = pg.SPECS[name][0]
            rows = [data[split, name, m] for m in ("ga", "pg")]
            key = {
                "lipogram": "lipograms",
                "haiku": "haikus",
                "rhyme": "rhymes",
                "diverge": "entropy_ok",
            }[k]
            yield row(
                split,
                NAMES[name],
                " / ".join(str(int(r["metrics"][key])) for r in rows),
                *(
                    " / ".join(f"{r['metrics'][col]:.5f}" for r in rows)
                    for col in ("entropy", "nll", "repetition", "collapse")
                ),
                " / ".join(str(r["row"]["eos"].count(False)) for r in rows),
            )
    yield ""
    yield "### Behavioral distances within each method"
    yield ""
    yield "Each value is mean symmetric JSD in nats over the same questions. These comparisons use the four endpoints for each method. They are separate from the fixed reference populations used to calculate fitness."
    yield ""
    yield header(
        "Modes", *(f"{split} {m.upper()}" for split in ev.SPLITS for m in ("ga", "pg"))
    )
    for a, b in combinations(pg.gallery("mode4") + ["mode4"], 2):
        yield row(
            f"{a} vs {b}",
            *(
                f"{fitness.jsd(np.load(ev.DEST / split / f'{a}-{m}.npy'), np.load(ev.DEST / split / f'{b}-{m}.npy')):.6f}"
                for split in ev.SPLITS
                for m in ("ga", "pg")
            ),
        )


def ga_budget(name):
    path = ROOT / "search" / name
    seconds = 0
    tokens = 0
    groups = 0
    for j in range(1, pg.ROUND + 1):
        d = path / f"gen-{j:02}"
        seconds += load(d / "done.json")["seconds"]
        for f in d.glob("batch-*.json"):
            for r in load(f)["rows"]:
                tokens += sum(r["row"]["emitted"])
                groups += 1
    if groups != pg.REPS * pg.STEPS:
        raise ValueError("Unequal evaluation budgets")
    return tokens, seconds


def costs(records):
    yield "## What the updates cost"
    yield ""
    yield "Counts cover training after the common screen. The budget fixes numbers of answers and token caps. Actual emitted lengths include stop tokens. GA time sums the recorded generation batches. PG seconds cover sampling, reference scoring and reward calculation, and the teacher-forced gradient plus optimizer. These measurements exclude checkpointing between steps and final greedy evaluation. Peak GiB is MLX allocation, separate from system memory."
    yield ""
    yield header(
        "Arm",
        "Start ID",
        "GA ID",
        "PG step",
        "GA tokens",
        "PG tokens",
        "GA s",
        "Sample s",
        "Score s",
        "Backward s",
        "PG s",
        "Peak GiB",
    )
    for name, (end, steps) in records.items():
        tokens, t = ga_budget(name)
        secs = np.sum([r["seconds"] for r in steps], axis=0)
        i = load(ROOT / "search" / name / f"gen-{pg.ROUND:02}" / "done.json")["best"]
        yield row(
            NAMES[name],
            end["id"],
            i,
            end["selected"],
            tokens,
            sum(sum(r["emitted"]) for step in steps for r in step["answers"]),
            *(
                f"{x:.2f}"
                for x in (t, *secs, sum(secs), max(r["peak"] for r in steps) / 2**30)
            ),
        )
    yield ""
    yield "### Training diagnostics"
    yield ""
    yield "Log-probability errors compare cached BF16 sampling against teacher-forced replay on the same sampled tokens. An exactly zero coefficient can skip a backward pass when there is no direct logit term. Sampled fitness is the mean over all 128 sampled panels. Hits are counts on stochastic training answers and cannot be substituted for greedy evaluation."
    yield ""
    yield header(
        "Arm",
        "Updates with gradient",
        "Mean gradient norm",
        "Replayed tokens",
        "Mean abs error",
        "Max abs error",
        "Sample fitness",
        "e-free",
        "5–7–5",
        "Rhyme pairs",
        "Endpoint H",
    )
    for name, (end, steps) in records.items():
        n = sum(r["replay"]["replayed"] for r in steps)
        ms = [m for r in steps for m in r["metrics"]]
        yield row(
            NAMES[name],
            sum(r["gradient"] > 0 for r in steps),
            f"{np.mean([r['gradient'] for r in steps]):.5f}",
            n,
            f"{sum(r['replay']['sum_abs'] for r in steps) / max(1, n):.6f}",
            f"{max(r['replay']['max_abs'] for r in steps):.6f}",
            f"{np.mean([m['fitness'] for m in ms]):.6f}",
            *(sum(m[k] for m in ms) for k in ("lipograms", "haikus", "rhymes")),
            f"{end['final_entropy']:.6f}",
        )


def sensitivity():
    yield "## Distribution checks"
    yield ""
    yield "Each cell gives JSD to zero on one fresh question, GA / PG. This breakdown and the paired perturbations are post-hoc diagnostics. No selection depends on them."
    yield ""
    yield header("Question", *(f"Mode {i}" for i in range(1, 5)))
    path = ev.DEST / "fresh"
    z = np.load(path / "zero.npy")
    for j, q in enumerate(pg.FRESH):
        distances = []
        for i in range(1, 5):
            pair = [
                fitness.jsd(z[j], np.load(path / f"mode{i}-{m}.npy")[j])
                for m in ("ga", "pg")
            ]
            distances.append(" / ".join(f"{d:.5f}" for d in pair))
        yield row(q, *distances)
    yield ""
    yield "Use the original six training prompts and the same paired perturbations as the first study. Each probe changes every physical layer by 10% of its own RMS. Closer counts mean JSD to the endpoint below mean JSD to zero. The entropy column counts the probes still clearing the 0.7-nat floor. Radial and noise counts use distinct denominators."
    yield ""
    yield header(
        "Arm",
        "Method",
        "Radial closer /2",
        "Noise closer /6",
        "H pass /8",
        "Min H",
        "Max JSD to endpoint",
        "Min JSD to zero",
    )
    probes = load(pg.DEST / "probes.json")
    if probes["evaluation"] != digest(ev.DEST / "done.json") or probes[
        "code"
    ] != digest(policy_probe.__file__):
        raise ValueError("Unexpected sensitivity check")
    for tag, tests in probes["rows"].items():
        name, m = tag.split("-")
        if len(tests) != 8 or any(
            v["stable"] != (v["to_winner"] < v["to_zero"]) for v in tests.values()
        ):
            raise ValueError("Invalid paired probe")
        yield row(
            NAMES[name],
            m.upper(),
            *(
                sum(v["stable"] for k, v in tests.items() if k.startswith(prefix))
                for prefix in ("norm_", "noise_")
            ),
            sum(v["H"] >= fitness.MIN_ENTROPY for v in tests.values()),
            f"{min(v['H'] for v in tests.values()):.5f}",
            f"{max(v['to_winner'] for v in tests.values()):.5f}",
            f"{min(v['to_zero'] for v in tests.values()):.5f}",
        )


def samples(data):
    yield "## Fresh questions side by side"
    yield ""
    yield "We rotate through the four fresh questions by arm in the fixed execution order. These are greedy answers to the same neutral prompt, shown up to the 64-token limit."
    yield ""
    yield header("Arm", "Question", "Initial", "GA", "PG")
    for i, name in enumerate(pg.ORDER):
        j = i % len(pg.FRESH)
        yield row(
            NAMES[name],
            pg.FRESH[j],
            *(cell(data["fresh", name, m]["row"]["texts"][j]) for m in ev.METHODS),
        )


def render():
    records, data = archive()
    return (
        "\n\n".join(
            "\n".join(g).strip()
            for g in (performance(data), sensitivity(), costs(records), samples(data))
        )
        + "\n"
    )


if __name__ == "__main__":
    print(render(), end="")
