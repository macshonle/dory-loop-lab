"""Rebuild the public aggregate notebook tables, without model access or raw arrays."""

import html
import json
import statistics as st
from itertools import combinations
from pathlib import Path

import numpy as np

from ..fetch import digest
from . import calibrate, fitness, genome, prepare, prompts, readout, search
from .prepare import ARMS, ROOT, load

OUT = ROOT / "readout"
NAMES = {
    "without": "Lipogram −",
    "with": "Lipogram +",
    "haiku": "Haiku",
    "rhyme": "Couplets",
    **{f"mode{i}": f"Mode {i}" for i in range(1, 5)},
}
DESIGN = {
    "A": "A",
    "B": "B",
    "blend": "50/50",
    "early_A": "Early A • late B",
    "early_B": "Early B • late A",
}


def cell(value):
    if value == "":
        return "∅"
    text = (
        html.escape(str(value), quote=False)
        .replace("|", "&#124;")
        .replace("\n", "<br>")
        .replace("\r", "")
    )
    for c in "\x60*[]_~\\":
        text = text.replace(c, f"&#{ord(c)};")
    return "<code>" + text + "</code>"


def row(*fields):
    return "| " + " | ".join(map(str, fields)) + " |"


def header(*fields):
    return row(*fields) + "\n|---|" + "---:|" * (len(fields) - 1)


def check():
    cfg = load(ROOT / "search.json")
    if cfg["search"] != digest(search.__file__) or cfg["design"] != digest(
        ROOT / "design.json"
    ):
        raise ValueError("Search contract changed")
    plan = load(OUT / "plan.json")
    if plan["selection"] != digest(ROOT / "winners.json") or plan["readout"] != digest(
        readout.__file__
    ):
        raise ValueError("Selection or readout changed")
    if cfg["reference"] != digest(ROOT / "zero-train.npy") or load(
        ROOT / "design.json"
    )["prepare"] != digest(prepare.__file__):
        raise ValueError("Preparation changed")
    for k, sha in load(OUT / "done.json").items():
        if digest(OUT / k) != sha:
            raise ValueError("Changed readout")
    for module, sha in load(ROOT / "design.json")["modules"].items():
        if digest(Path(*module.split(".")).with_suffix(".py")) != sha:
            raise ValueError("Frozen code changed")
    if load(ROOT / "prepared.json")["norms"] != digest(ROOT / "norms.json") or cfg[
        "basis"
    ] != digest(ROOT / "norms.json"):
        raise ValueError("Natural norms changed")
    if load(ROOT / "norms.json")["sha"] != digest(ROOT / "basis.npy"):
        raise ValueError("Snapshot array changed")


def history(name, kind, steps):
    base = ROOT / "search" / name
    file = base / "winner.json"
    if digest(file) != load(ROOT / "winners.json")[name]:
        raise ValueError("Winner changed")
    receipt = load(file)
    best = []
    all_rows = []
    rounds = []
    sigma = np.array(load(base / "contract.json")["sigma"])
    for g in range(steps + 1):
        p = base / f"gen-{g:02}"
        d = load(p / "done.json")
        if (
            digest(p / "done.json") != receipt["trajectory"][g]
            or digest(p / "genes.npy") != d["genes"]
        ):
            raise ValueError("Checkpoint changed")
        if name == "without" and np.load(p / "genes.npy")[:, :, search.EXCLUDE].any():
            raise ValueError("Excluded basis reappeared")
        children = []
        for i, pin in enumerate(d["batches"]):
            batch = p / f"batch-{i}.json"
            if digest(batch) != pin:
                raise ValueError("Changed candidate")
            children.extend(load(batch)["rows"])
        if len(children) != genome.LAMBDA:
            raise ValueError("Incomplete generation")
        for j, r in enumerate(children):
            if r["id"] != g * genome.LAMBDA + j or len(r["row"]["texts"]) != 6:
                raise ValueError("Unexpected candidate or prompt count")
            r["max_rms"] = max(np.array(r["norms"]) / sigma)
            if r["max_rms"] > 1.50001:
                raise ValueError("Clamp failure")
            m = r["metrics"]
            guards = sum(
                m[key]
                for key in (
                    "fluency_penalty",
                    "repetition",
                    "distinct2_penalty",
                    "collapse",
                    "empty_penalty",
                    "entropy_penalty",
                )
            )
            if abs(m["reward"] + 0.25 * m["repulsion"] - guards - m["fitness"]) > 1e-8:
                raise ValueError("Objective mismatch")
        best = search.select(kind, best, children)
        if (
            d["elites"] != [r["id"] for r in best]
            or d["fitness"] != best[0]["metrics"]["fitness"]
        ):
            raise ValueError("Selection drift")
        rounds.append((d, best[0]))
        all_rows.extend(children)
    if receipt["id"] != best[0]["id"] or (
        kind == "diverge" and not receipt["metrics"]["entropy_ok"]
    ):
        raise ValueError("Ineligible winner")
    return rounds, all_rows


def held(name, winner):
    path = OUT / "held" / f"{name}-{winner['id']:04}.json"
    record = load(path)
    if winner["state"] != record["state"] or len(record["row"]["texts"]) != 4:
        raise ValueError("Held-out response mismatch")
    return record


def checkpoints(hist):
    for name, kind, _, steps in ARMS:
        for g, (info, incumbent) in enumerate(hist[name][0]):
            if search.checkpoint(steps, g):
                yield name, kind, g, incumbent, held(name, incumbent)


def audit(hist):
    """Re-score all selected distributions from their actual split and prior gallery."""
    refs = [np.load(ROOT / f"zero-{s}.npy") for s in ("train", "held")]
    prev = [[], []]
    allowed = set()
    for name, kind, g, train, test in checkpoints(hist):
        winner = train["id"]
        path = OUT / "held" / f"{name}-{winner:04}.json"
        allowed.add(path)
        files = (
            ROOT / "search" / name / f"p-{winner:04}.npy",
            path.with_suffix(".npy"),
        )
        for split, (r, f) in enumerate(zip((train, test), files, strict=True)):
            probs = np.load(f)
            if r["probs"] != search.stamp(probs) or r["id"] != winner:
                raise ValueError("Different readout distribution")
            expected = prepare.score(kind, (r["row"], probs), refs[split], prev[split])
            if any(abs(expected[k] - r["metrics"][k]) > 1e-9 for k in expected):
                raise ValueError("Score did not reproduce")
            if kind == "diverge" and g == len(hist[name][0]) - 1:
                prev[split].append(probs)
        if (
            g == len(hist[name][0]) - 1
            and load(OUT / "fingerprints" / f"{name}.json")["state"] != train["state"]
        ):
            raise ValueError("Wrong state for fingerprint")
    if set((OUT / "held").glob("*.json")) != allowed:
        raise ValueError("Unexpected held-out selection")


def scores(hist):
    yield "## Selected states on unseen questions"
    yield ""
    yield "Each row uses a training incumbent, including the initialization and midpoint. The four held-out prompts had no role in selection. For divergence, the bonus is recomputed against earlier winners on the same split. Compare raw JSD separately because the repulsion reference set changes between seeds."
    yield ""
    yield header(
        "Zero-state objective",
        "Train fitness",
        "Held fitness",
        "Train reward",
        "Held reward",
        "H train",
        "H held",
        "NLL₀ train",
        "NLL₀ held",
    )
    for kind in ("lipogram", "haiku", "rhyme", "diverge"):
        controls = [
            load(ROOT / f"zero-{s}.json")["metrics"][kind] for s in ("train", "held")
        ]
        yield row(
            kind,
            *(
                f"{m[k]:.6f}"
                for k in ("fitness", "reward", "entropy", "nll")
                for m in controls
            ),
        )
    yield ""
    yield header(
        "Search",
        "Generation",
        "ID",
        "Fitness train",
        "Fitness held",
        "Reward train",
        "Reward held",
        "H train",
        "H held",
        "JSD train",
        "JSD held",
        "NLL₀ train",
        "NLL₀ held",
    )
    for name, kind, g, a, b in checkpoints(hist):
        yield row(
            NAMES[name],
            g,
            a["id"],
            *(
                f"{o['metrics'][k]:.6f}"
                for k in ("fitness", "reward", "entropy", "jsd", "nll")
                for o in (a, b)
            ),
        )
    yield ""
    yield "### Exact hits and safeguards"
    yield ""
    yield "Counts cover six training or four held-out completions. Rhyme counts adjacent line pairs. The other exact-hit columns count completions. An e-free hit requires 20 alphabetic characters. Short covers completions below that threshold. A 64-token cutoff may end mid-line."
    yield ""
    yield header(
        "Final state",
        "Split",
        "e-free",
        "5-7-5",
        "Rhymes",
        "Trivial pairs",
        "Short",
        "Mean e-avoidance",
        "Meter",
        "Rhyme",
        "3-gram repeat",
        "Distinct-2",
        "Cross-overlap",
        "NLL₀ excess",
        "At cap",
    )
    for name, kind, _, steps in (("zero", "diverge", 0, 0), *ARMS):
        for split in ("train", "held"):
            if name == "zero":
                o = load(ROOT / f"zero-{split}.json")
                m = o["metrics"][kind]
            else:
                o = hist[name][0][-1][1]
                if split == "held":
                    o = held(name, o)
                m = o["metrics"]
            yield row(
                NAMES.get(name, "Zero"),
                split,
                *(
                    m[k]
                    for k in (
                        "lipograms",
                        "haikus",
                        "rhymes",
                        "trivial_rhymes",
                        "short",
                    )
                ),
                *(
                    f"{m[k]:.5f}"
                    for k in (
                        "lipogram",
                        "haiku",
                        "rhyme",
                        "repetition",
                        "distinct2",
                        "collapse",
                        "fluency_penalty",
                    )
                ),
                o["row"]["eos"].count(False),
            )


def modes(hist):
    yield "## Divergence gallery"
    yield ""
    yield "Distances in nats compare full next-token distributions on the same prompts. Zero is the frozen checkpoint with no initial state. Each training bonus uses 0.25 times the mean JSD to previously selected modes."
    yield ""
    yield header("Pair", "Train JSD", "Held JSD")
    dist = {}
    for split in ("train", "held"):
        dist["zero", split] = np.load(ROOT / f"zero-{split}.npy")
        for name, kind, _, _ in ARMS:
            if kind == "diverge":
                i = hist[name][0][-1][1]["id"]
                path = (
                    ROOT / "search" / name / f"p-{i:04}.npy"
                    if split == "train"
                    else OUT / "held" / f"{name}-{i:04}.npy"
                )
                dist[name, split] = np.load(path)
    for a, b in combinations(("zero", "mode1", "mode2", "mode3", "mode4"), 2):
        yield row(
            f"{a} vs {b}",
            *(f"{fitness.jsd(dist[a, s], dist[b, s]):.7f}" for s in ("train", "held")),
        )
    yield ""
    yield "### Which openings moved?"
    yield ""
    yield "Each cell pairs JSD to zero with the first six whitespace-separated words of the greedy answer. The distance measures only the first token distribution. An unchanged first word can hide a large probability shift."
    yield ""
    yield header("Split", "Question", "Zero", "Mode 1", "Mode 2", "Mode 3", "Mode 4")
    for split, questions in (("train", prompts.TRAIN), ("held", prompts.HELD)):
        zero = load(ROOT / f"zero-{split}.json")["row"]["texts"]
        answers = {}
        for i in range(1, 5):
            name = f"mode{i}"
            r = hist[name][0][-1][1]
            answers[name] = (held(name, r) if split == "held" else r)["row"]["texts"]
        for j, q in enumerate(questions):
            items = []
            for name, texts in answers.items():
                d = fitness.jsd(dist[name, split][j], dist["zero", split][j])
                items.append(f"{d:.5f} " + cell(" ".join(texts[j].split()[:6])))
            yield row(split, q, cell(" ".join(zero[j].split()[:6])), *items)
    yield ""
    yield "### Local stability on the six evolution prompts"
    yield ""
    yield "For each winner, the first two probes rescale every layer. Three independent random directions then supply paired signs. Each direction has RMS equal to 10% of the winning layer RMS. Diagnostic probes preserve that exact distance and never enter selection. The last column counts layers over the search ceiling after the change. A strict win means smaller JSD to the winner than to zero."
    yield ""
    yield header(
        "Winner",
        "Probe",
        "To winner",
        "To zero",
        "Closer to winner",
        "Layers over clamp",
    )
    for i in range(1, 5):
        tests = load(OUT / f"mode{i}-stability.json")
        if len(tests) != 8:
            raise ValueError("Missing stability probe")
        for key, d in sorted(tests.items(), key=lambda kv: ("noise" in kv[0], kv[0])):
            if not np.allclose(d["ratio"], 0.1, atol=1e-6) or d["stable"] != (
                d["to_winner"] < d["to_zero"]
            ):
                raise ValueError("Invalid stability decision")
            yield row(
                i,
                key.replace("_", " "),
                f"{d['to_winner']:.7f}",
                f"{d['to_zero']:.7f}",
                "yes" if d["stable"] else "no",
                d["above_search_clamp"],
            )


def examples(hist):
    yield "## What the states actually said"
    yield ""
    yield "Each row fixes the same first question in its split. Text is the full greedy completion up to EOS or the 64-token cap. The midpoint is generation 15 in the language searches and 12 in the divergence searches. Repeated text is retained."
    zero = {s: load(ROOT / f"zero-{s}.json")["row"]["texts"] for s in ("train", "held")}
    for name, kind, _, steps in ARMS:
        records = [hist[name][0][g][1] for g in (0, steps // 2, steps)]
        yield ""
        yield f"### {NAMES[name]}"
        yield ""
        yield header("Question", "Zero", "Generation 0", "Midpoint", "Final")
        for split, q in (("train", prompts.TRAIN), ("held", prompts.HELD)):
            sample = records if split == "train" else [held(name, r) for r in records]
            yield row(
                split + " · " + q[0],
                cell(zero[split][0]),
                *(cell(r["row"]["texts"][0]) for r in sample),
            )
        yield ""
        yield "<details><summary>Other held-out answers from the final state</summary>"
        yield ""
        yield header("Question", "Zero", "Final")
        for idx in range(1, 4):
            yield row(
                prompts.HELD[idx],
                cell(zero["held"][idx]),
                cell(sample[-1]["row"]["texts"][idx]),
            )
        yield ""
        yield "</details>"


def chimeras():
    control = load(ROOT / "calibration.json")
    if control["code"] != digest(calibrate.__file__) or any(
        digest(ROOT / "fixed" / f) != sha for f, sha in control["files"].items()
    ):
        raise ValueError("Fixed controls changed")
    fixed = {
        t["key"]: t
        for f in sorted((ROOT / "fixed").glob("group-*.json"))
        for t in load(f)["rows"]
    }
    zero = control["zero"]
    small = load(ROOT / "zero-held.json")["row"]["texts"]
    yield "## Fixed chimeras"
    yield ""
    yield "Each pair was specified in advance and tested on all four held-out questions. Early means P15 through P24 and late means P26 through P38 at the eleven GDP sites. These states did not evolve. Exact matches count identical completions, including truncations, and JSD is against zero. The same question is shown for all five states within a pair. Each held-out question appears in one pair."
    batch = load(OUT / "batch.json")
    yield ""
    yield f"The fixed groups run 16 rows per batch. Repeating the four-row zero control at that size reproduced {batch['matches']}/16 completions. Maximum prompt-averaged JSD was {batch['max_jsd']:.6g} and the largest absolute change in token probability was {batch['max_abs']:.6g}."
    yield ""
    yield "The matched column and zero examples below use the repeated 16-row control. The original four-row comparison is retained for transparency. We replayed the 20 first-token distributions in the original order and verified their original JSDs within 1e-9. Distances to each parent use the same 16-row layout. The crossover texts are the original archived answers."
    for i, (a, b) in enumerate(prompts.PAIRS):
        yield ""
        yield f"### {i + 1}. {a.title()} × {b.title()}"
        yield ""
        yield f"{prompts.HELD[i]} Matched zero gave {cell(zero[i])}"
        yield ""
        yield header(
            "State",
            "Same as matched /4",
            "Same as original /4",
            "Same as A /4",
            "Same as B /4",
            "JSD matched",
            "JSD original",
            "JSD to A",
            "JSD to B",
            "NLL₀",
            "Answer",
        )
        for key, label in DESIGN.items():
            t = fixed[f"{i}-{key}"]
            texts = t["row"]["texts"]
            m = t["metrics"]
            d = control["distances"][t["key"]]
            refs = [
                zero,
                small,
                *[fixed[f"{i}-{k}"]["row"]["texts"] for k in ("A", "B")],
            ]
            yield row(
                label,
                *(sum(x == y for x, y in zip(texts, r, strict=True)) for r in refs),
                *(f"{d[j]:.7f}" for j in ("matched", "original", "A", "B")),
                f"{m['nll']:.4f}",
                cell(texts[i]),
            )


def norms():
    data = load(ROOT / "norms.json")
    yield "## How large were the starting states?"
    yield ""
    yield "RMS is over 96 heads and their 32 × 64 matrices. Medians are computed separately at each physical site, before any projection. The lipogram exclusion changes the reference scale as well as the available directions."
    yield ""
    yield header("GDP site", "Median of 16", "Median without the lipogram")
    for p, a, b in zip(genome.SITES, data["natural"], data["excluded"], strict=True):
        yield row(f"P{p}", a, b)
    yield ""
    yield f"Snapshot array SHA-256 \x60{data['sha']}\x60."
    yield ""
    yield "<details><summary>All 176 original norms and unwrapped snippet lengths</summary>"
    yield ""
    yield header("Specimen", "Tokens", *(f"P{p}" for p in genome.SITES))
    for key, n, values in zip(prompts.BASIS, data["tokens"], data["rms"], strict=True):
        yield row(key, n, *values)
    yield ""
    yield "</details>"


def trajectory(hist):
    yield "## Search histories"
    yield ""
    yield "Wall time is the sum of the four timed batches in each generation, including state construction, inference, teacher scoring and fitness. It excludes model loading, between-generation bookkeeping, queue time and post-selection work. The same completion under the same zero-state prompt is scored once and its NLL reused."
    yield ""
    yield header(
        "Search",
        "Seed",
        "Evaluations",
        "Total seconds",
        "Median s/gen",
        "Min s/gen",
        "Max s/gen",
        "Last improvement",
        "Under H floor",
    )
    for name, kind, seed, steps in ARMS:
        rounds, rows = hist[name]
        times = [d["seconds"] for d, _ in rounds]
        last = rounds[-1][1]["id"] // genome.LAMBDA
        below = sum(not c["metrics"]["entropy_ok"] for c in rows)
        yield row(
            NAMES[name],
            seed,
            len(rows),
            f"{sum(times):.2f}",
            f"{st.median(times):.2f}",
            f"{min(times):.2f}",
            f"{max(times):.2f}",
            last,
            below if kind == "diverge" else "—",
        )
    yield ""
    yield "The incumbent can survive unchanged. The population mean uses only the 16 newly evaluated states, including the initialization at generation 0. Repulsion is shown before the 0.25 coefficient. All measures here are from the training split."
    yield ""
    yield "The next table counts all training completions, including repeated answers. Exact matches are heuristic. The entropy minimum is across candidate means. Peak NLL₀ is across individual completions."
    yield ""
    yield header(
        "Search",
        "Answers",
        "At cap",
        "e-free",
        "5-7-5",
        "Rhyme pairs",
        "Exact zero fitness",
        "Min H",
        "Peak NLL₀",
    )
    for name, (rounds, rows) in hist.items():
        yield row(
            NAMES[name],
            len(rows) * len(prompts.TRAIN),
            sum(r["row"]["eos"].count(False) for r in rows),
            *(
                sum(r["metrics"][key] for r in rows)
                for key in ("lipograms", "haikus", "rhymes")
            ),
            sum(r["metrics"]["fitness"] == 0 for r in rows),
            f"{min(r['metrics']['entropy'] for r in rows):.6f}",
            f"{max(max(r['row']['nll']) for r in rows):.6f}",
        )
    for name, kind, seed, steps in ARMS:
        rounds, rows = hist[name]
        yield ""
        yield f"<details><summary>{NAMES[name]} · all {steps + 1} rounds</summary>"
        yield ""
        yield header(
            "Gen",
            "Seconds",
            "New mean",
            "Best ID",
            "Fitness",
            "Reward",
            "H",
            "JSD",
            "Repulsion",
            "NLL₀",
            "Repeat",
            "Overlap",
        )
        for g, (d, r) in enumerate(rounds):
            fresh = rows[g * genome.LAMBDA : (g + 1) * genome.LAMBDA]
            avg = st.mean(c["metrics"]["fitness"] for c in fresh)
            yield row(
                g,
                f"{d['seconds']:.2f}",
                f"{avg:.6f}",
                r["id"],
                *(
                    f"{r['metrics'][k]:.6f}"
                    for k in (
                        "fitness",
                        "reward",
                        "entropy",
                        "jsd",
                        "repulsion",
                        "nll",
                        "repetition",
                        "collapse",
                    )
                ),
            )
        yield ""
        yield "</details>"


def token_string(t):
    v = t["decoded"]
    if "\ufffd" in v and t["token"] is not None:
        v = t["token"]
    return f"{t['id']} {json.dumps(v, ensure_ascii=False)} {t['delta']:+.4f}"


def xrays():
    yield "## Beyond the ten questions"
    yield ""
    yield "All probes start from literal text without a chat wrapper. The table gives continuations of \x60Hello.\x60 up to 48 tokens. Below it are the 15 largest boosts and 15 largest suppressions of log probability versus zero at each stem. Each entry gives the tokenizer ID, a quoted token and the signed change in nats. Incomplete UTF-8 tokens use their tokenizer spelling. Ties use ascending ID."
    names = dict(NAMES)
    for i, (a, b) in enumerate(prompts.PAIRS):
        for k, label in DESIGN.items():
            names[f"fixed-{i}-{k}"] = f"{a.title()} × {b.title()} · {label}"
    files = {key: load(OUT / "fingerprints" / f"{key}.json") for key in names}
    yield ""
    yield header("State", "Continuation")
    yield row("Zero", cell(load(OUT / "zero.json")["hello"]))
    for key, name in names.items():
        yield row(name, cell(files[key]["hello"]))
    for key, name in names.items():
        yield ""
        yield f"<details><summary>{name} · changes in log probability</summary>"
        yield ""
        stems = files[key]["stem"]
        if tuple(t["stem"] for t in stems) != prompts.STEMS:
            raise ValueError("Unexpected fingerprint probe")
        yield header(
            "Rank", *(f"{stem} {k}" for stem in prompts.STEMS for k in ("↑", "↓"))
        )
        terms = [t[k] for t in stems for k in ("boost", "suppress")]
        if any(len(group) != 15 for group in terms):
            raise ValueError("Incomplete fingerprint")
        for rank, entries in enumerate(zip(*terms, strict=True), 1):
            yield row(rank, *(cell(token_string(e)) for e in entries))
        yield ""
        yield "</details>"


COLUMNS = {
    "F": "fitness",
    "R": "reward",
    "H": "entropy",
    "ok": "entropy_ok",
    "J": "jsd",
    "repel": "repulsion",
    "N": "nll",
    "Npen": "fluency_penalty",
    "rep3": "repetition",
    "D2": "distinct2",
    "Dpen": "distinct2_penalty",
    "cross": "collapse",
    "emptyPen": "empty_penalty",
    "Hpen": "entropy_penalty",
    "noE": "lipogram",
    "meter": "haiku",
    "rhyme": "rhyme",
    "E0": "lipograms",
    "575": "haikus",
    "pairs": "rhymes",
    "bad": "trivial_rhymes",
    "short": "short",
    "empty": "empty",
}


def scalar_line(r):
    m = r["metrics"]
    if set(COLUMNS.values()) != m.keys():
        raise ValueError("Unreported metric")
    return " ".join(
        [
            str(r["id"]),
            *(format(m[k], ".7g") for k in COLUMNS.values()),
            format(r["max_rms"], ".7g"),
        ]
    )


def ledger(hist):
    yield "## Candidate ledger"
    yield ""
    yield "One line per assessed genome on the six training questions. Divide the arm-local ID by 16 and round down for generation. Scalars use seven significant digits. This is a record of the search, so the 3,648 rows should never be treated as independent test observations."
    yield ""
    yield "F is guarded fitness and R is raw reward. H is entropy, ok flags H ≥ 0.7, J is JSD to zero and repel is mean JSD to previous modes. N is mean NLL₀ and Npen is its mean excess. rep3 is repeated trigrams, D2 is distinct bigrams, Dpen is their shortfall and cross is between-question overlap. emptyPen and Hpen are penalties. noE, meter and rhyme are the three language scores. E0 and 575 count exact completions. pairs and bad count matching and disallowed adjacent endings. short counts answers below 20 letters and empty counts those without words. peak is maximum layer RMS divided by the corresponding natural median."
    for name, kind, seed, steps in ARMS:
        rows = hist[name][1]
        yield ""
        yield f"<details><summary>{NAMES[name]} · {len(rows)} states</summary>"
        yield ""
        yield "\x60\x60\x60text"
        yield "id " + " ".join(COLUMNS) + " peak"
        yield from map(scalar_line, rows)
        yield "\x60\x60\x60"
        yield ""
        yield "</details>"


def render():
    check()
    hist = {name: history(name, kind, steps) for name, kind, _, steps in ARMS}
    audit(hist)
    sections = (
        scores(hist),
        modes(hist),
        chimeras(),
        examples(hist),
        xrays(),
        norms(),
        trajectory(hist),
        ledger(hist),
    )
    return "\n\n".join("\n".join(section).strip() for section in sections) + "\n"


if __name__ == "__main__":
    print(render(), end="")
