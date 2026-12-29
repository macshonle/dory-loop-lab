"""Training-split-only elitist search. Every completed four-candidate batch can resume."""

import hashlib
import time

import numpy as np

from ..fetch import digest
from ..ptc.greedy import fingerprint
from . import engine, genome
from .prepare import (
    ARMS,
    BATCH,
    EXCLUDE,
    ROOT,
    array,
    basis,
    contract,
    load,
    record,
    score,
)
from .prompts import TRAIN


def stamp(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def rank(kind, r):
    m = r["metrics"]
    return (kind != "diverge" or m["entropy_ok"], m["fitness"], -r["id"])


def select(kind, parents, children):
    """Prefer a feasible elite, then fitness. Resolve exact ties by earlier evaluation."""
    pool = parents + children
    if len({r["id"] for r in pool}) != len(pool):
        raise ValueError("Repeated candidate ID")
    return sorted(pool, key=lambda r: rank(kind, r), reverse=True)[: genome.MU]


def checkpoint(generations, index):
    return index in (0, generations // 2, generations)


def restore_cache(net, updates):
    for p, y, loss in updates:
        key = tuple(p), tuple(y)
        if key in net.nll_cache and net.nll_cache[key] != loss:
            raise ValueError("Inconsistent fluency receipt")
        net.nll_cache[key] = loss


def run_arm(net, b, arm, ref, previous, seal):
    name, kind, seed, steps = arm
    path = ROOT / "search" / name
    exclude = EXCLUDE if name == "without" else None
    sigma = genome.natural(b, exclude)
    params = {
        "search": seal,
        "arm": arm,
        "previous": [stamp(q) for q in previous],
        "sigma": sigma.tolist(),
    }
    record(path / "contract.json", params)
    rng = np.random.default_rng(seed)
    pop = genome.initial(rng, exclude)
    elites = []
    genotypes = {}
    best = None
    for g in range(steps + 1):
        children = []
        elapsed = 0.0
        folder = path / f"gen-{g:02}"
        array(folder / "genes.npy", pop)
        for i in range(0, genome.LAMBDA, BATCH):
            batch = pop[i : i + BATCH]
            trial = folder / f"batch-{i // BATCH}.json"
            req = fingerprint([params, g, i, stamp(batch), best and best["id"]])
            if not trial.exists():
                start = time.perf_counter()
                states = genome.states(batch, b, sigma, exclude)
                prior = len(net.nll_cache)
                outcomes = net.evaluate(TRAIN, states)
                rows = []
                for j, (s, out) in enumerate(zip(states, outcomes, strict=True)):
                    metrics = score(kind, out, ref, previous)
                    norms = genome.rms(s)
                    if not np.all(norms <= 1.50001 * sigma):
                        raise ValueError("Search candidate above clamp")
                    rows.append(
                        {
                            "id": g * genome.LAMBDA + i + j,
                            "row": out[0],
                            "metrics": metrics,
                            "norms": norms.tolist(),
                            "state": stamp(s),
                            "probs": stamp(out[1]),
                        }
                    )
                top = select(kind, [], rows)[0]
                if best is None or rank(kind, top) > rank(kind, best):
                    j = top["id"] % BATCH
                    array(path / f"p-{top['id']:04}.npy", outcomes[j][1])
                updates = []
                for (x, y), value in reversed(net.nll_cache.items()):
                    if len(updates) == len(net.nll_cache) - prior:
                        break
                    updates.append((x, y, value))
                record(
                    trial,
                    {
                        "request": req,
                        "rows": rows,
                        "cache": updates[::-1],
                        "seconds": time.perf_counter() - start,
                    },
                )
                del states, outcomes, out, s
            result = load(trial)
            if result["request"] != req or len(result["rows"]) != BATCH:
                raise ValueError("Batch schedule changed")
            restore_cache(net, result["cache"])
            for candidate, w in zip(result["rows"], batch, strict=True):
                children.append(candidate)
                genotypes[candidate["id"]] = w.copy()
            best = select(kind, elites, children)[0]
            elapsed += result["seconds"]
        elites = select(kind, elites, children)
        if best != elites[0]:
            raise ValueError("Inconsistent archive")
        genotypes = {r["id"]: genotypes[r["id"]] for r in elites}
        leaders = np.stack(list(genotypes.values()))
        summary = {
            "g": g,
            "seconds": elapsed,
            "best": best["id"],
            "fitness": best["metrics"]["fitness"],
            "feasible": rank(kind, best)[0],
            "elites": list(genotypes),
            "batches": [
                digest(folder / f"batch-{j}.json")
                for j in range(genome.LAMBDA // BATCH)
            ],
            "genes": digest(folder / "genes.npy"),
        }
        record(folder / "done.json", summary)
        print(
            name,
            g,
            best["id"],
            round(summary["fitness"], 6),
            round(elapsed, 2),
            "s",
            flush=True,
        )
        if g < steps:
            pop = genome.offspring(leaders, rng, exclude)
    if not rank(kind, best)[0]:
        raise ValueError("No winner cleared entropy floor")
    probs = np.load(path / f"p-{best['id']:04}.npy", allow_pickle=False)
    if stamp(probs) != best["probs"]:
        raise ValueError("Final probability mismatch")
    record(
        path / "winner.json",
        {
            "id": best["id"],
            "metrics": best["metrics"],
            "trajectory": [
                digest(path / f"gen-{g:02}" / "done.json") for g in range(steps + 1)
            ],
        },
    )
    return probs


def main():
    with engine.locked():
        design = contract()
        if load(ROOT / "prepared.json")["design"] != design:
            raise ValueError("Missing preparation")
        config = {
            "design": design,
            "search": digest(__file__),
            "reference": digest(ROOT / "zero-train.npy"),
            "basis": digest(ROOT / "norms.json"),
        }
        record(ROOT / "search.json", config)
        b = basis()
        ref = np.load(ROOT / "zero-train.npy")
        net = engine.Engine()
        previous = []
        for arm in ARMS:
            winner = run_arm(net, b, arm, ref, previous, fingerprint(config))
            if arm[1] == "diverge":
                previous.append(winner)
        record(
            ROOT / "winners.json",
            {arm[0]: digest(ROOT / "search" / arm[0] / "winner.json") for arm in ARMS},
        )


if __name__ == "__main__":
    main()
