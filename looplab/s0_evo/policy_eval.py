"""Matched greedy endpoints for policy gradient and evolution, after all training."""

import time

import numpy as np

from ..fetch import digest
from . import engine, genome, prepare, prompts, readout, search
from . import reinforce as pg
from .prepare import EXCLUDE, ROOT, array, load, record

DEST = pg.DEST / "evaluation"
SPLITS = {"train": prompts.TRAIN, "held": prompts.HELD, "fresh": pg.FRESH}
METHODS = ("initial", "ga", "pg")


def verify(name, seal, winners):
    """Audit every optimizer transition and selection before using the new panel."""
    path = pg.DEST / name
    endpoint = load(path / "endpoint.json")
    if digest(path / "endpoint.json") != winners[name] or endpoint["plan"] != seal:
        raise ValueError("Unsealed comparison endpoint")
    _, state = pg.initial(name)
    records = []
    if len(endpoint["steps"]) != pg.STEPS:
        raise ValueError("Incomplete policy run")
    for j, pin in enumerate(endpoint["steps"], 1):
        receipt = path / f"step-{j:02}.json"
        r = load(receipt)
        if (
            digest(receipt) != pin
            or r["plan"] != seal
            or r["j"] != j
            or search.stamp(state) != r["source"]
        ):
            raise ValueError("Training record drift")
        state = np.load(receipt.with_suffix(".npy"))
        if search.stamp(state) != r["next"]:
            raise ValueError("Policy state drift")
        if len(r["answers"]) != pg.REPS or any(
            len(a["texts"]) != len(prompts.TRAIN) for a in r["answers"]
        ):
            raise ValueError("Sampling budget mismatch")
        records.append(r)
    if (
        pg.eligible_step(pg.SPECS[name][0], endpoint["final_entropy"], records)
        != endpoint["selected"]
    ):
        raise ValueError("Selection drift")
    return endpoint, records


def selected(name, b):
    step = load(pg.DEST / name / "endpoint.json")["selected"]
    x = (
        np.load(pg.DEST / name / f"step-{step:02}.npy")[0]
        if step
        else pg.initial(name)[1][0]
    )
    exclude = EXCLUDE if name == "without" else None
    return pg.matrix(x, b, genome.natural(b, exclude), exclude)


def archive(net, split, name, method, item, z, prior, state):
    path = DEST / split / f"{name}-{method}.json"
    if path.exists():
        if load(path)["state"] != search.stamp(state):
            raise ValueError("State changed")
        return
    row, p = item
    if len(row["texts"]) != len(SPLITS[split]):
        raise ValueError("Incomplete panel")
    kind = pg.SPECS[name][0]
    metrics = prepare.score(kind, item, z, prior)
    if kind == "diverge" and split == "train" and not metrics["entropy_ok"]:
        raise ValueError("Ineligible mode")
    array(path.with_suffix(".npy"), p)
    record(
        path,
        {
            "row": row,
            "state": search.stamp(state),
            "probs": search.stamp(p),
            "metrics": metrics,
        },
    )


def references(net, split, b):
    """Same previous GA modes as in the original arm, held fixed for both methods."""
    q = SPLITS[split]
    path = DEST / split
    f = path / "zero.json"
    if not f.exists():
        if split == "fresh":
            row, p = net.evaluate(q, np.zeros((1, *genome.STATE), np.float32))[0]
        else:
            row = load(ROOT / f"zero-{split}.json")["row"]
            p = np.load(ROOT / f"zero-{split}.npy")
        array(f.with_suffix(".npy"), p)
        record(f, {"row": row, "probs": search.stamp(p)})
    zero = np.load(f.with_suffix(".npy"))
    if search.stamp(zero) != load(f)["probs"]:
        raise ValueError("Wrong zero baseline")
    previous = []
    for key in pg.gallery("mode4"):
        f = path / f"prior-{key}.npy"
        if not f.exists():
            sample, x, p = readout.individual(key, pg.SPECS[key][2], b)
            if split == "held":
                p = np.load(ROOT / "readout" / "held" / f"{key}-{sample['id']:04}.npy")
            elif split == "fresh":
                seq = [net.encode(engine.chat(t)) for t in q]
                lp, _ = net.generate(seq, x[None], 0)
                p = np.exp(lp)
            array(f, p)
        previous.append(np.load(f))
    return zero, previous


def evaluate(net, name, b, refs):
    start = time.perf_counter()
    a, x, p = readout.individual(name, 0, b)
    c, y, q = readout.individual(name, pg.ROUND, b)
    states = [x, y, selected(name, b)]
    n = len(pg.gallery(name))
    for split, questions in SPLITS.items():
        zero, previous = refs[split]
        prior = previous[:n]
        if split == "train":
            # Replay both GA endpoints and zero as batch-matched checks.
            if not (DEST / split / f"{name}-pg.json").exists():
                outcomes = net.evaluate(
                    questions, np.stack([*states, np.zeros_like(x)])
                )
                for i, (r, ref) in enumerate(
                    (
                        (a, p),
                        (c, q),
                        (None, None),
                        (load(ROOT / "zero-train.json"), zero),
                    )
                ):
                    if r is None:
                        continue
                    row, prob = outcomes[i]
                    if (
                        not np.array_equal(prob, ref)
                        or r["row"]["texts"] != row["texts"]
                    ):
                        raise ValueError(
                            f"Matched training replay changed {name} row {i}"
                        )
                # Preserve the historical zero-state fluency measurements.
                for k, item, state in zip(
                    METHODS,
                    [(a["row"], p), (c["row"], q), outcomes[2]],
                    states,
                    strict=True,
                ):
                    archive(net, split, name, k, item, zero, prior, state)
        else:
            for k, state in zip(METHODS, states, strict=True):
                if (DEST / split / f"{name}-{k}.json").exists():
                    continue
                row = net.evaluate(questions, state[None])[0]
                archive(net, split, name, k, row, zero, prior, state)
    print("Greedy", name, round(time.perf_counter() - start, 2), "seconds", flush=True)


def main():
    with engine.locked():
        seal = pg.contract()
        winners = load(pg.DEST / "endpoints.json")
        for name in pg.ORDER:
            verify(name, seal, winners)
        record(
            DEST / "plan.json",
            {
                "plan": seal,
                "endpoints": digest(pg.DEST / "endpoints.json"),
                "code": digest(__file__),
                "splits": SPLITS,
            },
        )
        net = engine.Engine()
        b = prepare.basis()
        refs = {split: references(net, split, b) for split in SPLITS}
        for name in pg.ORDER:
            evaluate(net, name, b, refs)
        record(
            DEST / "done.json",
            {
                str(f.relative_to(DEST)): digest(f)
                for f in sorted(DEST.rglob("*"))
                if f.is_file() and f.name != "done.json"
            },
        )


if __name__ == "__main__":
    main()
