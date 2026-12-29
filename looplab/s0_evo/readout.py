"""Post-selection audit. Only train-ranked incumbents receive held-out evaluation."""

import time

import numpy as np

from ..fetch import digest
from . import engine, fitness, genome, prompts, search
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


def verify_search():
    config = load(ROOT / "search.json")
    if config["design"] != contract() or config["search"] != digest(search.__file__):
        raise ValueError("Code or design changed after search")
    expected = load(ROOT / "winners.json")
    for name, kind, _, steps in ARMS:
        folder = ROOT / "search" / name
        winner = folder / "winner.json"
        if digest(winner) != expected[name]:
            raise ValueError("Missing or changed final selection")
        receipt = load(winner)
        if kind == "diverge" and not receipt["metrics"]["entropy_ok"]:
            raise ValueError("Ineligible divergent mode")
        if len(receipt["trajectory"]) != steps + 1:
            raise ValueError("Missing rounds")
        for g, pin in enumerate(receipt["trajectory"]):
            f = folder / f"gen-{g:02}"
            data = load(f / "done.json")
            if pin != digest(f / "done.json") or data["genes"] != digest(
                f / "genes.npy"
            ):
                raise ValueError("Evolution archive changed")
            if data["batches"] != [
                digest(f / f"batch-{i}.json") for i in range(genome.LAMBDA // BATCH)
            ]:
                raise ValueError("Candidate archive changed")
        if receipt["id"] != data["best"]:
            raise ValueError("Wrong final genotype")


def individual(name, g, b):
    root = ROOT / "search" / name
    winner = load(root / f"gen-{g:02}" / "done.json")["best"]
    born, member = divmod(winner, genome.LAMBDA)
    folder = root / f"gen-{born:02}"
    group, j = divmod(member, BATCH)
    sample = load(folder / f"batch-{group}.json")["rows"][j]
    weights = np.load(folder / "genes.npy")[group * BATCH : (group + 1) * BATCH]
    exclude = EXCLUDE if name == "without" else None
    x = genome.states(weights, b, genome.natural(b, exclude), exclude)[j].copy()
    if search.stamp(x) != sample["state"] or sample["id"] != winner:
        raise ValueError("State did not reproduce")
    probs = np.load(root / f"p-{winner:04}.npy")
    if search.stamp(probs) != sample["probs"]:
        raise ValueError("Different distribution")
    return sample, x, probs


def extremes(delta):
    """Resolve tied log-probability shifts by ascending token ID."""
    if not np.isfinite(delta).all():
        raise ValueError("Unstable readout")
    return {
        label: np.argsort(s * delta, kind="stable")[:15]
        for label, s in (("boost", -1), ("suppress", 1))
    }


def fixed_batch_control(net, held):
    """Bound any batch-size effect on the fixed 16-row vs 4-row comparison."""
    path = ROOT / "readout" / "batch.json"
    if path.exists():
        return
    baseline = load(ROOT / "zero-held.json")["row"]["texts"]
    repeats = net.evaluate(prompts.HELD, np.zeros((BATCH, *genome.STATE), np.float32))
    record(
        path,
        {
            "max_jsd": max(fitness.jsd(p, held) for _, p in repeats),
            "max_abs": max(float(np.max(np.abs(p - held))) for _, p in repeats),
            "matches": sum(
                a == b
                for row, _ in repeats
                for a, b in zip(row["texts"], baseline, strict=True)
            ),
        },
    )


def xray(net, key, x, base):
    path = ROOT / "readout" / "fingerprints" / f"{key}.json"
    if path.exists():
        return
    logp, hello = net.xray(x[None], prompts.STEMS, prompts.HELLO)
    rows = []
    for stem, delta in zip(prompts.STEMS, logp - base, strict=True):
        row = {"stem": stem}
        for direction, ids in extremes(delta).items():
            row[direction] = [
                {
                    "id": int(i),
                    "token": net.tok.id_to_token(int(i)),
                    "decoded": net.tok.decode([int(i)], skip_special_tokens=False),
                    "delta": float(delta[i]),
                }
                for i in ids
            ]
        rows.append(row)
    record(path, {"stem": rows, "hello": hello, "state": search.stamp(x)})


def probes(net, name, x, p, ref, sigma, seed):
    path = ROOT / "readout" / f"{name}-stability.json"
    if path.exists():
        return
    rng = np.random.default_rng(seed + 50000)
    changes = list(genome.perturbations(x, sigma, rng))
    seq = [net.encode(engine.chat(t)) for t in prompts.TRAIN]
    result = {}
    for j in range(0, len(changes), BATCH):
        part = changes[j : j + BATCH]
        logits, _ = net.generate(seq, np.stack([s for _, s in part]), 0)
        ps = np.exp(logits).reshape(len(part), len(seq), -1)
        for (key, s), prob in zip(part, ps, strict=True):
            result[key] = {
                **fitness.stability(prob, p, ref),
                "state": search.stamp(s),
                "ratio": (genome.rms(s - x) / genome.rms(x)).tolist(),
                "above_search_clamp": int((genome.rms(s) > 1.500001 * sigma).sum()),
            }
    record(path, result)


def main():
    with engine.locked():
        verify_search()
        start = time.perf_counter()
        dest = ROOT / "readout"
        record(
            dest / "plan.json",
            {"readout": digest(__file__), "selection": digest(ROOT / "winners.json")},
        )
        net = engine.Engine()
        b = basis()
        sigma = genome.natural(b)
        zero = np.load(ROOT / "zero-train.npy")
        held = np.load(ROOT / "zero-held.npy")
        fixed_batch_control(net, held)
        reference, hello = net.xray(None, prompts.STEMS, prompts.HELLO)
        record(dest / "zero.json", {"hello": hello})
        previous = []
        for name, kind, seed, steps in ARMS:
            first = {}
            for g in range(steps + 1):
                if not search.checkpoint(steps, g):
                    continue
                sample, x, p = individual(name, g, b)
                winner = sample["id"]
                key = f"{name}-{winner:04}"
                file = dest / "held" / f"{key}.json"
                probs = file.with_suffix(".npy")
                if winner not in first and not file.exists():
                    row, q = net.evaluate(prompts.HELD, x[None])[0]
                    array(probs, q)
                    record(
                        file,
                        {
                            "id": winner,
                            "row": row,
                            "state": search.stamp(x),
                            "probs": search.stamp(q),
                            "metrics": score(kind, (row, q), held, previous),
                        },
                    )
                first[winner] = g
                q = np.load(probs)
                check = load(file)
                if (
                    check["probs"] != search.stamp(q)
                    or check["state"] != sample["state"]
                ):
                    raise ValueError("Different held-out state")
            xray(net, name, x, reference)
            if kind == "diverge":
                probes(net, name, x, p, zero, sigma, seed)
                previous.append(q)
            print(
                "Readouts",
                name,
                len(first),
                round(time.perf_counter() - start, 2),
                flush=True,
            )
        keys = tuple(prompts.BASIS)
        for i, (a, c) in enumerate(prompts.PAIRS):
            for key, x in genome.chimeras(
                b, sigma, keys.index(a), keys.index(c)
            ).items():
                xray(net, f"fixed-{i}-{key}", x, reference)
            print(
                "Fixed readouts",
                i + 1,
                round(time.perf_counter() - start, 2),
                flush=True,
            )
        record(
            dest / "done.json",
            {
                p.relative_to(dest).as_posix(): digest(p)
                for p in sorted(dest.rglob("*"))
                if p.is_file() and p.name != "done.json"
            },
        )


if __name__ == "__main__":
    main()
