"""Post-selection batch-size audit for the 20 fixed chimeras only."""

import numpy as np

from ..fetch import digest
from . import engine, fitness, genome, prompts, search
from .prepare import BATCH, ROOT, basis, contract, load, record


def compare(rows, matched, small):
    result = {}
    for key, p in rows.items():
        pair = key.split("-")[0]
        result[key] = {
            "matched": fitness.jsd(p, matched),
            "original": fitness.jsd(p, small),
            "A": fitness.jsd(p, rows[pair + "-A"]),
            "B": fitness.jsd(p, rows[pair + "-B"]),
        }
    return result


def main():
    with engine.locked():
        dest = ROOT / "calibration.json"
        if dest.exists():
            return
        contract()
        audit = ROOT / "readout"
        if load(audit / "plan.json")["selection"] != digest(ROOT / "winners.json"):
            raise ValueError("Unsealed selection")
        if load(audit / "done.json")["batch.json"] != digest(audit / "batch.json"):
            raise ValueError("Batch control changed")
        net = engine.Engine()
        small = np.load(ROOT / "zero-held.npy")
        original = load(ROOT / "zero-held.json")["row"]["texts"]
        repeated = net.evaluate(
            prompts.HELD, np.zeros((BATCH, *genome.STATE), np.float32)
        )
        ref, matched = repeated[0]
        for r, p in repeated:
            if r["texts"] != ref["texts"] or not np.array_equal(p, matched):
                raise ValueError("Different zero controls within a single batch")
        count = sum(a == b for a, b in zip(ref["texts"], original, strict=True))
        if BATCH * count != load(audit / "batch.json")["matches"]:
            raise ValueError("Batch calibration drift")
        # Recover the first-token distributions from the same state and batch order.
        # The original 64-token completions are used without any regeneration.
        b = basis()
        sigma = genome.natural(b)
        names = tuple(prompts.BASIS)
        matrices = {}
        for i, (a, c) in enumerate(prompts.PAIRS):
            for key, x in genome.chimeras(
                b, sigma, names.index(a), names.index(c)
            ).items():
                tag = f"{i}-{key}"
                if (
                    search.stamp(x)
                    != load(audit / "fingerprints" / f"fixed-{tag}.json")["state"]
                ):
                    raise ValueError("Crossover mismatch")
                matrices[tag] = x
        seq = [net.encode(engine.chat(t)) for t in prompts.HELD]
        rows = {}
        files = {}
        for file in sorted((ROOT / "fixed").glob("group-*.json")):
            files[file.name] = digest(file)
            batch = load(file)["rows"]
            x = np.stack([matrices[t["key"]] for t in batch])
            logp, _ = net.generate(seq, x, 0)
            for t, p in zip(
                batch, np.exp(logp).reshape(BATCH, len(seq), -1), strict=True
            ):
                if abs(fitness.jsd(p, small) - t["metrics"]["jsd"]) > 1e-9:
                    raise ValueError("Original first-token distance did not replay")
                rows[t["key"]] = p
        if set(rows) != set(matrices):
            raise ValueError("Missing fixed controls")
        record(
            dest,
            {
                "code": digest(__file__),
                "files": files,
                "zero": ref["texts"],
                "distances": compare(rows, matched, small),
            },
        )
        print(
            "Matched reference",
            count,
            "of",
            len(original),
            "unchanged, verified",
            len(rows),
            "crossovers",
            flush=True,
        )


if __name__ == "__main__":
    main()
