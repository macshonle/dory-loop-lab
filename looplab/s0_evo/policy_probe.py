"""Post-hoc paired local sensitivity for the eight matched divergence endpoints."""

import numpy as np

from ..fetch import digest
from . import engine, fitness, genome, prepare, prompts, readout, search
from . import policy_eval as ev
from . import reinforce as pg
from .prepare import BATCH, ROOT, load, record


def main():
    with engine.locked():
        plan = pg.contract()
        files = load(ev.DEST / "done.json")
        for key, sha in files.items():
            if digest(ev.DEST / key) != sha:
                raise ValueError("Changed greedy evaluation")
        net = engine.Engine()
        b = prepare.basis()
        scale = genome.natural(b)
        seq = [net.encode(engine.chat(q)) for q in prompts.TRAIN]
        ref = np.load(ROOT / "zero-train.npy")
        rows = {}
        for name, (kind, seed, _) in pg.SPECS.items():
            if kind != "diverge":
                continue
            for method in ("ga", "pg"):
                x = (
                    readout.individual(name, pg.ROUND, b)[1]
                    if method == "ga"
                    else ev.selected(name, b)
                )
                file = ev.DEST / "train" / f"{name}-{method}.json"
                if search.stamp(x) != load(file)["state"]:
                    raise ValueError("Different endpoint")
                p = np.load(file.with_suffix(".npy"))
                changes = list(
                    genome.perturbations(x, scale, np.random.default_rng(seed + 50000))
                )
                results = {}
                for j in range(0, len(changes), BATCH):
                    group = changes[j : j + BATCH]
                    states = np.stack([v for tag, v in group])
                    if not np.allclose(
                        genome.rms(states - x) / genome.rms(x), 0.1, atol=1e-6
                    ):
                        raise ValueError("Probe size drift")
                    lp, _ = net.generate(seq, states, 0)
                    for (tag, _), q in zip(
                        group, np.exp(lp).reshape(len(group), len(seq), -1), strict=True
                    ):
                        results[tag] = {
                            **fitness.stability(q, p, ref),
                            "H": fitness.entropy(q),
                        }
                rows[f"{name}-{method}"] = results
                print(
                    name, method, sum(v["stable"] for v in results.values()), flush=True
                )
        record(
            pg.DEST / "probes.json",
            {
                "code": digest(__file__),
                "plan": plan,
                "evaluation": digest(ev.DEST / "done.json"),
                "rows": rows,
            },
        )


if __name__ == "__main__":
    main()
