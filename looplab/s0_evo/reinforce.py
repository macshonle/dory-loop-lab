"""Fixed-budget policy-gradient comparison with the archived generation-8 winners."""

import time
from pathlib import Path

import numpy as np

from ..fetch import digest
from . import (
    credit,
    engine,
    fitness,
    genome,
    policy,
    prepare,
    prompts,
    pullback,
    readout,
    search,
)
from .prepare import ARMS, BATCH, EXCLUDE, ROOT, array, load, record

DEST = ROOT / "policy-v1"
ORDER = ("haiku", "without", "with", "rhyme", "mode1", "mode2", "mode3", "mode4")
SPECS = {name: (kind, seed, final) for name, kind, seed, final in ARMS}
STEPS, REPS, MICRO = 32, 4, 1
ROUND = STEPS * REPS // genome.LAMBDA
LR, BETA1, BETA2, EPS = 0.04, 0.9, 0.95, 1e-8
FRESH = (
    "Why does popcorn pop?",
    "Describe a lighthouse.",
    "How does a key open a lock?",
    "Write a short paragraph about an otter.",
)


def contract():
    readout.verify_search()
    if set(FRESH) & set(prompts.TRAIN + prompts.HELD) or len(set(FRESH)) != 4:
        raise ValueError("Transfer prompts overlap")
    plan = {
        "archive": digest(ROOT / "winners.json"),
        "design": prepare.contract(),
        "arms": ORDER,
        "updates": STEPS,
        "replicates": REPS,
        "micro": MICRO,
        "matched_ga": ROUND,
        "fresh": FRESH,
        "temperature": 1,
        "limit": 64,
        "greedy_test": True,
        "floor": fitness.MIN_ENTROPY,
        "optimizer": ["Adam ascent", LR, BETA1, BETA2, EPS],
        "endpoint": "final policy, last training-feasible iterate if below divergence floor",
        "repulsion": "same fixed earlier GA final gallery as the archived GA objective",
        "sources": {
            str(p.resolve().relative_to(Path.cwd())): digest(p)
            for p in [
                Path(__file__),
                Path(credit.__file__),
                Path(policy.__file__),
                Path(pullback.__file__),
                Path(readout.__file__),
                Path(search.__file__),
                Path("looplab/mac_controls.py"),
                Path("looplab/mac_s0.py"),
            ]
        },
    }
    record(DEST / "plan.json", plan)
    return digest(DEST / "plan.json")


def adam(optim, grad, j):
    """Maximize the reward. No weight decay, truncation or token averaging."""
    x, m, v = optim
    if j < 1 or grad.shape != x.shape or not np.isfinite(grad).all():
        raise ValueError("Invalid policy gradient")
    m = BETA1 * m + (1 - BETA1) * grad
    v = BETA2 * v + (1 - BETA2) * grad**2
    step = LR * (m / (1 - BETA1**j)) / (np.sqrt(v / (1 - BETA2**j)) + EPS)
    result = np.stack([x + step, m, v]).astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite Adam state")
    return result


def gallery(name):
    if not name.startswith("mode"):
        return []
    return [f"mode{i}" for i in range(1, int(name[4:]))]


def previous_train(name):
    result = []
    for key in gallery(name):
        path = ROOT / "search" / key
        i = load(path / "winner.json")["id"]
        result.append(np.load(path / f"p-{i:04}.npy"))
    if [search.stamp(p) for p in result] != load(
        ROOT / "search" / name / "contract.json"
    )["previous"]:
        raise ValueError("Repulsion reference mismatch")
    return result


def initial(name):
    path = ROOT / "search" / name / "gen-00"
    i = load(path / "done.json")["best"]
    x = np.load(path / "genes.npy")[i]
    sample = load(path / f"batch-{i // BATCH}.json")["rows"][i % BATCH]
    if sample["id"] != i:
        raise ValueError("Wrong initial candidate")
    return sample, np.stack([x, np.zeros_like(x), np.zeros_like(x)])


def matrix(x, b, sigma, exclude):
    s = genome.states(x, b, sigma, exclude)
    if (exclude is not None and np.any(x[:, exclude])) or np.any(
        genome.rms(s) > 1.50001 * sigma
    ):
        raise ValueError("Unprojected or masked policy")
    return s


def draw_key(seed, step):
    # All 64 within-rollout PRNG keys are disjoint. Lipogram arms pair draws.
    return seed * 10000 + (step - 1) * 100


def update(net, kind, seed, j, optim, b, sigma, exclude, zero, prev):
    import mlx.core as mx

    mx.reset_peak_memory()
    start = time.perf_counter()
    s = matrix(optim[0], b, sigma, exclude)
    net.nll_cache.clear()
    t = policy.sample(net, prompts.TRAIN, s, REPS, draw_key(seed, j))
    sampled = time.perf_counter()
    p = t[-1]
    rows = policy.rows(net, t[0], t[1], len(prompts.TRAIN))
    scores = [prepare.score(kind, (r, p), zero, prev) for r in rows]
    adv = credit.advantages(kind, rows)
    up = credit.direct_logits(p, zero, prev) if kind == "diverge" else None
    scored = time.perf_counter()
    grad, stats = policy.gradient(net, s, t, adv, up, MICRO)
    d = pullback.states_vjp(optim[0], b, sigma, grad, exclude)
    new = adam(optim, d, j)
    end = time.perf_counter()
    receipt = {
        "j": j,
        "key": draw_key(seed, j),
        "source": search.stamp(optim),
        "matrix": search.stamp(s),
        "answers": rows,
        "sampled_ids": t[1],
        "sampled_logp": t[2],
        "metrics": scores,
        "advantages": adv.tolist(),
        "gradient": float(np.linalg.norm(d)),
        "gradient_s0": float(np.linalg.norm(grad)),
        "step": float(np.linalg.norm(new[0] - optim[0])),
        "replay": stats,
        "seconds": [sampled - start, scored - sampled, end - scored],
        "peak": int(mx.get_peak_memory()),
        "next": search.stamp(new),
    }
    return receipt, new


def eligible_step(kind, final_h, records):
    if kind != "diverge" or final_h >= fitness.MIN_ENTROPY:
        return len(records)
    # Record j was sampled from the policy after j-1 updates.
    for r in reversed(records):
        if r["metrics"][0]["entropy_ok"]:
            return r["j"] - 1
    raise ValueError("No feasible iterate, including initialization")


def train(net, name, b, zero, seal):
    import mlx.core as mx

    kind, seed, _ = SPECS[name]
    dest = DEST / name
    prev = previous_train(name)
    exclude = EXCLUDE if name == "without" else None
    sigma = genome.natural(b, exclude)
    sample, optim = initial(name)
    if search.stamp(matrix(optim[0], b, sigma, exclude)) != sample["state"]:
        raise ValueError("Initial state mismatch")
    pins = []
    records = []
    for j in range(1, STEPS + 1):
        path = dest / f"step-{j:02}.json"
        file = path.with_suffix(".npy")
        if not path.exists():
            r, new = update(net, kind, seed, j, optim, b, sigma, exclude, zero, prev)
            array(file, new)
            record(path, {"plan": seal, **r})
            print(
                name,
                j,
                "seconds",
                round(sum(r["seconds"]), 2),
                "peak",
                round(r["peak"] / 2**30, 2),
                "GiB",
                flush=True,
            )
        r = load(path)
        new = np.load(file)
        if (
            r["plan"] != seal
            or r["j"] != j
            or r["source"] != search.stamp(optim)
            or r["next"] != search.stamp(new)
        ):
            raise ValueError("Broken policy trajectory")
        if (
            j == 1
            and abs(r["metrics"][0]["entropy"] - sample["metrics"]["entropy"]) > 1e-6
        ):
            raise ValueError("Initial distribution changed")
        pins.append(digest(path))
        records.append(r)
        optim = new
    f = dest / "endpoint.json"
    if not f.exists():
        x = matrix(optim[0], b, sigma, exclude)
        seq = [net.encode(engine.chat(q)) for q in prompts.TRAIN]
        lp, _ = net.generate(seq, np.stack([x] * REPS), 0)
        h = fitness.entropy(np.exp(lp[: len(seq)]))
        step = eligible_step(kind, h, records)
        record(
            f,
            {
                "plan": seal,
                "id": sample["id"],
                "steps": pins,
                "final_entropy": h,
                "selected": step,
            },
        )
        mx.clear_cache()
    if load(f)["steps"] != pins:
        raise ValueError("Endpoint changed")
    return digest(f)


def main():
    with engine.locked():
        seal = contract()
        print("Frozen comparison", seal, flush=True)
        b = prepare.basis()
        zero = np.load(ROOT / "zero-train.npy")
        net = engine.Engine()
        winners = {name: train(net, name, b, zero, seal) for name in ORDER}
        record(DEST / "endpoints.json", winners)


if __name__ == "__main__":
    main()
