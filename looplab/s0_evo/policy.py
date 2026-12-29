"""On-policy Dory rollouts and the score-function gradient through shared S0."""

import time

import numpy as np

from . import engine, genome


def sample(net, questions, state, copies, seed):
    """Unfiltered temperature-one draws. Include EOS and record exact sampling logps."""
    import mlx.core as mx

    prompts = [net.encode(engine.chat(t)) for t in questions] * copies
    logits, cache = net.start(prompts, state[None])
    first = None
    n = len(prompts)
    labels = [[] for _ in prompts]
    recorded = [[] for _ in prompts]
    done = set()
    for step in range(64):
        z = logits.astype(mx.float32)
        lp = z - mx.logsumexp(z, axis=-1, keepdims=True)
        if step == 0:
            first = np.exp(np.asarray(lp[: len(questions)]))
        y = mx.random.categorical(z, key=mx.random.key(seed + step))
        taken = lp[mx.arange(n), y]
        mx.eval(y, taken)
        for i, (token, logp) in enumerate(zip(y.tolist(), taken.tolist(), strict=True)):
            if i not in done:
                labels[i].append(token)
                recorded[i].append(logp)
                if token in net.eos:
                    done.add(i)
        if len(done) == n or step == 63:
            break
        logits = net.head(net.net(y[:, None], cache=cache)[:, -1])
    del cache
    return prompts, labels, recorded, first


def rows(net, prompts, labels, n):
    losses = net.teacher(list(zip(prompts, labels, strict=True)))
    result = []
    for j in range(0, len(prompts), n):
        tokens = labels[j : j + n]
        result.append(
            {
                "texts": [
                    net.tok.decode(
                        ids[:-1] if ids[-1] in net.eos else ids,
                        skip_special_tokens=False,
                    )
                    for ids in tokens
                ],
                "emitted": list(map(len, tokens)),
                "nll": losses[j : j + n],
                "eos": [ids[-1] in net.eos for ids in tokens],
            }
        )
    return result


def pack(prompts, labels):
    if (
        not prompts
        or len(prompts) != len(labels)
        or not all(prompts)
        or not all(labels)
    ):
        raise ValueError("Empty or mismatched trajectories")
    width = max(len(p) + len(y) - 1 for p, y in zip(prompts, labels, strict=True))
    data = np.zeros((len(prompts), width), np.int32)
    positions = []
    first = []
    owners = []
    targets = []
    for i, (p, y) in enumerate(zip(prompts, labels, strict=True)):
        data[i, : len(p) + len(y) - 1] = p + y[:-1]
        start = width * i + len(p) - 1
        first.append(len(positions))
        positions.extend(range(start, start + len(y)))
        owners.extend([i] * len(y))
        targets.extend(y)
    return data, positions, first, owners, targets


def replay(net, state, prompts, labels, coeff, extra=None):
    """One small teacher-forced VJP. Hold all sampled actions and advantages fixed."""
    import mlx.core as mx

    from ..mac_controls import forward

    data, pos, first, owners, tgt = pack(prompts, labels)
    ids = mx.array(data)
    indices = mx.array(pos)
    target = mx.array(tgt)
    weights = mx.array(np.asarray(coeff, np.float32)[owners])
    if extra is not None:
        extra = mx.array(extra)

    def objective(s):
        params = {f"p{k}": s[j] for j, k in enumerate(genome.SITES)}
        # Greedy replaced net.lm_head by identity. Project only scored positions.
        h, _ = forward(net.net, "s0", params, ids, training=True)
        z = net.head(h.reshape(-1, h.shape[-1])[indices]).astype(mx.float32)
        lp = z[mx.arange(len(tgt)), target] - mx.logsumexp(z, axis=-1)
        value = (weights * lp).sum()
        if extra is not None:
            value = value + (z[mx.array(first)] * extra).sum()
        return value, lp

    (value, taken), grad = mx.value_and_grad(objective)(state)
    mx.eval(value, taken, grad)
    return np.array(taken), grad


def gradient(net, state, trajectories, advantages, direct, micro):
    import mlx.core as mx

    prompts, labels, logged, _ = trajectories
    groups, n = advantages.shape
    if (
        len(prompts) != groups * n
        or len(labels) != len(prompts)
        or len(logged) != len(labels)
    ):
        raise ValueError("Misaligned policy coefficients")
    coeff = advantages.reshape(-1) / groups
    x = mx.array(state)
    total = mx.zeros_like(x)
    diffs = []
    for i in range(0, len(labels), micro):
        sl = slice(i, i + micro)
        # The direct first-token term already averages across the questions.
        # Apply it once, on the first replicate of the panel.
        up = None
        if direct is not None and i < n:
            if i + micro > n:
                raise ValueError(
                    "Direct term needs microbatches dividing the question count"
                )
            up = direct[sl]
        if not np.any(coeff[sl]) and up is None:
            continue
        lp, g = replay(net, x, prompts[sl], labels[sl], coeff[sl], up)
        total = total + g
        mx.eval(total)
        diffs.extend((lp - np.concatenate(logged[sl])).tolist())
        del g
    delta = np.abs(diffs)
    stats = {
        "replayed": len(delta),
        "sum_abs": float(delta.sum()),
        "max_abs": float(delta.max(initial=0)),
    }
    grad = np.array(total)
    if not np.isfinite(grad).all() or not np.isfinite(delta).all():
        raise FloatingPointError("Unstable backward pass")
    return grad, stats


def smoke():
    """Validate native teacher forcing and VJP with unrelated diagnostic inputs."""
    with engine.locked():
        import mlx.core as mx

        net = engine.Engine()
        state = np.zeros(genome.STATE, np.float32)
        start = time.perf_counter()
        traj = sample(
            net,
            ["Explain why ice floats in water.", "Describe a kite on a windy day."],
            state,
            1,
            40009000,
        )
        print(
            "sample", time.perf_counter() - start, list(map(len, traj[1])), flush=True
        )
        grads = []
        for size in (1, 2):
            mx.reset_peak_memory()
            start = time.perf_counter()
            g, stats = gradient(
                net, state, traj, np.array([[0.05, -0.06]], np.float32), None, size
            )
            print(
                "micro",
                size,
                "peak GiB",
                mx.get_peak_memory() / 2**30,
                "seconds",
                time.perf_counter() - start,
                "|grad|",
                np.linalg.norm(g),
                stats,
                flush=True,
            )
            if not np.linalg.norm(g) > 0:
                raise ValueError("No policy gradient")
            grads.append(g)
        print(
            "alignment",
            np.vdot(*grads) / np.prod([np.linalg.norm(g) for g in grads]),
            flush=True,
        )


if __name__ == "__main__":
    smoke()
