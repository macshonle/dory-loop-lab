"""Independent singleton checks for the K4-progress, half-budget intervention."""

from ..fetch import digest
from . import aim_budget, confirm, greedy, logic_v2
from . import aim_graph as g


def samples():
    """One fixed graph per family, depth and response format. No item selection by score."""
    rows = logic_v2.cases()
    for i in range(0, len(rows), 10):
        for arm in ("base", "written"):
            yield rows[i], arm, g.prompt(rows[i], "original", arm)


def check(net, seq, steps):
    import mlx.core as mx

    z, cache, _ = net.prefill(4, [seq], share=False)
    result = []
    for j in range(steps):
        logits = z[0].astype(mx.float32)
        if not mx.isfinite(logits).all().item():
            raise ValueError("Non-finite logits")
        chosen = mx.argmax(logits).item()
        result.append((chosen, float(mx.softmax(logits)[chosen].item()), logits))
        if j + 1 < steps:
            z = net.head(net.net(mx.array([[chosen]]), cache=cache)[:, -1])
    return result


def main():
    seal = g.freeze()
    out = g.ROOT.parent / "sanity.json"
    if out.exists():
        raise FileExistsError(out)
    with greedy.exclusive(confirm.LOCK):
        import time

        import mlx.core as mx

        start = time.perf_counter()
        mx.set_memory_limit(11 * 2**30)
        net = greedy.Greedy(confirm.MODEL)
        mx.set_cache_limit(96 * 2**20)
        if net.net.model.embed_tokens.weight.dtype != mx.bfloat16:
            raise ValueError("Wrong checkpoint precision")
        net.net.set_loops(4)
        # The exit layers share coordinates (progress 1, budget 1/2) with K2.
        _, exit2, _ = net.net._vectors(2)
        net.net._vectors(4)
        rows = []
        for r, arm, text in samples():
            seq = net.encode(text)
            before = check(net, seq, 2)
            with aim_budget.k4_budget2(net.net):
                _, exit4, _ = net.net._vectors(4)
                if not all(
                    (a is b if a is None or b is None else mx.array_equal(a, b).item())
                    for i in exit2
                    for a, b in zip(exit2[i], exit4[i], strict=True)
                ):
                    raise ValueError("Different exit vectors")
                ablated = check(net, seq, 4)
            after = check(net, seq, 2)
            if not all(
                mx.array_equal(x[-1], y[-1]).item()
                for x, y in zip(before, after, strict=True)
            ):
                raise ValueError("Native K4 was not restored")
            if mx.get_peak_memory() >= 11 * 2**30:
                raise MemoryError("Singleton reached 11 GiB")
            rows.append(
                {
                    "id": r["id"],
                    "arm": arm,
                    "native": [x[0] for x in before],
                    "intervention": [x[0] for x in ablated],
                    "prob": [x[1] for x in ablated],
                }
            )
            print(r["family"], r["hop"], arm, "finite and restored", flush=True)
        g.write(
            out,
            {
                "seal": seal,
                "code": digest(__file__),
                "rows": rows,
                "time": time.perf_counter() - start,
                "peak": mx.get_peak_memory(),
            },
        )


if __name__ == "__main__":
    main()
