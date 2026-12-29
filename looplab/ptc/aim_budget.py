"""Four physical Dory visits at native K4 progress with the K2 budget input."""

from contextlib import contextmanager

# Coordinates passed to Dory's conditioner, before its sinusoidal embedding.
SCHEDULE = tuple((j / 4, 2 / 4) for j in range(1, 5))


def _vectors(net):
    """Build recurrent, output and seam vectors with just the budget changed."""
    a, m = net.args, net.model
    if (
        a.n_input_layers,
        a.n_recurrent_layers,
        a.num_hidden_layers,
        a.loop_conditioning_max_loops,
        a.recurrent_kv_cache_mode,
    ) != (14, 24, 52, 4, "per_loop"):
        raise ValueError("Expected Dory 2.0 with independent per-visit caches")

    def layers(sites, cond):
        return {i: m.layers[i].loop_conditioning.vectors(cond) for i in sites}

    conds = [m.loop_conditioner(progress, budget) for progress, budget in SCHEDULE]
    rec = [layers(range(14, 38), c) for c in conds]
    out = layers(range(38, 52), conds[-1])
    seam = [m.loop_seam.vectors(c, visit) for visit, c in enumerate(conds)]
    return rec, out, seam


@contextmanager
def k4_budget2(net):
    """Use under the Metal lock. Start a fresh K4 cache for each request.

    Replace only the K4 lookup on this instance. Greedy.prefill can call
    set_loops(4) on every batch. The original vector table and physical loop
    count are restored together even if decoding is interrupted.
    """
    import mlx.core as mx

    vectors = _vectors(net)
    mx.eval(*vectors)
    table, loops = net._vec.table, net.args.n_recurrent_loops
    try:
        net.set_loops(4)
        net._vec.table = {**table, 4: vectors}
        yield net
    finally:
        net._vec.table = table
        net.set_loops(loops)
