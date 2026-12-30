"""Conditioning-only interventions on the pinned MLX Dory 2.0 forward pass."""

SCHEDULES = {"K4@2": (1, 2), "K2-as-K4-tail": (1, 4)}


def _vectors(net, variant):
    """Build the native two-visit vector tuple with a fixed four-pass budget."""
    if variant not in SCHEDULES:
        raise ValueError(f"Unknown conditioning control {variant!r}")
    a, m = net.args, net.model
    if (
        a.n_input_layers,
        a.n_recurrent_layers,
        a.num_hidden_layers,
        a.loop_conditioning_max_loops,
        a.recurrent_kv_cache_mode,
    ) != (14, 24, 52, 4, "per_loop"):
        raise ValueError("Expected Dory 2.0 with independent per-visit caches")
    conds = [m.loop_conditioner(cycle / 4, 1.0) for cycle in SCHEDULES[variant]]

    def layers(sites, cond):
        return {i: m.layers[i].loop_conditioning.vectors(cond) for i in sites}

    rec = [layers(range(14, 38), c) for c in conds]
    out = layers(range(38, 52), conds[-1])
    # The native seam adds one to the exit gate only on the first real visit.
    seam = [m.loop_seam.vectors(c, visit) for visit, c in enumerate(conds)]
    return rec, out, seam


def install(net, variant):
    """Install on a frozen instance before make_cache(), persisting across batches.

    Greedy.prefill sets the physical loop count to two on every request. The
    native MLX model consults _vec.table[n] for recurrent, post and seam heads.
    Only that lookup changes. clear_loop_cache() restores native K2.
    """
    import mlx.core as mx

    vectors = _vectors(net, variant)
    mx.eval(*vectors)
    net.set_loops(2)
    net._vec.table[2] = vectors
    return net
