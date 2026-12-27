"""Visit-specific FFN and attention LoRA for the four-pass MLX experiment.

C and D reproduce the original Mac pilot's seed-421 parameter trees. Placement
spends D's entire budget on FFN factors. Widths, sites and parameter names
refer to Dory 2.0 4B. Sites and cycle numbers are one-based. This module
does not load a checkpoint or require MLX until a numerical call is made.
"""

FFN_SITES = (16, 18, 21, 23, 25, 28, 30, 32, 35, 37)
ATTN_SITES = (20, 27, 34)
WIDTH, HIDDEN = 3072, 12288
PROJECTIONS = {
    "q": (WIDTH, WIDTH),
    "k": (WIDTH, 1024),
    "v": (WIDTH, 1024),
    "o": (WIDTH, WIDTH),
}
COUNTS = {"C": 82_575_360, "D": 11_796_480, "placement": 11_796_480}
SEED = 421


def ffn_layout(arm):
    """Yield physical site, expert count and rank per expert for one pass."""
    if arm not in COUNTS:
        raise ValueError(f"Unknown Mac adapter arm {arm!r}")
    for site in FFN_SITES:
        if arm == "C":
            yield site, 16, 4
        elif arm == "D":
            yield site, 1, 8
        else:
            # Across the ten FFNs this gives 96 ranks per pass, 16 more than D.
            yield site, 1, 9 if site in (18, 23, 30, 35) else 10


def initialize(arm):
    """Create independent FP32 A factors, routers and exactly zero B factors."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    def normal(shape, seed, fan_in):
        return mx.random.normal(shape, dtype=mx.float32, key=mx.random.key(seed)) * (
            fan_in**-0.5
        )

    params = {}
    for site, experts, rank in ffn_layout(arm):
        for cycle in range(1, 5):
            name = f"p{site}_pass{cycle}"
            seed = SEED + site * 100 + cycle * 4
            params[name] = {
                "au": normal((experts, WIDTH, rank), seed, WIDTH),
                "bu": mx.zeros((experts, rank, HIDDEN), mx.float32),
                "ad": normal((experts, HIDDEN, rank), seed + 1, HIDDEN),
                "bd": mx.zeros((experts, rank, WIDTH), mx.float32),
            }
            if experts > 1:
                params["router_" + name] = normal((WIDTH, experts), seed + 2, WIDTH)
    if arm in ("C", "D"):
        for site in ATTN_SITES:
            for cycle in range(1, 5):
                bank = {}
                for i, (name, (d, e)) in enumerate(PROJECTIONS.items()):
                    seed = 1_000_000 + SEED * 1000 + site * 20 + (cycle - 1) * 4 + i
                    bank[name] = {
                        "a": normal((d, 8), seed, d),
                        "b": mx.zeros((8, e), mx.float32),
                    }
                params[f"attn_{site}_{cycle}"] = bank
    assert sum(x.size for _, x in tree_flatten(params)) == COUNTS[arm]
    return params


def _without_bos(rows, length):
    """Exclude the leading position in every sequence of a flattened batch."""
    return rows.reshape(-1, length, rows.shape[-1])[:, 1:].reshape(-1, rows.shape[-1])


def _route(flat, router, length, bos):
    import mlx.core as mx

    if router is None:
        shape = (len(flat), 1)
        return mx.zeros(shape, mx.uint32), mx.ones(shape), mx.array(0.0)

    v = mx.fast.rms_norm(flat.astype(mx.float32), None, 1.0e-6)
    logits = v @ router.astype(mx.float32)
    ids = mx.stop_gradient(mx.argpartition(-logits, 1, axis=-1)[:, :2])
    weights = mx.softmax(mx.take_along_axis(logits, ids, axis=-1), axis=-1)
    # Route every token through the FFN. Omit BOS only from the occupancy and
    # probability averages in the auxiliary objective, never from the forward.
    if bos and length == 1:
        return ids, weights, mx.array(0.0)
    assigned = _without_bos(ids, length) if bos else ids
    scores = _without_bos(logits, length) if bos else logits
    experts = router.shape[-1]
    count = (
        (assigned[:, :, None] == mx.arange(experts)[None, None, :])
        .astype(mx.float32)
        .mean((0, 1))
    )
    balance = (
        experts * (mx.stop_gradient(count) * mx.softmax(scores, axis=-1).mean(0)).sum()
    )
    return ids, weights, balance


def _lowrank(x, a, b, ids):
    import mlx.core as mx

    hidden = mx.gather_mm(x.astype(a.dtype), a, rhs_indices=ids)
    return mx.gather_mm(hidden, b, rhs_indices=ids)[:, :, 0, :].astype(mx.float32)


def ffn(layer, x, vec, params, site, cycle, bos=False):
    """Return the residual after one FFN visit and its scalar balancing loss."""
    import mlx.core as mx
    from mlx import nn

    name = f"p{site}_pass{cycle}"
    bank = params[name]
    router = params["router_" + name] if bank["au"].shape[0] > 1 else None
    z = layer.loop_conditioning.modulate(layer.norm(x), vec)
    flat = z.reshape(-1, z.shape[-1])
    ids, weights, balance = _route(flat, router, z.shape[1], bos)
    up = layer.mixer.up_proj(z).reshape(len(flat), -1)
    du = _lowrank(flat[:, None, None, :], bank["au"], bank["bu"], ids)
    plain = mx.square(nn.relu(up))
    active = mx.square(nn.relu(up[:, None, :] + du.astype(up.dtype)))
    w = weights[:, :, None]
    # Center the mixture on the original activation to preserve exact parity
    # at initialization even if the two rounded gate weights do not sum to 1.
    avg = plain + ((active.astype(mx.float32) - plain[:, None, :]) * w).sum(1).astype(
        plain.dtype
    )
    dense = layer.mixer.down_proj(avg.reshape(*z.shape[:-1], -1))
    delta = _lowrank(active[:, :, None, :], bank["ad"], bank["bd"], ids)
    branch = dense + (delta * w).sum(1).reshape(z.shape).astype(dense.dtype)
    return x + branch * vec[3], balance


def attention(layer, x, vec, mask, params, site, cycle):
    """Apply C or D's pass-specific Q, K, V and O updates without a KV cache."""
    import mlx.core as mx
    from mlx_lm.models.base import scaled_dot_product_attention

    bank = params[f"attn_{site}_{cycle}"]
    z = layer.loop_conditioning.modulate(layer.norm(x), vec)
    batch, length, _ = z.shape
    mixer = layer.mixer

    def project(key, h):
        y = getattr(mixer, key + "_proj")(h)
        factors = bank[key]
        delta = (h.astype(mx.float32) @ factors["a"]) @ factors["b"]
        return y + delta.astype(y.dtype)

    def heads(key, n):
        return project(key, z).reshape(batch, length, n, mixer.hd).transpose(0, 2, 1, 3)

    context = scaled_dot_product_attention(
        heads("q", mixer.nh),
        heads("k", mixer.nkv),
        heads("v", mixer.nkv),
        cache=None,
        scale=mixer.scale,
        mask=mask,
    )
    out = project("o", context.transpose(0, 2, 1, 3).reshape(batch, length, -1))
    return x + out * vec[3]
