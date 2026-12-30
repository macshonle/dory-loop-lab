"""Read-only Stage A/B1 GDP offsets for the pinned, unpadded MLX Dory server.

Adapted from NetProjects' Dory 2.0 GDP (see THIRD_PARTY_NOTICES.md).
"""

from contextlib import contextmanager
from functools import partial

from .pointers import S0_SITES


@contextmanager
def readout_offsets(net, offsets):
    """Share one O per recurrent site across visits, restoring even on abort."""
    saved = []
    try:
        if offsets is not None:
            for site in S0_SITES:
                layer = net.model.layers[site - 1]
                m = layer.mixer
                offset = offsets[f"p{site}"]
                if offset.shape != (m.hv, m.dv, m.dk):
                    raise ValueError("Offset does not match GDP dimensions")
                saved.append((layer, m))
                layer.mixer = partial(_offset_gdp, m, offset)
        yield
    finally:
        for layer, mixer in saved:
            layer.mixer = mixer


def read_offset(query, offset):
    """Group adjacent value heads to avoid repeating each normalized q 12 times."""
    b, t, hk, dk = query.shape
    hv, dv, _ = offset.shape
    weights = offset.reshape(hk, -1, dk).swapaxes(-1, -2)
    result = query.swapaxes(1, 2) @ weights
    return result.swapaxes(1, 2).reshape(b, t, hv, dv)


def _offset_gdp(m, offset, x, mask, cache):
    import mlx.core as mx
    from mlx import nn
    from mlx_lm.models.gated_delta import gated_delta_kernel, normalize_qk

    if mask is not None or cache is None:
        raise ValueError("Expected an unpadded serving cache")
    b, t, _ = x.shape
    steps, hk, hv, dk, dv = m.m, m.hk, m.hv, m.dk, m.dv
    tail, state = cache[0], cache[1]
    keep = m.kernel_size - 1
    if tail is None:
        tail = mx.zeros((b, keep, m.conv_dim), x.dtype)
    mixed = mx.concatenate([m.v_proj(x), m.k_proj(x), m.q_proj(x)], -1)
    conv_in = mx.concatenate([tail, mixed], axis=1)
    cache[0] = mx.contiguous(conv_in[:, -keep:])
    conv = nn.silu(m.conv1d(conv_in))
    v, k, q = mx.split(conv, [steps * m.vd, steps * (m.vd + m.kd)], -1)
    v = v.reshape(b, t * steps, hv, dv)
    k = k.reshape(b, t * steps, hk, dk)
    q, k = normalize_qk(q.reshape(b, t, 1, hk, dk), k, inv_scale=dk**-0.5, eps=1e-6)
    # The kernel returns its readout in q.dtype. Promote the already scaled
    # query so the only BF16 rounding is *after* the FP32 offset addition.
    q = q.astype(mx.float32)
    zeros = mx.zeros((b, t, steps - 1, hk, dk), q.dtype)
    virtual = mx.concatenate([zeros, q], axis=2).reshape(k.shape)
    a = m.a_proj(x).astype(mx.float32)
    decay = mx.exp(-mx.exp(m.A_log.astype(mx.float32)) * nn.softplus(a + m.dt_bias))
    ones = mx.ones((b, t, steps - 1, hv), mx.float32)
    g = mx.concatenate([decay[:, :, None], ones], axis=2).reshape(b, t * steps, hv)
    beta = mx.sigmoid(m.b_proj(x)).reshape(b, t * steps, hv)
    if state is None:
        state = mx.zeros((b, hv, dv, dk), mx.float32)
    base, cache[1] = gated_delta_kernel(virtual, k, v, g, beta, state)
    cache.advance(t)

    # Only the last of the three virtual steps reads the updated state.
    out = base[:, steps - 1 :: steps] + read_offset(q[:, :, 0], offset)
    out = out.reshape(b, t, m.vd).astype(x.dtype)
    y = out.astype(mx.float32) * nn.silu(m.z_proj(x).astype(mx.float32))
    y = mx.fast.rms_norm(y.reshape(b, t, hk, -1), None, m.eps)
    return m.out_proj((y.reshape(b, t, m.vd) * m.norm.weight).astype(x.dtype))
