"""Differentiable Dory GDP prefill with an optional learned initial state.

For the Mac experiments only. Each sequence and each physical visit starts
with a fresh state. There is no streaming continuation or left padding.
The projection and grouping layout follows NetProjects' Dory 2.0 MLX port
(see THIRD_PARTY_NOTICES.md). The checkpointed Metal reverse pass includes
the derivative with respect to the incoming FP32 state as well as q/k/v,
decay and beta.
"""

import os
from functools import cache

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_ops, normalize_qk

# A SIMD group owns a row of the FP32 state matrix. Eight rows reduce their
# contributions to Q and K together, then MLX reduces across value groups.
_ROWS = 8
_CHUNK = 9
_INDEX = r"""
    constexpr int W = DK / 32;
    int n = thread_position_in_grid.z;
    int b = n / HV, hv = n % HV, hk = hv / (HV / HK);
    int row = thread_position_in_grid.y;
    int lane = thread_position_in_grid.x;
    int col = lane * W;
    int blocks = (T + C - 1) / C;
    int offset = ((n * DV + row) * blocks) * DK + col;
    int state_offset = (n * DV + row) * DK + col;
    float s[W];
"""

# s' = g s + beta (v - <g s,k>) k. Save only one incoming state per chunk.
_STEP = r"""
    int vi = ((b * T + t) * HV + hv);
    int ki = ((b * T + t) * HK + hk) * DK + col;
    float decay = float(g[vi]);
    float prediction = 0;
    for (int j = 0; j < W; ++j) {
        s[j] *= decay;
        prediction += s[j] * float(k[ki+j]);
    }
    float error = float(v[vi * DV + row]) - simd_sum(prediction);
    float delta = error * float(beta[vi]);
    for (int j = 0; j < W; ++j)
        s[j] += delta * float(k[ki+j]);
"""
_SAVE = (
    _INDEX
    + r"""
    for (int j = 0; j < W; ++j) s[j] = initial[state_offset + j];
    for (int t = 0; t < T; ++t) {
        if (t % C == 0)
            for (int j = 0; j < W; ++j)
                snapshots[offset + (t / C) * DK + j] = s[j];
"""
    + _STEP
    + "}"
)

# Recompute each short chunk in registers. Reverse the readout, rank-one
# update, prediction and decay in that order. No division by decay or beta.
_BACK = (
    _INDEX
    + r"""
    int local_row = thread_position_in_threadgroup.y;
    threadgroup float2 shared_qk[R * DK];
    float carry[W], prev[C][W], errors[C];
    for (int j = 0; j < W; ++j) carry[j] = 0;
    for (int block = blocks - 1; block >= 0; --block) {
        int start = block * C;
        int count = min(int(C), int(T) - start);
        for (int j = 0; j < W; ++j)
            s[j] = snapshots[offset + block * DK + j];
        for (int r = 0; r < count; ++r) {
            int t = start + r;
            for (int j = 0; j < W; ++j) prev[r][j] = s[j];
"""
    + _STEP
    + r"""
            errors[r] = error;
        }
        for (int r = count - 1; r >= 0; --r) {
            int t = start + r;
            int vi = (b * T + t) * HV + hv;
            int ki = ((b * T + t) * HK + hk) * DK + col;
            float decay = float(g[vi]), rate = float(beta[vi]);
            float upstream = float(dy[vi * DV + row]);
            float ddelta = 0;
            for (int j = 0; j < W; ++j) {
                carry[j] += upstream * float(q[ki+j]);
                ddelta += carry[j] * float(k[ki+j]);
            }
            ddelta = simd_sum(ddelta);
            float dvalue = ddelta * rate;
            float ddecay = 0;
            for (int j = 0; j < W; ++j) {
                float old = prev[r][j];
                float dq = upstream * s[j];
                float dk = (rate * errors[r]) * carry[j] - dvalue * (decay * old);
                shared_qk[local_row * DK + col + j] = float2(dq, dk);
                float db = carry[j] - dvalue * float(k[ki+j]);
                ddecay += db * old;
                carry[j] = db * decay;
                s[j] = old;
            }
            ddecay = simd_sum(ddecay);
            if (lane == 0) {
                int i = vi * DV + row;
                dv[i] = dvalue;
                dgdb[2*i] = ddecay;
                dgdb[2*i+1] = ddelta * errors[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = local_row*32 + lane; j < DK; j += R*32) {
                float2 value = 0;
                for (int u = 0; u < R; ++u) value += shared_qk[u*DK+j];
                int i = ((vi * (DV/R) + row/R) * DK + j) * 2;
                dqdk[i] = value.x;
                dqdk[i+1] = value.y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // At the first chunk boundary carry is dL/dS0. This SIMD lane owns
    // its own state coordinates. MLX sums gradients across batch broadcasts.
    for (int j = 0; j < W; ++j)
        dinitial[state_offset + j] = carry[j];
"""
)


@cache
def _kernels():
    save = mx.fast.metal_kernel(
        name="dory_s0_checkpoints",
        input_names=["k", "v", "g", "beta", "initial", "T"],
        output_names=["snapshots"],
        source=_SAVE,
    )
    back = mx.fast.metal_kernel(
        name="dory_s0_reverse",
        input_names=["q", "k", "v", "g", "beta", "T", "snapshots", "dy"],
        output_names=["dqdk", "dv", "dgdb", "dinitial"],
        source=_BACK,
    )
    return save, back


@mx.custom_function
def _metal(q, k, v, g, beta, initial):
    return gated_delta_kernel(q, k, v, g, beta, initial)[0]


@_metal.vjp
def _reverse(primals, dy, output):
    q, k, v, g, beta, initial = primals
    b, t, hk, dk = q.shape
    hv, dv = v.shape[2:]
    save, back = _kernels()
    dispatch = {
        "grid": (32, dv, b * hv),
        "threadgroup": (32, _ROWS, 1),
        "template": [
            ("DK", dk),
            ("DV", dv),
            ("HK", hk),
            ("HV", hv),
            ("C", _CHUNK),
            ("R", _ROWS),
        ],
    }
    checkpoints = save(
        inputs=[k, v, g, beta, initial, t],
        output_shapes=[(b, hv, dv, (t + _CHUNK - 1) // _CHUNK, dk)],
        output_dtypes=[mx.float32],
        **dispatch,
    )[0]
    qk, val, gb, grad_initial = back(
        inputs=[q, k, v, g, beta, t, checkpoints, dy],
        output_shapes=[
            (b, t, hv, dv // _ROWS, dk, 2),
            v.shape,
            (*v.shape, 2),
            initial.shape,
        ],
        output_dtypes=[mx.float32] * 4,
        **dispatch,
    )
    qk = qk.reshape(b, t, hk, -1, dk, 2).sum(axis=3)
    gb = gb.sum(axis=3)
    return (
        qk[..., 0].astype(q.dtype),
        qk[..., 1].astype(k.dtype),
        val.astype(v.dtype),
        gb[..., 0].astype(g.dtype),
        gb[..., 1].astype(beta.dtype),
        grad_initial,
    )


def gdp(q, k, v, g, beta, initial):
    """Return [B,T,Hv,Dv] using the native forward with a bounded-memory VJP."""
    if (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and q.shape[-1] == 64
        and v.shape[-1] % _ROWS == 0
        and g.ndim == 3
        and os.getenv("EARLY_DELTA_REFERENCE") != "1"
    ):
        return _metal(q, k, v, g, beta, initial)
    return gated_delta_ops(q, k, v, g, beta, initial)[0]


def delta(mixer, x, initial=None, training=True):
    """Return the projected GDP branch for one visit, before its residual gate.

    Pass initial as [value heads, value width, key width], FP32. Batch
    expansion is differentiable so each example contributes to the same
    parameter. Leave the backbone in eval mode. With training=False, use
    the mixer's own prefill with an isolated state and fresh convolution.
    """
    b, t, _ = x.shape
    steps, hk, hv, dk, dv = mixer.m, mixer.hk, mixer.hv, mixer.dk, mixer.dv
    if initial is None:
        if not training:
            return mixer(x)
        state = mx.zeros((b, hv, dv, dk), dtype=mx.float32)
    else:
        if initial.shape != (hv, dv, dk) or initial.dtype != mx.float32:
            raise ValueError(f"Expected initial state [{hv}, {dv}, {dk}] in FP32")
        state = mx.broadcast_to(initial, (b, hv, dv, dk))
        if not training:
            cache = ArraysCache(size=2)
            cache[1] = state
            return mixer(x, cache=cache)

    zero = mx.zeros((b, mixer.kernel_size - 1, mixer.conv_dim), dtype=x.dtype)
    mixed = mx.concatenate([mixer.v_proj(x), mixer.k_proj(x), mixer.q_proj(x)], -1)
    conv = nn.silu(mixer.conv1d(mx.concatenate((zero, mixed), axis=1)))
    v, k, q = mx.split(conv, [steps * mixer.vd, steps * (mixer.vd + mixer.kd)], -1)
    v = v.reshape(b, t * steps, hv, dv)
    k = k.reshape(b, t * steps, hk, dk)
    q = q.reshape(b, t, 1, hk, dk)
    q, k = normalize_qk(q, k, inv_scale=dk**-0.5, eps=1e-6)
    q = mx.concatenate([mx.zeros((b, t, steps - 1, hk, dk), q.dtype), q], axis=2)
    a = mixer.a_proj(x).astype(mx.float32)
    decay = mx.exp(
        -mx.exp(mixer.A_log.astype(mx.float32)) * nn.softplus(a + mixer.dt_bias)
    )
    keep = mx.ones((b, t, steps - 1, hv), mx.float32)
    decay = mx.concatenate([decay[:, :, None], keep], axis=2)
    beta = mx.sigmoid(mixer.b_proj(x)).reshape(b, t * steps, hv)
    v = gdp(q.reshape(k.shape), k, v, decay.reshape(beta.shape), beta, state)
    v = v.reshape(b, t, steps, hv * dv)[:, :, -1]
    y = v.astype(mx.float32) * nn.silu(mixer.z_proj(x).astype(mx.float32))
    y = mx.fast.rms_norm(y.reshape(b, t, hk, -1), None, mixer.eps)
    y = (y.reshape(b, t, -1) * mixer.norm.weight).astype(x.dtype)
    return mixer.out_proj(y)
