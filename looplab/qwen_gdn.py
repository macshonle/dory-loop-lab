"""Serial FP32 GatedDeltaNet and a first-order CUDA implementation for Qwen3.5."""

from functools import lru_cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable


def reference(q, k, v, decay, beta, initial=None):
    """Ordinary PyTorch autograd, state indexed by value then key."""
    b, t, h, d = q.shape
    s = q.new_zeros((b, h, d, d)) if initial is None else initial.expand(b, -1, -1, -1)
    y = []
    for i in range(t):
        key = k[:, i, :, None, :]
        s = s * decay[:, i, :, None, None]
        r = v[:, i] - (s * key).sum(-1)
        s = s + key * (r * beta[:, i, :, None]).unsqueeze(-1)
        y.append((s * q[:, i, :, None, :]).sum(-1))
    return torch.stack(y, 1)


@lru_cache(maxsize=None)
def _kernel(device, name):
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(
            Path(__file__).with_suffix(".cu").read_text(encoding="utf8"), name,
            nvcc_options=["--fmad=false", "--ftz=false"],
        )


def _launch(name, q, *args):
    _kernel(q.device, name)(
        grid=(q.size(2), 32, q.size(0)), block=(32, 4, 1), args=[q, *args],
        stream=torch.cuda.current_stream(q.device),
    )


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, decay, beta, initial, save):
        y = torch.empty_like(q)
        history = q.new_empty((*q.shape, 128)) if save else q.new_empty(0)
        ctx.edit = initial is not None
        _launch("gdn_forward", q, k, v, decay, beta, initial if ctx.edit else q,
                y, history, q, q, q.size(1), int(save), int(ctx.edit))
        if save:
            ctx.save_for_backward(q, k, v, decay, beta, history)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        q, k, v, decay, beta, history = ctx.saved_tensors
        dy = dy.resolve_neg().contiguous()
        carry = q.new_zeros((q.size(2), 128, 128))
        dq, dk, dv, dg, db = [torch.empty_like(a) for a in (q, k, v, decay, beta)]
        # Limit scratch to four 32-token state histories. Preserve autograd's
        # separate key reductions. Decay reduces a full matrix per time step.
        for end in range(q.size(1), 0, -32):
            start = max(end - 32, 0)
            sl = (slice(None), slice(start, end))
            query, write, read, fading = [torch.empty_like(history[sl]) for _ in range(4)]
            rate = torch.empty_like(v[sl])
            _launch("gdn_backward", q[sl], k[sl], v[sl], decay[sl], beta[sl],
                    history[sl], dy[sl], query, write, read, dv[sl], fading, rate,
                    carry, end - start)
            dq[sl] = query.sum(-2)
            dk[sl] = write.sum(-2) + read.sum(-2)
            dg[sl] = torch.stack([a.sum((-2, -1)) for a in fading.unbind(1)], 1)
            db[sl] = rate.sum(-1)
            del query, write, read, fading, rate
        return dq, dk, dv, dg, db, carry if ctx.edit else None, None


def scan(q, k, v, decay, beta, initial=None, *, cache=None, lengths=None):
    if q.ndim != 4 or not q.is_cuda:
        raise ValueError("Expected CUDA [batch, time, heads, 128]")
    b, t, h, d = q.shape
    args = [q, k, v, decay, beta]
    shapes = [q.shape] * 3 + [q.shape[:-1]] * 2
    if initial is not None:
        args.append(initial)
        shapes.append((h, d, d))
    if not (1 <= b <= 8 and 1 <= t <= 4096 and 1 <= h <= 32 and d == 128) or any(
        x.shape != s or x.dtype != torch.float32 or x.device != q.device
        or x.layout != torch.strided for x, s in zip(args, shapes, strict=True)
    ):
        raise ValueError("Invalid FP32 Qwen scan inputs")
    grad = torch.is_grad_enabled() and any(x.requires_grad for x in args)
    if grad and (b != 1 or t > 1024):
        raise ValueError("Training requires batch one and at most 1024 inputs")
    xs = [x.resolve_neg().contiguous() for x in args]
    if cache is None:
        if lengths is not None:
            raise ValueError("Lengths are only supported in cached prefill")
        return _Scan.apply(*xs[:5], xs[5] if initial is not None else None, grad)
    if (grad or cache.shape != (b, h, d, d) or cache.device != q.device
            or cache.dtype != torch.float32 or not cache.is_contiguous()):
        raise ValueError("Expected a contiguous FP32 inference state per sequence")
    if lengths is not None:
        if (lengths.dtype != torch.int32 or lengths.device != q.device
                or lengths.shape != (b,) or not lengths.is_contiguous()):
            raise ValueError("Expected int32 cache lengths")
        if initial is not None:
            cache.copy_(initial)
    elif t != 1:
        raise ValueError("Advance the cache one token at a time")
    y = torch.zeros_like(xs[0])
    _launch("gdn_forward", *xs[:5], q, y, q, cache,
            lengths if lengths is not None else q, t, 0, 2 if lengths is not None else 3)
    return y
