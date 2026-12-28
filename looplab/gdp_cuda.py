"""Optional first-order CUDA GDP for batch-one Dory training windows."""

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from .backbone import _GDP, _rms


@lru_cache(maxsize=None)
def _compile(device, name):
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(
            Path(__file__).with_name("gdp.cu").read_text(encoding="utf8"),
            name,
            nvcc_options=["--fmad=false", "--ftz=false"],
        )


def _launch(name, q, *args):
    with torch.cuda.device(q.device):
        _compile(q.device, name)(
            grid=(q.size(2), 8, q.size(0)),
            block=(32, 4, 1),
            args=[q, *args],
            stream=torch.cuda.current_stream(q.device),
        )


class _Recurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, decay, beta, initial, save):
        y = q.new_empty((*q.shape[:-1], 32))
        history = q.new_empty((*y.shape, 64)) if save else q.new_empty(0)
        ctx.has_initial = initial is not None
        _launch(
            "gdp_forward", q, k, v, decay, beta, initial if ctx.has_initial else q,
            y, history, q.size(1), int(save), int(ctx.has_initial),
        )
        if save:
            ctx.save_for_backward(q, k, v, decay, beta, history)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        q, k, v, decay, beta, history = ctx.saved_tensors
        dy = dy.resolve_neg().contiguous()
        carry = q.new_zeros((q.size(2), 32, 64))
        grads = [torch.empty_like(x) for x in (q, k, v, decay, beta)]
        dq, dk, dv, ddecay, dbeta = grads
        # Bound unreduced derivatives to 384 MiB at 96 heads. Only the
        # recurrent adjoint crosses chunks. Each time slice is contiguous
        # because training requires batch one.
        for end in range(q.size(1), 0, -64):
            start = max(0, end - 64)
            s = (slice(None), slice(start, end))
            query = torch.empty_like(history[s])
            write = q.new_empty((*v[s].shape, 64))
            read = torch.empty_like(write)
            retention = torch.empty_like(query)
            rate = torch.empty_like(v[s])
            _launch(
                "gdp_backward", q[s], k[s], v[s], decay[s], beta[s], history[s],
                dy[s], query, write, read, dv[s], retention, rate, carry, end - start,
            )
            # Reduce the key terms independently, in the reference order.
            dq[s] = query.sum(-2)
            dk[s] = write.sum(-2) + read.sum(-2)
            # At small head counts ATen changes its tree with outer size.
            ddecay[s] = retention.sum((-2, -1)) if q.size(2) == 96 else torch.stack(
                [x.sum((-2, -1)) for x in retention.unbind(1)], 1
            )
            dbeta[s] = rate.sum(-1, keepdim=True)
            del query, write, read, retention, rate
        return *grads, carry if ctx.has_initial else None, None


def recurrence(q, k, v, decay, beta, initial=None):
    """Use already scaled, expanded queries/keys and already exponentiated decay."""
    if q.ndim != 4 or not q.is_cuda:
        raise ValueError("Expected CUDA queries [batch, time, heads, 64]")
    b, t, h, _ = q.shape
    inputs = (q, k, v, decay, beta)
    shapes = ((b, t, h, 64), (b, t, 3, h, 64), (b, t, 3, h, 32),
              (b, t, h), (b, t, 3, h, 1))
    if initial is not None:
        inputs += (initial,)
        shapes += ((h, 32, 64),)
    if not (1 <= b <= 8 and 1 <= t <= 1024 and 1 <= h <= 96) or any(
        x.shape != shape or x.device != q.device or x.dtype != torch.float32
        or x.layout != torch.strided for x, shape in zip(inputs, shapes, strict=True)
    ):
        raise ValueError("Expected FP32 Dory GDP inputs, batch <= 8 and length <= 1024")
    save = torch.is_grad_enabled() and any(x.requires_grad for x in inputs)
    if save and b != 1:
        raise ValueError("GDP gradients require batch one")
    tensors = [x.resolve_neg().contiguous() for x in inputs]
    if initial is None:
        tensors.append(None)
    return _Recurrence.apply(*tensors, save)


class _CudaGDP(torch.nn.Module):
    """Keep the reference module and its parameters intact for comparisons."""

    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, x, initial=None):
        # Mirror the pre/post operations in backbone._GDP.forward. That source
        # file is hashed by existing training, QA and resume checkpoints.
        m = self.original
        batch, length, _ = x.shape
        hk, hv, dk, dv = m.hk, m.hv, m.dk, m.dv
        mixed = torch.cat((m.v_proj(x), m.k_proj(x), m.q_proj(x)), -1)
        causal = F.pad(mixed.transpose(1, 2), (3, 0))
        conv = F.silu(m.conv1d(causal).transpose(1, 2))
        v, k, q = conv.split((3 * hv * dv, 3 * hk * dk, hk * dk), -1)
        v = v.reshape(batch, length, 3, hv, dv).float()
        k = k.reshape(batch, length, 3, hk, dk)
        q = q.reshape(batch, length, hk, dk)
        k = _rms(k.float(), 1e-6 / dk).to(x.dtype) * (dk**-0.5)
        q = _rms(q.float(), 1e-6 / dk).to(x.dtype) / dk
        k = k.repeat_interleave(hv // hk, -2).float()
        q = q.repeat_interleave(hv // hk, -2).float()
        interval = F.softplus(m.a_proj(x).float() + m.dt_bias)
        decay = torch.exp(-m.A_log.float().exp() * interval)
        beta = m.b_proj(x).sigmoid().reshape(batch, length, 3, hv, 1).float()
        out = recurrence(q, k, v, decay, beta, initial).flatten(2).to(x.dtype)
        gated = out.float() * F.silu(m.z_proj(x).float())
        grouped = _rms(gated.reshape(batch, length, hk, -1))
        return m.out_proj((grouped.flatten(2) * m.norm.weight).to(x.dtype))


@contextmanager
def fused(model):
    """Keep this context active through checkpoint recomputation and backward."""
    sites = [(b, b.mixer) for b in model.layers if isinstance(b.mixer, _GDP)]
    if not sites or any((m.dk, m.dv) != (64, 32) for _, m in sites):
        raise ValueError("Expected an unmodified Dory model with 64 x 32 GDP heads")
    try:
        for block, original in sites:
            block.mixer = _CudaGDP(original)
        yield model
    finally:
        for block, original in sites:
            block.mixer = original
