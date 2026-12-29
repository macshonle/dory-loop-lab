"""Batched BF16 greedy decoding for the fixed Dory PTC panels on CUDA.

One fresh cache per call. A slot belongs to a visit, not a physical layer.
Keep full-prompt arithmetic on prefill and advance each cache by one token
per replay. Padding never enters a row's GDP or visible KV state.
"""

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import _Attention, _GDP, _rms
from .pointers import eos_ids


@lru_cache(maxsize=None)
def _kernel(device):
    with torch.cuda.device(device):
        source = "\n".join(Path(__file__).with_name(f).read_text(encoding="utf8")
                           for f in ("gdp.cu", "ptc_decode.cu"))
        return torch.cuda._compile_kernel(
            source, "gdp_cached", nvcc_options=["--fmad=false", "--ftz=false"]
        )


class _Cache:
    def __init__(self, lengths, capacity, device):
        self.batch, self.width = len(lengths), max(lengths)
        self.capacity = capacity
        self.lengths = torch.tensor(lengths, device=device, dtype=torch.int32)
        self.columns = torch.arange(capacity, device=device)
        self.prompts = self.columns < self.lengths[:, None]
        self.cursor = torch.tensor([self.width], device=device)
        self.slots = {}
        self.prefill = True

    def begin(self, rows=slice(None)):
        self.visit = 0
        self.rows = rows
        self.lens = self.lengths[rows]
        if not self.prefill:
            # Generated tokens start at the same column for every row. Hide
            # both the intervening padding and the unwritten cache tail.
            generated = (self.columns >= self.width) & (self.columns <= self.cursor)
            self.mask = (self.prompts | generated)[:, None, None, :]

    def slot(self, x, *specs):
        i = self.visit
        self.visit += 1
        if i not in self.slots:
            self.slots[i] = tuple(
                torch.zeros((self.batch, *shape), device=x.device, dtype=dtype)
                for dtype, shape in specs
            )
        return (a[self.rows] for a in self.slots[i])


class _CachedGDP(nn.Module):
    def __init__(self, original, cache, offset=None):
        super().__init__()
        self.original, self.cache = original, cache
        self.offset = offset

    def forward(self, x, initial=None):
        m, c = self.original, self.cache
        b, t, _ = x.shape
        hk, hv, dk, dv = m.hk, m.hv, m.dk, m.dv
        mixed = torch.cat((m.v_proj(x), m.k_proj(x), m.q_proj(x)), -1)
        state, tail = c.slot(x, (torch.float32, (hv, dv, dk)), (x.dtype, (3, mixed.size(2))))
        if c.prefill and initial is not None:
            state.copy_(initial)
        causal = torch.cat((tail, mixed), 1)
        if c.prefill:
            idx = c.lens[:, None].long() + torch.arange(3, device=x.device)
            tail.copy_(causal[torch.arange(b, device=x.device)[:, None], idx])
        else:
            tail.copy_(causal[:, -3:])
        conv = F.silu(m.conv1d(causal.transpose(1, 2)).transpose(1, 2))
        v, k, q = conv.split((3 * hv * dv, 3 * hk * dk, hk * dk), -1)
        v = v.reshape(b, t, 3, hv, dv).float()
        k = _rms(k.reshape(b, t, 3, hk, dk).float(), 1e-6 / dk).to(x.dtype) * (dk**-0.5)
        q = _rms(q.reshape(b, t, hk, dk).float(), 1e-6 / dk).to(x.dtype) / dk
        k = k.repeat_interleave(hv // hk, -2).float()
        q = q.repeat_interleave(hv // hk, -2).float()
        interval = F.softplus(m.a_proj(x).float() + m.dt_bias)
        decay = torch.exp(-m.A_log.float().exp() * interval)
        beta = m.b_proj(x).sigmoid().reshape(b, t, 3, hv, 1).float()
        out = q.new_zeros((b, t, hv, dv))
        _kernel(x.device)(
            grid=(hv, 8, b), block=(32, 4, 1),
            args=[q.contiguous(), k.contiguous(), v.contiguous(), decay.contiguous(),
                  beta.contiguous(), state, out, c.lens, t],
            stream=torch.cuda.current_stream(x.device),
        )
        # Read only. Neither the live recurrent state nor the causal tail
        # contains the offset. The same physical site shares it across visits.
        if self.offset is not None:
            out = out + torch.einsum("bthk,hvk->bthv", q, self.offset)
        gated = out.flatten(2).to(x.dtype).float() * F.silu(m.z_proj(x).float())
        grouped = _rms(gated.reshape(b, t, hk, -1))
        return m.out_proj((grouped.flatten(2) * m.norm.weight).to(x.dtype))


class _CachedAttention(nn.Module):
    def __init__(self, original, cache):
        super().__init__()
        self.original, self.cache = original, cache

    def forward(self, x, adapters=None):
        m, c = self.original, self.cache

        def apply(name, layer, inputs):
            base = layer(inputs)
            return base if adapters is None else base + adapters[name](inputs).to(base.dtype)

        def project(name, layer):
            return apply(name, layer, x).unflatten(-1, (-1, m.d)).transpose(1, 2)

        q, k, v = project("q", m.q_proj), project("k", m.k_proj), project("v", m.v_proj)
        spec = x.dtype, (k.size(1), c.capacity, m.d)
        keys, values = c.slot(x, spec, spec)
        if c.prefill:
            keys[:, :, :k.size(2)].copy_(k)
            values[:, :, :v.size(2)].copy_(v)
            y = F.scaled_dot_product_attention(
                q, k.repeat_interleave(m.groups, 1), v.repeat_interleave(m.groups, 1),
                is_causal=True,
            ).transpose(1, 2).flatten(2)
        else:
            keys.index_copy_(2, c.cursor, k)
            values.index_copy_(2, c.cursor, v)
            # With one query position the GQA groups can occupy the query
            # dimension. All groups share the same key mask.
            grouped = q.reshape(x.size(0), k.size(1), m.groups, m.d)
            y = F.scaled_dot_product_attention(grouped, keys, values, attn_mask=c.mask)
            y = y.reshape(x.size(0), 1, -1)
        return apply("o", m.o_proj, y)


@contextmanager
def _cached(net, cache, offsets=None):
    if offsets and set(offsets) != {
        str(b.site) for b in net.layers if b.kind == "D" and 15 <= b.site <= 38
    }:
        raise ValueError("Expected an offset per recurrent GDP site")
    saved = []
    try:
        for block in net.layers:
            m = block.mixer
            if block.kind in ("D", "A") and not isinstance(m, (_GDP, _Attention)):
                raise ValueError("Cache requires unwrapped Dory mixers")
            if isinstance(m, (_GDP, _Attention)):
                saved.append((block, m))
                if isinstance(m, _GDP):
                    key = str(block.site)
                    offset = offsets[key] if offsets and key in offsets else None
                    block.mixer = _CachedGDP(m, cache, offset)
                else:
                    block.mixer = _CachedAttention(m, cache)
        yield
    finally:
        for block, m in saved:
            block.mixer = m


class CudaGreedy:
    def __init__(self, model, tokenizer, update=None, *, graph=True, micro=4):
        self.net, self.tok, self.update = model, tokenizer, update
        self.device = model.lm_head.weight.device
        if self.device.type != "cuda" or model.lm_head.weight.dtype != torch.bfloat16:
            raise ValueError("A CUDA BF16 model is required")
        if any((m.dk, m.dv) != (64, 32) for m in model.modules() if isinstance(m, _GDP)):
            raise ValueError("Expected Dory's 64 by 32 GDP heads")
        if update is not None and update.mode not in ("s0", "static"):
            raise ValueError("PTC decoding supports only static and S0 updates")
        if micro < 1:
            raise ValueError("Expected a positive prefill batch")
        self.eos = eos_ids(tokenizer)
        self.graph, self.micro = graph, micro
        self.stream = torch.cuda.Stream(device=self.device)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def _logits(self, cache, k, ids, rows=slice(None)):
        cache.begin(rows)
        if self.update is not None:
            self.update.reset()
        h = self.net(ids, passes=k, intervention=self.update, hidden=True)
        if cache.prefill:
            last = h[torch.arange(len(ids), device=ids.device), cache.lens.long() - 1]
        else:
            last = h[:, 0]
            cache.cursor.add_(1)
        return self.net.lm_head(last)

    def _prefill(self, cache, k, seq):
        parts = []
        for i in range(0, len(seq), self.micro):
            rows = slice(i, i + self.micro)
            width = max(map(len, seq[rows]))
            ids = torch.tensor([r + [0] * (width - len(r)) for r in seq[rows]], device=self.device)
            parts.append(self._logits(cache, k, ids, rows))
        cache.prefill = False
        return torch.cat(parts)

    @torch.inference_mode()
    def decode(self, k, seq, limit):
        if k not in (1, 2, 4) or not seq or not all(seq) or limit <= 0:
            raise ValueError("Expected K1/K2/K4, nonempty prompts and a positive cap")
        if len(seq) > 16 or max(map(len, seq)) + limit > 4096:
            raise ValueError("Batch or cache exceeds the tested PTC panel envelope")
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        start = time.perf_counter()
        with torch.cuda.stream(self.stream):
            cache = _Cache(list(map(len, seq)), max(map(len, seq)) + limit, self.device)
            with _cached(self.net, cache, getattr(self.update, "offsets", None)):
                first = self._prefill(cache, k, seq)
                finite = first.isfinite().all()
                ids = first.argmax(-1)
                self.stream.synchronize()
                pref = time.perf_counter() - start

                def advance():
                    scores = self._logits(cache, k, ids[:, None])
                    finite.logical_and_(scores.isfinite().all())
                    ids.copy_(scores.argmax(-1))

                out = [[] for _ in seq]
                ended = {}
                graph = None
                for step in range(limit):
                    for i, token in enumerate(ids.tolist()):
                        if i in ended:
                            continue
                        if token in self.eos:
                            ended[i] = step + 1
                        else:
                            out[i].append(token)
                    if len(ended) == len(seq) or step + 1 == limit:
                        break
                    if self.graph and step >= 2:
                        if graph is None:
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph, stream=self.stream):
                                advance()
                        graph.replay()
                    else:
                        advance()
                if not finite.item():
                    raise FloatingPointError("Nonfinite CUDA generation logits")
        elapsed = time.perf_counter() - start
        # As in the MLX journals, peak_bytes is the process high-water mark.
        return [
            dict(text=self.tok.decode(row, skip_special_tokens=False), tokens=row,
                 stop="eos" if i in ended else "cap", emitted=ended.get(i, limit))
            for i, row in enumerate(out)
        ], dict(shared_prefix=0, prefill_s=pref, wall_s=elapsed, steps=step + 1,
                peak_bytes=torch.cuda.max_memory_allocated(self.device))
