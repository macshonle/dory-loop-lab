"""Frozen A4 sampling with a fixed per-item stream of independent uniforms."""

from dataclasses import dataclass
import time

import torch

from . import qwen_decode as dec
from .qwen_ptc import EOS


@dataclass(frozen=True)
class Preset:
    temperature: float
    presence_penalty: float
    top_k: int = 20
    top_p: float = 0.95
    min_p: float = 0.0
    repetition_penalty: float = 1.0


PRESETS = {"general": Preset(1.0, 1.5), "coding": Preset(0.6, 0.0)}
LIMIT = 32768
SEED = 421


def uniforms():
    # Allocate the whole table once. Ending a row early, resuming or changing
    # batch size cannot shift any other row's draw. Both arms use this table.
    return torch.rand(40, LIMIT, generator=torch.Generator().manual_seed(SEED))


class Sampler:
    def __init__(self, scores, preset):
        if (preset.min_p != 0 or preset.repetition_penalty != 1
                or not 0 < preset.top_p <= 1 or preset.temperature <= 0
                or not 1 <= preset.top_k <= scores.size(1)):
            raise ValueError("Invalid or unsupported sampling settings")
        self.p = preset
        self.penalties = torch.zeros_like(scores, dtype=torch.float32)
        rank = torch.arange(preset.top_k, device=scores.device)
        self.lower = rank[:, None] >= rank[None, :]

    def draw(self, scores, u):
        """Penalize generated IDs once, then temperature, top-k and nucleus."""
        p = self.p
        values, choices = (scores.float() - self.penalties).topk(p.top_k)
        prob = (values / p.temperature).softmax(-1)
        # Parallel sums over just 20 entries avoid nondeterministic CUDA cumsum.
        cdf = (prob[:, None, :] * self.lower).sum(-1)
        last = (cdf < p.top_p).sum(-1, keepdim=True).clamp_max(p.top_k - 1)
        threshold = u.reshape(-1, 1) * cdf.gather(1, last)
        rank = torch.minimum((cdf <= threshold).sum(-1, keepdim=True), last)
        ids = choices.gather(1, rank)
        self.penalties.scatter_(1, ids, p.presence_penalty)
        return ids.squeeze(1)


class _Cache(dec.Cache):
    """Allocate full GPU KV once. Restrict attention to a growing prefix."""

    def __init__(self, seq, limit, device):
        super().__init__(seq, limit, device, long_decode=True)
        self.window = min(self.cap, max(2048, self.width + 1))

    def attention(self, i, k, v):
        k, v = super().attention(i, k, v)
        return k[:, :, :self.window], v[:, :, :self.window]

    def begin(self):
        super().begin()
        if not self.prefill:
            self.mask = self.mask[..., :self.window]


@torch.inference_mode()
def sample(engine, seq, preset, draws, *, graph=True):
    """One draw per prompt. Use a new graph when the attention window grows."""
    if engine.edit is not None or draws.size(0) != len(seq):
        raise ValueError("Expected one stream per frozen prompt")
    limit = draws.size(1)
    device = engine.device
    engine.stream.wait_stream(torch.cuda.current_stream(device))
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.cuda.stream(engine.stream):
        c = _Cache(seq, limit, device)
        draws = draws.to(device)
        scores = dec.last(engine.net, None, dec.padded(seq, device), c.lengths, c)
        c.prefill = False
        finite = scores.isfinite().all()
        sampler = Sampler(scores, preset)
        ids = sampler.draw(scores, draws[:, 0])
        engine.stream.synchronize()
        prefill = time.perf_counter() - start

        def advance():
            scores.copy_(dec.last(engine.net, None, ids[:, None], None, c))
            finite.logical_and_(scores.isfinite().all())
            u = draws.index_select(1, c.cursor - c.width)
            ids.copy_(sampler.draw(scores, u))

        capture = None
        output = [[] for _ in seq]
        ended = {}
        for step in range(limit):
            for i, tok in enumerate(ids.tolist()):
                if i not in ended:
                    if tok in EOS:
                        ended[i] = step + 1
                    else:
                        output[i].append(tok)
            if len(ended) == len(seq) or step + 1 == limit:
                break
            if step + c.width >= c.window:
                capture = None
                c.window = min(2 * c.window, c.cap)
                advance()
            elif graph and step >= 2:
                if capture is None:
                    capture = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(capture, stream=engine.stream):
                        advance()
                capture.replay()
            else:
                advance()
            if step % 1024 == 0 and torch.cuda.max_memory_reserved(device) >= 14 * 2**30:
                raise MemoryError("A4 GPU reservation reached 14 GiB")
        if not finite.item():
            raise ValueError("Nonfinite logits")
    elapsed = time.perf_counter() - start
    return [
        dict(tokens=row, stop="eos" if i in ended else "cap",
             emitted=ended.get(i, limit), input=len(seq[i]))
        for i, row in enumerate(output)
    ], dict(wall_s=elapsed, prefill_s=prefill, steps=step + 1,
            peak_bytes=torch.cuda.max_memory_allocated(device),
            reserved_bytes=torch.cuda.max_memory_reserved(device))
