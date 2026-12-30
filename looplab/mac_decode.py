"""MLX lockstep decoding of up to four lanes with identical prompt tokens."""

import secrets

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache
from mlx_lm.sample_utils import apply_top_p
from tokenizers.decoders import DecodeStream

from .pointers import seed_s0


class _Sampler:
    """All sampling and text state travels with a lane, never its row number."""

    def __init__(self, request, tokenizer):
        self.request = request
        seed = request.seed if request.seed is not None else secrets.randbits(64)
        self.key = mx.random.key(seed % 2**64)
        self.seen = set()
        self.decoder = DecodeStream(skip_special_tokens=False)
        self.tokenizer = tokenizer
        self.end_think = tokenizer.token_to_id("</think>") if request.thinking else None

    def sample(self, logits):
        r = self.request
        if self.seen:
            logits = logits.astype(mx.float32)
            logits[:, mx.array(list(self.seen))] -= r.presence_penalty
        if r.temperature == 0 or r.top_p == 0:
            return mx.argmax(logits, axis=-1)
        scaled = logits.astype(mx.float32) / r.temperature
        if r.top_p < 1:
            logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
            scaled = apply_top_p(logp, r.top_p)
        self.key, draw = mx.random.split(self.key)
        return mx.random.categorical(scaled, axis=-1, key=draw)

    def text(self, token):
        if self.request.presence_penalty > 0:
            self.seen.add(token)
        if self.end_think is not None:
            if token == self.end_think:
                self.end_think = None
            return ""
        return self.decoder.step(self.tokenizer, token) or ""


def _select_rows(cache, rows):
    """Replicate row zero or compact survivors, preserving per-visit KV offsets.

    All rows start and advance together, so even a multi-row KVCache has one
    integer position. Gather the allocated capacity, including its spare tail.
    """
    indices = mx.array(rows)
    for slot in cache:
        if isinstance(slot, ArraysCache):
            slot.filter(indices)  # Both causal convolution and GDP state.
        else:
            slot.keys = slot.keys[indices]
            slot.values = slot.values[indices]
    mx.eval([c.state for c in cache])


def decode(engine, lanes, tokens, s0):
    net = engine.net
    net.set_loops(lanes[0].request.k)
    cache = net.make_cache()
    if s0 is not None:
        seed_s0(net, cache, s0, 1, broadcast_to=mx.broadcast_to)

    chunk = 512
    for i in range(0, len(tokens), chunk):
        if all(lane.disconnected() for lane in lanes):
            return
        hidden = net(mx.array([tokens[i : i + chunk]]), cache=cache)
        if i + chunk < len(tokens):
            mx.eval([c.state for c in cache])
    logits = engine.head(hidden[:, -1])
    del hidden
    active = [(lane, _Sampler(lane.request, engine.tok)) for lane in lanes]
    width = 1
    step = 0
    while active:
        # Sample the first token of every lane from the same B=1 projection.
        draws = [
            sampler.sample(logits if width == 1 else logits[i : i + 1])
            for i, (_, sampler) in enumerate(active)
        ]
        ids = mx.concatenate(draws).tolist()
        step += 1
        keep = []
        for i, ((lane, sampler), token) in enumerate(zip(active, ids, strict=True)):
            if lane.disconnected():
                continue
            if token in engine.eos:
                lane.emit(None)
            else:
                lane.emit(sampler.text(token))
                if step < lane.request.max_tokens:
                    keep.append(i)

        # A completion can trigger the client's early exit on another socket.
        keep = [i for i in keep if not active[i][0].disconnected()]
        if not keep:
            return
        if width != len(keep):
            _select_rows(cache, [0] * len(keep) if width == 1 else keep)
        width = len(keep)
        active = [active[i] for i in keep]
        inputs = mx.array([[ids[i]] for i in keep])
        logits = engine.head(net(inputs, cache=cache)[:, -1])
