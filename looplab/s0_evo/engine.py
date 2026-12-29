"""Frozen Dory K4. Inject once per independent GDP visit, before the first token."""

from pathlib import Path

import numpy as np

from ..pointers import S0_SITES
from ..ptc.greedy import Greedy, exclusive

MODEL = Path("../dory2/bf16")
LOCK = Path("../atlas/.metal.lock")
SHAPE = (len(S0_SITES), 96, 32, 64)


def chat(text):
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think>"


def visits(net):
    """The MLX plan uses zero-based layer and visit indices."""
    a = net.args
    if a.n_recurrent_loops != 4 or a.recurrent_kv_cache_mode != "per_loop":
        raise ValueError("Requires four independent visits")
    plan, _ = net._cache_plan()
    found = tuple(
        i + 1
        for i in range(a.n_input_layers, a.n_input_layers + a.n_recurrent_layers)
        if a.layer_types[i] == "linear_attention"
    )
    if found != S0_SITES:
        raise ValueError("Wrong GDP layout")
    slots = [[plan[p - 1, k] for k in range(4)] for p in found]
    if len({slot for group in slots for slot in group}) != 44:
        raise ValueError("Shared cache would confound visits")
    return slots


def install(cache, slots, states):
    """Install only the recurrent matrix. Leave convolution and KV state empty."""
    if len(states) != len(slots):
        raise ValueError("Missing layer state")
    for group, value in zip(slots, states, strict=True):
        for pos in group:
            if cache[pos][1] is not None:
                raise ValueError("Never overwrite an ongoing sequence")
            cache[pos][1] = value


def final_visit(cache, slots):
    return [cache[g[-1]][1] for g in slots]


def locked():
    return exclusive(LOCK)


class Engine(Greedy):
    def __init__(self):
        import mlx.core as mx

        super().__init__(MODEL)
        self.net.set_loops(4)
        self.net._vectors(4)
        self.slots = visits(self.net)
        if self.net.model.embed_tokens.weight.dtype != mx.bfloat16:
            raise ValueError("Requires pinned BF16 weights")
        self.nll_cache = {}
        mx.set_cache_limit(128 * 1024**2)

    def start(self, seq, states=None):
        import mlx.core as mx
        from mlx_lm.models.cache import ArraysCache, BatchKVCache

        n = len(seq)
        lens = [len(t) for t in seq]
        w = max(lens)
        if min(lens) < 1:
            raise ValueError("No empty prompts")
        cache = self.net.make_cache()
        if n > 1:
            for i, c in enumerate(cache):
                if isinstance(c, ArraysCache):
                    if min(lens) != w:
                        c.prepare(lengths=lens)
                else:
                    slot = BatchKVCache([0] * n)
                    slot.step = 96
                    slot.prepare(right_padding=[w - l for l in lens])
                    cache[i] = slot
        if states is not None:
            if (
                states.shape[1:] != SHAPE
                or n % len(states)
                or states.dtype != np.float32
            ):
                raise ValueError("Wrong GDP matrix batch")
            values = [
                mx.contiguous(
                    mx.repeat(
                        mx.array(np.ascontiguousarray(states[:, i])),
                        n // len(states),
                        axis=0,
                    )
                )
                for i in range(len(self.slots))
            ]
            install(cache, self.slots, values)
        ids = mx.array([x + [0] * (w - len(x)) for x in seq])
        h = self.net(ids, cache=cache)
        logits = self.head(h[mx.arange(n), mx.array(lens) - 1])
        for slot in cache:
            if hasattr(slot, "finalize"):
                slot.finalize()
        mx.eval(logits, [c.state for c in cache])
        return logits, cache

    def snapshots(self, texts):
        import mlx.core as mx

        rows = []
        for s in texts:
            _, cache = self.start([self.encode(chat(s))])
            a = np.asarray(
                mx.stack(final_visit(cache, self.slots))[:, 0].astype(mx.float32)
            ).copy()
            if a.shape != SHAPE or not np.all(np.isfinite(a)):
                raise ValueError("Invalid basis matrix")
            rows.append(a)
            del cache
        return np.stack(rows)

    def generate(self, seq, states, limit):
        """One prompt set per candidate. Retain stop tokens for teacher forcing."""
        import mlx.core as mx

        prompts = seq * (len(states) if states is not None else 1)
        z, cache = self.start(prompts, states)
        logp = z.astype(mx.float32)
        logp = np.asarray(logp - mx.logsumexp(logp, axis=-1, keepdims=True)).copy()
        if not np.isfinite(logp).all():
            raise ValueError("Non-finite logits")
        output = [[] for _ in prompts]
        finished = set()
        for step in range(limit):
            y = mx.argmax(z, axis=-1)
            for i, t in enumerate(y.tolist()):
                if i not in finished:
                    output[i].append(t)
                    if t in self.eos:
                        finished.add(i)
            if len(finished) == len(prompts) or step + 1 == limit:
                break
            z = self.head(self.net(y[:, None], cache=cache)[:, -1])
        return logp, output

    def teacher(self, seqs):
        """Mean NLL over each completion only, under native S0=None and the same prompt."""
        import mlx.core as mx

        todo = list(
            dict.fromkeys(
                (tuple(p), tuple(y))
                for p, y in seqs
                if (tuple(p), tuple(y)) not in self.nll_cache
            )
        )
        for start in range(0, len(todo), 8):
            block = todo[start : start + 8]
            width = max(len(p) + len(y) - 1 for p, y in block)
            x = mx.array(
                [
                    list((p + y)[:-1]) + [0] * (width - len(p) - len(y) + 1)
                    for p, y in block
                ]
            )
            # Causal right padding cannot affect any scored position.
            h = self.net(x)
            mx.eval(h)
            idx = [
                i * width + len(p) - 1 + t
                for i, (p, y) in enumerate(block)
                for t in range(len(y))
            ]
            labels = [v for _, y in block for v in y]
            flat = h.reshape(-1, h.shape[-1])
            losses = []
            for j in range(0, len(idx), 128):
                targets = mx.array(labels[j : j + 128])
                z = self.head(flat[mx.array(idx[j : j + 128])]).astype(mx.float32)
                losses.extend(
                    (
                        mx.logsumexp(z, axis=-1) - z[mx.arange(len(targets)), targets]
                    ).tolist()
                )
            j = 0
            for key in block:
                t = len(key[1])
                self.nll_cache[key] = sum(losses[j : j + t]) / t
                j += t
        return [self.nll_cache[tuple(p), tuple(y)] for p, y in seqs]

    def evaluate(self, texts, states=None):
        seq = [self.encode(chat(t)) for t in texts]
        logp, ids = self.generate(seq, states, 64)
        nll = self.teacher(ziplist(seq, ids))
        scores = []
        for i in range(0, len(ids), len(texts)):
            cut = slice(i, i + len(texts))
            tokens = ids[cut]
            row = {
                "texts": [
                    self.tok.decode(
                        o[:-1] if o[-1] in self.eos else o, skip_special_tokens=False
                    )
                    for o in tokens
                ],
                "emitted": list(map(len, tokens)),
                "eos": [o[-1] in self.eos for o in tokens],
                "nll": nll[cut],
            }
            scores.append((row, np.exp(logp[cut])))
        return scores

    def xray(self, states, stems, hello):
        seq = [self.encode(t) for t in stems]
        logp, _ = self.generate(seq, states, 0)
        _, out = self.generate([self.encode(hello)], states, 48)
        return logp, self.tok.decode(out[0], skip_special_tokens=True)


def ziplist(seq, ids):
    return list(zip(seq * (len(ids) // len(seq)), ids, strict=True))
