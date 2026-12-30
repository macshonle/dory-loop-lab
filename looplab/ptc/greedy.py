"""Frozen, independently conditioned MLX greedy generation with a local journal."""

import hashlib
import json
import os
import time
from contextlib import contextmanager

from ..fetch import SPEC, digest, verify
from .sandbox import compact


def fingerprint(data):
    return hashlib.sha256(compact(data).encode()).hexdigest()


@contextmanager
def exclusive(path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def common(rows):
    """Leave one or more tokens for each row's last hidden state."""
    last = min(map(len, rows)) - 1
    if last < 0:
        raise ValueError("Empty prompt")
    for i in range(last):
        if any(r[i] != rows[0][i] for r in rows[1:]):
            return i
    return last


class Greedy:
    def __init__(self, model):
        import mlx.core as mx
        from mlx import nn
        from mlx_lm.utils import load_model
        from tokenizers import Tokenizer

        from ..pointers import MODEL_CODE, eos_ids

        verify(model)
        if digest(model / "dory2.py") != MODEL_CODE:
            raise ValueError("Wrong implementation")
        for key in ("DORY2_LOOPS", "DORY2_KV_CACHE"):
            os.environ.pop(key, None)
        self.tok = Tokenizer.from_file(str(model / "tokenizer.json"))
        self.eos = eos_ids(self.tok)
        mx.set_cache_limit(192 * 1024**2)
        self.net, _ = load_model(model, trust_remote_code=True)
        self.net.eval()
        self.head, self.net.lm_head = self.net.lm_head, nn.Identity()
        mx.eval(self.net.parameters(), self.head.parameters())

    def encode(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def prefill(self, k, seq, share=True):
        import mlx.core as mx
        from mlx_lm.models.cache import ArraysCache, BatchKVCache

        self.net.set_loops(k)
        cache = self.net.make_cache()
        b = len(seq)
        n = common(seq) if share and b > 1 else 0
        n = n if n >= 32 else 0
        if n:
            self.net(mx.array([seq[0][:n]]), cache=cache)
            mx.eval([c.state for c in cache])
        lens = [len(r) - n for r in seq]
        w = max(lens)
        pad = [w - l for l in lens]
        if b > 1:
            # Broadcast only identical prefix states within this K. GDP ignores
            # right padding. Finalize rolls KV padding left before decoding.
            batch = []
            for slot in cache:
                if isinstance(slot, ArraysCache):
                    c = ArraysCache(2)
                    if n:
                        for i in (0, 1):
                            c[i] = mx.broadcast_to(slot[i], (b, *slot[i].shape[1:]))
                    if max(pad):
                        c.prepare(lengths=lens)
                else:
                    c = BatchKVCache([0] * b)
                    if n:
                        keys, values = slot.keys[..., :n, :], slot.values[..., :n, :]
                        c.update_and_fetch(
                            *[
                                mx.broadcast_to(x, (b, *x.shape[1:]))
                                for x in (keys, values)
                            ]
                        )
                    c.prepare(right_padding=pad)
                batch.append(c)
            cache = batch
        x = mx.array([r[n:] + [0] * p for r, p in zip(seq, pad, strict=True)])
        # Bound intermediate GDP and FFN tensors even for long schemas.
        chunk = max(32, 1536 // b)
        # Consume all full chunks, then the shortest remaining prefix minus
        # one. Only the last chunk includes padding or a row's final token.
        while w > chunk:
            step = min(chunk, min(lens) - 1)
            if step <= 0:
                break
            self.net(x[:, :step], cache=cache)
            mx.eval([c.state for c in cache])
            x = x[:, step:]
            lens = [l - step for l in lens]
            w -= step
        h = self.net(x, cache=cache)
        last = h[mx.arange(b), mx.array(lens) - 1]
        for c in cache:
            if hasattr(c, "finalize"):
                c.finalize()
        logits = self.head(last)
        mx.eval(logits, [c.state for c in cache])
        return logits, cache, n

    def decode(self, k, seq, limit):
        import mlx.core as mx

        start = time.perf_counter()
        logits, cache, n = self.prefill(k, seq)
        ids = mx.argmax(logits, axis=-1)
        mx.eval(ids)
        pref = time.perf_counter() - start
        out = [[] for _ in seq]
        ended = {}
        for step in range(limit):
            values = ids.tolist()
            for i, v in enumerate(values):
                if i not in ended:
                    if v in self.eos:
                        ended[i] = step + 1
                    else:
                        out[i].append(v)
            if len(ended) == len(seq) or step + 1 == limit:
                break
            ids = mx.argmax(
                self.head(self.net(ids[:, None], cache=cache)[:, -1]), axis=-1
            )
            mx.eval(ids)
        elapsed = time.perf_counter() - start
        return [
            {
                "text": self.tok.decode(row, skip_special_tokens=False),
                "tokens": row,
                "stop": "eos" if i in ended else "cap",
                "emitted": ended.get(i, limit),
            }
            for i, row in enumerate(out)
        ], {
            "shared_prefix": n,
            "prefill_s": pref,
            "wall_s": elapsed,
            "steps": step + 1,
            "peak_bytes": mx.get_peak_memory(),
        }

    def parity(self):
        """Fabricated, non-evaluation strings for mixed-length cache validation."""
        import mlx.core as mx
        import numpy as np

        texts = [
            "Read this short entry. " * 10 + "What comes after " + s + "? Answer:"
            for s in ("9", "the first ten positive integers")
        ]
        seq = list(map(self.encode, texts))
        report = []
        for k in (2, 4):

            def pair(rows, k=k):
                z, c, _n = self.prefill(k, rows)
                nxt = mx.argmax(z, axis=-1)
                y = self.head(self.net(nxt[:, None], cache=c)[:, -1])
                return np.stack([np.asarray(a.astype(mx.float32)) for a in (z, y)])

            single = np.concatenate([pair([r]) for r in seq], axis=1)
            batch = pair(seq)
            agree = (batch.argmax(-1) == single.argmax(-1)).sum()
            report.append(
                {
                    "K": k,
                    "matched": int(agree),
                    "total": int(single.shape[0] * single.shape[1]),
                    "max_diff": float(np.abs(batch - single).max()),
                }
            )
        return report


def groups(prompts, batch):
    """Each identical public input is decoded once at a given K."""
    unique = {}
    for s in prompts:
        unique.setdefault(s, None)
    rows = sorted(unique, key=lambda s: (len(s), s))
    for i in range(0, len(rows), batch):
        yield rows[i : i + batch]


def generate(engine, folder, plan, manifest, *, batch):
    """plan entries are (group name,K,limit,list of strings). Resume whole batches."""
    folder.mkdir(parents=True, exist_ok=True)
    info = {
        **manifest,
        "model": SPEC["revision"],
        "greedy": digest(__file__),
        "batch": batch,
        "plan": fingerprint(plan),
    }
    path = folder / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != info:
        raise ValueError(
            "Input, code or configuration drift. Choose a fresh directory."
        )
    if not path.exists():
        path.write_text(compact(info) + "\n")
    seen = set()
    serial = 0
    for group, k, limit, strings in plan:
        pending = []
        for s in strings:
            if (k, limit, s) not in seen:
                pending.append(s)
                seen.add((k, limit, s))
        for rows in groups(pending, batch):
            serial += 1
            dst = folder / f"batch-{serial:04d}.json"
            if dst.exists():
                continue
            seq = list(map(engine.encode, rows))
            print(
                serial,
                group,
                k,
                len(rows),
                min(map(len, seq)),
                max(map(len, seq)),
                flush=True,
            )
            outputs, timing = engine.decode(k, seq, limit)
            data = {
                "group": group,
                "k": k,
                "limit": limit,
                "timing": timing,
                "rows": [
                    {"prompt": s, "n_in": len(tokens), **answer}
                    for s, tokens, answer in zip(rows, seq, outputs, strict=True)
                ],
            }
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(compact(data) + "\n")
            tmp.replace(dst)
            print(serial, timing, flush=True)
    (folder / "done.json").write_text(
        compact({"count": serial, "manifest": digest(path)}) + "\n"
    )


def read(folder, plan):
    info = json.loads((folder / "manifest.json").read_text())
    done = json.loads((folder / "done.json").read_text())
    if done["manifest"] != digest(folder / "manifest.json") or info[
        "plan"
    ] != fingerprint(plan):
        raise ValueError("Wrong plan")
    results = {}
    for i in range(1, done["count"] + 1):
        block = json.loads((folder / f"batch-{i:04d}.json").read_text())
        for row in block["rows"]:
            key = block["k"], block["limit"], row["prompt"]
            if key in results:
                raise ValueError("Duplicate generation")
            results[key] = {
                **row,
                "serial": i,
                "batch": len(block["rows"]),
                **block["timing"],
            }
    if set(results) != {
        (k, limit, s) for _, k, limit, strings in plan for s in strings
    }:
        raise ValueError("Missing or unexpected generations")
    return results
