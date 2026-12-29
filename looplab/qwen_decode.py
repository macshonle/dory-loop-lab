"""Greedy single-pass inference with per-row delta, convolution and KV caches."""

from pathlib import Path
import time

import torch

from . import qwen_model as qm, qwen_ptc, qwen_train
from .fetch import digest
from .qwen_fetch import MODEL, REV


class Cache:
    def __init__(self, seq, limit, device, *, long_decode=False):
        self.width = max(map(len, seq))
        self.cap = self.width + limit
        if not all(seq) or limit < 1:
            raise ValueError("Invalid decode request")
        if long_decode:
            if len(seq) > 2 or self.width > 4096 or limit > 32768:
                raise ValueError("Invalid long decode request")
            self.cap = ((self.cap + 1023) // 1024) * 1024
        elif len(seq) > 8 or self.cap > 4096:
            raise ValueError("Invalid decode request")
        self.lengths = torch.tensor(list(map(len, seq)), dtype=torch.int32, device=device)
        self.col = torch.arange(self.cap, device=device)
        self.prompt = self.col < self.lengths[:, None]
        self.cursor = torch.tensor([self.width], device=device)
        self.prefill = True
        self.kv, self.delta, self.tails = {}, {}, {}

    def begin(self):
        if not self.prefill:
            visible = (self.col >= self.width) & (self.col <= self.cursor)
            self.mask = (self.prompt | visible)[:, None, None, :]

    def positions(self):
        return self.lengths[:, None] + (self.cursor - self.width)

    def attention(self, i, k, v):
        if self.prefill:
            shape = (k.size(0), k.size(1), self.cap, k.size(3))
            keys, values = k.new_zeros(shape), v.new_zeros(shape)
            keys[:, :, :self.width].copy_(k)
            values[:, :, :self.width].copy_(v)
            self.kv[i] = keys, values
            return k, v
        keys, values = self.kv[i]
        keys.index_copy_(2, self.cursor, k)
        values.index_copy_(2, self.cursor, v)
        return keys, values

    def convolution(self, i, x):
        if self.prefill:
            joined = torch.nn.functional.pad(x, (0, 0, 3, 0))
            tail = self.lengths[:, None].long() + torch.arange(3, device=x.device)
            rows = torch.arange(len(x), device=x.device)[:, None]
            self.tails[i] = joined[rows, tail]
        else:
            joined = torch.cat((self.tails[i], x), 1)
            self.tails[i].copy_(joined[:, -3:])
        return joined

    def state(self, i):
        if self.prefill:
            self.delta[i] = torch.zeros(
                (len(self.lengths), 32, 128, 128), device=self.lengths.device,
            )
            return dict(cache=self.delta[i], lengths=self.lengths)
        return dict(cache=self.delta[i])


def padded(seq, device):
    width = max(map(len, seq))
    return torch.tensor([row + [qm.EOT]*(width-len(row)) for row in seq], device=device)


def last(model, edit, ids, lengths, cache=None):
    if cache is not None:
        cache.begin()
    h = model.hidden(ids, edit, cache=cache)
    if cache is None or cache.prefill:
        h = h[torch.arange(len(h), device=h.device), lengths.long()-1]
    else:
        h = h[:, 0]
        cache.cursor.add_(1)
    return model.logits(h)


class Engine:
    def __init__(self, model=MODEL, updates=None, *, net=None, edit=None):
        torch.use_deterministic_algorithms(True)
        self.net = net if net is not None else qm.Text(model)
        self.edit = qwen_train.load(self.net, updates) if updates is not None else edit
        self.device = self.net.device
        self.chat = qwen_ptc.Chat(Path(model))
        self.stream = torch.cuda.Stream(device=self.device)
        self.provenance = dict(
            adapter=digest(updates) if updates is not None else None,
            revision=REV, source=qm.sources(), decoder=digest(__file__),
            hardware=qwen_train.hardware(), graph=True, dtype="bfloat16",
        )

    @torch.inference_mode()
    def scores(self, seq, ids):
        lengths = torch.tensor(list(map(len, seq)), device=self.device)
        out = last(self.net, self.edit, padded(seq, self.device), lengths)
        if not out.isfinite().all():
            raise ValueError("Nonfinite choice logits")
        return out[:, list(ids)].float().tolist()

    @torch.inference_mode()
    def decode(self, seq, limit, *, graph=True, audit=None):
        """During an audit continue to the fixed horizon even if EOS occurs."""
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        start = time.perf_counter()
        with torch.cuda.stream(self.stream):
            c = Cache(seq, limit, self.device)
            scores = last(self.net, self.edit, padded(seq, self.device), c.lengths, c)
            c.prefill = False
            finite = scores.isfinite().all()
            ids = scores.argmax(-1)
            self.stream.synchronize()
            pref = time.perf_counter() - start

            def advance():
                scores.copy_(last(self.net, self.edit, ids[:, None], None, c))
                finite.logical_and_(scores.isfinite().all())
                ids.copy_(scores.argmax(-1))

            capture = None
            output = [[] for _ in seq]
            finished = {}
            for step in range(limit):
                if audit is not None:
                    audit.append(scores.clone())
                for i, token in enumerate(ids.tolist()):
                    if i not in finished:
                        if token in qwen_ptc.EOS:
                            finished[i] = step + 1
                        else:
                            output[i].append(token)
                if (audit is None and len(finished) == len(seq)) or step + 1 == limit:
                    break
                if graph and step >= 2:
                    if capture is None:
                        capture = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(capture, stream=self.stream):
                            advance()
                    capture.replay()
                else:
                    advance()
            if not finite.item():
                raise ValueError("Nonfinite cached logits")
        elapsed = time.perf_counter() - start
        return [
            dict(tokens=row, text=self.chat.tokenizer.decode(row, skip_special_tokens=False),
                 stop="eos" if i in finished else "cap", emitted=finished.get(i, limit))
            for i, row in enumerate(output)
        ], dict(wall_s=elapsed, prefill_s=pref, steps=step+1,
                peak_bytes=torch.cuda.max_memory_allocated(self.device))

    @torch.inference_mode()
    def audit(self):
        """Compare choices on the identical greedy history at every step."""
        prompts = [
            "List integers from one to fifty, separated by commas.",
            "Describe the water cycle in five complete sentences.",
            "Write a Python function to count words in a list of strings.",
            "Translate the following into French and explain the grammar: I had a blue book.",
            "Write a 100-word story about a small boat and a large lake.",
        ]
        seq = [self.chat.tokenizer.encode(self.chat.render(x), add_special_tokens=False).ids
               for x in prompts]
        replay, eager = [], []
        self.decode(seq, 18, audit=replay)
        self.decode(seq, 18, graph=False, audit=eager)
        records = []
        for t, (cached, plain) in enumerate(zip(replay, eager, strict=True)):
            if not torch.equal(cached.view(torch.uint8), plain.view(torch.uint8)):
                raise ValueError("Graph replay changed a cached logit")
            lengths = torch.tensor(list(map(len, seq)), device=self.device)
            full = last(self.net, self.edit, padded(seq, self.device), lengths)
            diff = (cached.float() - full.float()).abs()
            if not diff.isfinite().all() or (t == 0 and diff.max().item() != 0):
                raise ValueError("Invalid cached prefill or full-prefix result")
            ids = cached.argmax(-1)
            records.append(dict(step=t, match=(ids == full.argmax(-1)).sum().item(),
                                n=len(seq), max_abs=diff.max().item(), mean_abs=diff.mean().item()))
            for row, token in zip(seq, ids.tolist(), strict=True):
                row.append(token)
        return records
