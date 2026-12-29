"""Aim 2, Stage A. Persistent Qwen read offsets on the frozen B5 backbone.

The historical trainer, checkpoint checks, CUDA scan and cache stay untouched.
Both training and cached inference call the same offset read at every token.
"""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import qwen_decode, qwen_gdn, qwen_model as qm, qwen_train as qt
from .fetch import digest
from .ptc_parity import fingerprint
from .updates import _zero

ARMS = ("offset", "s0-offset", "offset-D")


def source():
    return {**qt.source(), "aim_qwen.py": digest(__file__)}


def counts(c):
    base = qm.counts(c)
    return {"offset": base["s0"], "s0-offset": 2 * base["s0"], "offset-D": base["s0-D"]}


class Adapter(qm.Adapter):
    """Use the same FP32 [head, value, key] layout and LoRA seeds as B5."""

    def __init__(self, c, arm, seed):
        if arm not in ARMS:
            raise ValueError(arm)
        if arm == "offset":
            nn.Module.__init__(self)
            self.states, self.a, self.b = nn.ParameterDict(), nn.ParameterDict(), nn.ParameterDict()
        else:
            super().__init__(c, "s0" if arm == "s0-offset" else "D", seed)
        self.offsets = nn.ParameterDict()
        for i, kind in enumerate(c["layer_types"]):
            if kind == "linear_attention":
                self.offsets[str(i)] = _zero(c["linear_num_value_heads"],
                                             c["linear_value_head_dim"], c["linear_key_head_dim"])
        if sum(p.numel() for p in self.parameters()) != counts(c)[arm]:
            raise ValueError("Wrong offset parameter count")


def read_offset(query, offset):
    """query [B,T,H,K] already contains both the L2 normalization and scale."""
    return (query.transpose(1, 2) @ offset.transpose(-2, -1)).transpose(1, 2)


def readout(q, k, v, decay, beta, initial, offset, fast, **options):
    # The *same* scaled tensor reads both matrices. Only the first read can
    # modify the recurrent cache, and neither read rounds to BF16 until added.
    query = q * (128**-0.5)
    fn = qwen_gdn.scan if fast else qwen_gdn.reference
    recurrent = fn(query, k, v, decay, beta, initial, **options)
    return recurrent + read_offset(query, offset)


def _delta(x, weights, initial, offset, fast, cache, layer):
    """B5 linear block with one additional read before the BF16 cast and RMS."""
    def w(name):
        return weights["linear_attn." + name]

    def linear(name):
        return F.linear(x, w(f"in_proj_{name}.weight"))

    mixed = linear("qkv")
    if cache is None:
        mixed = F.pad(mixed.transpose(1, 2), (3, 0))
    else:
        mixed = cache.convolution(layer, mixed).transpose(1, 2)
    mix = F.silu(F.conv1d(mixed, w("conv1d.weight"), groups=8192))
    q, k, v = mix.transpose(1, 2).split((2048, 2048, 4096), -1)
    q, k = (qm._qk(t.unflatten(-1, (16, 128)).repeat_interleave(2, 2)) for t in (q, k))
    v = v.unflatten(-1, (32, 128)).float()
    beta = linear("b").sigmoid().float()
    dt = F.softplus(linear("a").float() + w("dt_bias"))
    decay = torch.exp(-w("A_log").float().exp() * dt)
    options = {} if cache is None else cache.state(layer)
    out = readout(q, k, v, decay, beta, initial, offset, fast, **options).to(x.dtype)
    normed = out.float() * torch.rsqrt(out.float().square().mean(-1, keepdim=True) + 1e-6)
    gated = (w("norm.weight") * normed.to(x.dtype)).flatten(2) * F.silu(linear("z").float())
    return F.linear(gated.to(x.dtype), w("out_proj.weight"))


class Text(qm.Text):
    """Dispatch only offset-bearing GatedDeltaNet blocks to the extra read."""

    def _block(self, x, i, edit, fast, angles, cache):
        if not isinstance(edit, Adapter) or str(i) not in edit.offsets:
            return super()._block(x, i, edit, fast, angles, cache)
        w = self.layers[i]
        z = qm._norm(x, w["input_layernorm.weight"])
        initial = edit.states[str(i)] if str(i) in edit.states else None
        x = x + _delta(z, w, initial, edit.offsets[str(i)], fast, cache, i)
        z = qm._norm(x, w["post_attention_layernorm.weight"])

        def project(t, key):
            base = F.linear(t, w[f"mlp.{key}.weight"])
            return edit.project(t, base, f"{i}_{key}") if len(edit.a) else base

        act = F.silu(project(z, "gate_proj")) * project(z, "up_proj")
        return x + project(act, "down_proj")

    def merged(self, edit):
        if isinstance(edit, Adapter):
            raise ValueError("Merging would discard the persistent read offset")
        return super().merged(edit)


def optimizer(edit, lr_offset, lr_s0=None, lr_d=None):
    groups = []
    for name, params, lr in (
        ("s0", list(edit.states.parameters()), lr_s0),
        ("offset", list(edit.offsets.parameters()), lr_offset),
        ("d", [*edit.a.parameters(), *edit.b.parameters()], lr_d),
    ):
        if params:
            if lr is None or not (math.isfinite(lr) and lr > 0):
                raise ValueError(f"Need a positive {name} learning rate")
            groups.append(dict(name=name, params=params, lr=lr, initial_lr=lr))
        elif lr is not None:
            raise ValueError(f"No active {name} parameters")
    return torch.optim.AdamW(groups, lr=lr_offset, betas=(0.9, 0.95), eps=1e-8,
                             weight_decay=0.1, foreach=False)


def load(model, path):
    """Validate an offset endpoint, an archived B5 checkpoint, or frozen."""
    if path is None:
        return None
    path = Path(path)
    summary = json.loads(path.with_name("summary.json").read_bytes())
    c = summary["config"]
    if c["arm"] not in ARMS:
        return qt.load(model, path)
    if not isinstance(model, Text):
        raise ValueError("Offset checkpoints require aim_qwen.Text")
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    if (summary != state["summary"] or c["revision"] != qt.REV or c["source"] != source()
            or not c["deterministic"] or c["boundary"] is not None
            or c["manifest"] != qt.manifest(c["task"]) or summary["targets"] != c["budget"]
            or len(summary["trace"]) != c["steps"] or summary["trace"][-1]["lr"] != 0):
        raise ValueError("Unverified offset checkpoint")
    edit = Adapter(model.c, c["arm"], c["seed"])
    edit.load_state_dict(state["update"], strict=True)
    if fingerprint(list(edit.parameters())) != summary["weights"]:
        raise ValueError("Offset checkpoint weights changed")
    return edit.to(model.device).eval()


def engine(model_folder=qt.MODEL, checkpoint_path=None):
    """Native non-thinking decoder for legacy and Stage A evaluation panels."""
    torch.use_deterministic_algorithms(True)
    net = Text(model_folder)
    edit = load(net, checkpoint_path)
    decoder = qwen_decode.Engine(model_folder, net=net, edit=edit)
    decoder.provenance["adapter"] = digest(checkpoint_path) if checkpoint_path else None
    decoder.provenance["aim_qwen"] = digest(__file__)
    return decoder


@torch.no_grad()
def extra_band(model, edit, tokens):
    """Score positions 513–1024 in bare 1,025-ID documents, one at a time."""
    if (tokens.ndim != 2 or tokens.shape[1] != 1025 or not len(tokens)
            or not np.issubdtype(tokens.dtype, np.integer)):
        raise ValueError("Expected a nonempty [N,1025] integer token array")
    scores = []
    for row in tokens:
        ids = torch.tensor(row, dtype=torch.long, device=model.device)
        h = model.hidden(ids[None, :-1], edit)
        logits = model.logits(h[0, 512:])
        nll = F.cross_entropy(logits.float(), ids[513:], reduction="none").mean()
        if not torch.isfinite(nll):
            raise ValueError("Nonfinite extra-band NLL")
        scores.append(nll.item())
    return scores


def fit(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.use_deterministic_algorithms(True)
    rows, valid = qt.data(args.task, args.budget)
    model = Text(args.model)
    edit = Adapter(model.c, args.arm, args.seed).to(model.device)
    opt = optimizer(edit, args.lr_offset, args.lr_s0, args.lr_d)
    config = dict(revision=qt.REV, source=source(), manifest=qt.manifest(args.task),
                  task=args.task, arm=args.arm, seed=args.seed, steps=len(rows),
                  budget=args.budget, lr=args.lr_offset, lr_offset=args.lr_offset,
                  lr_s0=args.lr_s0, lr_d=args.lr_d, schedule="cosine", deterministic=True,
                  boundary=None)
    args.out.mkdir(parents=True)
    print(json.dumps(config), flush=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    trace = []
    for i, row in enumerate(rows, 1):
        rec = qt.step(model, edit, opt, row, args.task, i, len(rows), args.lr_offset,
                      no_eot_boundary=True)
        trace.append(rec)
        if i <= 2 or i % 50 == 0 or i == len(rows):
            print(json.dumps(dict(**rec, seconds=time.perf_counter()-start,
                                  peak=torch.cuda.max_memory_allocated())), flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if sum(r["labels"] for r in trace) != args.budget:
        raise ValueError("Wrong target budget")
    opt.zero_grad(set_to_none=True)
    val = qt.validate(model, edit, valid, no_eot_boundary=True)
    summary = dict(config=config, hardware=qt.hardware(), params=counts(model.c)[args.arm],
                   targets=args.budget, trace=trace, seconds=seconds, valid=val,
                   peak_bytes=torch.cuda.max_memory_allocated(), weights=fingerprint(list(edit.parameters())))
    qt.train.persist(args.out, dict(summary=summary, update=edit.state_dict(), optimizer=opt.state_dict()))
    loaded = load(model, args.out / "last.pt")
    with torch.no_grad():
        if fingerprint(qt.forward(model, loaded, rows[0], no_eot_boundary=True)[0]) != fingerprint(
                qt.forward(model, edit, rows[0], no_eot_boundary=True)[0]):
            raise ValueError("Reload changed logits")
    print(json.dumps({k: float(np.mean(v)) for k, v in val.items()}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train",))
    p.add_argument("--model", type=Path, default=qt.MODEL)
    p.add_argument("--task", choices=qt.TASKS, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--budget", type=int, choices=(16000, 64000), default=64000)
    p.add_argument("--seed", type=int, default=421)
    p.add_argument("--lr-offset", type=float, required=True)
    p.add_argument("--lr-s0", type=float)
    p.add_argument("--lr-d", type=float)
    p.add_argument("--out", type=Path, required=True)
    fit(p.parse_args())


if __name__ == "__main__":
    main()
