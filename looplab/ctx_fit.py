"""B1. Fixed-order, batch-one state distillation and the matched gold CE fit."""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import aim_dory, ctx_cache, ctx_loss, ctx_pack, ctx_state, train
from .ctx_state import ROOT
from .fetch import digest

S0 = {"s0": 1e-4, "s0low": 3e-5, "s0high": 3e-4}
O = {"o": 3e-6, "ohigh": 1e-5}
MATCHED = ("so", "ce", "anchor")
INTERVAL = 4
WEIGHT = 1.


def recipe(name, primary):
    if name in S0 and primary is None:
        return "s0", dict(s0=S0[name])
    if name in O and primary is None:
        return "offset", dict(offset=O[name])
    if name not in MATCHED or primary not in S0:
        raise ValueError("Only CE, SO and the anchor require a selected S0 KL arm")
    rates = dict(s0=S0[primary])
    if name == "so":
        return "s0-offset", dict(**rates, offset=O["o"])
    return "s0", rates


def anchor_step(model, edit, window):
    # S0-only arm, so disabling the intervention gives the unmodified K4.
    with torch.no_grad():
        target, _ = ctx_cache.student(model, None, window, bos=False)
        logp = F.log_softmax(target.float(), dim=-1)
    out, _ = ctx_cache.student(model, edit, window, bos=False)
    kl = (logp.exp() * (logp - F.log_softmax(out.float(), dim=-1))).sum(-1).mean()
    (WEIGHT * kl).backward()
    return kl.item()


def step(model, edit, opt, name, row, teacher, i, steps, window=None):
    opt.zero_grad(set_to_none=True)
    logits, gold = ctx_cache.student(model, edit, row)
    if name == "ce":
        values = F.cross_entropy(logits.float(), gold, reduction="none")
    else:
        values = ctx_loss.kl(logits, teacher)
    loss = values.mean()
    loss.backward()
    point = dict(step=i, loss=loss.item(), labels=gold.numel())
    del logits, loss, values
    if window is not None:
        start = time.monotonic()
        point["anchor"] = anchor_step(model, edit, window)
        point["anchor_seconds"] = time.monotonic() - start
    params = list(edit.parameters())
    if i == 1:
        norms = [p.grad.norm().item() for p in params]
        if not all(0 < v < math.inf for v in norms):
            raise ValueError("Missing site gradient")
        point["site_norms"] = norms
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    point["norm"] = norm.item()
    if not point["norm"] > 0 or not math.isfinite(point["loss"]):
        raise ValueError("Nonfinite loss or zero gradient")
    factor = train.lr_factor(i, steps, "cosine", 0, 0)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * factor
        point["lr_" + group["name"]] = group["lr"]
    opt.step()
    return point


def fit(name, primary):
    arm, rates = recipe(name, primary)
    folder = ROOT / "fits" / name
    if folder.exists():
        raise FileExistsError(folder)
    rows, valid, audit = ctx_pack.load_pack()
    net, _ = ctx_state.setup()
    cached, validation, meta = ctx_cache.load(audit)
    edit = aim_dory.make(net, arm, 421, 4)
    opt = aim_dory.optimizer(edit, rates)
    anchors = ctx_pack.anchor_rows(len(rows) // INTERVAL) if name == "anchor" else []
    config = dict(name=name, arm=arm, rates=rates, primary=primary, loss="ce" if name == "ce" else "kl",
                  steps=len(rows), budget=64000, batch=1, k=64, deterministic=True,
                  anchor_weight=WEIGHT if anchors else 0, anchor_interval=INTERVAL if anchors else 0,
                  manifest=audit["manifest"], cache=meta["sha256"], trainer=digest(Path(__file__)))
    trace = []
    torch.cuda.synchronize()
    start = time.monotonic()
    with aim_dory.mixers(net, edit):
        for i, (row, teacher) in enumerate(zip(rows, cached, strict=True), 1):
            window = anchors[i // INTERVAL - 1] if anchors and i % INTERVAL == 0 else None
            point = step(net, edit, opt, name, row, teacher, i, len(rows), window)
            trace.append(point)
            if i <= 2 or i % 50 == 0 or i == len(rows):
                print(json.dumps(dict(**point, seconds=time.monotonic() - start)), flush=True)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        result = ctx_cache.validate(net, edit, valid, validation)
    targets = sum(t["labels"] for t in trace)
    if targets != 64000 or len(trace) != 703 or any(g["lr"] for g in opt.param_groups):
        raise ValueError("Wrong budget or terminal rate")
    if len(anchors) != sum("anchor" in t for t in trace):
        raise ValueError("Anchor count mismatch")
    ctx_state.save(folder, edit, config, targets, trace=trace, valid=result, train_seconds=elapsed,
                   anchor_targets=64*len(anchors), anchor_seconds=sum(t.get("anchor_seconds", 0) for t in trace),
                   seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
    ctx_state.load(net, folder / "last.pt")
    print(name, rates, result, "train seconds", elapsed, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=(*S0, *O, *MATCHED))
    ap.add_argument("--primary", choices=S0)
    args = ap.parse_args()
    fit(args.name, args.primary)
