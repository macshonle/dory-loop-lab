"""K4 B2. Train only the rank-eight D factors on matched B4 predictors."""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import aim_dory, b2_adapter, b2_cache, ctx_cache, ctx_loss, ctx_pack, ctx_state, train
from .b2_eval import ROOT
from .fetch import digest
from .ptc_parity import fingerprint


def calibration(predictions):
    """Top-one reliability against the masked gold tokens, ten equal-width bins."""
    confidence, correct = (torch.cat(xs).double().cpu() for xs in zip(*predictions, strict=True))
    bins = (confidence * 10).long().clamp_max(9)
    gap = torch.zeros(10, dtype=torch.double).scatter_add_(0, bins, confidence - correct)
    return dict(accuracy=correct.mean().item(), confidence=confidence.mean().item(),
                ece=gap.abs().sum().item()/len(correct))


def top_one(logits, gold, ids=None):
    # In a compressed distribution the tail log-sum-exp contributes to
    # normalization but cannot be chosen as an individual token.
    x = logits.float()
    value, index = (x if ids is None else x[:, :-1]).max(1)
    if ids is not None:
        index = ids.gather(1, index[:, None]).squeeze(1)
    return (value - x.logsumexp(1)).exp(), index == gold


def check_initial_gradients(edit):
    # B starts at zero, so the first backward has no gradient through A.
    groups = {"a": [], "b": []}
    for key, p in edit.named_parameters():
        groups[key.rsplit(".", 1)[1][0]].append(p.grad.norm())
    a, b = (torch.stack(group) for group in groups.values())
    if (len(a) != 128 or len(b) != 128 or a.count_nonzero()
            or not torch.isfinite(b).all() or not (b > 0).all()):
        raise ValueError("Incorrect first-step LoRA gradients")
    return dict(zero_a=len(a), nonzero_b=len(b))


def step(net, edit, optimizer, row, teacher, index, steps, rate):
    optimizer.zero_grad(set_to_none=True)
    logits, gold = ctx_cache.student(net, edit, row)
    losses = (F.cross_entropy(logits.float(), gold, reduction="none")
              if teacher is None else ctx_loss.kl(logits, teacher))
    loss = losses.mean()
    loss.backward()
    audit = check_initial_gradients(edit) if index == 1 else {}
    norm = torch.nn.utils.clip_grad_norm_(edit.parameters(), 1., error_if_nonfinite=True)
    if not norm.item() > 0 or not math.isfinite(loss.item()):
        raise ValueError("Missing gradient or nonfinite objective")
    lr = rate * train.lr_factor(index, steps, "cosine", 0, 0)
    optimizer.param_groups[0]["lr"] = lr
    optimizer.step()
    return dict(step=index, loss=loss.item(), norm=norm.item(), lr=lr, inputs=len(row[0]),
                labels=gold.numel(), **audit)


@torch.no_grad()
def validate(net, edit, rows, caches):
    """Compare every endpoint to both teachers on a single forward per row."""
    totals = dict(o=[], ctx=[], ce=[])
    predictions = dict(o=[], ctx=[], student=[])
    count = 0
    for row, o, ctx in zip(rows, caches["o"][1], caches["ctx"][1], strict=True):
        out, gold = ctx_cache.student(net, edit, row)
        for key, target in (("o", o), ("ctx", ctx)):
            totals[key].append(ctx_loss.kl(out, target).double().sum().item())
            predictions[key].append(top_one(target[1], gold, target[0]))
        predictions["student"].append(top_one(out, gold))
        nll = F.cross_entropy(out.float(), gold, reduction="none")
        totals["ce"].append(nll.double().sum().item())
        count += len(gold)
    means = {k: math.fsum(v)/count for k, v in totals.items()}
    if (len(rows), count) != (78, 7068) or not all(map(math.isfinite, means.values())):
        raise ValueError("Invalid masked validation")
    return dict(rows=len(rows), targets=count, **means,
                calibration={k: calibration(v) for k, v in predictions.items()})


def ce_parity(edit, trace, valid):
    """Match every update and every FP32 factor to the archived D421 run."""
    folder = Path("runs/ptc04/fits/D-64000-421")
    ref = ctx_state.read(folder / "summary.json")
    original = ctx_state.read(ROOT.parent / "eval/k4/D421/summary.json")
    if digest(folder / "last.pt") != original["adapter"]:
        raise ValueError("D421 archive changed")
    for a, b in zip(trace, ref["trace"], strict=True):
        if ((a["loss"], a["labels"], a["norm"], a["lr"], a["inputs"])
                != (b["nll"], b["active"], b["norm"], b["lr"], b["inputs"])):
            raise ValueError(f"D421 trace mismatch at step {a['step']}")
    saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=True, mmap=True)
    if (saved["summary"] != ref or valid["ce"] != ref["valid"]["nll"]
            or set(saved["update"]) != set(edit.state_dict())
            or any(not torch.equal(x.cpu().view(torch.uint8), saved["update"][k].view(torch.uint8))
                   for k, x in edit.state_dict().items())):
        raise ValueError("D421 validation or adapter mismatch")
    return dict(steps=len(trace), tensors=len(saved["update"]), weights=fingerprint(list(edit.parameters())))


def fit(name):
    from .b2_stats import parity

    parity("teacher")
    teacher, rate = b2_adapter.FITS[name]
    if (ROOT / "fits" / name).exists():
        raise FileExistsError(name)
    rows, valid, audit = ctx_pack.load_pack()
    net, _ = ctx_state.setup()
    caches = b2_cache.load(audit)
    edit = b2_adapter.make(net)
    optimizer = train.optimizer(edit, rate, 1)
    config = dict(name=name, teacher=teacher, rate=rate, loss="kl" if teacher else "ce",
                  steps=len(rows), budget=64000, batch=1, deterministic=True, bos=True,
                  k=64 if teacher else None, cache=caches[teacher][2]["sha256"] if teacher else None,
                  manifest=audit["manifest"], trainer=digest(Path(__file__)))
    targets = caches[teacher][0] if teacher else [None]*len(rows)
    trace = []
    with aim_dory.mixers(net, edit):
        initial = b2_cache.zero_check(net, edit, rows[0])
        if initial != caches["o"][2]["zero"][0]:
            raise ValueError("Initial predictors changed")
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i, (row, target) in enumerate(zip(rows, targets, strict=True), 1):
            point = step(net, edit, optimizer, row, target, i, len(rows), rate)
            trace.append(point)
            if i <= 2 or i % 50 == 0 or i == len(rows):
                print(json.dumps(dict(**point, seconds=time.perf_counter()-start)), flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        optimizer.zero_grad(set_to_none=True)
        result = validate(net, edit, valid, caches)
    if trace[-1]["lr"] != 0 or sum(p.numel() for p in edit.parameters()) != 11796480:
        raise ValueError("Wrong schedule or D size")
    match = ce_parity(edit, trace, result) if name == "ce" else None
    b2_adapter.save(net, name, edit, config, trace=trace, valid=result, initial=initial,
                    train_seconds=elapsed, seconds=time.perf_counter()-start,
                    ce_parity=match, peak_bytes=torch.cuda.max_memory_allocated())
    print(name, result, "train seconds", elapsed, "D421 parity", match, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=b2_adapter.FITS)
    fit(ap.parse_args().name)
