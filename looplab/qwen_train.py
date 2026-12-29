"""Deterministic batch-one B5 fits. One row per optimizer step, no packing."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import qwen_data, qwen_ptc, train
from .fetch import digest
from .paper_controls import bands, partition
from .ptc_parity import fingerprint
from .qwen_fetch import MODEL, REV
from .qwen_model import ARMS, Adapter, EOT, Text, counts, sources

RATES = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
TASKS = ("curve", "long", "reset", "ptc")
# B5.1–3 at 79421be. Only the training driver changed among the pinned sources.
B5_TRAIN = "1106ce0707306495df111daf6bced2300b44ed7ba970ad902f36a9fb5bd4a9fc"


def source():
    return {**sources(), **{f: digest(Path(__file__).with_name(f)) for f in (
        "qwen_train.py", "train.py", "qwen_data.py", "qwen_ptc.py", "paper_controls.py",
    )}}


def manifest(task):
    if task == "ptc":
        return qwen_ptc.MANIFEST
    return qwen_data.PIN[64 if task == "curve" else 512]


def data(task, budget):
    if task not in TASKS or budget not in ((16000, 64000) if task == "curve" else (64000,)):
        raise ValueError("Expected a B5 task and a 16k sweep or 64k fit")
    if task == "ptc":
        rows, valid = qwen_ptc.load(budget=budget)
        if sum(len(r.labels) for r in rows) != budget:
            raise ValueError("Wrong supervised budget")
        return rows, valid
    span = 64 if task == "curve" else 512
    path = qwen_data.OUT[span]
    qwen_data.check(path)
    rows, valid = (torch.from_numpy(np.load(path / f"{split}.npy")).long()
                   for split in ("train", "valid"))
    return list(rows[:budget//span].split(1)), valid


def prepare(row, device, no_eot_boundary=False):
    if isinstance(row, torch.Tensor):
        original = row.to(device)
        if no_eot_boundary:
            return original[:, :-1], slice(None), original[:, 1:].flatten()
        ids = F.pad(original[:, :-1], (1, 0), value=EOT)
        return ids, slice(1, None), original[:, 1:].flatten()
    return (torch.tensor([row.ids], device=device), torch.tensor(row.positions, device=device),
            torch.tensor(row.labels, device=device))


def forward(model, edit, row, fast=True, no_eot_boundary=False):
    ids, pos, target = prepare(row, model.device, no_eot_boundary)
    h = model.hidden(ids, edit, fast=fast, recompute=torch.is_grad_enabled())
    h = h[:, pos] if isinstance(pos, slice) else h.index_select(1, pos)
    logits = model.logits(h.flatten(0, 1))
    if len(logits) != target.numel():
        raise ValueError("Wrong aligned loss shape")
    return logits, target


def optimizer(edit, lr, lr_s0=None, lr_d=None):
    """Share one clipping norm and cosine multiplier across parameter groups."""
    if lr_s0 is None and lr_d is None:
        return train.optimizer(edit, lr, 1)
    groups = []
    for name, params, override in (
        ("s0", list(edit.states.parameters()), lr_s0),
        ("d", [*edit.a.parameters(), *edit.b.parameters()], lr_d),
    ):
        if params:
            peak = lr if override is None else override
            groups.append(dict(name=name, params=params, lr=peak, initial_lr=peak))
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8,
                             weight_decay=0.1, foreach=False)


def step(model, edit, opt, row, task, index, steps, lr, *, fast=True, audit=False,
         no_eot_boundary=False):
    opt.zero_grad(set_to_none=True)
    parts = partition(row, 64) if task == "reset" else (row,)
    metrics = {}
    total = 0
    loss_sum = 0
    for part in parts:
        logits, labels = forward(model, edit, part, fast, no_eot_boundary)
        if audit:
            metrics["logits"] = fingerprint(logits)
        loss = F.cross_entropy(logits.float(), labels, reduction="none").mean() / len(parts)
        loss.backward()
        total += labels.numel()
        loss_sum = loss_sum + loss.detach()
        del logits, loss
    params = list(edit.parameters())
    if audit:
        metrics["raw"] = fingerprint([p.grad for p in params])
        if not all(p.grad.count_nonzero().item() for p in edit.states.values()):
            raise ValueError("Disconnected S0")
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    if audit:
        metrics["clipped"] = fingerprint([p.grad for p in params])
    factor = train.lr_factor(index, steps, "cosine", 0, 0)
    for group in opt.param_groups:
        group["lr"] = group.get("initial_lr", lr) * factor
        if "name" in group:
            metrics["lr_" + group["name"]] = group["lr"]
    opt.step()
    if audit:
        metrics["parameters"] = fingerprint(params)
        for key in ("exp_avg", "exp_avg_sq"):
            metrics[key] = fingerprint([opt.state[p][key] for p in params])
    if not math.isfinite(loss_sum.item()) or not norm.item() > 0:
        raise FloatingPointError("Invalid loss or gradient")
    return dict(step=index, labels=total, lr=lr * factor, nll=loss_sum.item(), norm=norm.item(), **metrics)


@torch.no_grad()
def validate(model, edit, valid, no_eot_boundary=False):
    losses = []
    if isinstance(valid, torch.Tensor):
        for row in valid.split(1):
            out, labels = forward(model, edit, row, no_eot_boundary=no_eot_boundary)
            losses.append(F.cross_entropy(out.float(), labels, reduction="none").cpu())
        return bands(torch.stack(losses))
    for row in valid:
        out, labels = forward(model, edit, row)
        loss = F.cross_entropy(out.float(), labels, reduction="none")
        losses.append((loss.double().sum().item(), len(labels)))
    n = sum(m for _, m in losses)
    return dict(rows=len(valid), targets=n, nll=math.fsum(v for v, _ in losses) / n)


def load(model, path):
    path = Path(path)
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    summary = state["summary"]
    c = summary["config"]
    current = source()
    legacy = {**current, "qwen_train.py": B5_TRAIN}
    if (summary != json.loads(path.with_name("summary.json").read_bytes())
            or c["revision"] != REV or c["source"] not in (current, legacy) or not c["deterministic"]
            or c["manifest"] != manifest(c["task"]) or summary["targets"] != c["budget"]
            or len(summary["trace"]) != c["steps"] or summary["trace"][-1]["lr"] != 0):
        raise ValueError("Unverified B5 checkpoint")
    edit = Adapter(model.c, c["arm"], c["seed"])
    edit.load_state_dict(state["update"], strict=True)
    return edit.to(model.device).eval()


def hardware():
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), deterministic=torch.are_deterministic_algorithms_enabled())


def fit(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    rows, valid = data(args.task, args.budget)
    model = Text(args.model)
    edit = Adapter(model.c, args.arm, args.seed).to(model.device)
    opt = optimizer(edit, args.lr, args.lr_s0, args.lr_d)
    bare = args.no_eot_boundary
    c = dict(revision=REV, source=source(), manifest=manifest(args.task), task=args.task,
             arm=args.arm, seed=args.seed, steps=len(rows), budget=args.budget, lr=args.lr,
             lr_s0=(args.lr_s0 or args.lr) if edit.states else None,
             lr_d=(args.lr_d or args.lr) if edit.a else None,
             schedule="cosine", deterministic=True, boundary=None if bare or args.task == "ptc" else EOT)
    print(json.dumps(c), flush=True)
    args.out.mkdir(parents=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    trace = []
    for i, row in enumerate(rows, 1):
        point = step(model, edit, opt, row, args.task, i, len(rows), args.lr, no_eot_boundary=bare)
        trace.append(point)
        if i <= 2 or i % 50 == 0 or i == len(rows):
            print(json.dumps(dict(**point, seconds=time.perf_counter()-start,
                                  peak=torch.cuda.max_memory_allocated())), flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if sum(x["labels"] for x in trace) != args.budget:
        raise ValueError("Wrong number of labels")
    opt.zero_grad(set_to_none=True)
    val = validate(model, edit, valid, bare)
    summary = dict(config=c, hardware=hardware(), params=counts(model.c)[args.arm],
                   targets=args.budget, trace=trace, seconds=elapsed, valid=val,
                   peak_bytes=torch.cuda.max_memory_allocated(), weights=fingerprint(list(edit.parameters())))
    train.persist(args.out, dict(summary=summary, update=edit.state_dict(), optimizer=opt.state_dict()))
    loaded = load(model, args.out / "last.pt")
    with torch.no_grad():
        if (fingerprint(list(loaded.parameters())) != summary["weights"]
                or fingerprint(forward(model, loaded, rows[0], no_eot_boundary=bare)[0])
                != fingerprint(forward(model, edit, rows[0], no_eot_boundary=bare)[0])):
            raise ValueError("Checkpoint reload changed model")
    print(json.dumps({key: float(np.mean(v)) for key, v in val.items()}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, default=421)
    p.add_argument("--lr", type=float, choices=RATES, default=1e-4)
    p.add_argument("--lr-s0", type=float, choices=RATES, help="S0 peak LR (default: --lr)")
    p.add_argument("--lr-d", type=float, choices=RATES, help="LoRA peak LR (default: --lr)")
    p.add_argument("--no-eot-boundary", action="store_true",
                   help="Omit the curve window delimiter in training and evaluation")
    p.add_argument("--budget", type=int, choices=(16000, 64000), default=64000)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.no_eot_boundary and args.task != "curve":
        p.error("--no-eot-boundary requires --task curve")
    torch.use_deterministic_algorithms(True)
    fit(args)


if __name__ == "__main__":
    main()
