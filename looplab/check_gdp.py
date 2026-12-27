"""Compare checkpointed BF16 updates on one GPU, one backward pass at a time."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import torch

from . import train
from .backbone import Dory
from .fetch import DEFAULT, verify
from .gdp_cuda import fused
from .updates import Update


def identical(label, a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"{label} changed shape or dtype")
    left = a.detach().contiguous().reshape(-1).view(torch.uint8)
    right = b.detach().contiguous().reshape(-1).view(torch.uint8)
    if not torch.equal(left, right):
        n = (a != b).count_nonzero().item()
        err = (a.float() - b.float()).abs().max().item()
        raise ValueError(f"{label} differs in bits ({n} unequal, max error {err:g})")


def step(model, update, optimizer, row, fast, *, bos=False):
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with fused(model) if fast else nullcontext():
        update.reset(bos=bos)
        logits = model(train.inputs(row, bos), intervention=update, checkpoint=True)
        loss = torch.nn.functional.cross_entropy(
            logits[:, int(bos):].float().flatten(0, 1), row[:, 1:].reshape(-1), reduction="none"
        ).mean()
        balance = update.balance()
        (loss + 0.01 * balance if update.balance_mode == "loss" else loss).backward()
        norm = torch.nn.utils.clip_grad_norm_(
            update.parameters(), 1.0, error_if_nonfinite=True
        )
        if not torch.isfinite(loss + balance) or norm.item() <= 0:
            raise ValueError("Nonfinite objective or invalid gradient")
        stats = update.stats()
        optimizer.step()
        update.step_bias()
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return logits.detach(), loss.item(), balance.item(), norm.item(), stats, elapsed


def compare_saved(reference, candidate):
    """Check tensor bytes and all non-timing results from two existing fits."""
    def load(folder):
        item = torch.load(
            folder / "last.pt", weights_only=True, map_location="cpu", mmap=True
        )
        s = item["summary"]
        if s != json.loads((folder / "summary.json").read_text(encoding="utf8")):
            raise ValueError(f"{folder.name}: saved state and summary disagree")
        hw = s.pop("hardware")
        for field in ("peak_bytes", "seconds", "targets_per_second", "supervised_targets_per_second"):
            s.pop(field)
        for record in s["trace"]:
            record.pop("seconds")
        return item, hw

    def check(key, a, b):
        if type(a) is not type(b):
            raise ValueError(f"{key} changed type")
        if isinstance(a, torch.Tensor):
            identical(key, a, b)
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                raise ValueError(f"{key} changed keys")
            for name in a:
                check(f"{key}.{name}", a[name], b[name])
        elif isinstance(a, (tuple, list)):
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                check(f"{key}[{i}]", x, y)
        elif a != b:
            raise ValueError(f"{key} changed")

    a, ah = load(reference)
    b, bh = load(candidate)
    from .train_gdp import backend

    if "gdp_cuda" in ah or bh.get("gdp_cuda") != backend():
        raise ValueError("Expected the reference followed by the current fused backend")
    for key in ("name", "torch", "cuda_build"):
        check(key, ah[key], bh[key])
    check("checkpoint", a, b)
    print(f"Exact fit and optimizer match for {candidate.name}", flush=True)


def compare(model, mode, train_rows, valid, *, bos=False, s0=False, attention_rank=None,
            rslora=False, balance_mode="loss", rank=None):
    def arm():
        update = Update(
            mode, model.width, model.hidden, seed=421, shape=model.shape, s0=s0,
            attention_rank=attention_rank, rslora=rslora, balance_mode=balance_mode, rank=rank,
        ).cuda()
        opt = torch.optim.AdamW(
            update.parameters(), lr=1e-4, betas=(0.9, 0.95),
            eps=1e-8, weight_decay=0.1, foreach=False,
        )
        return update, opt

    ref, fast = arm(), arm()
    train.parity(model, ref[0], train_rows[:1], bos=bos)
    with fused(model):
        train.parity(model, fast[0], train_rows[:1], bos=bos)
    for i, row in enumerate(train_rows.split(1), 1):
        if i > 1 and (s0 or mode == "s0"):
            if not all(p.count_nonzero() for p in ref[0].initial_states.values()):
                raise ValueError("An initial state remained zero")
        a = step(model, *ref, row, False, bos=bos)
        b = step(model, *fast, row, True, bos=bos)
        identical("logits", a[0], b[0])
        if a[1:5] != b[1:5]:
            raise ValueError(f"{mode} step {i}: loss, balance, gradient norm or routes changed")
        for (name, x), (_, y) in zip(ref[0].named_buffers(), fast[0].named_buffers(), strict=True):
            identical(name, x, y)
        for (name, x), (_, y) in zip(
            ref[0].named_parameters(), fast[0].named_parameters(), strict=True
        ):
            identical(name + ".grad", x.grad, y.grad)
            identical(name, x, y)
            for key in ("exp_avg", "exp_avg_sq"):
                identical(name + "." + key, ref[1].state[x][key], fast[1].state[y][key])
        print(json.dumps(dict(
            mode=mode, step=i, reference_s=a[-1], fused_s=b[-1],
            loss=a[1], balance=a[2], norm=a[3], exact=True,
        )), flush=True)
        del a, b
    ref_valid = train.validate(model, ref[0], valid, 1, "cuda", bos=bos)
    with fused(model):
        fast_valid = train.validate(model, fast[0], valid, 1, "cuda", bos=bos)
    if ref_valid != fast_valid:
        raise ValueError(f"{mode}: validation scores changed")
    print(f"{mode}: exact validation on {len(valid)} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--data", type=Path, default=Path("data/curve-v1"))
    parser.add_argument("--steps", type=train.positive, default=3)
    parser.add_argument("--saved", nargs=2, type=Path, metavar=("REFERENCE", "FUSED"))
    modes = ("static", "separate", "pool", "shared")
    parser.add_argument("--modes", nargs="+", choices=(*modes, "s0", "pass_router"), default=modes)
    parser.add_argument("--bos", action="store_true")
    parser.add_argument("--s0", action="store_true")
    parser.add_argument("--attention-rank", type=train.positive)
    parser.add_argument("--rank", type=train.positive)
    parser.add_argument("--rslora", action="store_true")
    parser.add_argument("--balance-mode", choices=("bias", "none", "loss"), default="loss")
    args = parser.parse_args()
    if args.saved:
        compare_saved(*args.saved)
        return
    print(json.dumps(train.hardware("cuda")), flush=True)
    rows, valid, _ = train.data_arrays(args.data, 2)
    if len(rows) < args.steps:
        parser.error("Too few training rows")
    verify(args.model)
    model = Dory.from_folder(args.model, "cuda")
    for mode in args.modes:
        compare(model, mode, rows[:args.steps].cuda(), valid, bos=args.bos, s0=args.s0,
                attention_rank=args.attention_rank, rslora=args.rslora,
                balance_mode=args.balance_mode, rank=args.rank)


if __name__ == "__main__":
    main()
