"""Batch-one CUDA controls with fixed 64k target budgets, BF16 Dory and cosine LR."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import statistics
import time

import torch

from . import paper_controls as controls, train
from .backbone import Dory
from .fetch import DEFAULT, SPEC, digest, verify
from .gdp_cuda import fused
from .ptc_parity import fingerprint
from .train_gdp import backend

CURVE = "601dec52a1756a0304e2eba1f02a179469725ac4e972dc2eafb2cb83edec8c94"
ARMS = (*controls.BASE, *controls.COMPARATORS)
LR = 1e-4


def sources():
    return {name: digest(Path(__file__).with_name(name)) for name in (
        "paper_controls.py", "paper_fit.py", "backbone.py", "train.py", "updates.py"
    )}


def arrays(folder, long):
    # Refuse a different array even if its self-reported hash is valid.
    if long:
        from .paper_data import check
        check(folder)
    elif digest(folder / "manifest.json") != CURVE:
        raise ValueError("Need pinned curve-v1")
    rows, valid, sha = train.data_arrays(folder, None)
    rows = rows[:125 if long else 1000]
    if (rows.shape, valid.shape) != (((125, 513), (32, 513)) if long
                                     else ((1000, 65), (128, 65))):
        raise ValueError("Wrong screen geometry")
    return rows, valid, sha


def step(model, update, opt, row, span, index, horizon, *, audit=False):
    opt.zero_grad(set_to_none=True)
    chunks = controls.partition(row, span)
    losses = []
    proof = {}
    for part in chunks:
        out = controls.predictors(model, update, part, checkpoint=True)
        loss = controls.nll(out, part).mean() / len(chunks)
        loss.backward()
        losses.append(loss.detach())
        if audit:
            proof["logits"] = fingerprint(out)
        del out, loss
    params = list(update.parameters())
    if audit:
        proof["raw"] = fingerprint([p.grad for p in params])
        if isinstance(update, controls.Visit) and any(not p.grad.count_nonzero() for p in params):
            raise ValueError("Missing GDP visit gradient")
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    lr = LR * train.lr_factor(index, horizon, "cosine", 0, 0)
    opt.param_groups[0]["lr"] = lr
    if audit:
        proof["clipped"] = fingerprint([p.grad for p in params])
    opt.step()
    if audit:
        proof["params"] = fingerprint(params)
        for key in ("exp_avg", "exp_avg_sq"):
            proof[key] = fingerprint([opt.state[p][key] for p in params])
    value = torch.stack(losses).sum().item()
    if not norm.item() > 0 or not math.isfinite(value):
        raise FloatingPointError("Zero gradient or nonfinite loss")
    return dict(step=index, nll=value, norm=norm.item(), lr=lr, **proof)


@torch.no_grad()
def predict_once(model, update, row):
    return controls.predictors(model, update, row).detach()


def trial(model, arm, seed, rows, fast):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    update = controls.make(model, arm, seed)
    opt = train.optimizer(update, LR, 1)
    results = []
    start = time.perf_counter()
    with fused(model) if fast else nullcontext(), controls.installed(model, update):
        for i, row in enumerate(rows[:2].split(1), 1):
            point = step(model, update, opt, row.cuda(), 64, i, 1000, audit=True)
            results.append(point)
            print(json.dumps(dict(arm=arm, fused=fast, **point,
                                  seconds=time.perf_counter()-start,
                                  peak=torch.cuda.max_memory_allocated())), flush=True)
        results.append(fingerprint(predict_once(model, update, rows[2:3].cuda())))
    return results


def parity(model, arms, seed, rows):
    for arm in arms:
        got = trial(model, arm, seed, rows, True)
        want = trial(model, arm, seed, rows, False)
        if got != want:
            raise ValueError(f"Fused and literal training disagree for {arm}")
        print(json.dumps(dict(arm=arm, exact=True, readout=got[-1])), flush=True)


@torch.no_grad()
def overhead(model, update, row, repeats=21):
    """Synchronized full-prompt prefill, one real row and one final projection."""
    def once():
        intervention = update if isinstance(update, controls.Update) else None
        if intervention is not None:
            intervention.reset(bos=True)
        h = model(train.inputs(row, True), passes=4, intervention=intervention, hidden=True)
        return model.lm_head(h[:, -1])
    for _ in range(3):
        once()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        once()
        torch.cuda.synchronize()
        values.append(1000 * (time.perf_counter() - start))
    return dict(median_ms=statistics.median(values), ms=values, peak=torch.cuda.max_memory_allocated())


def describe(valid):
    return {k: statistics.mean(v) for k, v in valid.items()}


def run(args):
    torch.use_deterministic_algorithms(True)
    long = args.regime != "curve"
    if long and (args.arm not in controls.BASE or args.parity):
        raise ValueError("Use the base arms for the paired context control")
    if not args.parity and (not args.arm or not args.out or args.out.exists()):
        raise ValueError("Specify an arm and a fresh --out directory")
    hw = dict(train.hardware("cuda"), gdp_cuda=backend())
    folder = args.data or Path("data/paper-b-v1" if long else "data/curve-v1")
    rows, valid, sha = arrays(folder, long)
    verify(args.model)
    model = Dory.from_folder(args.model, "cuda")
    if args.parity:
        return parity(model, (args.arm,) if args.arm else controls.COMPARATORS, args.seed, rows)
    span = 512 if args.regime == "long" else 64
    update = controls.make(model, args.arm, args.seed)
    opt = train.optimizer(update, LR, 1)
    cfg = dict(revision=SPEC["revision"], data_sha256=sha, source=sources(), arm=args.arm,
               seed=args.seed, regime=args.regime, bos=True, span=span, passes=4,
               prefix=getattr(update, "slots", 0), schedule="cosine", initial_lr=LR,
               schedule_steps=len(rows), deterministic=True, checkpoint=True)
    trace = []
    summary = dict(config=cfg, hardware=hw, trace=trace, params=sum(p.numel() for p in update.parameters()))
    print(json.dumps(cfg), flush=True)
    args.out.mkdir(parents=True)
    with fused(model):
        probe = next(iter(controls.partition(rows[:1].cuda(), span)))
        base = predict_once(model, None, probe)
        with controls.installed(model, update):
            initial = predict_once(model, update, probe)
            if args.arm == "soft":
                # A prefix changes attention normalization even with frozen embeddings.
                summary["initial"] = controls.validate(model, update, valid)
                print(json.dumps({"initial": describe(summary["initial"])}), flush=True)
            elif not torch.equal(initial.view(torch.uint8), base.view(torch.uint8)):
                raise ValueError("Zero edit changed the frozen prediction")
            del base, initial
            torch.cuda.synchronize()
            start = time.perf_counter()
            for i, row in enumerate(rows.split(1), 1):
                point = step(model, update, opt, row.cuda(), span, i, len(rows))
                trace.append(point)
                if i <= 2 or i % 25 == 0 or i == len(rows):
                    print(json.dumps(dict(**point, seconds=time.perf_counter()-start)), flush=True)
            torch.cuda.synchronize()
            summary.update(step=len(rows), targets=rows.numel()-len(rows),
                           seconds=time.perf_counter()-start)
            opt.zero_grad(set_to_none=True)
            summary.update(valid=controls.validate(model, update, valid),
                           peak_bytes=torch.cuda.max_memory_allocated())
            end = predict_once(model, update, probe)
        if summary["targets"] != 64000:
            raise ValueError("Wrong training budget")
        train.persist(args.out, dict(summary=summary, update=update.state_dict(),
                                      optimizer=opt.state_dict()))
        loaded = load(args.out, model)
        with controls.installed(model, loaded):
            if not torch.equal(end.view(torch.uint8), predict_once(model, loaded, probe).view(torch.uint8)):
                raise ValueError("Reload changed output")
        print(json.dumps(dict(arm=args.arm, valid=describe(summary["valid"]),
                              seconds=summary["seconds"], peak=summary["peak_bytes"])), flush=True)


def load(folder, model):
    state = torch.load(folder / "last.pt", map_location="cpu", mmap=True, weights_only=True)
    summary = state["summary"]
    c = summary["config"]
    if (summary != json.loads((folder / "summary.json").read_bytes())
            or c["source"] != sources() or summary["hardware"]["gdp_cuda"] != backend()
            or c["revision"] != SPEC["revision"] or summary["targets"] != 64000
            or summary["step"] != c["schedule_steps"] or c["passes"] != 4 or not c["bos"]):
        raise ValueError("Incompatible saved control")
    update = controls.make(model, c["arm"], c["seed"])
    update.load_state_dict(state["update"], strict=True)
    return update.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--regime", choices=("curve", "long", "reset"), default="curve")
    p.add_argument("--seed", type=int, default=421)
    p.add_argument("--bos", required=True, action="store_true")
    p.add_argument("--parity", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
