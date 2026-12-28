"""Independent cosine fits on the fixed, verified PTC pack. One program per update."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import ptc_data, train
from .backbone import Dory
from .fetch import DEFAULT, SPEC, digest, verify
from .gdp_cuda import fused
from .train_gdp import backend
from .updates import Update

ARMS = ("s0", "D", "s0-D")
SOURCES = ("ptc_train.py", "ptc_data.py", "train.py", "backbone.py", "updates.py")


def config(arm, seed, budget):
    if arm not in ARMS:
        raise ValueError(arm)
    rank = None if arm == "s0" else 8
    return dict(
        task="ptc-train-v1", data_sha256=ptc_data.MANIFEST, budget=budget,
        tiny=False, revision=SPEC["revision"], passes=4, batch=1, bos=True,
        max_length=ptc_data.MAX_LENGTH, valid_windows=78, checkpoint=True,
        deterministic=True,
        mode="s0" if rank is None else "static", arm=arm, seed=seed, site=None,
        s0=arm != "D", rank=rank, attention_rank=rank, balance_mode="none",
        initial_lr=1e-4, schedule="cosine", schedule_steps=ptc_data.STEPS[budget],
        warmup_steps=0, min_lr_ratio=0.0,
        source={name: digest(Path(__file__).with_name(name)) for name in SOURCES},
    )


def check_summary(summary, tiny):
    cfg = summary["config"]
    n = summary["targets"]
    if (tiny or n not in ptc_data.STEPS or summary["step"] != ptc_data.STEPS[n]
            or cfg != config(cfg["arm"], cfg["seed"], n)
            or summary["hardware"]["gdp_cuda"] != backend()
            or summary["valid"]["targets"] != 7068 or summary["valid"]["rows"] != 78):
        raise ValueError("Incompatible PTC checkpoint, source or budget")


def make_update(model, cfg):
    return Update(
        cfg["mode"], model.width, model.hidden, seed=cfg["seed"],
        rank=cfg["rank"], attention_rank=cfg["attention_rank"],
        balance_mode="none", shape=model.shape, s0=cfg["s0"],
    ).to(model.lm_head.weight.device)


def logits(model, update, row):
    device = model.lm_head.weight.device
    ids = torch.tensor([row.ids], device=device)
    positions = torch.tensor(row.positions, device=device)
    if update is not None:
        update.reset(bos=True)
    hidden = model(ids, passes=4, intervention=update, checkpoint=True, hidden=True)
    # Recurrent context still sees every input token. Only supervised
    # predictors reach the large frozen vocabulary projection.
    return model.lm_head(hidden.index_select(1, positions)).squeeze(0)


def losses(out, row):
    labels = torch.tensor(row.labels, device=out.device)
    return F.cross_entropy(out.float(), labels, reduction="none")


@torch.no_grad()
def validate(model, update, rows):
    stats = defaultdict(list)
    for row in rows:
        nll = losses(logits(model, update, row), row)
        stats[row.family].append((nll.double().sum().item(), nll.numel()))

    def aggregate(values):
        n = sum(t for _, t in values)
        mean = math.fsum(s for s, _ in values) / n
        if not math.isfinite(mean):
            raise FloatingPointError("Nonfinite validation NLL")
        return dict(rows=len(values), targets=n, nll=mean)

    return dict(**aggregate([v for group in stats.values() for v in group]),
                families={k: aggregate(g) for k, g in sorted(stats.items())})


def step(model, update, optimizer, row, cfg, index, observe=None):
    optimizer.zero_grad(set_to_none=True)
    out = logits(model, update, row)
    loss = losses(out, row).mean()
    loss.backward()
    if observe:
        observe("logits", out)
        observe("raw", [p.grad for p in update.parameters()])
    norm = torch.nn.utils.clip_grad_norm_(update.parameters(), 1.0, error_if_nonfinite=True)
    if not norm.item() > 0 or not math.isfinite(loss.item()):
        raise FloatingPointError("Zero gradient or nonfinite loss")
    if observe:
        observe("clipped", [p.grad for p in update.parameters()])
    rate = cfg["initial_lr"] * train.lr_factor(index, cfg["schedule_steps"], "cosine", 0, 0)
    optimizer.param_groups[0]["lr"] = rate
    optimizer.step()
    if observe:
        observe("params", list(update.parameters()))
        for key in ("exp_avg", "exp_avg_sq"):
            observe(key, [optimizer.state[p][key] for p in update.parameters()])
    return dict(step=index, nll=loss.item(), norm=norm.item(), lr=rate,
                inputs=len(row.ids), active=len(row.labels))


def run(args):
    torch.use_deterministic_algorithms(True)
    hw = dict(train.hardware("cuda"), gdp_cuda=backend())
    cfg = config(args.arm, args.seed, args.budget)
    rows, valid = ptc_data.load(args.data, args.model, args.budget)
    verify(args.model)
    model = Dory.from_folder(args.model, "cuda")
    update = make_update(model, cfg)
    opt = train.optimizer(update, cfg["initial_lr"], 1)
    args.out.mkdir(parents=True, exist_ok=False)
    trace = []
    summary = dict(config=cfg, hardware=hw, params=sum(p.numel() for p in update.parameters()),
                   trace=trace, seconds=0.0, targets=0, processed_tokens=0)
    with fused(model):
        with torch.no_grad():
            base = logits(model, None, rows[0])
            zero = logits(model, update, rows[0])
            if not torch.equal(base.view(torch.uint8), zero.view(torch.uint8)):
                raise ValueError("Initial masked logits differ from frozen Dory")
            del base, zero
        if args.frozen:
            summary["frozen"] = validate(model, None, valid)
            print(json.dumps({"frozen": summary["frozen"]}), flush=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for index, row in enumerate(rows, 1):
            point = step(model, update, opt, row, cfg, index)
            summary["targets"] += point["active"]
            summary["processed_tokens"] += point["inputs"]
            point["targets"] = summary["targets"]
            trace.append(point)
            if index <= 2 or index % 10 == 0 or index == len(rows):
                torch.cuda.synchronize()
                print(json.dumps(dict(**point, seconds=time.perf_counter()-start)), flush=True)
        torch.cuda.synchronize()
        summary.update(step=len(rows), seconds=time.perf_counter()-start)
        opt.zero_grad(set_to_none=True)
        summary.update(valid=validate(model, update, valid),
                       peak_bytes=torch.cuda.max_memory_allocated())
    check_summary(summary, False)
    train.persist(args.out, dict(summary=summary, update=update.state_dict(), optimizer=opt.state_dict()))
    print(json.dumps({k: v for k, v in summary.items() if k != "trace"}), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--data", type=Path, default=Path("data/ptc-train-v1"))
    p.add_argument("--seed", type=int, default=421)
    p.add_argument("--bos", action="store_true", required=True)
    return p


def main():
    p = parser()
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--budget", type=int, choices=ptc_data.STEPS, required=True)
    p.add_argument("--schedule", choices=["cosine"], required=True)
    p.add_argument("--frozen", action="store_true", help="Also log the frozen validation control")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
