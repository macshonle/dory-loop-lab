"""Stage B3. Joint K4 distillation from the sealed B1 context distribution."""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import aim_dory, b2_fit, ctx_cache, ctx_loss, ctx_pack, ctx_state, train
from .fetch import SPEC, digest
from .ptc_parity import fingerprint

ROOT = Path("runs/aim2/b3")
CACHE = "5b61ab69fe4812ec98081da1c5e5a94f754ad89d3ea55edd28a06e09721cc71f"
FROZEN_KL = 0.14390933446186605
FITS = {
    "od": ("offset-D", dict(offset=3e-6, d=1e-4)),
    "odlow": ("offset-D", dict(offset=3e-6, d=3e-5)),
    "odhigh": ("offset-D", dict(offset=1e-5, d=1e-4)),
    "j": ("s0-D", dict(s0=1e-4, d=1e-4)),
    "jlow": ("s0-D", dict(s0=3e-5, d=3e-5)),
    "jhigh": ("s0-D", dict(s0=1e-4, d=3e-4)),
}
STEPS = 703


def cache(audit):
    train_rows, validation, meta = ctx_cache.load(audit)
    if (meta["sha256"] != CACHE or ctx_cache.CACHE.stat().st_size != 36_674_845
            or meta["frozen"]["kl"] != FROZEN_KL):
        raise ValueError("Expected the original B1 context cache and Frozen validation")
    for rows, count, targets in ((train_rows, STEPS, 64000), (validation, 78, 7068)):
        if (len(rows) != count or sum(len(ids) for ids, _ in rows) != targets
                or any(ids.shape[1] != 64 or raw.shape != (len(ids), 65)
                       or raw.dtype != torch.float32 or ids.dtype != torch.int32
                       for ids, raw in rows)):
            raise ValueError("Unexpected top-64 partition or label count")
    return train_rows, validation


def config(name):
    arm, rates = FITS[name]
    return dict(stage="B3", name=name, arm=arm, rates=rates, seed=421, passes=4, rank=8,
                batch=1, bos=True, steps=STEPS, budget=64000, loss="kl", k=64, temperature=1,
                clip=1., schedule="cosine", deterministic=True, revision=SPEC["revision"],
                manifest=ctx_pack.ptc_data.MANIFEST, cache=CACHE, trainer=digest(Path(__file__)),
                source={**aim_dory.source(), **ctx_cache.sources(),
                        "b2_fit.py": digest(Path(b2_fit.__file__))})


@torch.no_grad()
def zero(net, edit, row, fast=True):
    """Compare every vocabulary logit at every input position, with separate mixers."""
    ids = torch.tensor([row[0]], device=net.lm_head.weight.device)
    with aim_dory.mixers(net, None, fast):
        frozen = fingerprint(net(ids, passes=4))
    with aim_dory.mixers(net, edit, fast):
        edit.reset(bos=True)
        initial = fingerprint(net(ids, passes=4, intervention=edit))
    if frozen != initial:
        raise ValueError("Zero joint edit changed Frozen logits")
    return frozen


def gradients(edit):
    groups = {"state": [], "a": [], "b": []}
    for key, p in edit.named_parameters():
        if p.grad is None:
            raise ValueError(f"Missing gradient on {key}")
        group = key.rsplit(".", 1)[1][0] if aim_dory.component(key) == "d" else "state"
        groups[group].append(p.grad.norm())
    state, a, b = (torch.stack(groups[k]) for k in ("state", "a", "b"))
    if ((len(state), len(a), len(b)) != (11, 128, 128) or a.count_nonzero()
            or any(not v.isfinite().all() or not (v > 0).all() for v in (state, b))):
        raise ValueError("Invalid first-step joint gradients")
    return dict(state_sites=len(state), output_factors=len(b), zero_input_factors=len(a),
                min_state=state.min().item(), min_output=b.min().item())


def schedule(opt, index):
    if not 1 <= index <= STEPS:
        raise ValueError("Step outside the B4 schedule")
    factor = train.lr_factor(index, STEPS, "cosine", 0, 0)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * factor
    return {group["name"]: group["lr"] for group in opt.param_groups}


def step(net, edit, opt, row, teacher, index):
    opt.zero_grad(set_to_none=True)
    logits, gold = ctx_cache.student(net, edit, row)
    loss = ctx_loss.kl(logits, teacher).mean()
    loss.backward()
    audit = gradients(edit) if index == 1 else {}
    norm = torch.nn.utils.clip_grad_norm_(edit.parameters(), 1., error_if_nonfinite=True)
    if not norm.item() > 0 or not math.isfinite(loss.item()):
        raise ValueError("Invalid training loss or norm")
    rates = schedule(opt, index)
    opt.step()
    return dict(step=index, loss=loss.item(), labels=gold.numel(), norm=norm.item(),
                rates=rates, **audit)


@torch.no_grad()
def validate(net, edit, rows, targets):
    """Score B4 masked gold-token calibration and KL to the same context teacher."""
    kl, nll, predictions = [], [], []
    count = 0
    with aim_dory.mixers(net, edit):
        for row, teacher in zip(rows, targets, strict=True):
            logits, gold = ctx_cache.student(net, edit, row)
            kl.append(ctx_loss.kl(logits, teacher).double().sum().item())
            nll.append(F.cross_entropy(logits.float(), gold, reduction="none").double().sum().item())
            predictions.append(b2_fit.top_one(logits, gold))
            count += gold.numel()
    if (len(rows), count) != (78, 7068) or not all(map(math.isfinite, kl + nll)):
        raise ValueError("Invalid B4 validation")
    return dict(kl=math.fsum(kl)/count, ce=math.fsum(nll)/count, rows=len(rows), targets=count,
                calibration=b2_fit.calibration(predictions))


def check(summary, name):
    c = config(name)
    trace = summary["trace"]
    v = summary["valid"]
    if (summary["config"] != c or summary["params"] != 13_959_168
            or summary["targets"] != sum(r["labels"] for r in trace)
            or summary["targets"] != 64000 or len(trace) != STEPS
            or (v["targets"], v["rows"]) != (7068, 78) or not 0 <= v["kl"] < math.inf
            or (trace[0]["state_sites"], trace[0]["output_factors"],
                trace[0]["zero_input_factors"]) != (11, 128, 128)):
        raise ValueError("Incomplete or incompatible B3 fit")
    for i, r in enumerate(trace, 1):
        factor = train.lr_factor(i, STEPS, "cosine", 0, 0)
        if (r["step"] != i or not math.isfinite(r["loss"]) or not 0 < r["norm"] < math.inf
                or r["rates"] != {k: lr * factor for k, lr in c["rates"].items()}):
            raise ValueError("B3 optimizer trace mismatch")


def load(model, path):
    path = Path(path)
    name = path.parent.name
    if path.name != "last.pt" or name not in FITS:
        raise ValueError("Expected a full B3 fit")
    summary = ctx_state.read(path.with_name("summary.json"))
    check(summary, name)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (state["summary"] != summary
            or any(t.dtype != torch.float32 for t in state["update"].values())):
        raise ValueError("Mismatched B3 checkpoint")
    edit = aim_dory.make(model, FITS[name][0], 421, 4)
    edit.load_state_dict(state["update"], strict=True)
    if fingerprint(list(edit.parameters())) != summary["weights"]:
        raise ValueError("Wrong B3 weight fingerprint")
    return edit.requires_grad_(False).eval()


def fit(name):
    folder = ROOT / "fits" / name
    if folder.exists():
        raise FileExistsError(folder)
    c = config(name)
    rows, valid, audit = ctx_pack.load_pack()
    net, _ = ctx_state.setup()
    training, validation = cache(audit)
    edit = aim_dory.make(net, c["arm"], 421, 4)
    opt = aim_dory.optimizer(edit, c["rates"])
    initial = zero(net, edit, rows[0])
    trace = []
    torch.cuda.synchronize()
    start = time.monotonic()
    with aim_dory.mixers(net, edit):
        for i, (row, teacher) in enumerate(zip(rows, training, strict=True), 1):
            point = step(net, edit, opt, row, teacher, i)
            trace.append(point)
            if i <= 2 or i % 50 == 0 or i == STEPS:
                print(json.dumps(dict(**point, seconds=time.monotonic()-start)), flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    opt.zero_grad(set_to_none=True)
    result = validate(net, edit, valid, validation)
    summary = dict(config=c, trace=trace, valid=result, initial=initial, train_seconds=elapsed,
                   targets=sum(x["labels"] for x in trace), peak_bytes=torch.cuda.max_memory_allocated(),
                   weights=fingerprint(list(edit.parameters())), params=sum(p.numel() for p in edit.parameters()))
    check(summary, name)
    folder.mkdir(parents=True)
    train.persist(folder, dict(summary=summary, update=edit.state_dict()))
    load(net, folder / "last.pt")
    print(name, result, "training seconds", elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=FITS)
    fit(parser.parse_args().name)
