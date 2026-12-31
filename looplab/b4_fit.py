"""Fixed-order Aim 2 B4 repeats. Only the LoRA input factors use random initialization."""

import argparse
import json
import math
from pathlib import Path
import time

import torch

from . import aim_dory, b3_fit, ctx_fit, ctx_pack, ctx_state, train
from .fetch import digest
from .ptc_parity import fingerprint

ROOT = Path("runs/aim2/b4")
SEEDS = (421, 422, 423)
RECIPES = {
    "so": ctx_fit.recipe("so", "s0"),
    "low": ctx_fit.recipe("so", "s0low"),
    "o": ctx_fit.recipe("o", None),
    "od": b3_fit.FITS["od"],
}
FITS = {f"{family}{seed}": (arm, rates, seed)
        for family, (arm, rates) in RECIPES.items() for seed in SEEDS
        if seed != 421 or family in ("so", "low")}


def config(name):
    arm, rates, seed = FITS[name]
    c = b3_fit.config("od")
    c.update(stage="B4", name=name, arm=arm, rates=rates, seed=seed,
             rank=8 if "d" in rates else None, trainer=digest(__file__))
    c["source"].update({f: digest(Path(__file__).with_name(f)) for f in ("ctx_fit.py", "b3_fit.py")})
    return c


def check(summary, name):
    c = config(name)
    rates = c["rates"]
    trace = summary["trace"]
    valid = summary["valid"]
    params = sum(11_796_480 if k == "d" else 2_162_688 for k in rates)
    if (summary["config"] != c or summary["params"] != params
            or len(trace) != 703 or summary["targets"] != 64000
            or sum(r["labels"] for r in trace) != 64000
            or (valid["rows"], valid["targets"]) != (78, 7068)
            or not all(0 <= valid[k] < math.inf for k in ("kl", "ce"))):
        raise ValueError("Unexpected B4 configuration, budget or validation")
    for i, r in enumerate(trace, 1):
        factor = train.lr_factor(i, 703, "cosine", 0, 0)
        if (r["step"] != i or not math.isfinite(r["loss"]) or not 0 < r["norm"] < math.inf
                or r["rates"] != {k: peak * factor for k, peak in rates.items()}):
            raise ValueError("Invalid optimizer trajectory")
    first = trace[0]
    if "d" in rates:
        if (first["state_sites"], first["output_factors"], first["zero_input_factors"]) != (11, 128, 128):
            raise ValueError("Missing OD gradients")
    elif (len(first["site_norms"]) != 11 * len(rates)
          or not all(0 < n < math.inf for n in first["site_norms"])):
        raise ValueError("Missing state gradients")


def saved(path):
    path = Path(path)
    name = path.parent.name
    if name not in FITS or path != ROOT / "fits" / name / "last.pt":
        raise ValueError("Expected B4 checkpoint")
    summary = ctx_state.read(path.with_name("summary.json"))
    check(summary, name)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    tensors = state["update"]
    if (state["summary"] != summary or any(t.dtype != torch.float32 for t in tensors.values())
            or fingerprint(list(tensors.values())) != summary["weights"]):
        raise ValueError("B4 checkpoint changed")
    return state


def load(model, path):
    state = saved(path)
    c = state["summary"]["config"]
    edit = aim_dory.make(model, c["arm"], c["seed"], 4)
    edit.load_state_dict(state["update"], strict=True)
    if fingerprint(list(edit.parameters())) != state["summary"]["weights"]:
        raise ValueError("B4 reload mismatch")
    return edit.eval().requires_grad_(False)


def step(net, edit, opt, row, teacher, i, rates):
    if "d" in rates:
        return b3_fit.step(net, edit, opt, row, teacher, i)
    result = ctx_fit.step(net, edit, opt, "so" if "s0" in rates else "o", row, teacher, i, 703)
    result["rates"] = {k: result.pop("lr_" + k) for k in rates}
    return result


def fit(name):
    folder = ROOT / "fits" / name
    if folder.exists():
        raise FileExistsError(folder)
    c = config(name)
    rows, valid, audit = ctx_pack.load_pack()
    net, _ = ctx_state.setup()
    cached, validation = b3_fit.cache(audit)
    # setup loads the same frozen model for every run. Vary the experiment seed
    # only after loading the pinned assets, without permuting any B4 examples.
    torch.manual_seed(c["seed"])
    edit = aim_dory.make(net, c["arm"], c["seed"], 4)
    opt = aim_dory.optimizer(edit, c["rates"])
    start_weights = fingerprint(list(edit.parameters()))
    initial = b3_fit.zero(net, edit, rows[0])
    trace = []
    torch.cuda.synchronize()
    start = time.monotonic()
    with aim_dory.mixers(net, edit):
        for i, (row, teacher) in enumerate(zip(rows, cached, strict=True), 1):
            r = step(net, edit, opt, row, teacher, i, c["rates"])
            trace.append(r)
            if i <= 2 or i % 50 == 0 or i == 703:
                print(json.dumps(dict(step=i, loss=r["loss"], norm=r["norm"], rates=r["rates"],
                                      seconds=time.monotonic()-start)), flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    opt.zero_grad(set_to_none=True)
    values = b3_fit.validate(net, edit, valid, validation)
    summary = dict(config=c, trace=trace, initial=initial, start_weights=start_weights,
                   train_seconds=elapsed, targets=sum(r["labels"] for r in trace), valid=values,
                   weights=fingerprint(list(edit.parameters())), peak_bytes=torch.cuda.max_memory_allocated(),
                   params=sum(p.numel() for p in edit.parameters()))
    check(summary, name)
    folder.mkdir(parents=True)
    train.persist(folder, dict(summary=summary, update=edit.state_dict()))
    load(net, folder / "last.pt")
    print(name, values, "training seconds", elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=FITS)
    fit(parser.parse_args().name)
