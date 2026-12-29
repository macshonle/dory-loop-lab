"""Stage A. Shared FP32 GDP readout offsets, independent of the carried state.

Run with the original backbone and CUDA recurrence. The intervention changes
only the recurrent section. Existing B1/B4 checkpoint readers remain usable.
"""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import gdp_cuda, paper_controls, paper_fit, ptc_data, ptc_train, train
from .backbone import Dory, _GDP, _rms
from .fetch import DEFAULT, SPEC, digest, verify
from .ptc_parity import fingerprint
from .updates import Update

ARMS = ("s0", "D", "s0-D", "offset", "s0-offset", "offset-D")
TASKS = ("curve", "long", "reset", "ptc")
SITES = (15, 17, 19, 22, 24, 26, 29, 31, 33, 36, 38)


def source():
    return {**paper_fit.sources(), **{f: digest(Path(__file__).with_name(f)) for f in (
        "aim_dory.py", "ptc_train.py", "ptc_data.py", "gdp.cu", "gdp_cuda.py",
    )}}


def read_offset(q, offset):
    """q is already normalized, scaled and expanded to value heads.

    Dory stores both S0 and the offset as [head, value, key]. No state write.
    """
    return torch.einsum("bthk,hvk->bthv", q, offset)


def project_query(raw, heads):
    dk = raw.shape[-1]
    scaled = _rms(raw.float(), 1e-6 / dk).to(raw.dtype) / dk
    return scaled.repeat_interleave(heads // raw.size(-2), -2).float()


def literal(q, k, v, decay, beta, initial):
    """PyTorch oracle for the three sequential writes in backbone._GDP."""
    b, t, h, d = q.shape
    state = (q.new_zeros((b, h, v.size(-1), d)) if initial is None
             else initial.expand(b, -1, -1, -1))
    outputs = []
    for i in range(t):
        state = state * decay[:, i, :, None, None]
        for j in range(3):
            key = k[:, i, j, :, None, :]
            residual = v[:, i, j] - (state * key).sum(-1)
            state = state + (residual * beta[:, i, j]).unsqueeze(-1) * key
        outputs.append((state * q[:, i, :, None, :]).sum(-1))
    return torch.stack(outputs, 1)


class _OffsetGDP(nn.Module):
    def __init__(self, original, offset, fast):
        super().__init__()
        self.m, self.offset, self.fast = original, offset, fast

    def forward(self, x, initial=None):
        m = self.m
        b, t, _ = x.shape
        hk, hv, dk, dv = m.hk, m.hv, m.dk, m.dv
        mixed = torch.cat((m.v_proj(x), m.k_proj(x), m.q_proj(x)), -1)
        conv = F.silu(m.conv1d(F.pad(mixed.transpose(1, 2), (3, 0))).transpose(1, 2))
        v, k, q = conv.split((3 * hv * dv, 3 * hk * dk, hk * dk), -1)
        v = v.reshape(b, t, 3, hv, dv).float()
        k = _rms(k.reshape(b, t, 3, hk, dk).float(), 1e-6 / dk).to(x.dtype) * (dk**-0.5)
        k = k.repeat_interleave(hv // hk, -2).float()
        q = project_query(q.reshape(b, t, hk, dk), hv)
        interval = F.softplus(m.a_proj(x).float() + m.dt_bias)
        decay = torch.exp(-m.A_log.float().exp() * interval)
        beta = m.b_proj(x).sigmoid().reshape(b, t, 3, hv, 1).float()
        base = (gdp_cuda.recurrence if self.fast else literal)(q, k, v, decay, beta, initial)
        out = (base + read_offset(q, self.offset)).flatten(2).to(x.dtype)
        gated = out.float() * F.silu(m.z_proj(x).float())
        grouped = _rms(gated.reshape(b, t, hk, -1))
        return m.out_proj((grouped.flatten(2) * m.norm.weight).to(x.dtype))


@contextmanager
def mixers(model, edit, fast=True):
    """Must remain installed through all backward checkpoint recomputations."""
    originals = [(b, b.mixer) for b in model.layers if b.kind == "D"]
    if not all(isinstance(m, _GDP) for _, m in originals):
        raise ValueError("Expected fresh original GDP mixers")
    offsets = getattr(edit, "offsets", {})
    if offsets and set(offsets) != set(map(str, SITES)):
        raise ValueError("Wrong offset sites")
    try:
        for block, m in originals:
            if str(block.site) in offsets:
                block.mixer = _OffsetGDP(m, offsets[str(block.site)], fast)
            elif fast:
                block.mixer = gdp_cuda._CudaGDP(m)
        yield model
    finally:
        for block, m in originals:
            block.mixer = m


def make(model, arm, seed, passes):
    if arm not in ARMS or passes not in (1, 4):
        raise ValueError("Expected Stage A arm and independent depth 1 or 4")
    has_d = "D" in arm
    rank = 8 if has_d else None
    edit = Update("static" if has_d else "s0", model.width, model.hidden,
                  seed=seed, rank=rank, balance_mode="none", shape=model.shape,
                  attention_rank=rank, s0="s0" in arm)
    if arm == "offset":
        del edit.initial_states
    if has_d and passes == 1:
        for module in (edit.banks, edit.attention):
            for key in list(module.keys()):
                if not key.endswith("_pass1"):
                    del module[key]
    edit.offsets = nn.ParameterDict()
    if "offset" in arm:
        for site in SITES:
            m = model.layers[site - 1].mixer
            if not isinstance(m, _GDP):
                raise ValueError("Unexpected GDP site")
            edit.offsets[str(site)] = nn.Parameter(torch.zeros((m.hv, m.dv, m.dk)))
    return edit.to(model.lm_head.weight.device)


def load(model, path):
    """Read a Stage A edit or a checked archival B4 edit. Never load a backbone."""
    if path is None:
        return None
    path = Path(path)
    if path.name != "last.pt":
        raise ValueError("Expected last.pt")
    s = json.loads(path.with_name("summary.json").read_bytes())
    c = s["config"]
    if c.get("stage") != "A":
        from . import qa
        legacy = qa.check_run(path.parent, False)
        return qa.load_update(path.parent, legacy, model, model.lm_head.weight.device)
    if c["revision"] != SPEC["revision"] or c["source"] != source():
        raise ValueError("Dory model or training source changed")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state["summary"] != s or s["targets"] != c["budget"]:
        raise ValueError("Checkpoint not paired with its completed summary")
    edit = make(model, c["arm"], c["seed"], c["passes"])
    edit.load_state_dict(state["update"], strict=True)
    if fingerprint(list(edit.parameters())) != s["weights"]:
        raise ValueError("Wrong adapter tensors")
    return edit.eval()


def component(name):
    return ("s0" if name.startswith("initial_states.") else
            "offset" if name.startswith("offsets.") else "d")


def optimizer(edit, rates):
    grouped = {}
    for name, p in edit.named_parameters():
        grouped.setdefault(component(name), []).append(p)
    if set(grouped) != set(rates) or any(not 0 < rate <= 0.01 for rate in rates.values()):
        raise ValueError("Specify exactly the positive rates for the active components")
    return torch.optim.AdamW(
        [dict(params=params, name=k, lr=rates[k], peak=rates[k]) for k, params in grouped.items()],
        betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, foreach=False,
    )


def program_logits(model, edit, row, passes):
    device = model.lm_head.weight.device
    if edit is not None:
        edit.reset(bos=True)
    h = model(torch.tensor([row.ids], device=device), passes=passes, intervention=edit,
              checkpoint=True, hidden=True)
    return model.lm_head(h.index_select(1, torch.tensor(row.positions, device=device))).squeeze(0)


def step(model, edit, opt, row, task, passes, index, steps, audit=False):
    opt.zero_grad(set_to_none=True)
    proof, active, total = {}, 0, []
    chunks = ((row,) if task == "ptc" else
              paper_controls.partition(row, 512 if task == "long" else 64))
    for part in chunks:
        if task == "ptc":
            logits = program_logits(model, edit, part, passes)
            losses = ptc_train.losses(logits, part)
        else:
            logits = paper_controls.predictors(model, edit, part, checkpoint=True, passes=passes)
            losses = paper_controls.nll(logits, part)
        loss = losses.mean() / len(chunks)
        loss.backward()
        total.append(loss.detach())
        active += losses.numel()
        if audit:
            proof["logits"] = fingerprint(logits)
        del logits, loss, losses
    params = list(edit.parameters())
    if audit:
        proof["raw"] = fingerprint([p.grad for p in params])
        for key in ("offsets", "initial_states"):
            values = getattr(edit, key, {})
            norms = [p.grad.norm().item() for p in values.values()]
            if norms and not all(math.isfinite(x) and x > 0 for x in norms):
                raise ValueError("Missing or invalid state gradients")
            proof[key] = norms
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    if audit:
        proof["clipped"] = fingerprint([p.grad for p in params])
    rates = {}
    for g in opt.param_groups:
        g["lr"] = g["peak"] * train.lr_factor(index, steps, "cosine", 0, 0)
        rates["lr_" + g["name"]] = g["lr"]
    opt.step()
    if audit:
        proof["params"] = fingerprint(params)
        for k in ("exp_avg", "exp_avg_sq"):
            proof[k] = fingerprint([opt.state[p][k] for p in params])
    value = torch.stack(total).sum().item()
    if not norm.item() > 0 or not math.isfinite(value):
        raise FloatingPointError("Missing gradient or nonfinite NLL")
    return dict(step=index, nll=value, norm=norm.item(), labels=active, **rates, **proof)


@torch.no_grad()
def validate(model, edit, rows, task, passes):
    if task == "ptc":
        loss, labels = [], 0
        for row in rows:
            y = ptc_train.losses(program_logits(model, edit, row, passes), row)
            loss.append(y.double().sum().item())
            labels += y.numel()
        if labels != 7068 or len(rows) != 78 or not math.isfinite(math.fsum(loss)):
            raise ValueError("Invalid program validation")
        return dict(rows=len(rows), targets=labels, nll=math.fsum(loss) / labels)
    return paper_controls.bands(torch.cat([
        paper_controls.nll(paper_controls.predictors(model, edit, x, passes=passes), x).cpu()
        for row in rows.split(1) for x in (row.to(model.lm_head.weight.device),)
    ]))


def dataset(task, budget):
    if task not in TASKS or (budget != 64000 and not (task == "curve" and budget == 16000)):
        raise ValueError("Only 16k sweeps or 64k fits")
    if task == "ptc":
        rows, valid = ptc_data.load(Path("data/ptc-train-v1"), DEFAULT, budget)
        return rows, valid, ptc_data.MANIFEST
    long = task in ("long", "reset")
    rows, valid, stamp = paper_fit.arrays(Path("data/paper-b-v1" if long else "data/curve-v1"), long)
    return list(rows[:budget // (512 if long else 64)].split(1)), valid, stamp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--arm", choices=(*ARMS, "frozen"), required=True)
    p.add_argument("--passes", type=int, choices=(1, 4), required=True)
    p.add_argument("--seed", type=int, default=421)
    p.add_argument("--budget", type=int, choices=(16000, 64000), default=64000)
    p.add_argument("--out", type=Path, required=True)
    for k in ("s0", "offset", "d"):
        p.add_argument("--lr-" + k, type=float)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    rows, valid, manifest = dataset(args.task, args.budget)
    verify(DEFAULT)
    net = Dory.from_folder(DEFAULT, "cuda")
    rates = {k: v for k in ("s0", "offset", "d") if (v := getattr(args, "lr_" + k)) is not None}
    c = dict(stage="A", task=args.task, budget=args.budget, steps=len(rows), seed=args.seed,
             bos=True, schedule="cosine", passes=args.passes, arm=args.arm, rates=rates,
             deterministic=True, revision=SPEC["revision"], manifest=manifest, source=source())
    if args.arm == "frozen":
        with mixers(net, None):
            result = validate(net, None, valid, args.task, args.passes)
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "summary.json").write_text(json.dumps(dict(config=c, valid=result)))
        return
    edit = make(net, args.arm, args.seed, args.passes)
    opt = optimizer(edit, rates)
    args.out.mkdir(parents=True, exist_ok=False)
    trace, curves = [], []
    start = time.perf_counter()
    with mixers(net, edit):
        for i, row in enumerate(rows, 1):
            if args.task != "ptc":
                row = row.cuda()
            point = step(net, edit, opt, row, args.task, args.passes, i, len(rows))
            trace.append(point)
            if i <= 2 or i % 50 == 0 or i == len(rows):
                print(json.dumps(dict(**point, seconds=time.perf_counter()-start)), flush=True)
            if i == len(rows) or (args.task == "curve" and i % 250 == 0):
                result = validate(net, edit, valid, args.task, args.passes)
                if args.task != "ptc":
                    curves.append(dict(step=i, **paper_fit.describe(result)))
    targets = sum(t["labels"] for t in trace)
    if targets != args.budget or any(g["lr"] != 0 for g in opt.param_groups):
        raise ValueError("Wrong budget or terminal rate")
    summary = dict(config=c, trace=trace, targets=targets, valid=result, curve=curves,
                   params=sum(p.numel() for p in edit.parameters()), seconds=time.perf_counter()-start,
                   weights=fingerprint(list(edit.parameters())), peak_bytes=torch.cuda.max_memory_allocated())
    train.persist(args.out, dict(summary=summary, update=edit.state_dict()))
    load(net, args.out / "last.pt")
    print(json.dumps(dict(params=summary["params"], seconds=summary["seconds"],
                          score=result.get("nll") if args.task == "ptc" else curves[-1]["rest"])))


if __name__ == "__main__":
    main()
