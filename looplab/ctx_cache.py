"""One frozen K4 owner-example pass per masked B4 record, plus Frozen validation."""

import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import aim_dory, ctx_loss, ctx_pack, ctx_prompt
from .ctx_state import ROOT, read, setup, write
from .fetch import digest, SPEC
from .ptc_decode import _Cache, _cached

CACHE = ROOT / "teacher.pt"


def sources():
    return {f: digest(Path(__file__).with_name(f)) for f in (
        "ctx_prompt.py", "ctx_pack.py", "ctx_loss.py", "ctx_cache.py", "ctx_state.py",
        "ptc_decode.py", "ptc_decode.cu", "gdp.cu", "gdp_cuda.py", "backbone.py",
    )}


def check_gate():
    gate = read(ROOT / "gate.json")
    if (not gate["projected"]["exact"] or not gate["training_path"]["exact"]
            or not gate["intact_exact_tokens"] or len(set(gate["zero"].values())) != 1
            or any(sources()[f] != h for f, h in gate["sources"].items())
            or digest(ROOT / "fits/snapshot/last.pt") != gate["checkpoint"]):
        raise ValueError("B1 parity gate or source mismatch")


def student(model, edit, row, bos=True):
    pos, gold = ctx_loss.masked(row, model.lm_head.weight.device)
    if edit is not None:
        edit.reset(bos=bos)
    h = model(torch.tensor([row[0]], device=pos.device), passes=4, intervention=edit,
              checkpoint=torch.is_grad_enabled(), hidden=True)
    return model.lm_head(h.index_select(1, pos)).squeeze(0), gold


@torch.no_grad()
def validate(model, edit, rows, cache):
    losses, nll, count = [], [], 0
    for row, teacher in zip(rows, cache, strict=True):
        out, gold = student(model, edit, row)
        losses.append(ctx_loss.kl(out, teacher).double().sum().item())
        nll.append(F.cross_entropy(out.float(), gold, reduction="none").double().sum().item())
        count += gold.numel()
    if (len(rows), count) != (78, 7068) or not all(map(math.isfinite, losses + nll)):
        raise ValueError("Invalid validation results")
    return dict(kl=math.fsum(losses)/count, ce=math.fsum(nll)/count, targets=count, rows=len(rows))


@torch.no_grad()
def teacher_row(net, tok, row, compare=False):
    ids = ctx_prompt.teacher_ids(tok, row[0])
    shift = len(ids) - len(row[0])
    if shift != ctx_pack.SHIFT:
        raise ValueError("Unexpected demonstration token count")
    pos, _ = ctx_loss.masked(row, "cuda")
    x = torch.tensor([ids], device="cuda")
    # The ordinary training wrapper stops at 1024. Use the unmodified decode
    # prefill for every row, including the 13 longer teacher sequences.
    c = _Cache([len(ids)], len(ids), "cuda")
    c.begin()
    with _cached(net, c):
        h = net(x, passes=4, hidden=True)
    out = net.lm_head(h.index_select(1, pos + shift)).squeeze(0)
    if compare:
        with aim_dory.mixers(net, None):
            ref = net(x, passes=4, hidden=True)
        if not torch.equal(h, ref):
            raise ValueError("Teacher prefill differs from training implementation")
    indices, raw = ctx_loss.compress(out)
    if not raw.isfinite().all() or ctx_loss.kl(out, (indices, raw)).abs().max() != 0:
        raise ValueError("Invalid cached distribution")
    return indices.cpu(), raw.cpu()


def build():
    check_gate()
    start = time.monotonic()
    checks = dict(cpu=ctx_loss.synthetic("cpu"))
    train, valid, audit = ctx_pack.load_pack()
    print("Verified pack", audit["train"], audit["valid"], flush=True)
    net, tok = setup()
    checks["cuda"] = ctx_loss.synthetic("cuda")
    saved = {}
    for name, rows in (("train", train), ("valid", valid)):
        parts = []
        for i, row in enumerate(rows, 1):
            parts.append(teacher_row(net, tok, row, compare=i == 1))
            if i == 1 or i % 50 == 0 or i == len(rows):
                print(name, i, round(time.monotonic()-start, 2), flush=True)
        sizes = [len(pair[0]) for pair in parts]
        if sum(sizes) != audit[name]["targets"]:
            raise ValueError("Missing cached targets")
        saved[name] = dict(sizes=sizes, ids=torch.cat([p[0] for p in parts]),
                           raw=torch.cat([p[1] for p in parts]))
    with aim_dory.mixers(net, None):
        frozen = validate(net, None, valid, split(saved["valid"]))
    payload = sum(x["ids"].nbytes + x["raw"].nbytes for x in saved.values())
    if CACHE.exists():
        raise FileExistsError(CACHE)
    torch.save(saved, CACHE)
    report = dict(pack=audit, k=64, checks=checks, revision=SPEC["revision"], sources=sources(),
                  sha256=digest(CACHE), bytes=CACHE.stat().st_size, payload=payload,
                  frozen=frozen, seconds=time.monotonic()-start)
    write(ROOT / "cache.json", report)
    print("Cache", payload, CACHE.stat().st_size, frozen, flush=True)


def split(part):
    sizes = part["sizes"]
    return list(zip(part["ids"].cuda().split(sizes), part["raw"].cuda().split(sizes), strict=True))


def load(audit):
    check_gate()
    meta = read(ROOT / "cache.json")
    if (meta["sha256"] != digest(CACHE) or meta["sources"] != sources()
            or meta["pack"] != audit or meta["revision"] != SPEC["revision"] or meta["k"] != 64):
        raise ValueError("Stale teacher cache")
    saved = torch.load(CACHE, map_location="cpu", weights_only=True)
    return split(saved["train"]), split(saved["valid"]), meta


if __name__ == "__main__":
    build()
