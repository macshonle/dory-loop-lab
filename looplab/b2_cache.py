"""Cache the B1 offset's raw top 64 and log tail on unmodified B4 predictors."""

from pathlib import Path
import time

import torch

from . import aim_dory, b2_adapter, ctx_cache, ctx_loss, ctx_pack, ctx_state
from .b2_eval import ROOT, checkpoint
from .fetch import SPEC, digest
from .ptc_parity import fingerprint

CACHE = ROOT / "teacher.pt"


def sources():
    return {**ctx_cache.sources(), **aim_dory.source(), **{
        f: digest(Path(__file__).with_name(f))
        for f in ("b2_cache.py", "b2_eval.py", "b2_adapter.py")
    }}


@torch.no_grad()
def zero_check(net, edit, row):
    """Called inside the same fused mixer context as D optimization."""
    x, _ = ctx_cache.student(net, None, row)
    y, _ = ctx_cache.student(net, edit, row)
    ref = fingerprint(x)
    if ref != fingerprint(y):
        raise ValueError("D changed initial Frozen K4 masked logits")
    return ref


@torch.no_grad()
def teacher_row(net, edit, row):
    # The offset is installed by aim_dory.mixers. There is no prefix operation
    # or position shift here: both endpoints see the original BOS + B4 IDs.
    if (not edit.offsets or getattr(edit, "initial_states", None)
            or any(p.requires_grad for p in edit.parameters())):
        raise ValueError("Expected a frozen O-only teacher")
    logits, _ = ctx_cache.student(net, edit, row)
    ids, raw = ctx_loss.compress(logits)
    if not raw.isfinite().all() or ctx_loss.kl(logits, (ids, raw)).abs().max() != 0:
        raise ValueError("Invalid teacher distribution")
    return ids.cpu(), raw.cpu()


def pack(parts, rows):
    sizes = [len(ids) for ids, _ in parts]
    if sizes != [sum(y != ctx_pack.IGNORE for y in labels) for _, labels in rows]:
        raise ValueError("Misaligned predictors")
    return dict(sizes=sizes, ids=torch.cat([ids for ids, _ in parts]),
                raw=torch.cat([raw for _, raw in parts]))


def build():
    if CACHE.exists():
        raise FileExistsError(CACHE)
    start = time.monotonic()
    train, valid, audit = ctx_pack.load_pack()
    net, _ = ctx_state.setup()
    _, context, baseline = ctx_cache.load(audit)
    path = checkpoint("teacher")
    teacher = ctx_state.load(net, path).requires_grad_(False)
    if len(teacher.offsets) != 11:
        raise ValueError("Missing teacher offsets")
    zero = b2_adapter.make(net)
    with aim_dory.mixers(net, zero):
        probes = [zero_check(net, zero, row) for row in (train[0], max(train, key=lambda r: len(r[0])),
                                                        valid[0])]
    print("Zero D matched Frozen for all probes", probes, flush=True)
    del zero
    saved = {}
    with aim_dory.mixers(net, teacher):
        for split, rows in (("train", train), ("valid", valid)):
            parts = []
            for i, row in enumerate(rows, 1):
                parts.append(teacher_row(net, teacher, row))
                if i % 50 == 0 or i in (1, len(rows)):
                    print(split, i, round(time.monotonic()-start, 2), flush=True)
            saved[split] = pack(parts, rows)
        # Reproduce the archived B1 O validation losses from the same unprefixed
        # model. This also catches silent omission of the readout offset.
        replay = ctx_cache.validate(net, teacher, valid, context)
        if replay != ctx_state.read(path.with_name("summary.json"))["valid"]:
            raise ValueError("B1 O validation changed")
    with aim_dory.mixers(net, None):
        frozen = ctx_cache.validate(net, None, valid, ctx_cache.split(saved["valid"]))
    if frozen["ce"] != baseline["frozen"]["ce"] or not frozen["kl"] > 0:
        raise ValueError("Frozen predictors changed or O had no effect")
    payload = sum(x["ids"].nbytes + x["raw"].nbytes for x in saved.values())
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, CACHE)
    report = dict(pack=audit, k=64, prefix_tokens=0, teacher=digest(path), context=baseline["sha256"],
                  zero=probes, replay=replay, revision=SPEC["revision"], sources=sources(),
                  sha256=digest(CACHE), bytes=CACHE.stat().st_size, payload=payload,
                  frozen=frozen, seconds=time.monotonic()-start)
    ctx_state.write(ROOT / "cache.json", report)
    print("Saved", report["sha256"], payload, frozen, flush=True)


def load(audit):
    meta = ctx_state.read(ROOT / "cache.json")
    context = ctx_cache.load(audit)
    if (meta["sha256"] != digest(CACHE) or meta["teacher"] != digest(checkpoint("teacher"))
            or meta["sources"] != sources() or meta["context"] != context[2]["sha256"]
            or meta["pack"] != audit or meta["revision"] != SPEC["revision"]
            or meta["k"] != 64 or meta["prefix_tokens"] != 0 or len(meta["zero"]) != 3):
        raise ValueError("Stale B2 teacher cache or parity receipt")
    saved = torch.load(CACHE, map_location="cpu", weights_only=True)
    return dict(o=(ctx_cache.split(saved["train"]), ctx_cache.split(saved["valid"]), meta),
                ctx=context)


if __name__ == "__main__":
    build()
