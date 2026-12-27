"""Paired long-window S0 check. The only new fit is the 32-step BOS arm."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_model

from . import mac_controls as mc
from .fetch import DEFAULT, digest, verify
from .pointers import MODEL_CODE

ARCHIVE = {
    "s0": "9700bb7cb737493b4beb6b662eb88db525a9c59ff69d6ae351179c7cb9b030e1",
    "D-bos": "976c5e163ece0d9246b34561cb1c592bbe5711fc7038bc597a85c3bc9c1cc2d1",
}
BATCH = 2


def get_panel(path):
    from .decay_data import PIN

    rows = np.load(path / "valid.npy", allow_pickle=False)
    sha = hashlib.sha256(rows.tobytes()).hexdigest()
    if rows.dtype != np.dtype("<i4") or rows.shape != (32, 513) or sha != PIN:
        raise ValueError("Expected the pinned 32-document decay panel")
    return rows, sha


def archived(folder, name):
    info = json.loads((folder / f"{name}.json").read_bytes())
    arm = name.split("-")[0]
    sig = info["signature"]
    expected = {
        "arm": arm,
        "bos": name.endswith("-bos"),
        "K": 4,
        "mask": 0,
        "steps": 32,
        "seed": 421,
        "data": mc.PIN["train"],
        "count": mc.COUNTS[arm],
    }
    if not expected.items() <= sig.items() or info["sha"] != ARCHIVE[name]:
        raise ValueError("This is not the saved Sprint 01 checkpoint")
    return mc.restore(folder / f"{name}.safetensors", info["sha"], arm)


def nll(net, arm, params, seq):
    # [BOS, x0, ..., x(n-1)] -> discard the logit for x0 and score x1 ... xn.
    ids = mc.inputs(seq, True)
    z = net(ids) if arm == "frozen" else mc.forward(net, arm, params, ids, bos=True)[0]
    # Reduce vocabulary in chunks to avoid a full FP32 logits matrix.
    chunks = []
    for first in range(1, seq.shape[1], 64):
        logits = z[:, first : first + 64].astype(mx.float32)
        labels = seq[:, first : first + 64, None]
        chunk = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(
            logits, labels, axis=-1
        ).squeeze(-1)
        mx.eval(chunk)
        chunks.append(chunk)
    loss = np.array(mx.concatenate(chunks, axis=1))
    if loss.shape != (len(seq), seq.shape[1] - 1) or not np.isfinite(loss).all():
        raise ValueError("Invalid token losses")
    return loss


def evaluate(net, args, rows, sha, name, p):
    arm = name.split("-")[0]
    target = args.out / f"{name}.eval.json"
    meta = {
        "model": MODEL_CODE,
        "panels_sha256": sha,
        "batch": BATCH,
        "name": name,
        "parameters": digest(args.out / "s0-bos.safetensors")
        if name == "s0-bos"
        else ARCHIVE.get(name),
        "source": digest(__file__),
    }
    if target.exists():
        if not meta.items() <= json.loads(target.read_bytes()).items():
            raise ValueError("Incompatible previous evaluation")
        print(name, "already evaluated")
        return
    start = time.monotonic()
    results = {}
    for length in (256, 512):
        losses = []
        for i in range(0, len(rows), BATCH):
            seq = mx.array(rows[i : i + BATCH, : length + 1])
            losses.extend(nll(net, arm, p, seq).tolist())
            if len(losses) % 8 == 0:
                print(
                    name,
                    length,
                    len(losses),
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
        results[str(length)] = losses
        print(name, length, "5–64", np.mean(np.asarray(losses)[:, 4:64]), flush=True)
    mc.atomic(
        target,
        {
            **meta,
            "nll": results,
            "elapsed": time.monotonic() - start,
            "peak": mx.get_peak_memory(),
        },
    )


def run(args):
    rows, sha = get_panel(args.panel)
    verify(args.model)
    if digest(args.model / "dory2.py") != MODEL_CODE:
        raise ValueError("Unreviewed MLX source")
    for key in ("DORY2_LOOPS", "DORY2_KV_CACHE"):
        os.environ.pop(key, None)
    mx.set_cache_limit(192 * 1024**2)
    net, _ = load_model(args.model, trust_remote_code=True)
    net.set_loops(4)
    net.eval()
    net._vectors(4)
    for name in ("s0", "D-bos", "frozen"):
        mx.clear_cache()
        mx.reset_peak_memory()
        p = {} if name == "frozen" else archived(args.archive, name)
        evaluate(net, args, rows, sha, name, p)
        del p
    if args.base_only:
        return
    mx.clear_cache()
    mx.reset_peak_memory()
    recipe = SimpleNamespace(out=args.out, bos=True, mask_first=0)
    p = mc.train(net, recipe, "s0-bos", "s0", mc.data(args.data, "train"))
    evaluate(net, args, rows, sha, "s0-bos", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=DEFAULT)
    ap.add_argument("--panel", type=Path, default=Path("data/decay-v1"))
    ap.add_argument("--archive", type=Path, default=Path("runs/sprint-03"))
    ap.add_argument("--out", type=Path, default=Path("runs/decay"))
    ap.add_argument("--data", type=Path, default=Path("data/curve-v1"))
    ap.add_argument("--lock", type=Path, default=Path("runs/.metal.lock"))
    ap.add_argument("--base-only", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    args.lock.parent.mkdir(exist_ok=True, parents=True)
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


if __name__ == "__main__":
    main()
