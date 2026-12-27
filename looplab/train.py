"""Train an intervention on fixed-length windows with a frozen four-pass Dory."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .backbone import Dory
from .fetch import DEFAULT, SPEC, digest, verify
from .probe import hardware
from .updates import MODES, SINGLE, Update


def data_arrays(folder, limit):
    path = folder / "manifest.json"
    meta = json.loads(path.read_text(encoding="utf8"))
    if meta["tokenizer_sha256"] != SPEC["files"]["tokenizer.json"]["sha256"]:
        raise ValueError("Tokenizer mismatch")
    arrays = []
    seen = set()
    for key in ("train", "valid"):
        info = meta["splits"][key]
        f = folder / f"{key}.npy"
        if digest(f) != info["sha256"]:
            raise ValueError(f"Corrupt {key} array")
        a = np.load(f, allow_pickle=False)
        if (
            a.dtype != np.dtype("<i4")
            or a.shape != (info["windows"], meta["length"] + 1)
            or len(a) == 0
            or a.shape[1] < 6
            or info["targets"] != len(a) * meta["length"]
            or a.min() < 0
            or a.max() >= 131072
        ):
            raise ValueError(f"Invalid {key} array")
        for row in a:
            s = row.tobytes()
            if s in seen:
                raise ValueError("Duplicate training or validation window")
            seen.add(s)
        arrays.append(torch.from_numpy(a.astype(np.int64)))
    train, valid = arrays
    if limit and limit > len(valid):
        raise ValueError("Too few validation rows")
    return train, valid[:limit], digest(path)


def losses(model, data, update=None, checkpoint=False):
    if update is not None:
        update.reset()
    logits = model(data[:, :-1], passes=4, intervention=update, checkpoint=checkpoint)
    return F.cross_entropy(
        logits.float().flatten(0, 1), data[:, 1:].reshape(-1), reduction="none"
    ).reshape(len(data), -1)


@torch.no_grad()
def validate(model, update, valid, batch, device):
    pieces = [
        losses(model, rows.to(device), update).cpu() for rows in valid.split(batch)
    ]
    x = torch.cat(pieces)
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite validation loss")
    return {
        "all": x.mean(1).tolist(),
        "first4": x[:, :4].mean(1).tolist(),
        "rest": x[:, 4:].mean(1).tolist(),
    }


@torch.no_grad()
def parity(model, update, rows):
    ids = rows[:, :-1]
    native = model(ids)
    update.reset()
    edited = model(ids, intervention=update)
    if not torch.equal(native, edited) or not torch.isfinite(native).all():
        raise ValueError("Zero-update logits disagree with frozen model")
    update.reset()


def persist(out, state):
    # Never serialize the frozen model. Replace the last state only after a successful write.
    tmp = out / "next.pt"
    torch.save(state, tmp)
    tmp.replace(out / "last.pt")
    tmp = out / "summary.tmp"
    tmp.write_text(
        json.dumps(state["summary"], indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    tmp.replace(out / "summary.json")


def run(args):
    if args.mode == "replay" and args.checkpoint:
        raise ValueError(
            "Replay shares routing graphs across passes. Disable checkpointing."
        )
    if args.mode not in SINGLE and (args.match_rms or args.site != 37):
        raise ValueError("--site and --match-rms apply to single-site methods only")
    if args.lr is not None and (
        not math.isfinite(args.lr) or args.lr <= 0 or args.match_rms
    ):
        raise ValueError("Choose a positive learning rate or --match-rms")
    if args.tiny and (args.data is not None or args.device == "cuda"):
        raise ValueError("Tiny mode uses its own CPU fixture and synthetic data")
    if args.out.exists() and not args.resume:
        raise FileExistsError(f"Use a fresh --out directory or --resume for {args.out}")
    device = args.device or ("cpu" if args.tiny else "cuda")
    info = hardware(device)
    print(json.dumps(info), flush=True)
    if args.tiny:
        torch.set_num_threads(1)
        model = Dory.tiny()
        data = torch.randint(
            0, 128, (20, 7), generator=torch.Generator().manual_seed(77)
        )
        train, valid, data_hash = data[:16], data[16:], "fixture-v1"
        if args.valid_windows and args.valid_windows > len(valid):
            raise ValueError("Too few validation rows")
        valid = valid[: args.valid_windows]
    else:
        if args.data is None:
            raise ValueError("Supply --data from looplab.data")
        train, valid, data_hash = data_arrays(args.data, args.valid_windows)
        verify(args.model)
        model = Dory.from_folder(args.model, device)

    if args.steps * args.batch > len(train):
        raise ValueError(
            "Requested more windows than available. No implicit repetition."
        )
    update = Update(
        args.mode,
        model.width,
        model.hidden,
        seed=args.seed,
        rank=args.rank,
        site=args.site,
    ).to(device)
    n = sum(p.numel() for p in update.parameters())
    length = train.size(1) - 1
    lr = args.lr if args.lr is not None else (1e-5 if args.mode == "dense" else 1e-4)
    config = {
        "tiny": args.tiny,
        "revision": "fixture-v1" if args.tiny else SPEC["revision"],
        "data_sha256": data_hash,
        "mode": args.mode,
        "seed": args.seed,
        "batch": args.batch,
        "length": length,
        "passes": 4,
        "rank": update.rank if args.mode != "dense" else None,
        "site": args.site if args.mode in SINGLE else None,
        "initial_lr": None if args.match_rms else lr,
        "match_rms": args.match_rms,
        "checkpoint": args.checkpoint,
        "valid_windows": len(valid),
        "source": {
            f: digest(Path(__file__).with_name(f))
            for f in ("train.py", "backbone.py", "updates.py")
        },
    }
    print(json.dumps({"config": config, "params": n}), flush=True)
    opt = torch.optim.AdamW(
        update.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        foreach=False,
    )
    parity(model, update, train[: args.batch].to(device))
    if args.resume:
        state = torch.load(args.out / "last.pt", map_location="cpu", weights_only=True)
        summary = state["summary"]
        if config != summary["config"] or any(
            info.get(k) != summary["hardware"].get(k)
            for k in ("device", "name", "torch", "cuda_build")
        ):
            raise ValueError("Run configuration, software, hardware or data changed")
        if args.steps <= summary["step"]:
            raise ValueError("--steps must exceed the saved total when resuming")
        update.load_state_dict(state["update"])
        opt.load_state_dict(state["optimizer"])
        del state
    else:
        frozen = validate(model, None, valid, args.batch, device)
        summary = {
            "config": config,
            "params": n,
            "hardware": info,
            "step": 0,
            "seconds": 0.0,
            "frozen": frozen,
            "trace": [],
            "curve": [],
        }
        print(f"Frozen validation NLL {np.mean(frozen['all']):.6f}", flush=True)
        args.out.mkdir(parents=True, exist_ok=False)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for step in range(summary["step"] + 1, args.steps + 1):
        start = time.perf_counter()
        rows = train[(step - 1) * args.batch : step * args.batch].to(device)
        opt.zero_grad(set_to_none=True)
        loss = losses(model, rows, update, args.checkpoint).mean()
        balance = update.balance()
        objective = loss + 0.01 * balance
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            update.parameters(), 1.0, error_if_nonfinite=True
        )
        if not torch.isfinite(objective).item() or not norm.item() > 0:
            raise FloatingPointError("Invalid objective or no gradient")
        if args.match_rms and step == 1:
            opt.param_groups[0]["lr"] = update.calibrated_lr()
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        point = {
            "step": step,
            "seconds": elapsed,
            "nll": loss.item(),
            "balance": balance.item(),
            "norm": norm.item(),
            "lr": opt.param_groups[0]["lr"],
        }
        summary["trace"].append(point)
        summary["seconds"] += elapsed
        if step <= 2 or step % 10 == 0 or step == args.steps:
            print(json.dumps(point), flush=True)
        if step % args.eval_every and step != args.steps:
            continue
        routes = update.stats()
        opt.zero_grad(set_to_none=True)
        result = validate(model, update, valid, args.batch, device)
        targets = step * args.batch * length
        means = {key: float(np.mean(v)) for key, v in result.items()}
        summary["curve"].append(dict(step=step, targets=targets, **means))
        summary.update(
            step=step,
            targets=targets,
            valid=result,
            routes_last_train_batch=routes,
            targets_per_second=targets / summary["seconds"],
            peak_bytes=max(
                summary.get("peak_bytes", 0), torch.cuda.max_memory_allocated()
            )
            if device == "cuda"
            else None,
        )
        persist(
            args.out,
            {
                "summary": summary,
                "update": update.state_dict(),
                "optimizer": opt.state_dict(),
            },
        )
        print(
            json.dumps(
                {
                    "valid": means,
                    "targets": targets,
                    "peak_bytes": summary["peak_bytes"],
                    "targets_per_second": summary["targets_per_second"],
                }
            ),
            flush=True,
        )
    return summary


def positive(value):
    if int(value) <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return int(value)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tiny", action="store_true", help="synthetic CPU fixture, no downloads"
    )
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), help="default cuda for real weights"
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument(
        "--steps",
        type=positive,
        default=2,
        help="total updates, including resumed steps",
    )
    parser.add_argument("--batch", type=positive, default=1)
    parser.add_argument("--rank", type=positive)
    parser.add_argument("--site", type=positive, default=37)
    parser.add_argument("--lr", type=float)
    parser.add_argument(
        "--match-rms",
        action="store_true",
        help="calibrate single-site first step to 1e-5 RMS",
    )
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument(
        "--eval-every",
        type=positive,
        default=100,
        help="evaluate and save after N updates and at the end",
    )
    parser.add_argument(
        "--valid-windows", type=positive, help="debug only, first N validation windows"
    )
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        help="recompute blocks during backward to save activations",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse())
