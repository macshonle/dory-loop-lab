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


def inputs(data, bos):
    x = data[:, :-1]
    return F.pad(x, (1, 0), value=1) if bos else x


def losses(model, data, update=None, checkpoint=False, bos=False, mask_first=0):
    """Keep all input context. Each retained logit predicts its original target."""
    if not 0 <= mask_first < data.size(1) - 1:
        raise ValueError("mask_first must leave at least one target")
    if update is not None:
        update.reset(bos=bos)
    logits = model(
        inputs(data, bos), passes=4, intervention=update, checkpoint=checkpoint
    )
    if bos or mask_first:
        logits = logits[:, int(bos) + mask_first :]
    return F.cross_entropy(
        logits.float().flatten(0, 1),
        data[:, 1 + mask_first :].reshape(-1),
        reduction="none",
    ).reshape(len(data), -1)


@torch.no_grad()
def validate(model, update, valid, batch, device, bos=False):
    training = update.training if update is not None else False
    if update is not None:
        update.eval()
    try:
        pieces = [
            losses(model, rows.to(device), update, bos=bos).cpu()
            for rows in valid.split(batch)
        ]
    finally:
        if update is not None:
            update.train(training)
    x = torch.cat(pieces)
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite validation loss")
    metrics = {
        "all": x.mean(1).tolist(),
        "first4": x[:, :4].mean(1).tolist(),
        "rest": x[:, 4:].mean(1).tolist(),
    }
    if x.size(1) == 64:
        metrics["last32"] = x[:, 32:].mean(1).tolist()
    return metrics


@torch.no_grad()
def parity(model, update, rows, bos=False):
    ids = inputs(rows, bos)
    native = model(ids)
    update.reset(bos=bos)
    edited = model(ids, intervention=update)
    if (
        not torch.equal(
            native.contiguous().view(torch.uint8), edited.contiguous().view(torch.uint8)
        )
        or not torch.isfinite(native).all()
    ):
        raise ValueError("Zero-update logits disagree with frozen model")
    update.reset()


def lr_factor(step, horizon, schedule, warmup_steps, min_lr_ratio):
    """One-based updates. The peak is reached on the last warmup step."""
    if step <= warmup_steps:
        return step / warmup_steps
    if schedule == "constant" or horizon == 1:
        return 1.0
    peak = max(1, warmup_steps)
    progress = (step - peak) / (horizon - peak)
    return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2


def optimizer(update, lr, ratio):
    if ratio == 1:
        params = update.parameters()
    else:
        base, output = [], []
        for name, p in update.named_parameters():
            (output if name.split(".")[-1] in ("bu", "bd", "b") else base).append(p)
        if not output:
            raise ValueError("--lora-plus-ratio requires LoRA factors")
        params = [{"params": base}, {"params": output, "lr": lr * ratio}]
    return torch.optim.AdamW(
        params, lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, foreach=False
    )


def recipe(args):
    if not math.isfinite(args.lora_plus_ratio) or args.lora_plus_ratio <= 0:
        raise ValueError("--lora-plus-ratio must be finite and positive")
    if args.warmup_steps < 0 or not 0 <= args.min_lr_ratio <= 1:
        raise ValueError("Invalid warmup or minimum LR ratio")
    if not math.isfinite(args.bias_step) or args.bias_step <= 0:
        raise ValueError("--bias-step must be finite and positive")
    if args.mask_first < 0:
        raise ValueError("--mask-first must be nonnegative")
    if args.mode in ("sparse", "dense") and (args.rslora or args.lora_plus_ratio != 1):
        raise ValueError("Scaling and asymmetric rates require LoRA factors")
    if args.balance_mode == "bias" and args.mode in (*SINGLE, "static", "s0"):
        raise ValueError("Bias balancing requires a router")
    horizon = args.schedule_steps
    if args.schedule == "cosine":
        horizon = horizon or args.steps
        if horizon < args.steps or args.warmup_steps >= horizon:
            raise ValueError("Cosine horizon must cover training and exceed warmup")
    elif horizon is not None or args.min_lr_ratio:
        raise ValueError("--schedule-steps and --min-lr-ratio require cosine")
    return {
        "schedule": args.schedule,
        "schedule_steps": horizon,
        "warmup_steps": args.warmup_steps,
        "min_lr_ratio": args.min_lr_ratio,
        "bos": args.bos,
        "mask_first": args.mask_first,
        "balance_mode": args.balance_mode,
        "bias_step": args.bias_step,
        "rslora": args.rslora,
        "s0": args.s0 or args.mode == "s0",
        "attention_rank": args.attention_rank,
        "lora_plus_ratio": args.lora_plus_ratio,
    }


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
    options = recipe(args)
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
    if args.mask_first >= train.size(1) - 1:
        raise ValueError("--mask-first must leave at least one supervised prediction")
    update = Update(
        args.mode,
        model.width,
        model.hidden,
        seed=args.seed,
        rank=args.rank,
        site=args.site,
        balance_mode=args.balance_mode,
        bias_step=args.bias_step,
        rslora=args.rslora,
        shape=model.shape,
        attention_rank=args.attention_rank,
        s0=options["s0"],
    ).to(device)
    n = sum(p.numel() for p in update.parameters())
    length = train.size(1) - 1
    lr = args.lr if args.lr is not None else (1e-5 if args.mode == "dense" else 1e-4)
    config = {
        **options,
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
        "balance_coefficient": 0.01 if args.balance_mode == "loss" else 0.0,
        "source": {
            f: digest(Path(__file__).with_name(f))
            for f in ("train.py", "backbone.py", "updates.py")
        },
    }
    print(json.dumps({"config": config, "params": n}), flush=True)
    opt = optimizer(update, lr, args.lora_plus_ratio)
    parity(model, update, train[: args.batch].to(device), bos=args.bos)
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
        lr = summary["base_lr"]
        del state
    else:
        frozen = validate(model, None, valid, args.batch, device, bos=args.bos)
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
        loss = losses(
            model, rows, update, args.checkpoint, args.bos, args.mask_first
        ).mean()
        balance = update.balance()
        objective = (
            loss + config["balance_coefficient"] * balance
            if args.balance_mode == "loss"
            else loss
        )
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            update.parameters(), 1.0, error_if_nonfinite=True
        )
        if not torch.isfinite(objective).item() or not norm.item() > 0:
            raise FloatingPointError("Invalid objective or no gradient")
        if args.match_rms and step == 1:
            lr = update.calibrated_lr(lora_plus_ratio=args.lora_plus_ratio)
        factor = lr_factor(
            step,
            options["schedule_steps"],
            args.schedule,
            args.warmup_steps,
            args.min_lr_ratio,
        )
        opt.param_groups[0]["lr"] = lr * factor
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = lr * factor * args.lora_plus_ratio
        evaluating = step % args.eval_every == 0 or step == args.steps
        if evaluating:
            # Compare the expert functions that actually processed this batch.
            if device == "cuda":
                torch.cuda.synchronize()
            diagnostics_start = time.perf_counter()
            routes = update.stats()
            start += time.perf_counter() - diagnostics_start
        opt.step()
        update.step_bias()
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
        if len(opt.param_groups) > 1:
            point["lr_b"] = opt.param_groups[1]["lr"]
        summary["trace"].append(point)
        summary["seconds"] += elapsed
        if step <= 2 or step % 10 == 0 or step == args.steps:
            print(json.dumps(point), flush=True)
        if not evaluating:
            continue
        opt.zero_grad(set_to_none=True)
        result = validate(model, update, valid, args.batch, device, bos=args.bos)
        targets = step * args.batch * length
        means = {key: float(np.mean(v)) for key, v in result.items()}
        summary["curve"].append(dict(step=step, targets=targets, **means))
        summary.update(
            base_lr=lr,
            processed_tokens=step * args.batch * (length + int(args.bos)),
            supervised_targets=step * args.batch * (length - args.mask_first),
            supervised_targets_per_second=step
            * args.batch
            * (length - args.mask_first)
            / summary["seconds"],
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
    parser.add_argument("--mode", choices=(*MODES, "s0"), required=True)
    parser.add_argument("--s0", action="store_true", help="Also learn each recurrent GDP initial state")
    parser.add_argument("--attention-rank", type=positive, help="Per-visit Q/K/V/O rank, multiplier one")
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
        "--schedule", choices=("constant", "cosine"), default="constant"
    )
    parser.add_argument(
        "--schedule-steps",
        type=positive,
        help="Fix cosine horizon across an interrupted run (default --steps)",
    )
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.0)
    parser.add_argument(
        "--bos", action="store_true", help="Add BOS 1 before each input window"
    )
    parser.add_argument(
        "--mask-first",
        type=int,
        default=0,
        help="Skip the first N training targets only, retaining input context",
    )
    parser.add_argument(
        "--balance-mode", choices=("loss", "none", "bias"), default="loss"
    )
    parser.add_argument("--bias-step", type=float, default=0.001)
    parser.add_argument("--rslora", action="store_true")
    parser.add_argument(
        "--lora-plus-ratio",
        type=float,
        default=1.0,
        help="B factor learning rate divided by base learning rate",
    )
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
