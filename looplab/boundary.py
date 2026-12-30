"""Post-hoc K4 check of BOS sensitivity using identical validation targets."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .backbone import Dory
from .fetch import DEFAULT, digest, verify
from .probe import hardware
from .qa import check_run, load_update
from .train import data_arrays, positive

BOS = 1
METRICS = ("first", "two_to_four", "five_onward", "all")


@torch.inference_mode()
def token_losses(model, rows, bos, update=None):
    """Keep forward shapes identical. The right pad is strictly after all scored queries."""
    x, y = rows[:, :-1], rows[:, 1:]
    if update is not None:
        update.reset()
    x = F.pad(x, (1, 0), value=BOS) if bos else F.pad(x, (0, 1), value=0)
    logits = model(x, passes=4, intervention=update)
    logits = logits[:, 1:] if bos else logits[:, :-1]
    nll = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")
    if not torch.isfinite(nll).all():
        raise FloatingPointError("Invalid next-token loss")
    return nll.cpu()


def score(model, valid, device, batch, update=None):
    results = {}
    for arm in ("regular", "bos"):
        losses = torch.cat(
            [
                token_losses(model, rows.to(device), arm == "bos", update)
                for rows in valid.split(batch)
            ]
        ).double()
        results[arm] = torch.stack(
            (
                losses[:, 0],
                losses[:, 1:4].mean(1),
                losses[:, 4:].mean(1),
                losses.mean(1),
            ),
            dim=1,
        )
    return results


def summarize(scores):
    return {
        key: {
            "mean": dict(zip(METRICS, values.mean(0).tolist(), strict=True)),
            "rows": dict(zip(METRICS, values.T.tolist(), strict=True)),
        }
        for key, values in scores.items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--valid-windows", type=positive, help="first N validation windows"
    )
    parser.add_argument("--batch", type=positive, default=1)
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument(
        "--tiny", action="store_true", help="CPU synthetic fixture only"
    )
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    if len({p.name for p in args.runs}) != len(args.runs):
        raise ValueError("Use distinct run directory names")
    device = args.device or ("cpu" if args.tiny else "cuda")
    if args.tiny:
        if args.data is not None or device != "cpu":
            parser.error("--tiny uses internal CPU data")
        torch.set_num_threads(1)
        rows = torch.randint(
            0, 128, (20, 7), generator=torch.Generator().manual_seed(77)
        )
        train, valid, data_hash = (
            rows[:16],
            rows[16:][: args.valid_windows],
            "fixture-v1",
        )
        if args.valid_windows and len(valid) != args.valid_windows:
            raise ValueError("Too few validation rows")
    else:
        if not args.data:
            parser.error("Supply --data from training")
        train, valid, data_hash = data_arrays(args.data, args.valid_windows)
    runs = {p: check_run(p, args.tiny) for p in args.runs}
    for path, summary in runs.items():
        cfg = summary["config"]
        if (
            cfg["data_sha256"] != data_hash
            or cfg["length"] != valid.size(1) - 1
            or summary["step"] * cfg["batch"] > len(train)
        ):
            raise ValueError(f"Training manifest or budget mismatch for {path.name}")
    meta = hardware(device)
    if args.tiny:
        model = Dory.tiny()
    else:
        verify(args.model)
        model = Dory.from_folder(args.model, device)
    frozen = score(model, valid, device, args.batch)
    report = {
        "exploratory": True,
        "passes": 4,
        "bos_id": BOS,
        "hardware": meta,
        "data_sha256": data_hash,
        "batch": args.batch,
        "valid_windows": len(valid),
        "length": valid.size(1) - 1,
        "frozen": summarize(frozen),
        "runs": {},
        "interpretation": "Nats per target in validation file order. Negative deltas favor the fitted model. Positive interaction means less benefit with BOS.",
    }
    for path, summary in runs.items():
        update = load_update(path, summary, model, device)
        fitted = score(model, valid, device, args.batch, update)
        del update
        delta = {arm: fitted[arm] - frozen[arm] for arm in frozen}
        delta["interaction"] = delta["bos"] - delta["regular"]
        report["runs"][path.name] = {
            "config": summary["config"],
            "training_targets": summary["targets"],
            "checkpoint_sha256": digest(path / "last.pt"),
            "nll": summarize(fitted),
            "vs_frozen": summarize(delta),
        }
        print(
            path.name,
            {k: v["mean"] for k, v in report["runs"][path.name]["vs_frozen"].items()},
            flush=True,
        )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
