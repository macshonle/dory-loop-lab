"""Measure early gradients on a short training prefix. Never writes a model."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .backbone import Dory
from .boundary import BOS
from .fetch import DEFAULT, SPEC, verify
from .probe import hardware
from .train import data_arrays, losses, parity
from .updates import Update


def _norm(grads):
    return torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g) for g in grads])
    ).item()


def _measure(loss, named):
    # No accumulation into .grad. Keep one forward for all four questions.
    grads = torch.autograd.grad(loss, tuple(named.values()), retain_graph=True)
    routers = [g for k, g in zip(named, grads) if k.startswith("routers.")]
    return {"loss": loss.item(), "all": _norm(grads), "router": _norm(routers)}


@torch.no_grad()
def _support(update):
    # Top-two effective support is bounded by 1 and 2. Use every token-visit.
    gates = torch.cat([w for _, w, _ in update._routes.values()])
    ess = gates.square().sum(1).reciprocal()
    return {
        "token_visits": len(gates),
        "mean_support": ess.mean().item(),
        "fraction_below_1_1": (ess < 1.1).float().mean().item(),
    }


def paired_history(model, update, rows, checkpoint=False):
    """No updates. Compare unaltered targets at the same padded input shape."""
    device = next(model.parameters()).device
    named = dict(update.named_parameters())
    for index, row in enumerate(rows, 2):
        row = row[None].to(device)
        record = {"row": index}
        for arm, left in (("no_marker", 0), ("bos", 1)):
            update.reset()
            tokens = F.pad(row[:, :-1], (left, 1 - left), value=BOS if left else 0)
            logits = model(tokens, passes=4, intervention=update, checkpoint=checkpoint)
            scores = logits[0, left : left + row.size(1) - 1].float()
            nll = F.cross_entropy(scores, row[0, 1:], reduction="none")
            record[arm] = {
                "first": _measure(nll[0] / nll.numel(), named),
                "rest": _measure(nll[1:].sum() / nll.numel(), named),
            }
            del nll, scores, logits
        yield record


def audit(model, update, rows, checkpoint=False, balance=0.01):
    """Yield pre-update diagnostics. One complete window per AdamW step."""
    if not update.routers or rows.ndim != 2 or rows.shape[1] < 3 or not len(rows):
        raise ValueError("Expected routed LoRA and windows with at least two targets")
    if balance not in (0.0, 0.01):
        raise ValueError("Use the reference balance coefficient or zero")
    device = next(model.parameters()).device
    parity(model, update, rows[:1].to(device))
    named = dict(update.named_parameters())
    opt = torch.optim.AdamW(
        update.parameters(),
        lr=1e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        foreach=False,
    )
    for step, row in enumerate(rows, 1):
        opt.zero_grad(set_to_none=True)
        nll = losses(model, row[None].to(device), update, checkpoint).flatten()
        task = nll.mean()
        auxiliary = balance * update.balance()
        # Both parts have denominator T. Their gradients add as vectors.
        record = {
            "step": step,
            "targets": nll.numel(),
            "first": _measure(nll[0] / nll.numel(), named),
            "rest": _measure(nll[1:].sum() / nll.numel(), named),
            "task": _measure(task, named),
            # The final FFN's factors are downstream of every balancing term.
            "aux": {
                "loss": auxiliary.item(),
                "router": _norm(
                    torch.autograd.grad(
                        auxiliary, tuple(update.routers.values()), retain_graph=True
                    )
                ),
            },
            "routing": _support(update),
        }
        (task + auxiliary).backward()
        record["preclip"] = torch.nn.utils.clip_grad_norm_(
            update.parameters(), 1.0, error_if_nonfinite=True
        ).item()
        opt.step()
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="Synthetic CPU fixture")
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument(
        "--mode", choices=("separate", "pool", "shared"), default="separate"
    )
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--steps", type=int, choices=range(1, 17), default=8)
    parser.add_argument("--balance", type=float, choices=(0.0, 0.01), default=0.01)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument(
        "--pairs",
        action="store_true",
        help="Use one update and probe the rest at fixed weights",
    )
    args = parser.parse_args()
    device = args.device or ("cpu" if args.tiny else "cuda")
    if args.tiny:
        if args.data or device != "cpu":
            parser.error("Tiny mode uses synthetic rows on CPU")
        torch.set_num_threads(1)
        model = Dory.tiny()
        rows = torch.randint(
            0, 128, (20, 7), generator=torch.Generator().manual_seed(77)
        )[:16]
        revision = data_id = "fixture-v1"
    else:
        if not args.data:
            parser.error("Specify --data or use --tiny")
        rows, _, data_id = data_arrays(args.data, None)
        verify(args.model)
        revision = SPEC["revision"]
        hardware(device)
        model = Dory.from_folder(args.model, device)
    if args.steps > len(rows):
        parser.error("Too few training rows")
    if args.pairs and args.steps < 2:
        parser.error("Paired mode needs at least two rows")
    update = Update(args.mode, model.width, model.hidden, seed=args.seed).to(device)
    print(
        json.dumps(
            {
                "hardware": hardware(device),
                "revision": revision,
                "data_sha256": data_id,
                "mode": args.mode,
                "seed": args.seed,
                "balance": args.balance,
                "steps": args.steps,
                "checkpoint": args.checkpoint,
                "pairs": args.pairs,
            }
        ),
        flush=True,
    )
    n = 1 if args.pairs else args.steps
    for record in audit(model, update, rows[:n], args.checkpoint, args.balance):
        print(json.dumps(record, allow_nan=False), flush=True)
    if args.pairs:
        update.zero_grad(set_to_none=True)
        for record in paired_history(
            model, update, rows[1 : args.steps], args.checkpoint
        ):
            print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
