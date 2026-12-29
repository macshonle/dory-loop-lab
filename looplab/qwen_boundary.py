"""Inference-only sensitivity to the optional text-window EOT delimiter.

Use the same validation documents, labels, checkpoints and final readout
as the primary scores. Omit the delimiter without replacing it by another
token. This changes input length and positions by one.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import qwen_train
from .fetch import digest


@torch.no_grad()
def bare(model, edit, rows):
    losses = []
    for row in rows.split(1):
        row = row.to(model.device)
        h = model.hidden(row[:, :-1], edit)
        out = model.logits(h.flatten(0, 1))
        losses.append(F.cross_entropy(out.float(), row[:, 1:].flatten(), reduction="none").cpu())
    return qwen_train.bands(torch.stack(losses))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=qwen_train.MODEL)
    p.add_argument("--fit", action="append", nargs=2, metavar=("NAME", "DIR"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or len(dict(args.fit)) != len(args.fit) or "frozen" in dict(args.fit):
        p.error("Use a fresh output and distinct non-frozen labels")
    torch.use_deterministic_algorithms(True)
    model = qwen_train.Text(args.model)
    panels = {task: qwen_train.data(task, 64000)[1] for task in ("curve", "long")}
    result = dict(source=qwen_train.source(), code=digest(__file__), revision=qwen_train.REV,
                  data={task: qwen_train.manifest(task) for task in panels}, results={})
    for name, path in [("frozen", None), *args.fit]:
        ckpt = Path(path) / "last.pt" if path else None
        edit = qwen_train.load(model, ckpt) if ckpt else None
        scores = {task: bare(model, edit, rows) for task, rows in panels.items()}
        result["results"][name] = dict(checkpoint=digest(ckpt) if ckpt else None, **scores)
        print(name, {task: sum(score["all"])/len(score["all"])
                     for task, score in scores.items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
