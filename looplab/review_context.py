"""B3 for Qwen. Run the B5.4 bare training path on matched 512-label rows.

Use the existing fit function so the B5.3 and B5.4 provenance checks and
evaluation seals continue to validate the unmodified historical trainer.
"""

import argparse
from pathlib import Path

import torch

from . import qwen_train as train

SEEDS = (421, 422, 423)
REGIMES = ("long", "reset")


def settings(task, arm, seed, out):
    if task not in REGIMES or arm not in train.ARMS or seed not in SEEDS:
        raise ValueError("Expected a matched B3 arm and seed")
    return argparse.Namespace(
        model=train.MODEL, task=task, arm=arm, seed=seed, budget=64000,
        lr=1e-4, lr_s0=1e-5 if arm != "D" else None,
        lr_d=3e-4 if arm != "s0" else None, no_eot_boundary=True, out=out,
    )


def check_rows(rows):
    if len(rows) != 125:
        raise ValueError("Expected 125 steps")
    for row in rows:
        if tuple(row.shape) != (1, 513):
            raise ValueError("Expected 512 adjacent predictions")
        pieces = train.partition(row, 64)
        data = [train.prepare(t, "cpu", True) for t in pieces]
        if (not torch.equal(torch.cat([x for x, _, _ in data], 1), row[:, :-1])
                or not torch.equal(torch.cat([y for _, _, y in data]), row[0, 1:])):
            raise ValueError("Reset changed an input or target")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=REGIMES)
    p.add_argument("arm", choices=train.ARMS)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--out", type=Path, required=True)
    args = settings(**vars(p.parse_args()))
    torch.use_deterministic_algorithms(True)
    rows, valid = train.data(args.task, args.budget)
    check_rows(rows)
    if tuple(valid.shape) != (32, 513):
        raise ValueError("Expected 32 long validation documents")
    train.fit(args)


if __name__ == "__main__":
    main()
