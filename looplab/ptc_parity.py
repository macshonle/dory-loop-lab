"""Real CUDA audit of two masked AdamW steps against the literal BF16 model."""

from contextlib import nullcontext
import hashlib
import json
import time

import torch

from . import ptc_train as pt


def fingerprint(tensors):
    if isinstance(tensors, torch.Tensor):
        tensors = [tensors]
    sha = hashlib.sha256()
    for x in tensors:
        if not torch.isfinite(x).all().item():
            raise FloatingPointError("Nonfinite parity tensor")
        sha.update(str((tuple(x.shape), x.dtype)).encode())
        sha.update(x.detach().contiguous().view(torch.uint8).cpu().numpy())
    return sha.hexdigest()


def trial(model, cfg, rows, fast):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    update = pt.make_update(model, cfg)
    opt = pt.train.optimizer(update, cfg["initial_lr"], 1)
    records = []
    with pt.fused(model) if fast else nullcontext():
        for i, row in enumerate(rows, 1):
            observed = {}
            if i > 1 and cfg["s0"] and not all(
                torch.count_nonzero(x) for x in update.initial_states.values()
            ):
                raise ValueError("Expected nonzero S0 after step one")
            point = pt.step(model, update, opt, row, cfg, i,
                            lambda key, value: observed.update({key: fingerprint(value)}))
            records.append(dict(**point, hashes=observed))
            print(json.dumps(dict(arm=cfg["arm"], fused=fast, **point,
                                  seconds=time.perf_counter()-start,
                                  peak=torch.cuda.max_memory_allocated())), flush=True)
    return records


def main():
    torch.use_deterministic_algorithms(True)
    p = pt.parser()
    p.add_argument("--arms", choices=pt.ARMS, nargs="+", default=pt.ARMS)
    args = p.parse_args()
    pt.train.hardware("cuda")
    rows, _ = pt.ptc_data.load(args.data, args.model, 64000)
    pt.verify(args.model)
    model = pt.Dory.from_folder(args.model, "cuda")
    for arm in args.arms:
        cfg = pt.config(arm, args.seed, 64000)
        # Run the fast path first to catch memory issues on the longest row.
        got = trial(model, cfg, rows[:2], True)
        if arm == "s0-D":
            trial(model, cfg, [max(rows, key=lambda row: len(row.ids))], True)
        expected = trial(model, cfg, rows[:2], False)
        if got != expected:
            raise AssertionError((got, expected))
        print(json.dumps(dict(arm=arm, exact=got)), flush=True)


if __name__ == "__main__":
    main()
