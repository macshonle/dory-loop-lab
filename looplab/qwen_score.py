"""B5.2 long validation and prefill, or B5.3 retention with --no-timing.

The validation path always uses the original adapter. The merged measurement
includes the full forward and final head projection but excludes folding time.
"""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from . import qwen_data, qwen_fetch, qwen_model, qwen_train
from .fetch import digest
from .ptc_parity import fingerprint


def _forward(model, edit, ids):
    return model.logits(model.hidden(ids, edit)[:, -1])


def _timing(model, edit, ids):
    for _ in range(3):
        _forward(model, edit, ids)
    torch.cuda.synchronize()
    ms = []
    for _ in range(21):
        start = time.perf_counter()
        result = _forward(model, edit, ids)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - start) * 1000)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite prefill logits")
    return dict(median_ms=statistics.median(ms), ms=ms), result.cpu()


@torch.no_grad()
def prefill(model, edit, prompts):
    """Measure the same preloaded rows in both modes. Check BF16 merge drift."""
    reference, raw = {}, {}
    for n, ids in prompts.items():
        raw[n], reference[n] = _timing(model, edit, ids)
    if edit is None or not len(edit.a):
        return dict(unmerged=raw)
    merged = {}
    with model.merged(edit) as folded:
        for n, ids in prompts.items():
            measured, y = _timing(model, folded, ids)
            x = reference[n]
            merged[n] = dict(
                **measured, max_abs=(y.float() - x.float()).abs().max().item(),
                same_top1=torch.equal(y.argmax(-1), x.argmax(-1)),
            )
    # A single model is reused across fits. Verify restoration outside timing.
    for n, ids in prompts.items():
        if not torch.equal(reference[n], _forward(model, edit, ids).cpu()):
            raise ValueError("Unmerged logits changed after releasing merged weights")
    return dict(unmerged=raw, merged=merged)


def _validation(task):
    _, rows = qwen_train.data(task, 64000)
    if rows.shape != ((32, 513) if task == "long" else (128, 65)) or rows.dtype != torch.long:
        raise ValueError("Wrong Qwen validation geometry")
    return rows


def _sources():
    return {**qwen_train.source(), "qwen_score.py": digest(__file__)}


def _verify(checkpoint, edit, metrics):
    summary = json.loads(checkpoint.with_name("summary.json").read_bytes())
    if fingerprint(list(edit.parameters())) != summary["weights"]:
        raise ValueError("Changed adapter tensors")
    if summary["config"]["task"] in ("long", "reset") and summary["valid"] != metrics:
        raise ValueError("Changed 512-target validation replay")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=qwen_fetch.MODEL)
    parser.add_argument("--fit", action="append", nargs=2, metavar=("NAME", "DIR"), default=[])
    parser.add_argument("--no-timing", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if "frozen" in dict(args.fit) or len(dict(args.fit)) != len(args.fit):
        parser.error("Use unique labels, excluding frozen")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.use_deterministic_algorithms(True)
    rows = _validation("long")
    model = qwen_model.Text(args.model)
    prompts = {} if args.no_timing else {
        "65": qwen_train.prepare(_validation("curve")[:1], model.device)[0],
        "513": qwen_train.prepare(rows[:1], model.device)[0],
    }
    output = dict(
        revision=qwen_fetch.REV, data=qwen_data.PIN[512], sources=_sources(),
        prefill_data={} if not prompts else {str(n + 1): v for n, v in qwen_data.PIN.items()},
        hardware=qwen_train.hardware(), batch=1, eot=qwen_model.EOT, results={},
    )
    for label, folder in [("frozen", None), *args.fit]:
        checkpoint = Path(folder) / "last.pt" if folder else None
        stamp = digest(checkpoint) if checkpoint else None
        edit = qwen_train.load(model, checkpoint) if checkpoint else None
        metrics = qwen_train.validate(model, edit, rows)
        if checkpoint:
            _verify(checkpoint, edit, metrics)
        means = {k: statistics.mean(v) for k, v in metrics.items()}
        frozen = output["results"]["frozen"]["means"] if checkpoint else means
        drift = {k: v - frozen[k] for k, v in means.items()}
        timing = prefill(model, edit, prompts) if prompts else {}
        if checkpoint and digest(checkpoint) != stamp:
            raise ValueError("Checkpoint changed during measurement")
        output["results"][label] = dict(
            checkpoint=stamp, metrics=metrics, means=means, drift=drift, prefill=timing,
        )
        print(label, means, {
            mode: {n: v["median_ms"] for n, v in times.items()} for mode, times in timing.items()
        }, flush=True)
        del edit
    if _sources() != output["sources"]:
        raise ValueError("Source changed during scoring")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(output, allow_nan=False, indent=2)
    with args.out.open("x", encoding="utf8") as stream:
        stream.write(raw + "\n")


if __name__ == "__main__":
    main()
