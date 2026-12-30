"""Generate, execute or verify offline PTC fixtures, and export training traces."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ..fetch import DEFAULT, SPEC, digest
from . import lookups, workflows
from .sandbox import LOCK, compact, trial
from .traces import prompt, record

FAMILIES = {"knowledge": lookups, "workflow": workflows}


def attempt(task, code, seed, split):
    # Paired timeout worlds must also agree on all guest-visible random draws.
    public_seed = seed // 2 if isinstance(task, workflows.Workflow) else seed
    return trial(task, code, seed=public_seed, split=split)


def verify(model, out, seeds):
    from tokenizers import Tokenizer

    path = model / "tokenizer.json"
    if digest(path) != SPEC["files"]["tokenizer.json"]["sha256"]:
        raise ValueError("Wrong tokenizer")
    if out.exists():
        raise FileExistsError(out)
    tok = Tokenizer.from_file(str(path))
    counts = {}
    costs = Counter()
    violations = 0
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as td:
        dest = Path(td) / "verified"
        dest.mkdir()
        data = dest / "train.jsonl"
        with data.open("wb") as trace:
            for family, mod in FAMILIES.items():
                if set(mod.TEMPLATES["train"]) & set(mod.TEMPLATES["heldout"]):
                    raise ValueError("Shared template ID")
                for split in ("train", "heldout"):
                    for renamed in (False, True):
                        key = f"{family}/{split}/" + (
                            "renamed" if renamed else "original"
                        )
                        group = Counter()
                        for template in mod.TEMPLATES[split]:
                            for i in range(seeds):
                                seed = (420 if split == "train" else 10420) + i
                                task = mod.generate(
                                    seed, split, template=template, renamed=renamed
                                )
                                identity = {
                                    "family": family,
                                    "split": split,
                                    "template": template,
                                    "seed": seed,
                                    "renamed": renamed,
                                }
                                code = task.reference
                                result = attempt(task, code, seed, split)
                                if not result["score"]["passed"]:
                                    raise RuntimeError(
                                        f"Reference failed {identity} {result}"
                                    )
                                group.update(
                                    {"passed": 1, "calls": len(result["events"])}
                                )
                                for field in ("commits", "write_attempts", "retries"):
                                    if field in result["score"]:
                                        group[field] += result["score"][field]
                                # Controls must fail through grading. Never expose the reference to them.
                                control = mod.generate(
                                    seed, split, template=template, renamed=renamed
                                )
                                noop = attempt(control, "return null", seed, split)
                                if not noop["ok"]:
                                    raise RuntimeError(
                                        "No-op control failed to execute"
                                    )
                                violations += int(noop["score"]["passed"])
                                group["noops"] += 1
                                if split == "train" and not renamed:
                                    row = record(task, code, result, tok, identity)
                                    if not sum(row["retrieved_mask"]):
                                        raise ValueError(
                                            "Reference has no observations"
                                        )
                                    trace.write((compact(row) + "\n").encode())
                                    costs.update(
                                        {
                                            "examples": 1,
                                            "total": len(row["input_ids"]),
                                            "supervised": sum(row["loss_mask"]),
                                            "retrieved": sum(row["retrieved_mask"]),
                                        }
                                    )
                        counts[key] = dict(group)
                        print(key, dict(group), flush=True)
        if violations:
            raise RuntimeError(f"{violations} no-op false positives")
        meta = {
            "seed_count": seeds,
            "cells": counts,
            "noop_passes": violations,
            "training_tokens": dict(costs),
            "training_sha256": digest(data),
            "lock_sha256": LOCK,
            "tokenizer_sha256": digest(path),
            "sources": {
                p.name: digest(p)
                for p in sorted(Path(__file__).parent.iterdir())
                if p.suffix in (".py", ".mjs")
            },
        }
        (dest / "manifest.json").write_bytes((compact(meta) + "\n").encode())
        dest.rename(out)
        print(compact(meta))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(dest="mode", required=True)
    check = modes.add_parser(
        "verify", help="check reference and no-op controls and export training programs"
    )
    check.add_argument("--model", type=Path, default=DEFAULT)
    check.add_argument("--out", type=Path, default=Path("runs/ptc-v1"))
    check.add_argument("--seeds", type=int, default=4)
    case = modes.add_parser(
        "case", help="show a task prompt or run a local script on a fresh fixture"
    )
    case.add_argument("--family", choices=FAMILIES, required=True)
    case.add_argument("--split", choices=["train", "heldout"], default="heldout")
    case.add_argument("--template")
    case.add_argument("--seed", type=int, default=10421)
    case.add_argument("--renamed", action=argparse.BooleanOptionalAction, default=None)
    sol = case.add_mutually_exclusive_group()
    sol.add_argument("--script", type=Path)
    sol.add_argument("--reference", action="store_true")
    args = ap.parse_args(argv)
    if args.mode == "verify":
        if not 1 <= args.seeds <= 10000:
            ap.error("Choose 1 through 10,000 seeds")
        verify(args.model, args.out, args.seeds)
        return
    task = FAMILIES[args.family].generate(
        args.seed, args.split, template=args.template, renamed=args.renamed
    )
    if not (args.script or args.reference):
        print(prompt(task))
    else:
        code = (
            task.reference if args.reference else args.script.read_text(encoding="utf8")
        )
        print(json.dumps(attempt(task, code, args.seed, args.split), indent=2))


if __name__ == "__main__":
    main()
