"""Score 512-target bands or benchmark 65-input eager prefill on saved fits."""

import argparse
import json
from pathlib import Path

import torch

from . import paper_controls as controls, paper_fit as fit
from .backbone import Dory
from .fetch import DEFAULT, SPEC, digest, verify
from .gdp_cuda import fused
from .qa import check_run, load_update


def read(folder, model):
    summary = json.loads((folder / "summary.json").read_bytes())
    c = summary["config"]
    if "regime" in c:
        return fit.load(folder, model)
    checked = check_run(folder, False)
    if c["data_sha256"] != fit.CURVE or not c["bos"] or checked["targets"] != 64000:
        raise ValueError("Expected a verified 64k BOS fit")
    return load_update(folder, checked, model, "cuda")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("bands", "prefill"))
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--fit", action="append", nargs=2, metavar=("LABEL", "DIRECTORY"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if len(dict(args.fit)) != len(args.fit) or "frozen" in dict(args.fit):
        p.error("Supply a distinct non-frozen label for each fit")
    long = args.action == "bands"
    torch.use_deterministic_algorithms(True)
    verify(args.model)
    _, valid, sha = fit.arrays(Path("data/paper-b-v1" if long else "data/curve-v1"), long)
    model = Dory.from_folder(args.model, "cuda")
    output = dict(data=sha, model=SPEC["revision"], action=args.action, results={},
                  code=digest(__file__), sources=fit.sources(), gdp=fit.backend())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with fused(model):
        for name, path in [("frozen", None), *args.fit]:
            update = read(Path(path), model) if path else None
            stamp = digest(Path(path) / "last.pt") if path else None
            with controls.installed(model, update):
                if long:
                    metrics = controls.validate(model, update, valid)
                    print(name, fit.describe(metrics), flush=True)
                else:
                    metrics = fit.overhead(model, update, valid[:1].cuda())
                    print(name, metrics["median_ms"], metrics["peak"], flush=True)
            output["results"][name] = dict(checkpoint=stamp, metrics=metrics)
            del update
    with args.out.open("x", encoding="utf8") as f:
        json.dump(output, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
