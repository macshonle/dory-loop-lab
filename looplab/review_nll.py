"""Paired text contrasts from B3 and B1, conditional on the fitted seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from .pointers import paired_deltas

SEEDS = (421, 422, 423)
LONG = ("rest", "65-128", "129-256", "257-512")
SHORT = ("rest", "last32")
CONTRASTS = (("Joint", "D"), ("Joint", "S0"), ("S0", "D"))


def read(path):
    return json.loads(path.read_bytes())


def matrix(paths, bands, n):
    runs = [read(p / "summary.json") for p in paths]
    if (tuple(s["config"]["seed"] for s in runs) != SEEDS
            or any(s["targets"] != 64000 for s in runs)):
        raise ValueError("Unmatched seeds or budgets")
    values = np.array([[s["valid"][k] for k in bands] for s in runs])
    if values.shape != (3, len(bands), n) or not np.isfinite(values).all():
        raise ValueError("Incomplete validation")
    return values


def intervals(x, bands):
    """Resample matching documents, never pooled seed × document rows."""
    result = {}
    for band, delta in zip(bands, x.mean(axis=0), strict=True):
        stats = paired_deltas(delta)
        result[band] = {k: stats[k] for k in ("n", "mean", "ci95")}
    return result


def context(root):
    fixed = read(root / "s0-D-421-1e-5-bare.json")["results"]["frozen"]["long"]
    frozen = np.asarray([[fixed[k] for k in LONG]])
    arms = {"S0": "s0", "D": "D", "Joint": "s0-D"}
    contrast = CONTRASTS + tuple((x, "Frozen") for x in arms)
    out = {}
    by_regime = {}
    for regime in ("long", "reset"):
        data = {"Frozen": frozen}
        for name, arm in arms.items():
            paths = [root / "fits" / f"{regime}-{arm}-{s}" for s in SEEDS]
            for p in paths:
                c = read(p / "summary.json")["config"]
                expected = (regime, arm, 125, None, 1e-5 if arm != "D" else None,
                            3e-4 if arm != "s0" else None)
                if tuple(c[k] for k in ("task", "arm", "steps", "boundary", "lr_s0", "lr_d")) != expected:
                    raise ValueError("Wrong B3 fit")
            data[name] = matrix(paths, LONG, 32)
        by_regime[regime] = data
        out[regime] = {k: intervals(a, LONG) for k, a in data.items()}
        for a, b in contrast:
            out[regime][f"{a}-{b}"] = intervals(data[a] - data[b], LONG)
    change = {k: by_regime["long"][k] - by_regime["reset"][k] for k in arms}
    out["long-reset"] = {k: intervals(v, LONG) for k, v in change.items()}
    for a, b in CONTRASTS:
        out["long-reset"][f"{a}-{b}"] = intervals(change[a] - change[b], LONG)
    return out


def bracket(root):
    old = read(Path("runs/b05/b1.json"))
    data = {
        name: matrix([Path(r["folder"]) for r in old[k]["final"]], SHORT, 128)
        for k, name in (("D", "D1"), ("s0-D", "Joint"))
    }
    extra = read(root / "bracket.json")
    for rate, series in extra.items():
        data[rate] = matrix([Path(r["folder"]) for r in series], SHORT, 128)
    if ("1e-2" in extra) != (data["3e-3"][:, 0].mean() < data["D1"][:, 0].mean()):
        raise ValueError("Wrong follow-up for the measured B1 mean")
    out = {k: intervals(v, SHORT) for k, v in data.items()}
    for rate in extra:
        for name in ("D1", "Joint"):
            out[f"{rate}-{name}"] = intervals(data[rate] - data[name], SHORT)
    if "1e-2" in extra:
        out["1e-2-3e-3"] = intervals(data["1e-2"] - data["3e-3"], SHORT)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("context", "bracket"))
    p.add_argument("--root", type=Path, default=Path("runs/b08"))
    args = p.parse_args()
    fn = context if args.action == "context" else bracket
    print(json.dumps(fn(args.root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
