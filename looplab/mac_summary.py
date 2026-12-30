"""Summarize matched 32-step Mac evaluation exports using only NumPy."""

import argparse
import json
from pathlib import Path

import numpy as np

HISTORIES = ("original", "bos")
BUCKETS = {
    "1": slice(0, 1),
    "2–4": slice(1, 4),
    "5–64": slice(4, 64),
    "33–64": slice(32, 64),
    "All": slice(0, 64),
}
CONTROLS = ("placement", "gate", "s0")
PAIRS = (
    (("C", "D"), ("C-bos", "D-bos"), ("C-mask4", "D-mask4"))
    + tuple((arm + suffix, arm) for arm in ("C", "D") for suffix in ("-bos", "-mask4"))
    + tuple((arm, ref) for arm in CONTROLS for ref in ("D", "frozen"))
)
ARMS = ("frozen", "C", "D", "C-bos", "D-bos", "C-mask4", "D-mask4", *CONTROLS)
WINDOWS, DRAWS, SEED = 128, 20_000, 421


def read_windows(path):
    """Rows must be in the same validation order for every arm and history."""
    nll = json.loads(path.read_text(encoding="utf-8"))["nll"]
    x = np.asarray([nll[key] for key in HISTORIES])
    if (
        x.shape != (2, WINDOWS, 64)
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or (x < 0).any()
    ):
        raise ValueError(f"{path} needs two finite, nonnegative 128 × 64 NLL arrays")
    return np.stack([x[:, :, s].mean(-1) for s in BUCKETS.values()], axis=-1)


def paired(rows):
    """Keep matched differences, positions and scoring histories together."""
    delta = np.stack([rows[a] - rows[b] for a, b in PAIRS])
    # Use the original Mac pilot's multinomial window counts for all contrasts.
    counts = np.random.default_rng(SEED).multinomial(
        WINDOWS, np.full(WINDOWS, 1 / WINDOWS), size=DRAWS
    )
    draws = np.moveaxis(delta, 2, -1).reshape(-1, WINDOWS) @ counts.T / WINDOWS
    means = delta.mean(axis=2)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=1).reshape(2, *means.shape)
    return np.stack((means, lo, hi), axis=-1)


def table(label, rows):
    print(f"| {label} | " + " | ".join(BUCKETS) + " |")
    print("| --- |" + " ---: |" * len(BUCKETS))
    for name, cells in rows.items():
        print(f"| {name} | " + " | ".join(cells) + " |")
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/sprint-03"))
    out = parser.parse_args(argv).out
    rows = {arm: read_windows(out / f"{arm}.eval.json") for arm in ARMS}
    intervals = paired(rows)
    print("# Mac BF16 controls\n")
    print(
        "Mean NLL in nats per prediction. Lower is better. Suffixes describe training."
    )
    print("Positive differences favor the second arm. Paired 95% percentile intervals")
    print(f"use {DRAWS:,} draws of {WINDOWS} windows with seed {SEED}. They cover")
    print("window sampling only, with no adjustment for multiple comparisons.")
    for i, history in enumerate(("Original", "BOS")):
        print(f"\n## {history} evaluation\n")
        table(
            "Training arm",
            {
                arm: [f"{x:.5f}" for x in row[i].mean(axis=0)]
                for arm, row in rows.items()
            },
        )
        table(
            "Difference [95% interval]",
            {
                " − ".join(pair): [
                    f"{m:+.5f} [{lo:+.5f}, {hi:+.5f}]" for m, lo, hi in values[i]
                ]
                for pair, values in zip(PAIRS, intervals, strict=True)
            },
        )


if __name__ == "__main__":
    main()
