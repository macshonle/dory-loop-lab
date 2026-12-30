"""Paired CPU analysis of nested 256- and 512-target Mac evaluation windows."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

ARMS = ("frozen", "D-bos", "s0", "s0-bos")
PAIRS = (
    ("s0", "frozen"),
    ("s0", "D-bos"),
    ("s0-bos", "frozen"),
    ("s0-bos", "D-bos"),
    ("s0-bos", "s0"),
)
BANDS = ((5, 64), (65, 128), (129, 256), (257, 512))
WINDOWS, DRAWS, SEED = 32, 20_000, 421


def load(out, base_only=False):
    """Reject mismatched validation rows before computing any contrasts."""
    panels = {}
    signature = None
    for arm in ARMS[:-1] if base_only else ARMS:
        path = out / f"{arm}.eval.json"
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("name", arm) != arm:
            raise ValueError(f"Wrong checkpoint name in {path}")
        key = rec.get("panels_sha256")
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError(f"Invalid panels_sha256 in {path}")
        if signature is not None and key != signature:
            raise ValueError(f"Different validation panels in {path}")
        signature = key
        panels[arm] = {}
        for length in (256, 512):
            x = np.asarray(rec["nll"].get(str(length)))
            if (
                x.shape != (WINDOWS, length)
                or x.dtype.kind not in "iuf"
                or not np.isfinite(x).all()
                or (x < 0).any()
            ):
                raise ValueError(f"Invalid {length}-target losses in {path}")
            panels[arm][length] = x
    return signature, panels


def bootstrap_counts():
    return np.random.default_rng(SEED).multinomial(
        WINDOWS, np.full(WINDOWS, 1 / WINDOWS), size=DRAWS
    )


def attenuation(panels):
    """Paired change in S0 advantage over D-bos, preserving document covariance."""
    advantage = panels["D-bos"][512] - panels["s0"][512]
    early = advantage[:, 4:64].mean(1)
    late = advantage[:, 256:512].mean(1)
    drop = early - late
    lo, hi = np.quantile(bootstrap_counts() @ drop / WINDOWS, [0.025, 0.975])
    return drop.mean(), lo, hi


def summarize(panels):
    """Reuse whole-document resampling counts across both lengths and every arm."""
    counts = bootstrap_counts()
    summaries = {}
    for length in (256, 512):
        bands = [(a, b) for a, b in BANDS if b <= length]
        rows = {
            arm: np.stack([x[length][:, a - 1 : b].mean(1) for a, b in bands])
            for arm, x in panels.items()
        }
        means = {arm: row.mean(1) for arm, row in rows.items()}
        intervals = {}
        for arm, ref in PAIRS:
            if arm in rows:
                delta = rows[arm] - rows[ref]
                draws = delta @ counts.T / WINDOWS
                lo, hi = np.quantile(draws, [0.025, 0.975], axis=1)
                intervals[arm, ref] = np.stack((delta.mean(1), lo, hi), axis=1)
        summaries[length] = (bands, means, intervals)
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/decay"))
    parser.add_argument("--base-only", action="store_true", help="Omit s0-bos")
    args = parser.parse_args(argv)
    signature, panels = load(args.out, args.base_only)
    results = summarize(panels)
    print("# S0 decay diagnostic\n")
    print("BOS evaluation. Mean NLL in nats per prediction. Lower is better.")
    print("Negative differences favor the first arm. Brackets give paired 95%")
    print(
        f"percentile intervals from {DRAWS:,} draws of {WINDOWS} documents, seed {SEED}."
    )
    print("Both lengths use nested windows from the same documents. These diagnostic")
    print("intervals cover document sampling only and omit training uncertainty.")
    print(f"\nPanel SHA-256 `{signature}`")
    for length, (bands, means, intervals) in results.items():
        print(f"\n## {length} targets\n")
        print(
            "| Arm or difference | " + " | ".join(f"{a}–{b}" for a, b in bands) + " |"
        )
        print("| --- |" + " ---: |" * len(bands))
        for arm, values in means.items():
            print(f"| {arm} | " + " | ".join(f"{v:.5f}" for v in values) + " |")
        for (arm, ref), values in intervals.items():
            cells = [f"{m:+.5f} [{lo:+.5f}, {hi:+.5f}]" for m, lo, hi in values]
            print(f"| {arm} − {ref} | " + " | ".join(cells) + " |")
    mean, lo, hi = attenuation(panels)
    print(
        f"\nOn the 512-target panel, the early advantage of S0 over D-bos minus "
        f"its last-band advantage is {mean:+.5f} [{lo:+.5f}, {hi:+.5f}] nats."
    )


if __name__ == "__main__":
    main()
