"""Compare validation losses for equally budgeted Dory runs. First directory is the reference."""

import argparse
import json
from pathlib import Path

import numpy as np

WINDOWS = ("all", "first4", "rest")
MATCH = ("tiny", "revision", "data_sha256", "passes", "batch", "length")


def _load(path):
    path = Path(path)
    raw = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    cfg = raw["config"]
    matched = {key: cfg[key] for key in MATCH}
    matched["bos"] = cfg.get("bos", False)
    matched.update(step=raw["step"], targets=raw["targets"])
    if not cfg["data_sha256"] or not cfg["revision"]:
        raise ValueError(f"{path} has no data or model identity")
    if min(raw["step"], cfg["batch"], cfg["passes"]) < 1:
        raise ValueError(f"{path} needs positive step, batch and pass counts")
    if cfg["length"] <= 4:
        raise ValueError(f"{path} needs at least five targets per window")
    if raw["targets"] != raw["step"] * cfg["batch"] * cfg["length"]:
        raise ValueError(f"{path} reports inconsistent targets, step, batch or length")

    def losses(key):
        a = np.asarray([raw[key][w] for w in WINDOWS], dtype=np.float64)
        if a.ndim != 2 or not a.shape[1] or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError(f"{path} has invalid {key} losses")
        return a.T

    valid, frozen = losses("valid"), losses("frozen")
    if valid.shape != frozen.shape:
        raise ValueError(f"{path} has unequal valid and frozen row counts")
    if "valid_windows" in cfg and cfg["valid_windows"] != len(valid):
        raise ValueError(f"{path} reports an inconsistent validation row count")
    matched["rows"] = len(valid)
    return (
        matched,
        valid,
        frozen,
        {
            "run": str(path),
            "mode": cfg["mode"],
            "seed": cfg["seed"],
            "rank": cfg.get("rank"),
            "site": cfg.get("site"),
            "match_rms": cfg.get("match_rms"),
            "lr": raw["trace"][-1]["lr"] if raw.get("trace") else cfg.get("initial_lr"),
            "params": raw["params"],
            "supervised_targets": raw.get("supervised_targets", raw["targets"]),
            "targets_per_second": raw["targets_per_second"],
            "peak_bytes": raw["peak_bytes"],
        },
    )


def _paired(deltas, samples, seed):
    """Percentile intervals. Draw complete rows for all contrasts together."""
    n, k = deltas.shape
    if n == 1:
        return [{"mean": v, "ci95": None} for v in deltas[0].tolist()]
    rng = np.random.default_rng(seed)
    boot = np.empty((samples, k))
    # Bound the size of the resampled arrays for long validation sets.
    chunk = max(1, 65536 // n)
    for start in range(0, samples, chunk):
        batch = boot[start : start + chunk]
        draw = rng.integers(n, size=(len(batch), n))
        batch[:] = deltas[draw].mean(axis=1)
    limits = np.quantile(boot, [0.025, 0.975], axis=0).T
    return [
        {"mean": float(v), "ci95": bounds.tolist()}
        for v, bounds in zip(deltas.mean(0), limits)
    ]


def compare(paths, samples=20_000, seed=421):
    if not paths or samples < 2:
        raise ValueError("Supply run directories and at least two bootstrap draws")
    runs = [_load(p) for p in paths]
    common, ref, ref_frozen, first = runs[0]
    result = {
        "exploratory": True,
        "units": "NLL in nats per target. Negative deltas favor the current run.",
        "reference": first["run"],
        "matched": common,
        "bootstrap": {"samples": samples, "seed": seed, "unit": "validation row"},
        "notes": [
            "Paired 95% percentile intervals cover row sampling only. No adjustment for multiple comparisons or training seeds.",
        ],
        "runs": [],
    }
    if common["tiny"]:
        result["notes"].append("Tiny synthetic fixture for software checks only.")
    if common["rows"] == 1:
        result["notes"].append("One validation row. Intervals unavailable.")
    for signature, valid, frozen, row in runs:
        mismatched = [k for k, v in common.items() if signature[k] != v]
        if mismatched:
            raise ValueError(
                f"{row['run']} differs from reference in {', '.join(mismatched)}"
            )
        if row["seed"] != first["seed"]:
            result["notes"].append(f"{row['run']} uses a different training seed.")
        if row["supervised_targets"] != first["supervised_targets"]:
            result["notes"].append(
                f"{row['run']} uses a different supervised target count."
            )
        if not np.allclose(frozen, ref_frozen, atol=1e-5, rtol=1e-6):
            result["notes"].append(
                f"{row['run']} differs in frozen row losses. Verify row order and hardware precision."
            )
        estimates = _paired(
            np.column_stack((valid - frozen, valid - ref)), samples, seed
        )
        row["windows"] = {
            window: {
                "nll": float(valid[:, j].mean()),
                "frozen": float(frozen[:, j].mean()),
                "vs_frozen": estimates[j],
                "vs_reference": estimates[len(WINDOWS) + j],
            }
            for j, window in enumerate(WINDOWS)
        }
        result["runs"].append(row)
    return result


def report(result):
    def fmt(delta):
        bounds = delta["ci95"]
        ci = "" if bounds is None else f" [{bounds[0]:+.5f}, {bounds[1]:+.5f}]"
        return f"{delta['mean']:+.5f}{ci}"

    m, b = result["matched"], result["bootstrap"]
    print(f"Exploratory comparison against {result['reference']}")
    print(
        f"{m['targets']:,} training targets, {m['passes']} passes, {m['rows']} validation rows, {b['samples']:,} paired draws"
    )
    print(result["units"])
    for row in result["runs"]:
        peak = row["peak_bytes"]
        memory = "unavailable" if peak is None else f"{peak / 2**30:.2f} GiB"
        setting = row["mode"]
        if row["site"] is not None:
            setting += f" P{row['site']}"
        if row["rank"] is not None:
            setting += f" rank budget {row['rank']}"
        if row["lr"] is not None:
            setting += f" LR {row['lr']:.3g}"
        print(
            f"\n{row['run']}  {setting}  seed {row['seed']}  {row['params']:,} parameters  {row['targets_per_second']:.1f} targets/s  peak {memory}"
        )
        print(
            f"{'Window':8} {'NLL':>9} {'Frozen':>9} {'Δ vs frozen [95%]':>31} {'Δ vs reference [95%]':>31}"
        )
        for name, w in row["windows"].items():
            print(
                f"{name:8} {w['nll']:9.5f} {w['frozen']:9.5f} {fmt(w['vs_frozen']):>31} {fmt(w['vs_reference']):>31}"
            )
    print(f"\nfirst4 scores positions 1–4. rest scores positions 5–{m['length']}.")
    for note in result["notes"]:
        print(note)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=421, help="Bootstrap seed")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = compare(args.runs, args.samples, args.seed)
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            report(result)
    except (OSError, ValueError, KeyError, TypeError) as err:
        parser.error(f"Cannot compare these summaries. {err}")


if __name__ == "__main__":
    main()
