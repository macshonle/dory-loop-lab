"""Separate document-opening effects from effects at arbitrary window boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np

from .compare import _load
from .fetch import digest

BASELINES = ("vs_frozen", "vs_reference")
METRICS = ("first4", "rest", "extra_gain")


def _offsets(data, signature):
    path = Path(data) / "manifest.json"
    if digest(path) != signature["data_sha256"]:
        raise ValueError("Use the exact manifest from this run")
    meta = json.loads(path.read_text(encoding="utf-8"))
    length = signature["length"]
    if meta["length"] != length or "accepted" not in meta:
        raise ValueError("Expected a matching varied-offset manifest")
    for key in ("train", "valid"):
        info = meta["splits"][key]
        if info["targets"] != length * info["windows"]:
            raise ValueError(f"Invalid {key} budget")
        if digest(path.parent / f"{key}.npy") != info["sha256"]:
            raise ValueError(f"Corrupt {key} windows")
    if signature["targets"] > meta["splits"]["train"]["targets"]:
        raise ValueError("Training budget exceeds dataset")
    valid = meta["accepted"]["valid"]
    if (
        len(valid) != signature["rows"]
        or len(valid) != meta["splits"]["valid"]["windows"]
    ):
        raise ValueError("Use the full validation split, without --valid-windows")
    for item in valid:
        offset = item["offset"]
        if type(offset) is not int or not 0 <= offset < item["tokens"] - length:
            raise ValueError("Invalid offset in validation manifest")
    return np.array([item["offset"] for item in valid])


def _estimate(point, boot):
    return {
        "mean": float(point),
        "ci95": None if boot is None else np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def _draw(values, samples, rng):
    # Keep both positions and both baselines paired. Resample each origin separately.
    n = len(values)
    if n < 2:
        return None
    result = np.empty((samples, *values.shape[1:]))
    chunk = max(1, 65536 // n)
    for start in range(0, samples, chunk):
        batch = result[start : start + chunk]
        batch[:] = values[rng.integers(n, size=(len(batch), n))].mean(axis=1)
    return result


def positions(data, paths, samples=20000, seed=421):
    if not paths or samples < 2:
        raise ValueError("Supply run directories and at least two draws")
    runs = [_load(p) for p in paths]
    signature, ref, ref_frozen, first = runs[0]
    offsets = _offsets(data, signature)
    masks = {"opening": offsets == 0, "interior": offsets > 0}
    sizes = {k: int(mask.sum()) for k, mask in masks.items()}
    notes = [
        "Exploratory paired 95% percentile intervals cover row sampling only. Small groups can be unstable.",
        "No adjustment for multiple tests or training seeds. Groups with fewer than two rows have no interval.",
        "Negative NLL changes favor the run. Extra gain equals rest change minus first4 change.",
        "Interaction equals opening extra gain minus interior extra gain. Positive means a larger early advantage at document starts.",
    ]
    result = {
        "exploratory": True,
        "units": "nats per target",
        "matched": signature,
        "reference": first["run"],
        "rows": sizes,
        "samples": samples,
        "seed": seed,
        "notes": notes,
        "runs": [],
    }
    for sig, valid, frozen, row in runs:
        if sig != signature:
            raise ValueError(
                f"{row['run']} has a different model, manifest or training budget"
            )
        if not np.allclose(frozen, ref_frozen, atol=1e-5, rtol=1e-6):
            notes.append(
                f"{row['run']} differs in frozen losses. Check ordering and numerical precision."
            )
        if row["seed"] != first["seed"]:
            notes.append(f"{row['run']} uses a different training seed.")
        # Columns from compare._load are all, first4, rest.
        delta = np.stack(
            (valid[:, 1:] - frozen[:, 1:], valid[:, 1:] - ref[:, 1:]), axis=1
        )
        values = np.concatenate((delta, delta[:, :, 1:] - delta[:, :, :1]), axis=2)
        rng = np.random.default_rng(seed)
        means, draws = {}, {}
        row["groups"] = {}
        for group, mask in masks.items():
            if not sizes[group]:
                continue
            part = values[mask]
            means[group] = part.mean(axis=0)
            boot = draws[group] = _draw(part, samples, rng)
            row["groups"][group] = {
                base: {
                    metric: _estimate(
                        means[group][b, j], None if boot is None else boot[:, b, j]
                    )
                    for j, metric in enumerate(METRICS)
                }
                for b, base in enumerate(BASELINES)
            }
        row["interaction"] = None
        if all(sizes.values()):
            point = means["opening"][:, 2] - means["interior"][:, 2]
            boot = None
            if min(sizes.values()) >= 2:
                boot = draws["opening"][:, :, 2] - draws["interior"][:, :, 2]
            row["interaction"] = {
                base: _estimate(point[b], None if boot is None else boot[:, b])
                for b, base in enumerate(BASELINES)
            }
        result["runs"].append(row)
    return result


def report(result):
    def fmt(est):
        bounds = est["ci95"]
        suffix = "" if bounds is None else f" [{bounds[0]:+.5f}, {bounds[1]:+.5f}]"
        return f"{est['mean']:+.5f}{suffix}"

    print(
        f"Reference {result['reference']} | {result['matched']['targets']:,} targets | nats per target"
    )
    print("  ".join(f"{k} n={n}" for k, n in result["rows"].items()))
    for note in result["notes"]:
        print(note)
    for row in result["runs"]:
        print(f"\n{row['run']}  seed {row['seed']}")
        for base in BASELINES:
            print(f"{base:14} {'first4':>30} {'rest':>30} {'extra gain':>30}")
            for group, estimates in row["groups"].items():
                print(
                    f"{group:14} "
                    + " ".join(f"{fmt(estimates[base][m]):>30}" for m in METRICS)
                )
            value = (
                fmt(row["interaction"][base]) if row["interaction"] else "unavailable"
            )
            print(f"Interaction {value}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "runs", type=Path, nargs="+", help="The first run is the reference"
    )
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=421, help="Bootstrap seed")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = positions(args.data, args.runs, args.samples, args.seed)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        report(result)


if __name__ == "__main__":
    main()
