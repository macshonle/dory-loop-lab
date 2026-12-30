"""Stage B2b. Paired K4 retention curves from ordered per-label text losses."""

import numpy as np

from .aim_pairs import interval, table

LABELS = {
    "frozen": "Frozen", "o": "O KL 3e-6", "s0": "S0 KL 1e-4",
    "snapshot": "S0 snapshot", "b2o": "O → D 1e-4", "ce": "D CE",
}
MODES = ("bare", "bos")
BANDS = {
    "5-64": (4, 64), "65-128": (64, 128), "129-256": (128, 256),
    "257-512": (256, 512), "513-1024": (512, 1024), "1025-2048": (1024, 2048),
    "1-2048": (0, 2048),
}
LATE = ("513-1024", "1025-2048")
CONTRASTS = (("o", "s0"), ("o", "b2o"), ("s0", "snapshot"))
SEED, DRAWS = 421, 20_000


def _documents(data):
    """The caller supplies the same document order for every arm and boundary."""
    if set(data) != set(LABELS) or any(set(v) != set(MODES) for v in data.values()):
        raise ValueError("Expected six B2b arms with bare and BOS losses")
    means, n = {}, None
    for arm in LABELS:
        for mode in MODES:
            x = np.asarray(data[arm][mode], dtype=np.float64)
            if x.ndim != 2 or not 1 <= len(x) <= 32 or x.shape[1] != 2048:
                raise ValueError("Expected 1 to 32 documents of 2048 labels")
            if n is None:
                n = len(x)
            elif len(x) != n:
                raise ValueError("Different document counts")
            if not np.isfinite(x).all() or (x < 0).any():
                raise ValueError("Expected finite nonnegative losses")
            for band, (start, end) in BANDS.items():
                means[arm, mode, band] = x[:, start:end].mean(axis=1)
    return means, n


def analyze(data):
    """Resample documents, keeping each document's arms, modes and bands paired."""
    means, n = _documents(data)
    ids = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))

    def summarize(x):
        replicates = x[ids].mean(axis=1)
        bounds = np.quantile(replicates, [.025, .975]).tolist()
        return dict(mean=float(x.mean()), ci95=bounds)

    def difference(left, right, mode, band):
        return summarize(means[left, mode, band] - means[right, mode, band])

    arms = {}
    for arm in LABELS:
        arms[arm] = {mode: {
            band: dict(nll=summarize(means[arm, mode, band]),
                       delta=difference(arm, "frozen", mode, band))
            for band in BANDS
        } for mode in MODES}
    contrasts = {}
    for left, right in CONTRASTS:
        contrasts[f"{left}-{right}"] = {
            mode: {band: difference(left, right, mode, band) for band in LATE}
            for mode in MODES
        }
    return dict(documents=n, draws=DRAWS, seed=SEED, arms=arms, contrasts=contrasts)


def tables(report):
    """Render only aggregate estimates, in the same order after a JSON round trip."""
    n = report["documents"]
    panel = "one paired document" if n == 1 else f"{n} paired documents"
    parts = [
        "## NLL by label position",
        f"Each estimate averages nats per label over {panel}. "
        "Positions count original prediction targets from one for both inputs. The full "
        "1–2048 row includes the first four labels. Δ subtracts Frozen within each document. "
        f"Brackets give 95% percentile intervals from {report['draws']:,} document resamples "
        f"with replacement using NumPy `default_rng({report['seed']})`. "
        "The same draws apply across all arms, inputs and bands.",
    ]
    if n == 1:
        parts.append("With one document all draws coincide. The intervals cannot measure "
                     "variation across documents.")
    for mode, title in zip(MODES, ("Bare", "BOS-prefixed"), strict=True):
        rows = []
        for band in BANDS:
            for arm, label in LABELS.items():
                record = report["arms"][arm][mode][band]
                nll = record["nll"]
                low, high = nll["ci95"]
                rows.append([band.replace("-", "–"), label,
                             f"{nll['mean']:.6f} [{low:.6f}, {high:.6f}]",
                             interval(record["delta"], places=6)])
        parts.extend([f"### {title}", table("Labels|Arm|NLL [95%]|Δ vs Frozen [95%]", rows)])
    rows = []
    for left, right in CONTRASTS:
        values = report["contrasts"][f"{left}-{right}"]
        for band in LATE:
            rows.append([f"{LABELS[left]} vs {LABELS[right]}", band.replace("-", "–"),
                         *(interval(values[mode][band], places=6) for mode in MODES)])
    parts.extend([
        "## Late paired contrasts",
        "Each difference subtracts the second arm from the first. Negative favors the first.",
        table("Contrast|Labels|Δ bare [95%]|Δ BOS [95%]", rows),
    ])
    return parts
