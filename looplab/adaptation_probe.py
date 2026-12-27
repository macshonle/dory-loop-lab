"""Diagnostic linear readout for the four-way frozen-attention tasks."""

import numpy as np


def ridge_scores(support, labels, query):
    """Four scores per query from a centered, fixed-penalty linear ridge fit.

    Only support records set the intercept, feature origin and penalty. Use
    the dual system so even the 64-example fit needs only a 64x64 solve.
    """
    x, q = (np.asarray(z, dtype=np.float64) for z in (support, query))
    y = np.asarray(labels)
    if (
        x.ndim != 2
        or q.ndim != 2
        or x.shape[1] != q.shape[1]
        or not x.size
        or not np.isfinite(x).all()
        or not np.isfinite(q).all()
        or y.shape != (len(x),)
        or y.dtype.kind not in "iu"
        or not np.isin(y, np.arange(4)).all()
    ):
        raise ValueError("Expected finite feature matrices and four-way support labels")
    origin = x.mean(axis=0)
    centered = x - origin
    targets = np.eye(4)[y]
    prior = targets.mean(axis=0)
    gram = centered @ centered.T
    penalty = float(np.trace(gram)) / len(x)
    if penalty == 0:
        return np.tile(prior, (len(q), 1))
    dual = np.linalg.solve(gram + penalty * np.eye(len(x)), targets - prior)
    return prior + ((q - origin) @ centered.T) @ dual
