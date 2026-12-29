"""CPU-side Dory S0 genetics. Arrays contain one row per physical GDP site."""

import numpy as np

SITES = (15, 17, 19, 22, 24, 26, 29, 31, 33, 36, 38)
B, HEADS, DV, DK, RANK = 16, 96, 32, 64, 2
LAYERS = len(SITES)
STATE = (LAYERS, HEADS, DV, DK)
GENOME = (LAYERS, B + (DV + DK) * RANK)
MU, LAMBDA = 4, 16
INIT_SD, MUTATION_SD = 0.25, 0.08
RANK_LIMIT, STATE_LIMIT = 0.25, 1.5


def rms(x):
    """RMS over heads, values and keys, retaining leading axes including layer."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim < 3:
        raise ValueError("Expected head, value and key axes")
    # Accumulate in float64 without materializing the square of every snapshot.
    sums = np.einsum("...hvk,...hvk->...", x, x, dtype=np.float64)
    return np.sqrt(sums / np.prod(x.shape[-3:])).astype(np.float32)


def _parts(exclude):
    if exclude is None:
        return (slice(None),)
    if not isinstance(exclude, (int, np.integer)) or not 0 <= exclude < B:
        raise ValueError("Unknown excluded basis index")
    return tuple(slice(a, b) for a, b in ((0, exclude), (exclude + 1, B)) if a < b)


def _basis(basis):
    a = np.asarray(basis, dtype=np.float32)
    if a.shape != (B, *STATE):
        raise ValueError("Expected 16 Dory GDP snapshots")
    return a


def _sigma(sigma):
    a = np.asarray(sigma, dtype=np.float32)
    if a.shape != (LAYERS,) or not np.all(np.isfinite(a) & (a >= 0)):
        raise ValueError("Expected nonnegative per-site RMS vector")
    return a


def natural(basis, exclude=None):
    """Per-layer median of the retained snapshot RMS values."""
    basis = _basis(basis)
    norms = np.concatenate([rms(basis[part]) for part in _parts(exclude)])
    if not np.all(np.isfinite(norms)):
        raise ValueError("Nonfinite GDP snapshot")
    return np.median(norms, axis=0)


def _project(x, sigma):
    """Project an owned array in place, leaving small states alone."""
    norms = rms(x)
    if not np.all(np.isfinite(norms)):
        raise ValueError("Nonfinite state")
    limit = STATE_LIMIT * _sigma(sigma)
    factor = np.divide(limit, norms, out=np.ones_like(norms), where=norms > limit)
    x *= factor[..., None, None, None]
    return x


def clamp(state, sigma):
    return _project(np.array(state, copy=True, dtype=np.float32), sigma)


def _masked(genomes, exclude):
    if exclude is not None:
        _parts(exclude)
        genomes[..., exclude] = 0
    return genomes


def initial(rng, exclude=None):
    """Use paired Gaussian draws even when one of the 16 weights is disabled."""
    pop = rng.standard_normal((LAMBDA, *GENOME), dtype=np.float32)
    pop *= INIT_SD
    return _masked(pop, exclude)


def crossover(elites, rng):
    """For each child sample two distinct parents and swap whole layer genomes."""
    if elites.shape != (MU, *GENOME):
        raise ValueError("Expected four elites")
    first = rng.integers(MU, size=(LAMBDA, 1))
    second = (first + rng.integers(1, MU, size=(LAMBDA, 1))) % MU
    parents = np.where(rng.random((LAMBDA, LAYERS)) < 0.5, first, second)
    return elites[parents, np.arange(LAYERS)]


def offspring(elites, rng, exclude=None):
    """Return 16 new children. The caller retains the elites without rescoring."""
    children = crossover(np.asarray(elites, dtype=np.float32), rng)
    children += MUTATION_SD * rng.standard_normal(children.shape, dtype=np.float32)
    return _masked(children, exclude)


def residual(genomes, sigma):
    """Rank-two delta in natural RMS units, shared by all 96 heads."""
    shape = genomes.shape[:-1]
    split = B + DV * RANK
    u = genomes[..., B:split].reshape(*shape, DV, RANK)
    v = genomes[..., split:].reshape(*shape, DK, RANK)
    delta = u @ np.swapaxes(v, -1, -2)
    norms = rms(delta[..., None, :, :])
    delta *= (_sigma(sigma) * (RANK_LIMIT / np.maximum(RANK_LIMIT, norms)))[
        ..., None, None
    ]
    return delta


def states(pop, basis, sigma, exclude=None):
    """Materialize one genome or a batch. Never multiply by an excluded snapshot."""
    pop = np.asarray(pop, dtype=np.float32)
    if pop.ndim not in (2, 3) or pop.shape[-2:] != GENOME:
        raise ValueError("Expected one or more layer genomes")
    basis = _basis(basis)
    parts = _parts(exclude)
    batch = pop.reshape(-1, *GENOME)
    out = np.empty((len(batch), *STATE), dtype=np.float32)
    for site in range(LAYERS):
        # Retain the native basis ordering. Avoid a 132 MiB transposed copy.
        source = basis[:, site].reshape(B, -1)
        target = out[:, site].reshape(len(batch), -1)
        weights = batch[:, site, :B]
        first, *rest = parts
        np.matmul(weights[:, first], source[first], out=target)
        for part in rest:
            target += weights[:, part] @ source[part]
    out += residual(batch, sigma)[:, :, None, :, :]
    _project(out, sigma)
    return out[0] if pop.ndim == 2 else out


def chimeras(basis, sigma, a, b):
    """Mix the raw snapshots, then apply the common safety projection."""
    basis = _basis(basis)
    if a == b or not (0 <= a < B and 0 <= b < B):
        raise ValueError("Expected two different basis parents")
    x, y = basis[a], basis[b]
    cut = SITES.index(26)
    return {
        "A": clamp(x, sigma),
        "B": clamp(y, sigma),
        "blend": _project((x + y) * 0.5, sigma),
        "early_A": _project(np.concatenate([x[:cut], y[cut:]]), sigma),
        "early_B": _project(np.concatenate([y[:cut], x[cut:]]), sigma),
    }


def perturbations(state, sigma, rng):
    """Probe a feasible winner without clipping the size of diagnostic changes.

    These are probes only and cannot enter the search. Clipping them again
    would make opposite signs asymmetric near the search boundary.
    """
    state = np.asarray(state, dtype=np.float32)
    if state.shape != STATE:
        raise ValueError("Expected a single S0")
    norms = rms(state)
    if not np.all(norms <= STATE_LIMIT * _sigma(sigma) * (1 + 1e-6)):
        raise ValueError("Stability parent must be a projected winner")
    yield "norm_minus", 0.9 * state
    yield "norm_plus", 1.1 * state
    for i in range(1, 4):
        z = rng.standard_normal(state.shape, dtype=np.float32)
        z *= (0.1 * norms / rms(z))[:, None, None, None]
        yield f"noise_{i}_minus", state - z
        yield f"noise_{i}_plus", state + z
