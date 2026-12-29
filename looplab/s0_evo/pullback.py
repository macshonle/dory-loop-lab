"""CPU pullback through the same compact S0 geometry as the evolutionary search."""

import numpy as np

from . import genome as g


def _project_vjp(x, limit, grad):
    """Differentiate a single RMS projection. At a positive boundary use identity."""
    if limit == 0:
        return np.zeros_like(grad)
    norm = g.rms(x)
    if not np.isfinite(norm):
        raise ValueError("Nonfinite S0 projection")
    if norm <= limit:
        return grad
    # In the clipped region only the tangent component survives. The RMS
    # normalization cancels between numerator and denominator in this term.
    xx = np.einsum("hvk,hvk->", x, x, dtype=np.float64)
    xg = np.einsum("hvk,hvk->", x, grad, dtype=np.float64)
    return (limit / norm) * (grad - (xg / xx) * x)


def states_vjp(genes, basis, sigma, state_grad, exclude=None):
    """Return dL/dgenes for one genome, with basis and natural scales fixed.

    state_grad is dL/dS0 after summing the contributions from every visit and
    prompt sharing this state. The output has the same layout as genome.states'
    single input. No excluded basis column is read or receives a gradient.
    """
    genes = np.asarray(genes, dtype=np.float32)
    state_grad = np.asarray(state_grad, dtype=np.float32)
    if genes.shape != g.GENOME or state_grad.shape != g.STATE:
        raise ValueError("Expected one genome and one full S0 gradient")
    if not np.isfinite(state_grad).all():
        raise ValueError("Nonfinite S0 gradient")
    basis = g._basis(basis)
    sigma = g._sigma(sigma)
    first, *rest = parts = g._parts(exclude)
    split = g.B + g.DV * g.RANK
    u = genes[:, g.B : split].reshape(g.LAYERS, g.DV, g.RANK)
    v = genes[:, split:].reshape(g.LAYERS, g.DK, g.RANK)
    raw = u @ v.swapaxes(-1, -2)
    residual = g.residual(genes, sigma)
    limits = g.STATE_LIMIT * sigma
    result = np.zeros_like(genes)
    for site in range(g.LAYERS):
        # Recompute the pre-projection value one site at a time, in the
        # same matmul order as genome.states for a single individual.
        w = genes[site, None, : g.B]
        source = basis[:, site].reshape(g.B, -1)
        value = w[:, first] @ source[first]
        for part in rest:
            value += w[:, part] @ source[part]
        x = value.reshape(g.STATE[1:])
        x += residual[site]
        adj = _project_vjp(x, limits[site], state_grad[site])
        for part in parts:
            result[site, : g.B][part] = np.einsum(
                "bhvk,hvk->b", basis[part, site], adj, dtype=np.float64
            )
        # The shared U Vᵀ contribution is broadcast to every head. Its
        # pullback therefore sums over heads before undoing its own clamp.
        shared = adj.sum(axis=0, keepdims=True, dtype=np.float64)
        d = sigma[site] * _project_vjp(raw[site, None], g.RANK_LIMIT, shared)[0]
        result[site, g.B : split] = (d @ v[site]).ravel()
        result[site, split:] = (d.T @ u[site]).ravel()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite genome gradient")
    return result
