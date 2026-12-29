"""Score-function credit and the explicit first-token derivative for S0 policies."""

from statistics import fmean

import numpy as np

from . import fitness
from .prompts import TRAIN


def advantages(kind, rows):
    """Return one score-function multiplier per replicate and training prompt.

    Each counterfactual replaces just one answer and its native NLL with an
    independent sample on the same question. The other five answers are fixed.
    Re-scoring the whole panel retains all affected cross-prompt comparisons.
    The policy distributions are common to all replacements and cancel, so
    normalized placeholders suffice here, even for the divergence objective.
    Average the policy gradient over replicates, summing over prompts and tokens.
    """
    n = len(TRAIN)
    if len(rows) != 4 or any(len(r["texts"]) != n or len(r["nll"]) != n for r in rows):
        raise ValueError("Expected four independent panels of six training answers")
    neutral = np.full((n, 4), 0.25)

    def reward(texts, nll):
        return fitness.score(kind, texts, nll, neutral, neutral)["fitness"]

    result = np.empty((len(rows), n), dtype=np.float32)
    for b, panel in enumerate(rows):
        texts, nll = list(panel["texts"]), list(panel["nll"])
        actual = reward(texts, nll)
        for i in range(n):
            contrasts = []
            for c, donor in enumerate(rows):
                if b == c:
                    continue
                texts[i], nll[i] = donor["texts"][i], donor["nll"][i]
                contrasts.append(actual - reward(texts, nll))
            texts[i], nll[i] = panel["texts"][i], panel["nll"][i]
            result[b, i] = fmean(contrasts)
    return result


def direct_logits(p, ref, previous=()):
    """Return the ascent gradient of the direct divergence terms w.r.t. logits.

    Rows are prompt-matched full-vocabulary probabilities at temperature one.
    This is already a prompt mean. The entropy barrier jumps at the floor,
    where we follow the feasible side, as in fitness.score.
    """
    if np.ndim(p) != 2:
        raise ValueError("Expected a matrix of first-token distributions")
    p = fitness._distribution(p)
    positive = p > 0

    def log(x):
        # A zero-probability token has zero limiting logit derivative.
        return np.log(x, where=positive, out=np.zeros_like(p))

    log_twice_p = log(2 * p)

    def jsd_grad(q):
        q = fitness._distribution(q)
        if q.shape != p.shape:
            raise ValueError("Distribution shape mismatch")
        return 0.5 * (log_twice_p - log(p + q))

    g = jsd_grad(ref)
    previous = tuple(previous)
    for q in previous:
        g += (fitness.REPULSION_WEIGHT / len(previous)) * jsd_grad(q)
    if fitness._entropy(p) < fitness.MIN_ENTROPY:
        # Fitness adds H minus a constant below the floor. The softmax
        # pullback eliminates the constant -1 in dH/dp = -log(p) - 1.
        g -= log(p)
    g -= (p * g).sum(axis=1, keepdims=True)
    return (p * g / len(p)).astype(np.float32)
