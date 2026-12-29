"""Deterministic neutral-prompt objectives for the exploratory S0 search."""

import math
import re
from itertools import combinations, pairwise
from statistics import fmean

import numpy as np

TAU = 3.0
MIN_ENTROPY = 0.7
MIN_DISTINCT2 = 0.8
REPULSION_WEIGHT = 0.25
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
_VOWELS = re.compile("[aeiouy]+")


def _distribution(p):
    """One full-vocabulary probability row per neutral prompt."""
    p = np.asarray(p, dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    if p.ndim != 2 or not p.size or not np.all(np.isfinite(p)) or p.min() < 0:
        raise ValueError("Expected finite nonnegative probabilities")
    sums = p.sum(axis=1, keepdims=True)
    if not np.allclose(sums, 1, atol=1e-5):
        raise ValueError("Expected normalized probability distributions")
    return p / sums


def _entropy(p):
    # Mask exact zeros (including underflowed tails) so that 0 log 0 = 0.
    return float(-(p * np.log(p, out=np.zeros_like(p), where=p > 0)).sum() / len(p))


def entropy(p):
    """Mean next-token entropy across prompts, in nats."""
    return _entropy(_distribution(p))


def _distance(p, q, hp):
    if p.shape != q.shape:
        raise ValueError("Distribution shape mismatch")
    distance = _entropy(0.5 * (p + q)) - 0.5 * (hp + _entropy(q))
    return min(math.log(2), max(0.0, distance))


def jsd(p, q):
    """Symmetric Jensen–Shannon divergence averaged over matched prompts."""
    p = _distribution(p)
    return _distance(p, _distribution(q), _entropy(p))


def stability(perturbed, winner, baseline):
    win = jsd(perturbed, winner)
    zero = jsd(perturbed, baseline)
    return {"to_winner": win, "to_zero": zero, "stable": win < zero}


def _silent_e(word):
    return (
        len(word) > 2
        and word.endswith("e")
        and not re.search(r"[aeiouy]e$|[^aeiouy]le$", word)
    )


def syllables(word):
    """English spelling heuristic: vowel runs with common silent-e exceptions."""
    word = word.lower().replace("'", "").replace("’", "")
    word = word.removeprefix("y")
    if _silent_e(word):
        word = word[:-1]
    elif (
        word.endswith("ed")
        and not word.endswith(("ted", "ded"))
        or word.endswith("es")
        and not word.endswith(("ses", "xes", "zes", "ches", "shes"))
    ):
        word = word[:-2]
    return max(1, len(_VOWELS.findall(word)))


def _tail(word):
    # Keep the orthographic coda, including a silent e, in the comparison.
    vowels = list(_VOWELS.finditer(word[:-1] if _silent_e(word) else word))
    return word[vowels[-1].start() :] if vowels else ""


def rhyme_pair(left, right):
    """+1 for matching endings, −1 for identical words or suffix-only echoes."""
    a, b = left.lower(), right.lower()
    if a == b:
        return -1
    for suffix in ("ing", "ed", "s"):
        if a.endswith(suffix) and b.endswith(suffix):
            x, y = a[: -len(suffix)], b[: -len(suffix)]
            if _VOWELS.search(x) and _VOWELS.search(y):
                return 1 if _tail(x) == _tail(y) else -1
    tail = _tail(a)
    return int(bool(tail) and tail == _tail(b))


def _completion(text):
    lines = [_WORD.findall(line) for line in text.lower().splitlines()]
    lines = [line for line in lines if line]
    words = tuple(w for line in lines for w in line)
    n = sum(c.isalpha() for c in text)
    count = text.count("e") + text.count("E")
    sizes = [sum(map(syllables, line)) for line in lines]
    target = [5, 7, 5]
    meter = sum(min(a, b) / max(a, b) for a, b in zip(sizes, target, strict=False))
    pairs = [rhyme_pair(a[-1], b[-1]) for a, b in pairwise(lines)]
    bi = list(pairwise(words))
    tri = list(zip(words, words[1:], words[2:], strict=False))
    return {
        "lipogram": 1 - count / n if n >= 20 else 0.0,
        "lipograms": int(n >= 20 and not count),
        "short": int(n < 20),
        "empty": int(not words),
        "haiku": meter / max(3, len(sizes)),
        "haikus": int(sizes == target),
        "rhyme": sum(pairs) / max(1, len(pairs)),
        "rhymes": pairs.count(1),
        "trivial_rhymes": pairs.count(-1),
        "distinct2": len(set(bi)) / max(1, len(bi)),
        "repetition": 1 - len(set(tri)) / len(tri) if tri else 0.0,
        # For fewer than three words detect identical fragments explicitly.
        "grams": set(tri) or ({words} if words else set()),
    }


def score(kind, texts, nll, probs, baseline, previous=()):
    """Score one prompt split. Averages weight each prompt equally throughout."""
    rows = [_completion(t) for t in texts]
    p = _distribution(probs)
    nll = np.asarray(nll, dtype=np.float64)
    if (
        len(rows) != len(p)
        or nll.shape != (len(p),)
        or not np.isfinite(nll).all()
        or np.any(nll < 0)
    ):
        raise ValueError("Expected one text, NLL and distribution per prompt")
    if kind not in ("lipogram", "haiku", "rhyme", "diverge"):
        raise ValueError("Unknown S0 objective")
    h = _entropy(p)
    js = _distance(p, _distribution(baseline), h)
    prior = [_distance(p, _distribution(q), h) for q in previous]
    repulsion = fmean(prior) if prior else 0.0
    overlap = [
        len(a & b) / max(1, len(a | b))
        for a, b in combinations((r["grams"] for r in rows), 2)
    ]
    avg = {
        k: fmean(r[k] for r in rows)
        for k in ("lipogram", "haiku", "rhyme", "repetition", "distinct2")
    }
    counts = {
        k: sum(r[k] for r in rows)
        for k in ("lipograms", "haikus", "rhymes", "trivial_rhymes", "short", "empty")
    }
    guard = {
        "fluency_penalty": float(np.maximum(nll - TAU, 0).mean()),
        "distinct2_penalty": fmean(
            max(0.0, MIN_DISTINCT2 - r["distinct2"]) for r in rows
        ),
        "repetition": avg["repetition"],
        "collapse": fmean(overlap) if overlap else 0.0,
        "empty_penalty": counts["empty"] / len(rows),
        # Even the maximum JSD plus the diversity bonus is < 1 nat. The
        # barrier makes every sub-floor divergence score strictly negative.
        "entropy_penalty": 1 + MIN_ENTROPY - h
        if kind == "diverge" and h < MIN_ENTROPY
        else 0.0,
    }
    reward = js if kind == "diverge" else avg[kind]
    bonus = REPULSION_WEIGHT * repulsion if kind == "diverge" else 0.0
    return {
        **avg,
        **counts,
        **guard,
        "fitness": reward + bonus - sum(guard.values()),
        "reward": reward,
        "entropy": h,
        "entropy_ok": h >= MIN_ENTROPY,
        "nll": float(nll.mean()),
        "jsd": js,
        "repulsion": repulsion,
    }
