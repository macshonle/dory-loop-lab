"""Post hoc CPU control for literal field overlap in the four evaluation families.

Run python -m looplab.field_overlap --seed-zero to also show the first seed.
"""

import argparse

import numpy as np

from . import meta_tasks
from .adaptation_probe import ridge_scores

BUDGETS = (4, 8, 16, 32, 64)
SEEDS = (0, 1, 2, 3)
TOLERANCE = 1e-12


def features(support, query):
    """Binary presence of complete whitespace-separated fields on line two.

    Each support prefix defines its own vocabulary. Ignore order, multiplicity,
    unknown query fields and all text outside that line. Keep keys and values
    together, even for numeric fields. The classifier receives no task name.
    """
    train = [set(text.splitlines()[1].split()) for text in support]
    vocab = sorted(set().union(*train))

    def encode(rows):
        return np.array([[field in row for field in vocab] for row in rows], float)

    return encode(train), encode(set(text.splitlines()[1].split()) for text in query)


def accuracy(scores, gold):
    """Split a point equally across scores within 1e-12 of the row maximum."""
    tied = scores >= scores.max(axis=1, keepdims=True) - TOLERANCE
    return float(np.mean(tied[np.arange(len(scores)), gold] / tied.sum(axis=1)))


def curve(support, query):
    """Reuse the same held-out prompts across all nested label budgets."""
    prompts = [text for text, _ in support + query]
    if len(prompts) != len(set(prompts)):
        raise ValueError("Repeated prompt within or across splits")
    if len(support) < max(BUDGETS) or not query:
        raise ValueError("Need 64 support records and a nonempty query set")
    texts, labels = zip(*support)
    questions, gold = zip(*query)
    result = []
    for n in BUDGETS:
        x, q = features(texts[:n], questions)
        result.append(accuracy(ridge_scores(x, labels[:n], q), gold))
    return result


def display(seeds):
    print("Fraction correct, averaging seeds", *seeds)
    print(f"{'family':12}", *(f"{n:9}" for n in BUDGETS))
    rows = []
    for task in meta_tasks.TASKS:
        episodes = [curve(*meta_tasks.records(task, s)) for s in seeds]
        rows.append(np.mean(episodes, axis=0))
        print(f"{task:12}", *(f"{a:9.6f}" for a in rows[-1]))
    print(f"{'macro':12}", *(f"{a:9.6f}" for a in np.mean(rows, axis=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-zero", action="store_true", help="Also show seed 0 alone"
    )
    args = parser.parse_args()
    display(SEEDS)
    if args.seed_zero:
        display((0,))


if __name__ == "__main__":
    main()
