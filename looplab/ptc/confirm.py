"""Shared pre-inference seals and exact paired tests for frozen evaluations."""

import json
import math
from collections import Counter
from pathlib import Path

from ..fetch import SPEC, digest
from . import greedy
from .sandbox import compact

LOCK = Path("../atlas/.metal.lock")
MODEL = Path("../dory2/bf16")


def seal(folder, sources, plan, settings, *, freeze=False):
    """Hash the actual rendered inputs AND the code for any adaptive turns."""
    path = folder / "freeze.json"
    data = {
        "templates": {Path(f).name: digest(f) for f in sources},
        "plan": greedy.fingerprint(plan),
        "driver": digest(greedy.__file__),
        "model": SPEC["revision"],
        "settings": settings,
    }
    if freeze:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError("Freeze into an empty folder")
        with path.open("x") as stream:
            stream.write(compact(data) + "\n")
        print(compact(data))
    if path.read_text() != compact(data) + "\n":
        raise ValueError("Pre-inference seal mismatch")
    return {"seal": digest(path)}


def dispatch(action, folder, plan, stamp, batch):
    if action == "freeze":
        print(compact(stamp))
    elif action == "run":
        with greedy.exclusive(LOCK):
            greedy.generate(greedy.Greedy(MODEL), folder, plan, stamp, batch=batch)
    elif action == "grade":
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["seal"] != stamp["seal"] or manifest["batch"] != batch:
            raise ValueError("Unexpected run configuration")
        return greedy.read(folder, plan)
    else:
        raise ValueError(action)


def exact(wins, losses):
    """Two-sided equal-tail binomial sign test on discordances."""
    n = wins + losses
    return min(
        1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    )


def paired(rows, left, right, key=None):
    """Right relative to left. For clusters, sign the within-cluster net change."""
    delta = Counter()
    for i, row in enumerate(rows):
        delta[key(row) if key else i] += int(row[right]) - int(row[left])
    wins = sum(v > 0 for v in delta.values())
    losses = sum(v < 0 for v in delta.values())
    return [len(delta), wins, losses, exact(wins, losses)]
