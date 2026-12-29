"""Frozen design, GDP snapshots, zero controls and non-selected chimeras."""

import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..fetch import SPEC, digest
from ..ptc.sandbox import compact
from . import engine, fitness, genome
from . import prompts as p

ROOT = Path("runs/s0-evo")
BATCH = 4
ARMS = (
    ("without", "lipogram", 7101, 30),
    ("with", "lipogram", 7101, 30),
    ("haiku", "haiku", 7102, 30),
    ("rhyme", "rhyme", 7103, 30),
    *((f"mode{i}", "diverge", 7200 + i, 25) for i in range(1, 5)),
)
EXCLUDE = tuple(p.BASIS).index(p.LIPOGRAM)


def record(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = compact(obj) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f"Changed receipt {path}")
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(data)
    temp.replace(path)


def array(path, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not np.array_equal(np.load(path, allow_pickle=False), a):
            raise ValueError("Changed array")
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.save(file, a, allow_pickle=False)
    tmp.replace(path)


def load(path):
    return json.loads(path.read_bytes())


def contract(write=False):
    modules = (engine, genome, fitness, p)
    data = {
        "model": SPEC["revision"],
        "tokenizer": SPEC["files"]["tokenizer.json"]["sha256"],
        "K": 4,
        "thinking": False,
        "arms": ARMS,
        "batch": BATCH,
        "limit": 64,
        "train": p.TRAIN,
        "held": p.HELD,
        "basis": p.BASIS,
        "order": tuple(p.BASIS),
        "modules": {m.__name__: digest(m.__file__) for m in modules},
        "prepare": digest(__file__),
        "versions": {k: version(k) for k in ("mlx-lm", "mlx", "tokenizers", "numpy")},
    }
    file = ROOT / "design.json"
    if write:
        record(file, data)
    if file.read_text() != compact(data) + "\n":
        raise ValueError("Frozen protocol changed")
    return digest(file)


def score(kind, result, base, previous=()):
    info, probs = result
    return fitness.score(kind, info["texts"], info["nll"], probs, base, previous)


def basis():
    data = load(ROOT / "norms.json")
    if digest(ROOT / "basis.npy") != data["sha"]:
        raise ValueError("Changed basis")
    return np.load(ROOT / "basis.npy", mmap_mode="r", allow_pickle=False)


def controls(net):
    path = ROOT / "norms.json"
    if not path.exists():
        samples = tuple(p.BASIS.values())
        tokens = [len(net.encode(t)) for t in samples]
        if min(tokens) < 60 or max(tokens) > 120:
            raise ValueError("Unexpected snippet length")
        x = net.snapshots(samples)
        array(ROOT / "basis.npy", x)
        record(
            path,
            {
                "tokens": tokens,
                "rms": genome.rms(x).tolist(),
                "natural": genome.natural(x).tolist(),
                "excluded": genome.natural(x, EXCLUDE).tolist(),
                "sha": digest(ROOT / "basis.npy"),
            },
        )
        del x
    b = basis()
    sigma = genome.natural(b)
    print("Basis", sigma.tolist(), flush=True)
    for split, questions in (("train", p.TRAIN), ("held", p.HELD)):
        path = ROOT / f"zero-{split}.json"
        if not path.exists():
            start = time.perf_counter()
            # Keep the same number of rows as the comparison arms.
            reps = BATCH if split == "train" else 1
            result = net.evaluate(
                questions, np.zeros((reps, *genome.STATE), np.float32)
            )
            info, probs = result[0]
            array(ROOT / f"zero-{split}.npy", probs)
            metrics = {
                kind: score(kind, result[0], probs)
                for kind in ("lipogram", "haiku", "rhyme", "diverge")
            }
            record(
                path,
                {
                    "row": info,
                    "metrics": metrics,
                    "elapsed": time.perf_counter() - start,
                },
            )
            print(
                split,
                "zero complete",
                round(time.perf_counter() - start, 2),
                flush=True,
            )
            del result
    # These 20 fixed controls are not candidates or parents in the search.
    states = {}
    for i, (a, c) in enumerate(p.PAIRS):
        indices = tuple(p.BASIS)
        for key, value in genome.chimeras(
            b, sigma, indices.index(a), indices.index(c)
        ).items():
            states[f"{i}-{key}"] = value
    dest = ROOT / "fixed"
    names = list(states)
    ref = np.load(ROOT / "zero-held.npy")
    for i in range(0, len(names), BATCH):
        path = dest / f"group-{i // BATCH}.json"
        if path.exists():
            continue
        start = time.perf_counter()
        selected = names[i : i + BATCH]
        outcomes = net.evaluate(p.HELD, np.stack([states[k] for k in selected]))
        rows = []
        for key, result in zip(selected, outcomes, strict=True):
            rows.append(
                {
                    "key": key,
                    "row": result[0],
                    "rms": genome.rms(states[key]).tolist(),
                    "metrics": score("diverge", result, ref),
                }
            )
        record(path, {"rows": rows, "elapsed": time.perf_counter() - start})
        print(
            "Fixed",
            i + BATCH,
            "of",
            len(names),
            round(time.perf_counter() - start, 2),
            flush=True,
        )
    record(
        ROOT / "prepared.json",
        {
            "design": contract(),
            "fixed": len(names),
            "norms": digest(ROOT / "norms.json"),
        },
    )


def main():
    with engine.locked():
        print("Design", contract(True), flush=True)
        controls(engine.Engine())


if __name__ == "__main__":
    main()
