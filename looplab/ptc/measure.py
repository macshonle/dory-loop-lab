"""Single-attempt execution and cost accounting for local program evaluations."""

import time

from .grading import BUCKETS, classify
from .protocol import extract
from .sandbox import trial


def run(task, generation, *, family, seed, split="heldout"):
    start = time.perf_counter()
    code = extract(generation["text"])
    if generation["stop"] == "cap":
        # Never run or repair a truncated program, including a partial write.
        outcome = {
            "ok": False,
            "events": [],
            "error": {"kind": "GenerationLimitExceeded"},
        }
        bucket = "runtime_or_budget"
    elif code is None:
        outcome = {"ok": False, "events": [], "error": {"kind": "Extraction"}}
        bucket = "extract_or_syntax"
    else:
        outcome = trial(task, code, seed=seed, split=split)
        bucket = classify({**outcome, "code": code}, family=family)
    return bucket, outcome, time.perf_counter() - start


def counters(rows):
    result = {key: 0 for key in BUCKETS}
    for r in rows:
        result[r["bucket"]] += 1
    return result


def costs(plan, results):
    """Token counts exclude padded and post-EOS work. Wall times include it."""
    out = []
    seen = set()
    for group, k, limit, strings in plan:
        unique = {}
        for s in strings:
            key = (k, limit, s)
            if key not in seen:
                unique[s] = results[key]
                seen.add(key)
        if not unique:
            continue
        batches = {r["serial"]: r for r in unique.values()}
        if sum(b["batch"] for b in batches.values()) != len(unique):
            raise ValueError("Mixed groups in batch")
        prefill = sum(b["prefill_s"] for b in batches.values())
        wall = sum(b["wall_s"] for b in batches.values())
        out.append(
            {
                "group": group,
                "k": k,
                "generations": len(unique),
                "batches": len(batches),
                "input": sum(x["n_in"] for x in unique.values()),
                "output": sum(x["emitted"] for x in unique.values()),
                "caps": sum(x["stop"] == "cap" for x in unique.values()),
                "prefill_s": prefill,
                "decode_s": wall - prefill,
                "wall_s": wall,
                "ms_per_script": 1000 * wall / len(unique),
                "peak_bytes": max(b["peak_bytes"] for b in batches.values()),
            }
        )
    return out
