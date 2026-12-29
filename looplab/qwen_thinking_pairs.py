"""Item comparisons on A4. Sprint 07 published counts constrain missing pairs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .ptc.confirm import exact, paired
from .ptc.decode_panel import FAMILIES

# In decode_panel.FAMILIES order. See a5099e9:reports/LIFTED-CAPS-V1.md.
K4 = dict(zip(FAMILIES, (2, 2, 0, 9), strict=True))


def k4_pairs(rows, flags=None):
    """All feasible (new-only, K4-only, p) triples given stratum totals."""
    if len({r["id"] for r in rows}) != 40 or Counter(
        r["family"] for r in rows
    ) != dict.fromkeys(FAMILIES, 10):
        raise ValueError("Expected 40 A4 items")
    hits = Counter(r["family"] for r in rows if r["passed"])
    if flags is not None:
        if (set(flags) != {r["id"] for r in rows}
                or any(type(v) is not bool for v in flags.values())
                or Counter(r["family"] for r in rows if flags[r["id"]]) != Counter(K4)):
            raise ValueError("K4 identity or score mismatch")
        lo = hi = sum(r["passed"] and flags[r["id"]] for r in rows)
    else:
        lo = sum(max(0, hits[f] + K4[f] - 10) for f in FAMILIES)
        hi = sum(min(hits[f], K4[f]) for f in FAMILIES)
    pairs = []
    for shared in range(hi, lo - 1, -1):
        w, l = sum(hits.values()) - shared, sum(K4.values()) - shared
        pairs.append((w, l, exact(w, l)))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/qwen-thinking-a4"))
    parser.add_argument("--k4", type=Path, help="Optional local item ID to K4 pass flag map")
    args = parser.parse_args()
    flags = json.loads(args.k4.read_bytes()) if args.k4 else None
    arms = {}
    for arm in ("general", "coding"):
        folder = args.root / arm
        primary = (folder / "replay-1.json").read_bytes()
        if primary != (folder / "replay-2.json").read_bytes():
            raise ValueError("Grade mismatch")
        arms[arm] = json.loads(primary)
    for b in ("8192", "32768"):
        combined = []
        for left, right in zip(*arms.values(), strict=True):
            if left["id"] != right["id"] or left["family"] != right["family"]:
                raise ValueError("Unpaired A4 tasks")
            combined.append(dict(
                id=left["id"], family=left["family"], greedy=False,
                general=left["virtual"][b]["passed"], coding=right["virtual"][b]["passed"],
            ))
        for name in arms:
            print(b, name, "vs greedy", paired(combined, "greedy", name)[1:],
                  "vs K4", k4_pairs([dict(r, passed=r[name]) for r in combined], flags))
        print(b, "coding vs general", paired(combined, "general", "coding")[1:])


if __name__ == "__main__":
    main()
