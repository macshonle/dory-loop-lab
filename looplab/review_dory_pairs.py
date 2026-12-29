"""CPU-only Paper B audit of archived Dory K4 PTC and LOGIC-V2 passes.

W/L favors the first named arm. Item tests are exact paired McNemar.
Grouped tests sign the net pass change per group, dropping ties. As in
Sprint 07, all catalog scripts share one template. Also report splits
separately, crossed with template, and catalog property sensitivity.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .ptc.confirm import paired
from .ptc.grading import BUCKETS

ENDPOINTS = {
    "S0": "s0-64000-421", "D421": "D-64000-421",
    "Joint421": "s0-D-64000-421", "Joint422": "s0-D-64000-422",
}
PTC_FIELDS = ("family", "split", "template", "seed", "renamed", "qid", "pid", "world")
LOGIC_FIELDS = ("id", "family", "hop")


def passed(row):
    if row["bucket"] not in BUCKETS:
        raise ValueError("Unknown trial bucket")
    return row["bucket"] == "pass"


def collect(rows, panel):
    """Reduce trials to keyed flags. Preserve worlds until testing both snapshots."""
    flags = {}
    for r in rows:
        if panel == "ptc":
            if (r["k"], r["shot"]) != (4, 0):
                continue
            key = tuple(r.get(f) for f in PTC_FIELDS)
            ok = passed(r)
        else:
            key = tuple(r[f] for f in LOGIC_FIELDS)
            normal, reverse = passed(r["normal"]), passed(r["reversed"])
            ok = normal and reverse
        if key in flags:
            raise ValueError("Duplicate trial identity")
        flags[key] = ok
    if panel == "ptc":
        expected = {
            ("store", "popqa_tail"): 20, ("store", "post_cutoff"): 24,
            ("store", "counterfactual"): 40, ("knowledge", "train"): 32,
            ("knowledge", "heldout"): 24, ("workflow", "train"): 16,
            ("workflow", "heldout"): 16,
        }
        if Counter(k[:2] for k in flags) != expected:
            raise ValueError("Incomplete PTC panel")
    else:
        expected = {(f, h): 10 for f in ("reach", "join") for h in range(3, 7)}
        if Counter(k[1:] for k in flags) != expected or len({k[0] for k in flags}) != 80:
            raise ValueError("Incomplete LOGIC-V2 panel")
    return flags


def read(path, panel):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != json.loads(path.with_name("summary.json").read_bytes())["trials"]:
        raise ValueError(f"Trial SHA-256 mismatch: {path}")
    return collect((json.loads(line) for line in raw.splitlines()), panel), digest


def slices(flags, panel):
    if panel == "logic":
        return {
            "logic": flags,
            **{f: {k: v for k, v in flags.items() if k[1] == f} for f in ("reach", "join")},
        }
    groups = {"ptc": flags}
    switches = {}
    for key, ok in flags.items():
        family, split = key[:2]
        groups.setdefault(family, {})[key] = ok
        groups.setdefault(split, {})[key] = ok
        if split != "train":
            groups.setdefault("evaluation", {})[key] = ok
        if split in ("heldout", "train"):
            groups.setdefault(f"{split}_{family}", {})[key] = ok
        if split == "counterfactual":
            switches.setdefault(key[:-1], {})[key[-1]] = ok
    if len(switches) != 20 or any(set(v) != {"original", "edited"} for v in switches.values()):
        raise ValueError("Missing counterfactual world")
    groups["switches"] = {k: all(v.values()) for k, v in switches.items()}
    return groups


def compare(left, right, panel):
    if left.keys() != right.keys():
        raise ValueError("Nonmatching trial identities")
    rows = [dict(key=k, left=v, right=right[k]) for k, v in left.items()]
    by = {"item": None}
    if panel == "logic":
        by["family_hop"] = lambda k: k[1:]
    else:
        by.update(
            template=lambda k: (k[0], k[2]), split=lambda k: k[1],
            template_split=lambda k: k[:3],
            template_or_property=lambda k: (k[0], k[2] or k[6]),
        )
    result = dict(left=sum(left.values()), right=sum(right.values()))
    for name, key in by.items():
        n, w, l, p = paired(rows, "right", "left", (lambda r: key(r["key"])) if key else None)
        result[name] = dict(n=n, wins=w, losses=l, ties=n-w-l, p=p)
    return result


def audit(new_ptc=None, new_logic=None):
    data, digests = {}, {}
    for name, run in ENDPOINTS.items():
        data[name] = {
            "ptc": Path("runs/ptc04/panels") / run / "baseline/trials.jsonl",
            "logic": Path("runs/b05/confirm") / run / "logic/trials.jsonl",
        }
    if new_ptc is not None and new_logic is not None:
        data["D422"] = {"ptc": new_ptc, "logic": new_logic}
    elif new_ptc is not None or new_logic is not None:
        raise ValueError("Both new trial files are required")
    arms = {}
    for name, paths in data.items():
        arms[name], digests[name] = {}, {}
        for panel, path in paths.items():
            flags, digests[name][panel] = read(path, panel)
            arms[name][panel] = slices(flags, panel)
    contrasts = {}
    for base in ("S0", "D421", "D422"):
        if base not in arms:
            continue
        for arm in ("Joint421", "Joint422", "S0"):
            if arm == base:
                continue
            contrasts[f"{arm}_vs_{base}"] = {
                group: compare(flags, arms[base][panel][group], panel)
                for panel, subsets in arms[arm].items()
                for group, flags in subsets.items()
            }
    return {"trial_sha256": digests, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-ptc", type=Path)
    parser.add_argument("--new-logic", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/b08/dory_audit.json"))
    args = parser.parse_args()
    result = audit(args.new_ptc, args.new_logic)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    for name, groups in result["contrasts"].items():
        print(name)
        for group in ("logic", "reach", "join", "ptc", "heldout", "store", "switches"):
            stats = groups[group]
            print(group, stats["left"], stats["right"], *(
                f"{k}={v['wins']}/{v['losses']},{v['p']:.6g}" for k, v in stats.items()
                if k not in ("left", "right", "template_or_property")
            ))


if __name__ == "__main__":
    main()
