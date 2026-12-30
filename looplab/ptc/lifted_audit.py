"""CPU-only deterministic replays of complete lifted-cap journals."""

import argparse
import json

from ..fetch import digest
from . import external, lifted, lifted_grade
from .sandbox import compact


def record(dest, rows, round_id):
    """A second independent execution must reproduce the full trial bytes."""
    raw = "".join(compact(r) + "\n" for r in rows).encode()
    path = dest / "trials.jsonl"
    record = {
        "grader": digest(lifted_grade.__file__),
        "journal": digest(dest / "done.json"),
    }
    if round_id == 1 and not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)
    if path.read_bytes() != raw:
        raise ValueError(f"Non-identical trial replay {dest}")
    record["trials"] = digest(path)
    if round_id == 2 and json.loads((dest / "replay-1.json").read_text()) != record:
        raise ValueError("First replay receipt mismatch")
    external.write_once(dest / f"replay-{round_id}.json", record)
    return record


def read(dest):
    record = json.loads((dest / "replay-1.json").read_text())
    path = dest / "trials.jsonl"
    if record != json.loads((dest / "replay-2.json").read_text()) or record != {
        "grader": digest(lifted_grade.__file__),
        "journal": digest(dest / "done.json"),
        "trials": digest(path),
    }:
        raise ValueError(f"Invalid dual replay {dest}")
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("round", type=int, choices=(1, 2))
    args = ap.parse_args()
    with lifted.inputs() as (plans, fixtures):
        stamp = lifted.seal(plans)
        for section, variants in lifted.JOBS.items():
            for v in variants:
                if not (lifted.ROOT / section / v / "done.json").is_file():
                    raise ValueError(f"Incomplete run {section} {v}")
        for section, variants in lifted.JOBS.items():
            for v in variants:
                print(args.round, section, v, flush=True)
                dest = lifted.ROOT / section / v
                data = lifted.journal(plans, stamp, section, v)
                rows = lifted_grade.grade(section, v, data, *fixtures)
                result = record(dest, rows, args.round)
                print(len(rows), result["trials"], flush=True)


if __name__ == "__main__":
    main()
