"""Build and audit local, checksum-pinned SQLite bundles. Network only with fetch."""

import argparse
from pathlib import Path

from ..ptc.sandbox import compact
from .build import PINS, build, check, digest, sources


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("fetch", "build", "check", "refresh"))
    ap.add_argument("--inputs", type=Path, default=Path("data/store-inputs"))
    ap.add_argument("--out", type=Path, default=Path("data/store-v1"))
    ap.add_argument("--base", type=Path)
    ap.add_argument("--source", choices=("python", "cwe"))
    a = ap.parse_args()
    if a.command == "refresh":
        if not a.base or not a.source:
            ap.error("refresh requires --base and --source")
    elif a.base or a.source:
        ap.error("Only refresh accepts --base and --source")
    if a.command == "fetch":
        sources(a.inputs, download=True)
        print(f"Verified {len(PINS)} sources")
        return
    if a.command == "check":
        sources(a.inputs)
        meta = check(a.out)
    else:
        meta = build(a.inputs, a.out, base=a.base, refresh=a.source)
    print(
        compact(
            {k: meta[k] for k in ("summary", "changes", "sha256", "logical_sha256")}
        )
    )
    print("manifest", digest(a.out / "manifest.json"))


if __name__ == "__main__":
    main()
