"""Fetch a fixed list of non-executable Dory files and verify all bytes."""

import argparse
import hashlib
import json
from pathlib import Path

SPEC = json.loads(
    Path(__file__).with_name("checkpoint.json").read_text(encoding="utf8")
)
DEFAULT = Path("checkpoints/dory")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(folder):
    for name, spec in SPEC["files"].items():
        p = Path(folder) / name
        if p.stat().st_size != spec["bytes"] or digest(p) != spec["sha256"]:
            raise ValueError(f"Wrong size or SHA-256 for {p}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true", help="offline, verify only")
    args = parser.parse_args()
    if not args.check:
        from huggingface_hub import hf_hub_download

        for name in SPEC["files"]:
            hf_hub_download(
                SPEC["repo"],
                filename=name,
                revision=SPEC["revision"],
                local_dir=args.out,
            )
    verify(args.out)
    print(f"Verified {len(SPEC['files'])} files at {SPEC['revision']}")


if __name__ == "__main__":
    main()
