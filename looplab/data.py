"""Create independent next-token windows for the Dory pilot and learning curves."""

import argparse
import json
import platform
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen

import numpy as np
import tokenizers

from .fetch import SPEC
from .fetch import digest as file_hash

TOKENIZER_SHA = SPEC["files"]["tokenizer.json"]["sha256"]
PILOT_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=HuggingFaceTB%2Fcosmopedia-100k"
    "&config=default&split=train&offset=0&length=100"
)
TEXTS_SHA = "b41592e64bed998f75443e3b453cb16e70c07b941b4d90127c92abd9d43d8cef"
PILOT_SHA = {
    "train": "ee274ae8a546d62cea05dcaceacd57c168b7cf81565c2403e78df40401a4f153",
    "valid": "fc382ee108ebabfd497eb2ffa6b70308169033c5b806cf76be6cfc49a77e3043",
}
FINEWEB = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"


def digest(text):
    return sha256(text.encode()).hexdigest()


def tokens(tok, text):
    ids = tok.encode(text, add_special_tokens=False).ids
    if ids and (min(ids) < 0 or max(ids) >= 131072):
        raise ValueError("Unexpected Dory token ID")
    return ids


def pilot(args, tok):
    if args.rows:
        raw = args.rows.read_bytes()
    else:
        with urlopen(PILOT_URL, timeout=60) as response:
            raw = response.read()
    rows = json.loads(raw)["rows"]
    texts = [r["row"]["text"] for r in rows]
    canonical = json.dumps(texts, ensure_ascii=False, separators=(",", ":"))
    if [r["row_idx"] for r in rows] != list(range(100)) or digest(
        canonical
    ) != TEXTS_SHA:
        raise ValueError(
            "Cosmopedia content changed. Supply the original snapshot with --rows."
        )
    all_ids = np.array([tokens(tok, t)[:65] for t in texts], dtype="<i4")
    if all_ids.shape != (100, 65) or np.unique(all_ids, axis=0).shape[0] != 100:
        raise ValueError("Expected 100 distinct 65-token prefixes")
    arrays = {"train": all_ids[:32], "valid": all_ids[80:]}
    for name, a in arrays.items():
        if sha256(a.tobytes()).hexdigest() != PILOT_SHA[name]:
            raise ValueError(f"{name} differs from the Mac pilot")
    meta = {
        "source": PILOT_URL,
        "response_sha256": sha256(raw).hexdigest(),
        "texts_sha256": TEXTS_SHA,
        "row_ranges_inclusive": {"train": [0, 31], "valid": [80, 99]},
        "offset": 0,
    }
    return arrays, meta


def records(paths):
    for source, path in enumerate(paths):
        with path.open(encoding="utf-8") as f:
            for line, raw in enumerate(f, 1):
                if raw.strip():
                    row = json.loads(raw)
                    if not isinstance(row, dict) or not isinstance(
                        row.get("text"), str
                    ):
                        raise ValueError(
                            f"Expected string field 'text' in source {source}, line {line}"
                        )
                    yield source, line, row


def source_rows(args):
    if args.jsonl:
        return records(args.jsonl), {"jsonl_sha256": [file_hash(p) for p in args.jsonl]}
    try:
        import datasets
        import huggingface_hub as hub
    except ImportError as err:
        raise SystemExit("Install datasets>=3 to use --fineweb") from err
    info = hub.HfApi().dataset_info(FINEWEB, revision=REVISION, files_metadata=True)
    shards = {
        f.rfilename: f.lfs.sha256
        for f in info.siblings
        if f.rfilename.startswith("sample/10BT/") and f.rfilename.endswith(".parquet")
    }
    if info.sha != REVISION or not shards:
        raise ValueError("Could not verify the pinned FineWeb-Edu snapshot")
    stream = datasets.load_dataset(
        FINEWEB, "sample-10BT", revision=REVISION, split="train", streaming=True
    ).shuffle(seed=args.seed, buffer_size=4096)
    provenance = {
        "dataset": FINEWEB,
        "revision": REVISION,
        "config": "sample-10BT",
        "split": "train",
        "shard_sha256_from_hub": shards,
        "shuffle_buffer": 4096,
        "workers": 1,
        "datasets": datasets.__version__,
        "huggingface_hub": hub.__version__,
    }
    return ((0, i, row) for i, row in enumerate(stream, 1)), provenance


def spans(words, size):
    for i in range(len(words) - size + 1):
        yield tuple(words[i : i + size])


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def words(text):
    return re.findall(r"\w+", normalize(text))


def exclusions(paths):
    index = defaultdict(set)
    for _, _, row in records(paths):
        terms = words(row["text"])
        if not terms:
            raise ValueError("Empty benchmark exclusion after normalization")
        size = min(13, len(terms))
        index[size].update(spans(terms, size))
    return index


def url_key(url):
    if not url:
        return None
    try:
        parsed = urlsplit(url if "://" in url else "//" + url)
    except ValueError:
        return None
    if not parsed.hostname:
        return None
    return digest(parsed.hostname.removeprefix("www.") + parsed.path.rstrip("/"))


def build(args, tok):
    sizes = {"train": args.train_targets, "valid": args.valid_targets}
    if args.length <= 0 or any(n <= 0 or n % args.length for n in sizes.values()):
        raise ValueError("Budgets must be positive multiples of a positive --length")
    arrays = {
        k: np.empty((n // args.length, args.length + 1), dtype="<i4")
        for k, n in sizes.items()
    }
    index = exclusions(args.exclude)
    stream, source = source_rows(args)
    accepted = {k: [] for k in sizes}
    rejected = Counter()
    docs, urls, windows = set(), set(), set()
    for src, line, row in stream:
        text = row["text"]
        doc = digest(normalize(text))
        url = url_key(row.get("url"))
        if doc in docs or url in urls:
            rejected["duplicate_document_or_url"] += 1
            continue
        docs.add(doc)
        if url:
            urls.add(url)
        if index:
            terms = words(text)
            if any(
                ng in banned for k, banned in index.items() for ng in spans(terms, k)
            ):
                rejected["benchmark_overlap"] += 1
                continue
        ids = tokens(tok, text)
        choices = len(ids) - args.length
        if choices <= 0:
            rejected["short"] += 1
            continue
        # Split before choosing a window. Neither training budget nor model seed enters the split.
        split = "valid" if int(doc[:16], 16) % 32 == 0 else "train"
        draw = sha256(f"{args.seed}:{doc}".encode()).digest()
        start = 0 if draw[0] % 8 == 0 else int.from_bytes(draw[1:], "big") % choices
        window = np.asarray(ids[start : start + args.length + 1], dtype="<i4")
        key = sha256(window.tobytes()).digest()
        if key in windows:
            rejected["duplicate_window"] += 1
            continue
        # Reserve even over-quota windows so changing one budget leaves the other split unchanged.
        windows.add(key)
        n = len(accepted[split])
        if n == len(arrays[split]):
            rejected[f"{split}_full"] += 1
            continue
        arrays[split][n] = window
        accepted[split].append(
            {
                "source": src,
                "row": line,
                "text_sha256": digest(text),
                "offset": start,
                "tokens": len(ids),
            }
        )
        if all(len(accepted[k]) == len(a) for k, a in arrays.items()):
            break
    else:
        counts = {k: len(v) for k, v in accepted.items()}
        raise ValueError(
            f"Insufficient distinct windows. Available up to each quota {counts}"
        )
    meta = {
        "source": source,
        "seed": args.seed,
        "validation_modulus": 32,
        "exclude_sha256": [file_hash(p) for p in args.exclude],
        "rejected": dict(rejected),
        "accepted": accepted,
    }
    return arrays, meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--model", type=Path, required=True, help="Dory tokenizer directory"
    )
    common.add_argument(
        "--out", type=Path, required=True, help="New or empty directory"
    )
    replay = cmd.add_parser("pilot", parents=[common])
    replay.add_argument(
        "--rows", type=Path, help="Saved HF rows response for offline replay"
    )
    larger = cmd.add_parser("build", parents=[common])
    source = larger.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--jsonl", action="append", type=Path, help="Repeat for ordered input files"
    )
    source.add_argument(
        "--fineweb", action="store_true", help="Stream pinned FineWeb-Edu sample-10BT"
    )
    larger.add_argument(
        "--exclude", action="append", default=[], type=Path, help="Benchmark text JSONL"
    )
    larger.add_argument("--length", type=int, default=64)
    larger.add_argument("--train-targets", type=int, default=1_000_000)
    larger.add_argument("--valid-targets", type=int, default=8192)
    larger.add_argument("--seed", type=int, default=71)
    args = parser.parse_args(argv)
    out = args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Use a new or empty output directory")
    tok_path = args.model / "tokenizer.json"
    if file_hash(tok_path) != TOKENIZER_SHA:
        parser.error("Expected the pinned Dory tokenizer.json")
    tok = tokenizers.Tokenizer.from_file(str(tok_path))
    arrays, meta = (pilot if args.mode == "pilot" else build)(args, tok)
    manifest = dict(
        mode=args.mode,
        length=arrays["train"].shape[1] - 1,
        tokenizer_sha256=TOKENIZER_SHA,
        python=platform.python_version(),
        numpy=np.__version__,
        tokenizers=tokenizers.__version__,
        script_sha256=file_hash(Path(__file__)),
        splits={},
        **meta,
    )
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        for k, a in arrays.items():
            path = Path(tmp) / f"{k}.npy"
            np.save(path, a, allow_pickle=False)
            manifest["splits"][k] = {
                "windows": len(a),
                "targets": len(a) * manifest["length"],
                "sha256": file_hash(path),
                "token_bytes_sha256": sha256(a.tobytes()).hexdigest(),
            }
        manifest_path = Path(tmp) / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        for name in ("train.npy", "valid.npy", "manifest.json"):
            (Path(tmp) / name).rename(out / name)
    print(json.dumps(manifest["splits"], indent=2))


if __name__ == "__main__":
    main()
