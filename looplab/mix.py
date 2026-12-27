"""Build a deterministic, four-source training stream in the CPU data environment."""

import argparse
import json
import re
import shutil
import tarfile
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np

from . import curve, data, pointers, questions
from .fetch import DEFAULT, digest

DOMAINS = ("prose", "math", "code", "tools")
TRAIN, VALID = 15625, 128
GSM = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/"
SOURCES = {
    "wiki.parquet": (
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/train-00000-of-00002.parquet",
        "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
        "CC-BY-SA-3.0 / GFDL",
    ),
    "gsm8k-train.jsonl": (
        GSM + "grade_school_math/data/train.jsonl",
        "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
        "MIT",
    ),
    "gsm8k-test.jsonl": (
        GSM + "grade_school_math/data/test.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        "MIT, exclusion only",
    ),
    "gsm8k-LICENSE": (
        GSM + "LICENSE",
        "86bbb73e855821d7c401912fd4bf82e34313e6e3b6fd6f909f2b6cc9e209a53b",
        "MIT",
    ),
    "Python-3.13.5.tar.xz": (
        "https://www.python.org/ftp/python/3.13.5/Python-3.13.5.tar.xz",
        "93e583f243454e6e9e4588ca2c2662206ad961659863277afcdb96801647d640",
        "PSF-2.0",
    ),
    "toolace.json": (
        "https://huggingface.co/datasets/Team-ACE/ToolACE/resolve/6bda777c88d21e5a204703c1ee45597a8fa4f734/data.json",
        "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e",
        "Apache-2.0",
    ),
}
PIN = {
    "first_64k": (
        "67cd8dfbe9abc27150b1ec1c6ade2cd37b51926abb15402f00048ba0880eabf7",
        "3621e29876ab19cb91f4c34e2877e8170cae1c601bfeb501ed801c7e7e0e789f",
    ),
    "train": (
        "5c1b931c1d40743df7453d5bb4ada97a28a2f7021d2a412091c2bb3d5e84004f",
        "caceaa043a2826ebeb8439515fb938b357954f9b568fa25cfbe44aeb38b39f3f",
    ),
    "valid": (
        "f52e5dc976c4a9c3a2a585c98f931db02f1da31abe1229ed1c917547c45e1dbd",
        "c25202644ba6e233826db814ddf5d9e75d8410126e26803e5913173f3999a50f",
    ),
}
MANIFEST = "931cc8506d25149291acee3bed08db61bdcde428946ee4889518e371c3e73bb7"


def download(url, target):
    """Retry transient errors only. Never publish a partial or unverified file."""
    for attempt in range(4):
        try:
            with urlopen(url, timeout=120) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            return
        except (URLError, TimeoutError, ConnectionError) as exc:
            if attempt == 3 or (
                isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429
            ):
                raise
            time.sleep(2**attempt)


def sources(folder, offline):
    folder.mkdir(exist_ok=True, parents=True)
    for name, (url, expected, _) in SOURCES.items():
        path = folder / name
        if not path.exists() and not offline:
            with TemporaryDirectory(dir=folder) as tmp:
                temp = Path(tmp) / name
                download(url, temp)
                if digest(temp) != expected:
                    raise ValueError(f"Download changed for {name}")
                temp.rename(path)
        if digest(path) != expected:
            raise ValueError(f"Unexpected source {name}")


def gsm(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            yield row["question"], re.sub(r"<<.*?>>", "", row["answer"])


def wiki(folder):
    """One substantial prose paragraph per top-level article, no headers."""
    import pyarrow.parquet as pq

    article = None
    index = -1
    with pq.ParquetFile(folder / "wiki.parquet") as stream:
        for batch in stream.iter_batches(batch_size=1024, use_threads=False):
            for text in batch.column(0).to_pylist():
                index += 1
                s = text.strip()
                if re.fullmatch(r"= [^=].* =", s):
                    article = s
                elif article and len(s) >= 480 and not s.startswith("="):
                    yield index, article, s
                    article = None


def tools(folder):
    """Retain dialogues with an apparent assistant function call, omit system templates."""
    rows = json.loads((folder / "toolace.json").read_bytes())
    for i, row in enumerate(rows):
        turns = row["conversations"]
        if (
            len(turns) >= 2
            and turns[1]["from"] == "assistant"
            and turns[1]["value"].lstrip().startswith("[")
        ):
            body = "\n".join(f"{t['from']}: {t['value'].strip()}" for t in turns)
            yield i, body, body


def modules(folder):
    """Read data as UTF-8 text only. Never extract, import or execute a source file."""
    skip = {
        "antigravity",
        "keyword",
        "random",
        "hmac",
        "secrets",
        "socket",
        "ssl",
        "this",
        "tracemalloc",
        "decimal",
        "token",
        "stringprep",
    }
    notices = re.compile(
        r"copyright|licen[cs]e|public domain|all rights reserved|permission (?:is )?(?:hereby|to)|do not edit",
        re.IGNORECASE,
    )
    result = {}
    with tarfile.open(folder / "Python-3.13.5.tar.xz", "r|xz") as archive:
        for member in archive:
            if not member.isfile() or not re.fullmatch(
                r"Python-3\.13\.5/Lib/[^/_][^/]*\.py", member.name
            ):
                continue
            if Path(member.name).stem in skip:
                continue
            text = archive.extractfile(member).read().decode("utf8")
            if not notices.search(text):
                result[Path(member.name).name] = text
    return result


def rank(s):
    return int(data.digest("421|" + s), 16)


def candidates(folder, tok, domain):
    """Return a group key, proposed split, and one unpadded contiguous window."""
    if domain == "code":
        files = modules(folder)
        nv = 0
        for path in sorted(files, key=rank):
            ids = data.tokens(tok, files[path])
            valid = nv < 32 and len(ids) >= 520
            nv += int(valid)
            phase = rank("phase|" + path) % 65
            offsets = sorted(
                range(phase, len(ids) - 64, 65), key=lambda i: rank(f"{path}|{i}")
            )
            for offset in offsets[:4] if valid else offsets:
                yield valid, path, data.digest(path), offset, ids[offset : offset + 65]
        return
    if domain == "prose":
        rows = wiki(folder)
    elif domain == "math":
        rows = (
            (i, q, q + "\n" + a)
            for i, (q, a) in enumerate(gsm(folder / "gsm8k-train.jsonl"))
        )
    elif domain == "tools":
        rows = tools(folder)
    else:
        raise ValueError(domain)
    seen = set()
    for i, group, text in rows:
        key = data.digest(data.normalize(group))
        if key in seen:
            continue
        seen.add(key)
        enc = tok.encode(text, add_special_tokens=False)
        ids = enc.ids
        if len(ids) < 65:
            continue
        low, high = 0, len(ids) - 65
        if domain == "tools":
            marker = "\nassistant: "
            begin = text.index(marker + "[") + len(marker)
            end = text.find("]", begin)
            if end < 0:
                continue
            positions = [
                j for j, (a, b) in enumerate(enc.offsets) if b > begin and a <= end
            ]
            if not positions:
                continue
            overlap = min(8, len(positions))
            low = max(low, positions[overlap - 1] - 64)
            high = min(high, positions[-overlap])
        holdout = rank(key) % 24 == 0
        # Tool templates repeat across many calls. Allow alternative training
        # offsets, while keeping at most one window per dialogue in the stream.
        salts = (
            ("offset|", "second|", "third|")
            if domain == "tools" and not holdout
            else ("offset|",)
        )
        offsets = {low + rank(salt + key) % (high - low + 1) for salt in salts}
        for offset in sorted(offsets):
            yield holdout, i, key, offset, ids[offset : offset + 65]


def benchmark(folder, qa, tok):
    raw = qa.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != questions.QUESTIONS_SHA:
        raise ValueError("QA panel changed")
    for line in raw.splitlines():
        yield json.loads(line)["ids"]
    for item in pointers.items():
        yield data.tokens(tok, item["prompt"])
    for q, a in gsm(folder / "gsm8k-test.jsonl"):
        yield data.tokens(tok, q + "\n" + a)
        yield data.tokens(tok, a)


def grams(rows, size):
    return {
        piece
        for row in rows
        for piece in curve.pieces(np.asarray(row, dtype="<i4"), size)
    }


def intersects(row, size, blocked):
    return any(s in blocked for s in curve.pieces(row, size))


def choose(groups, banned, n=TRAIN, nvalid=VALID, cross=None):
    """Reserve validation across all fields first, then reject conflicts globally."""
    valid, pool, train = ({d: [] for d in DOMAINS} for _ in range(3))
    seen = set()
    tally = Counter()
    for domain in DOMAINS:
        for holdout, source, key, offset, tokens in groups[domain]:
            row = np.asarray(tokens, dtype="<i4")
            if cross and intersects(row, 8, cross[holdout]):
                tally[domain + "_cross"] += 1
                continue
            if intersects(row, 13, banned):
                tally[domain + "_benchmark"] += 1
                continue
            if row.tobytes() in seen:
                tally[domain + "_duplicate"] += 1
                continue
            seen.add(row.tobytes())
            origin = {"domain": domain, "source": source, "doc": key, "offset": offset}
            (valid if holdout else pool)[domain].append((row, origin))
        valid[domain].sort(
            key=lambda pair: rank(
                "holdout|" + pair[1]["doc"] + "|" + str(pair[1]["offset"])
            )
        )
        valid[domain] = valid[domain][:nvalid]
        if len(valid[domain]) != nvalid:
            raise ValueError(f"Too few {domain} validation windows")
    reserve = grams((row for records in valid.values() for row, _ in records), 8)
    for i, domain in enumerate(DOMAINS):
        required = len(range(i, n, 4))
        used = set()
        for row, origin in sorted(
            pool[domain], key=lambda pair: rank(f"{pair[1]['doc']}|{pair[1]['offset']}")
        ):
            if domain != "code" and origin["doc"] in used:
                continue
            if intersects(row, 8, reserve):
                tally[domain + "_validation"] += 1
                continue
            train[domain].append((row, origin))
            used.add(origin["doc"])
            if len(train[domain]) == required:
                break
        if len(train[domain]) != required:
            raise ValueError(
                f"Too few {domain} training windows ({len(train[domain])})"
            )

    def interleave(split, count):
        records = [split[DOMAINS[j % 4]][j // 4] for j in range(count)]
        return np.stack([r for r, _ in records]), [m for _, m in records]

    return interleave(train, n), interleave(valid, nvalid * 4), dict(tally)


def audit(arrays, accepted, banned=None):
    docs = {}
    seen = set()
    for k, size in (("train", TRAIN), ("valid", 4 * VALID)):
        x = arrays[k]
        if (
            x.shape != (size, 65)
            or len(accepted[k]) != size
            or x.min() < 0
            or x.max() >= 131072
        ):
            raise ValueError("Wrong shape or invalid ID")
        docs[k] = set()
        for i, (row, meta) in enumerate(zip(x, accepted[k], strict=True)):
            if meta["domain"] != DOMAINS[i % 4]:
                raise ValueError("Unbalanced stream")
            docs[k].add(meta["doc"])
            if row.tobytes() in seen:
                raise ValueError("Duplicate")
            seen.add(row.tobytes())
            if banned is not None and intersects(row, 13, banned):
                raise ValueError("Benchmark overlap")
    if docs["train"] & docs["valid"]:
        raise ValueError("Shared document")
    held = grams(arrays["valid"], 8)
    if any(intersects(row, 8, held) for row in arrays["train"]):
        raise ValueError("Shared 8-token span")


def fingerprints(arrays, accepted):
    return {
        "first_64k": curve.fingerprint(
            arrays["train"][:1000], accepted["train"][:1000]
        ),
        **{k: curve.fingerprint(a, accepted[k]) for k, a in arrays.items()},
    }


def check(out):
    path = out / "manifest.json"
    if digest(path) != MANIFEST:
        raise ValueError("Unrecognized mix-v1 manifest")
    meta = json.loads(path.read_bytes())
    arrays = curve.read_arrays(out, meta)
    audit(arrays, meta["accepted"])
    result = fingerprints(arrays, meta["accepted"])
    if result != PIN:
        raise ValueError("Wrong tokens or window provenance")
    return result


def build(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    tokenizer = args.model / "tokenizer.json"
    if digest(tokenizer) != data.TOKENIZER_SHA:
        raise ValueError("Tokenizer mismatch")
    tok = data.tokenizers.Tokenizer.from_file(str(tokenizer))
    sources(args.inputs, args.offline)
    banned = grams(benchmark(args.inputs, args.qa, tok), 13)
    groups = {d: candidates(args.inputs, tok, d) for d in DOMAINS}
    # Avoid train/valid collisions even when the two streams are cross-scored.
    curve.check(args.curve)
    cross = {
        held: grams(np.load(args.curve / name, allow_pickle=False), 8)
        for held, name in [(False, "valid.npy"), (True, "train.npy")]
    }
    train, valid, tally = choose(groups, banned, cross=cross)
    arrays = {"train": train[0], "valid": valid[0]}
    accepted = {"train": train[1], "valid": valid[1]}
    audit(arrays, accepted, banned)
    with TemporaryDirectory(dir=args.out.parent) as td:
        out = Path(td) / "stream"
        out.mkdir()
        splits = {}
        for k, x in arrays.items():
            path = out / f"{k}.npy"
            np.save(path, x, allow_pickle=False)
            splits[k] = {
                "windows": len(x),
                "targets": len(x) * 64,
                "sha256": digest(path),
                "token_bytes_sha256": sha256(x.tobytes()).hexdigest(),
            }
        meta = {
            "recipe": "dory-mix-v1",
            "length": 64,
            "seed": 421,
            "domains": DOMAINS,
            "sources": SOURCES,
            "curve": curve.PIN,
            "tokenizer_sha256": data.TOKENIZER_SHA,
            "qa_sha256": questions.QUESTIONS_SHA,
            "screen_13_sha256": sha256(b"".join(sorted(banned))).hexdigest(),
            "screen_13_count": len(banned),
            "rejected": tally,
            "splits": splits,
            "accepted": accepted,
        }
        (out / "manifest.json").write_bytes(
            (json.dumps(meta, sort_keys=True, separators=(",", ":")) + "\n").encode()
        )
        report = check(out)
        out.rename(args.out)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--inputs", type=Path, default=Path("data/mix-inputs"))
    parser.add_argument("--qa", type=Path, default=Path("data/qa/questions.jsonl"))
    parser.add_argument("--curve", type=Path, default=Path("data/curve-v1"))
    parser.add_argument("--out", type=Path, default=Path("data/mix-v1"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the finished stream without downloads",
    )
    args = parser.parse_args(argv)
    result = check(args.out) if args.check else build(args)
    print("Verified dory-mix-v1", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
