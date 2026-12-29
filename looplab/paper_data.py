"""Contiguous 512-target continuations of curve-v1 for the matched length study.

Build curve-v1, QA and looplab.decay_data first. Use requirements-curve.txt
for the first source replay. Later checks need only the finished directory.
Rows contain 513 source IDs. The trainer prepends BOS to the inputs and drops
its logit, so the supervised labels are always columns 1 through 512.
"""

import argparse
import json
import multiprocessing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import curve, data, decay_data, questions
from .fetch import DEFAULT, digest

DOCUMENTS = "e83705208169fbccb64269c676ee664b700ab16ba6951b1a5b914c422690eb4a"
MANIFEST = "410c25a1a546afdceb5287fda1cce6f08322f7583cd5ce420717fd7dc04c018d"
PIN = {
    "train": (
        "2eb42b45e7ff156a4d08b1cc63a988fd84eb2f5a40e2496db32c8ba9ce9504f0",
        "4fc0df625dce34db892abec0a61ee78436de39687440ede0f5666deeb406a951",
    ),
    "valid": (
        decay_data.PIN,
        "25fa1ae788b7907f2a0363994221de55c392240d90bad2b2e8e6196b5a958d25",
    ),
}


def documents(cache, model, records):
    """Re-use the decay reader and its full-text hash checks on the train split."""
    if cache.exists():
        raw = cache.read_bytes()
    else:
        # Isolate speculative Arrow I/O so it cannot hang the parent at shutdown.
        ctx = multiprocessing.get_context("spawn")
        rx, tx = ctx.Pipe(duplex=False)
        child = ctx.Process(target=decay_data.recover, args=(tx, model, records))
        child.start()
        tx.close()
        try:
            with rx:
                raw = rx.recv_bytes()
            child.join(timeout=5)
        except EOFError as exc:
            raise RuntimeError("Could not replay FineWeb-Edu train documents") from exc
        finally:
            if child.is_alive():
                child.kill()
            child.join()
            child.close()
    if sha256(raw).hexdigest() != DOCUMENTS:
        raise ValueError("Training documents or URL hashes changed")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("xb") as stream:
            stream.write(raw)
    return json.loads(raw)


def candidates(records):
    """Keep the original offset and ordering inside the published 64k prefix."""
    return [
        (i, r)
        for i, r in enumerate(records[:1000])
        if r["tokens"] - r["offset"] >= 513
    ]


def select(rows, eligible, train, valid, held_out, prompts, count=125):
    texts = {r["text_sha256"] for r in held_out}
    urls = {r["url_sha256"] for r in held_out}
    windows, origins = [], []
    for j, ((n, url, ids), (i, r)) in enumerate(zip(rows, eligible, strict=True)):
        start = r["offset"]
        x = np.asarray(ids[start : start + 513], dtype="<i4")
        if (
            n != j
            or len(ids) != r["tokens"]
            or len(x) != 513
            or not np.array_equal(train[i], x[:65])
        ):
            raise ValueError(f"Changed curve-v1 training window {i}")
        if not url or url in urls or r["text_sha256"] in texts:
            raise ValueError("Expected distinct documents and URLs")
        urls.add(url)
        texts.add(r["text_sha256"])
        windows.append(x)
        origins.append(dict(train_index=i, url_sha256=url, **r))
    # Apply the original exclusion rule to all 513 tokens, including new suffixes.
    keep = curve.keep(windows, valid, prompts, count)
    return np.stack([windows[i] for i in keep]), [origins[i] for i in keep]


def manifest(folder, accepted):
    splits = {}
    for name, n in (("train", 125), ("valid", 32)):
        path = folder / f"{name}.npy"
        x = np.load(path, allow_pickle=False)
        if (
            x.shape != (n, 513)
            or x.dtype != np.dtype("<i4")
            or curve.fingerprint(x, accepted[name]) != PIN[name]
        ):
            raise ValueError(f"Changed {name} tokens or provenance")
        splits[name] = {
            "windows": n,
            "targets": n * 512,
            "sha256": digest(path),
            "token_bytes_sha256": PIN[name][0],
            "rows_sha256": PIN[name][1],
            "label_bytes_sha256": sha256(x[:, 1:].tobytes()).hexdigest(),
        }
    return {
        "recipe": "paper-b-v1",
        "length": 512,
        "dataset": data.FINEWEB,
        "revision": data.REVISION,
        "seed": 71,
        "tokenizer_sha256": data.TOKENIZER_SHA,
        "curve_first_64k_sha256": curve.PIN["first_64k"][0],
        "curve_valid_sha256": curve.PIN["valid"][0],
        "eligible_documents_sha256": DOCUMENTS,
        "decay_manifest_sha256": decay_data.MANIFEST,
        "qa_sha256": questions.QUESTIONS_SHA,
        "splits": splits,
        "accepted": accepted,
    }


def check(folder):
    raw = (folder / "manifest.json").read_bytes()
    saved = json.loads(raw)
    if (
        sha256(raw).hexdigest() != MANIFEST
        or saved != manifest(folder, saved["accepted"])
    ):
        raise ValueError("Unexpected paper-b-v1 manifest")
    return saved["splits"]


def build(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    curve.check(args.curve)
    meta = json.loads((args.curve / "manifest.json").read_bytes())
    short = curve.read_arrays(args.curve, meta)
    decay = args.decay / "manifest.json"
    if digest(decay) != decay_data.MANIFEST:
        raise ValueError("Unexpected decay provenance")
    held_out = json.loads(decay.read_bytes())["origins"]
    valid = np.load(args.decay / "valid.npy", allow_pickle=False)
    decay_data.verify(valid)
    raw = args.qa.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != questions.QUESTIONS_SHA:
        raise ValueError("Unexpected QA prompts")
    prompts = [
        np.asarray(json.loads(line)["ids"], dtype="<i4") for line in raw.splitlines()
    ]
    eligible = candidates(meta["accepted"]["train"])
    rows = documents(args.cache, args.model, [r for _, r in eligible])
    train, origins = select(
        rows, eligible, short["train"], [*short["valid"], *valid], held_out, prompts
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        dest = Path(tmp) / "panel"
        dest.mkdir()
        np.save(dest / "train.npy", train, allow_pickle=False)
        np.save(dest / "valid.npy", valid, allow_pickle=False)
        info = manifest(dest, {"train": origins, "valid": held_out})
        raw = (json.dumps(info, indent=2) + "\n").encode()
        (dest / "manifest.json").write_bytes(raw)
        check(dest)
        dest.rename(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--curve", type=Path, default=Path("data/curve-v1"))
    parser.add_argument("--decay", type=Path, default=Path("data/decay-v1"))
    parser.add_argument("--qa", type=Path, default=Path("data/qa/questions.jsonl"))
    parser.add_argument(
        "--cache", type=Path, default=Path("data/paper-b-inputs/ids.json")
    )
    parser.add_argument("--out", type=Path, default=Path("data/paper-b-v1"))
    parser.add_argument("--check", action="store_true", help="Verify the panel offline")
    args = parser.parse_args()
    if not args.check:
        build(args)
    print(json.dumps(check(args.out), indent=2))
    print("manifest", digest(args.out / "manifest.json"))


if __name__ == "__main__":
    main()
