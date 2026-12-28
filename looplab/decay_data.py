"""Nested 256/512-target windows from screened curve-v1 validation documents."""

import argparse
import json
import multiprocessing
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .fetch import DEFAULT, digest

PIN = "7a86d608ac84db8cdb958cf2a24f7e247902b0841f295c51c229521080e0c5ec"
PREFIX = "7ac0c0542ba47164b147cb84b2083f0b95f86e551c8025acb37c5989947983f2"
DOCS = "ac7c9503ffe47cd583788b2714c0d536e78fa425339745dcee6f82e3bfd4d42f"
MANIFEST = "f4da49278fc4670d143fde3598f98950cfa754a498b2c00a9695597016334998"


def recover(pipe, model, records):
    """Replay the pinned shuffle only as far as the last original validation row."""
    import pyarrow as pa

    from . import data

    pa.set_io_thread_count(2)
    tokenizer = model / "tokenizer.json"
    if digest(tokenizer) != data.TOKENIZER_SHA:
        raise ValueError("Expected the pinned tokenizer")
    tok = data.tokenizers.Tokenizer.from_file(str(tokenizer))
    want = {r["row"]: i for i, r in enumerate(records)}
    rows = []
    stream, _ = data.source_rows(SimpleNamespace(jsonl=None, seed=71))
    for _, number, doc in stream:
        if number not in want:
            continue
        i = want[number]
        if data.digest(doc["text"]) != records[i]["text_sha256"]:
            raise ValueError(f"Changed FineWeb-Edu document {i}")
        rows.append([i, data.url_key(doc["url"]), data.tokens(tok, doc["text"])])
        if len(rows) == len(records):
            break
    with pipe:
        pipe.send_bytes(json.dumps(rows, separators=(",", ":")).encode())


def documents(cache, model, records):
    if cache.exists():
        raw = cache.read_bytes()
    else:
        # Keep Arrow's speculative I/O in a child. It can hang at interpreter exit.
        ctx = multiprocessing.get_context("spawn")
        receive, send = ctx.Pipe(duplex=False)
        child = ctx.Process(target=recover, args=(send, model, records))
        child.start()
        send.close()
        try:
            with receive:
                raw = receive.recv_bytes()
            child.join(timeout=5)
        except EOFError as exc:
            raise RuntimeError("Could not recover the curve-v1 documents") from exc
        finally:
            if child.is_alive():
                child.terminate()
                child.join(timeout=5)
                if child.is_alive():
                    child.kill()
            child.join()
            child.close()
    if sha256(raw).hexdigest() != DOCS:
        raise ValueError("Changed validation documents or URL hashes")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
    return json.loads(raw)


def select(rows, records, valid, train, prompts, count=32):
    """Prefer exact offsets, then smallest left shift, then original index."""
    from .curve import pieces

    candidates = []
    texts, urls = set(), set()
    for i, url, ids in rows:
        r = records[i]
        offset = r["offset"]
        if len(ids) != r["tokens"] or not np.array_equal(
            valid[i], ids[offset : offset + 65]
        ):
            raise ValueError(f"Original validation window {i} changed")
        if not url or url in urls or r["text_sha256"] in texts:
            raise ValueError("Expected distinct documents and URLs")
        urls.add(url)
        texts.add(r["text_sha256"])
        if len(ids) >= 513:
            start = min(offset, len(ids) - 513)
            candidates.append((offset - start, i, url, ids))

    blocked = {s for row in train for s in pieces(row, 8)}
    qa = {s for row in prompts for s in pieces(row, 13)}
    windows, origins = [], []
    for shift, i, url, ids in sorted(candidates):
        r = records[i]
        start = r["offset"] - shift
        window = np.asarray(ids[start : start + 513], dtype="<i4")
        if not blocked.isdisjoint(pieces(window, 8)) or not qa.isdisjoint(
            pieces(window, 13)
        ):
            continue
        windows.append(window)
        origins.append(
            {
                "valid_index": i,
                "text_sha256": r["text_sha256"],
                "url_sha256": url,
                "original_offset": r["offset"],
                "offset": start,
            }
        )
        if len(windows) == count:
            return np.asarray(windows, dtype="<i4"), origins
    raise ValueError("Not enough eligible validation documents")


def verify(a):
    if (
        a.shape != (32, 513)
        or a.dtype != np.dtype("<i4")
        or sha256(a.tobytes()).hexdigest() != PIN
        or sha256(a[:, :257].tobytes()).hexdigest() != PREFIX
    ):
        raise ValueError("Unexpected decay panel or nested prefix")


def build(args):
    from . import curve, data, questions

    curve.check(args.curve)
    meta = json.loads((args.curve / "manifest.json").read_bytes())
    records = meta["accepted"]["valid"]
    arrays = curve.read_arrays(args.curve, meta)
    raw = args.qa.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != questions.QUESTIONS_SHA:
        raise ValueError("Unexpected QA prompts")
    prompts = [
        np.asarray(json.loads(line)["ids"], dtype="<i4") for line in raw.splitlines()
    ]
    rows = documents(args.cache, args.model, records)
    windows, origins = select(rows, records, arrays["valid"], arrays["train"], prompts)
    verify(windows)
    manifest = {
        "recipe": "dory-decay-v1",
        "dataset": data.FINEWEB,
        "revision": data.REVISION,
        "tokenizer_sha256": data.TOKENIZER_SHA,
        "curve_train_sha256": curve.PIN["train"][0],
        "curve_valid_sha256": curve.PIN["valid"][0],
        "qa_sha256": questions.QUESTIONS_SHA,
        "documents_sha256": DOCS,
        "token_bytes_sha256": PIN,
        "prefix_bytes_sha256": PREFIX,
        "origins": origins,
    }
    provenance = (json.dumps(manifest, indent=2) + "\n").encode()
    if sha256(provenance).hexdigest() != MANIFEST:
        raise ValueError("Unexpected decay provenance")
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "valid.npy"
    if target.exists():
        verify(np.load(target, allow_pickle=False))
    else:
        np.save(target, windows, allow_pickle=False)
    (args.out / "manifest.json").write_bytes(provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--curve", type=Path, default=Path("data/curve-v1"))
    parser.add_argument("--qa", type=Path, default=Path("data/qa/questions.jsonl"))
    parser.add_argument(
        "--cache", type=Path, default=Path("data/decay-inputs/ids.json")
    )
    parser.add_argument("--out", type=Path, default=Path("data/decay-v1"))
    parser.add_argument(
        "--check", action="store_true", help="verify tokens and provenance offline"
    )
    args = parser.parse_args()
    if not args.check:
        build(args)
    verify(np.load(args.out / "valid.npy", allow_pickle=False))
    if digest(args.out / "manifest.json") != MANIFEST:
        raise ValueError("Unexpected decay provenance")
    print(f"Verified 32 nested 256/512-target windows, SHA-256 {PIN}")


if __name__ == "__main__":
    main()
