"""Retokenize the 64k curve prefix and the matched 512-target panel from raw text.

The pinned data-only requirements are needed on first build. All subsequent
builds and checks can use the local project environment without network access.
"""

import argparse
import json
import multiprocessing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer

from . import curve, data, paper_data, questions
from .fetch import DEFAULT, digest

TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
MODEL = Path("checkpoints/qwen")
CURVE = Path("data/curve-v1")
LONG = Path("data/paper-b-v1")
CACHE = Path("data/qwen-inputs/documents.json")
OUT = {64: Path("data/qwen-curve-v1"), 512: Path("data/qwen-long-v1")}
DOCUMENTS = "467cb9ae32258b46722d98abd4eacc3fab777f6df7660345b3532fff89d57e76"
PIN = {
    64: "2c248e19464ae425dafff3fdc4941b5d45853616b6cc213d386277f12bee7c9c",
    512: "e97417d60fe7e1b3c3e1a3911d1ed33efd7b7450fde8a261e4b1344953f1863e",
}


def _records():
    curve.check(CURVE)
    rows = json.loads((CURVE / "manifest.json").read_bytes())["accepted"]
    return {"train": rows["train"][:1000], "valid": rows["valid"]}


def _recover(pipe, records):
    import pyarrow as pa

    pa.set_io_thread_count(2)
    wanted = {r["row"]: r["text_sha256"] for r in records}
    docs = []
    stream, _ = data.source_rows(SimpleNamespace(jsonl=None, seed=71))
    for _, number, doc in stream:
        if number not in wanted:
            continue
        if data.digest(doc["text"]) != wanted[number]:
            raise ValueError(f"FineWeb-Edu source mismatch at row {number}")
        docs.append([number, data.url_key(doc["url"]), doc["text"]])
        if len(docs) == len(wanted):
            break
    with pipe:
        pipe.send_bytes(json.dumps(docs, separators=(",", ":"), ensure_ascii=False).encode())


def documents(cache, rows):
    """Read only the source prefix needed for curve-v1 train 64k and validation."""
    records = sorted(rows["train"] + rows["valid"], key=lambda r: r["row"])
    if cache.exists():
        raw = cache.read_bytes()
    else:
        ctx = multiprocessing.get_context("spawn")
        rx, tx = ctx.Pipe(duplex=False)
        child = ctx.Process(target=_recover, args=(tx, records))
        child.start()
        tx.close()
        try:
            with rx:
                raw = rx.recv_bytes()
            child.join(timeout=5)
        except EOFError as exc:
            raise RuntimeError("Failed to replay the curve-v1 documents") from exc
        finally:
            if child.is_alive():
                child.kill()
            child.join()
            child.close()
    if sha256(raw).hexdigest() != DOCUMENTS:
        raise ValueError("Unexpected source replay")
    docs = {}
    urls = set()
    for row, (i, url, text) in zip(records, json.loads(raw), strict=True):
        if (
            i != row["row"] or data.digest(text) != row["text_sha256"]
            or i in docs or not url or url in urls
        ):
            raise ValueError("Unexpected source ordering, document or URL")
        urls.add(url)
        docs[i] = text
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("xb") as stream:
            stream.write(raw)
    return docs


def window(original, target, record, expected):
    """Keep the nearest raw character start, breaking ties to the earlier ID."""
    source = record["offset"]
    if not np.array_equal(original.ids[source : source + len(expected)], expected):
        raise ValueError("Source window mismatch")
    anchor = original.offsets[source][0]
    starts = [x for x, _ in target.offsets]
    if len(starts) < len(expected):
        raise ValueError("Cannot fill window within its source document")
    nearest = min(range(len(starts)), key=lambda j: abs(anchor - starts[j]))
    start = min(nearest, len(starts) - len(expected))
    info = dict(
        text_sha256=record["text_sha256"], dory_offset=source, offset=start,
        dory_character=anchor, character=starts[start], shifted_for_length=nearest-start,
    )
    return target.ids[start : start + len(expected)], info


def _tokenizer(path, pin):
    if digest(path) != pin:
        raise ValueError("Unexpected tokenizer")
    return Tokenizer.from_file(str(path))


def _qa(dory, qwen):
    raw = Path("data/qa/questions.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != questions.QUESTIONS_SHA:
        raise ValueError("Unexpected QA exclusions")
    prompts = []
    for line in raw.splitlines():
        ids = json.loads(line)["ids"]
        text = dory.decode(ids, skip_special_tokens=False)
        if data.tokens(dory, text) != ids:
            raise ValueError("Changed QA prompt")
        prompts.append(np.asarray(qwen.encode(text, add_special_tokens=False).ids, dtype="<i4"))
    return prompts


def _panel(length, docs, records, dory, qwen):
    folder = CURVE if length == 64 else LONG
    meta = json.loads((folder / "manifest.json").read_bytes())
    arrays, accepted = {}, {}
    for split, count in zip(("train", "valid"), ((1000, 128) if length == 64 else (125, 32))):
        source = np.load(folder / f"{split}.npy", allow_pickle=False)
        ids, rows = [], []
        for i, record in enumerate(meta["accepted"][split][:count]):
            index = i if length == 64 else record[f"{split}_index"]
            ref = records[split][index]
            if ref["text_sha256"] != record["text_sha256"]:
                raise ValueError("Unexpected source identity")
            text = docs[ref["row"]]
            old = dory.encode(text, add_special_tokens=False)
            new = qwen.encode(text, add_special_tokens=False)
            values, row = window(old, new, record, source[i])
            ids.append(values)
            rows.append(dict(curve_index=index, row=ref["row"], **row))
        x = np.asarray(ids, dtype="<i4")
        if x.shape != (count, length + 1) or len(np.unique(x, axis=0)) != count:
            raise ValueError("Missing or duplicate Qwen windows")
        arrays[split], accepted[split] = x, rows
    return arrays, accepted


def _write(dest, length, arrays, accepted):
    dest.mkdir()
    splits = {}
    for split, values in arrays.items():
        path = dest / f"{split}.npy"
        np.save(path, values, allow_pickle=False)
        tokens, provenance = curve.fingerprint(values, accepted[split])
        splits[split] = dict(
            windows=len(values), targets=len(values)*length, sha256=digest(path),
            token_bytes_sha256=tokens, label_bytes_sha256=sha256(values[:, 1:].tobytes()).hexdigest(),
            rows_sha256=provenance,
        )
    meta = dict(
        recipe=OUT[length].name, length=length, tokenizer_sha256=TOKENIZER,
        dataset=data.FINEWEB, revision=data.REVISION, seed=71, documents_sha256=DOCUMENTS,
        curve_first_64k_sha256=curve.PIN["first_64k"][0], curve_valid_sha256=curve.PIN["valid"][0],
        long_manifest_sha256=paper_data.MANIFEST, qa_sha256=questions.QUESTIONS_SHA,
        splits=splits, accepted=accepted,
    )
    (dest / "manifest.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())


def check(folder):
    folder = Path(folder)
    raw = (folder / "manifest.json").read_bytes()
    meta = json.loads(raw)
    length = meta["length"]
    if sha256(raw).hexdigest() != PIN.get(length) or meta["tokenizer_sha256"] != TOKENIZER:
        raise ValueError("Unexpected Qwen text manifest")
    for split, spec in meta["splits"].items():
        path = folder / f"{split}.npy"
        if digest(path) != spec["sha256"]:
            raise ValueError(f"Changed {split} array")
        x = np.load(path, allow_pickle=False)
        if x.shape != (spec["windows"], length + 1) or x.dtype != np.dtype("<i4"):
            raise ValueError(f"Wrong {split} geometry")
    return meta["splits"]


def build(cache, model, root):
    records = _records()
    paper_data.check(LONG)
    dory = _tokenizer(DEFAULT / "tokenizer.json", data.TOKENIZER_SHA)
    qwen = _tokenizer(model / "tokenizer.json", TOKENIZER)
    docs = documents(cache, records)
    panels = {n: _panel(n, docs, records, dory, qwen) for n in OUT}
    # All original document exclusions still apply. Screen spans again after
    # retokenization, including train/validation pairs of unequal lengths.
    train, valid = [[row for panel, _ in panels.values() for row in panel[s]]
                    for s in ("train", "valid")]
    curve.keep(train, valid, _qa(dory, qwen), len(train))
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        for n, (arrays, rows) in panels.items():
            dest = Path(tmp) / OUT[n].name
            _write(dest, n, arrays, rows)
            check(dest)
        for folder in OUT.values():
            (Path(tmp) / folder.name).rename(root / folder.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check:
        if any((args.root / folder.name).exists() for folder in OUT.values()):
            parser.error("Choose fresh output directories or use --check")
        build(args.cache, args.model, args.root)
    for folder in OUT.values():
        dest = args.root / folder.name
        print(dest.name, json.dumps(check(dest), indent=2))
        print("manifest", digest(dest / "manifest.json"))


if __name__ == "__main__":
    main()
