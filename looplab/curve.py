"""Build or verify the nested FineWeb-Edu development sample for Dory."""

import argparse
import gc
import json
import multiprocessing
import sys
import traceback
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import data, questions
from .fetch import DEFAULT, digest


def get_items(path):
    if path is not None:
        raw = path.read_bytes().replace(b"\r\n", b"\n")
    else:
        items = (
            q
            for task, rows in questions.public_files()
            for q in questions.select(task, rows)
        )
        raw = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in items).encode()
    if sha256(raw).hexdigest() != questions.ITEMS_SHA:
        raise ValueError("Unexpected QA sample")
    return [json.loads(line) for line in raw.splitlines()]


def fragments(items):
    """No bare short phrases. Keep longer fields and contextualize short stems."""
    for row in questions.exclusion_rows(items):
        if len(data.words(row["text"])) >= 5:
            yield row
    for item in items:
        stem = item["question"]
        if len(data.words(stem)) >= 5:
            continue
        for option in item["choices"]:
            text = stem + " " + option
            if len(data.words(text)) >= 5:
                yield {"text": text}
        # Include short options in the sequence in which they occur together.
        sequence = " ".join([stem, *item["choices"]])
        if len(data.words(sequence)) >= 5:
            yield {"text": sequence}


PIN = {
    "first_64k": (
        "6be612097d87106c96982d68e2317766a0d3ef827b869db6c8b6e897179f49c1",
        "29b985b446aff1082511527b576174ab18d2626a366018a52943265489971812",
    ),
    "train": (
        "ef0eb66d498bdc2e828e5e896d1baf4b9348d4175e76a86701f57de8d54cd8a9",
        "d74907a4825c9cad3c3391736413575a83514c6c3802e6af3f96ac361c56c7b1",
    ),
    "valid": (
        "864a2f641c2e85d42a24077246fb2442050ddf48dabfba3653d9529a29791431",
        "6774b1e04c59ce6729d7249e3d3721ac531e2e8f1c6029108548c644adede0f5",
    ),
}
SCREEN = "190437ecffb2081963e42079555b7ba306fc12b43a0496cfcaa13f4f676e4a99"


def pieces(row, n):
    raw = row.astype("<i4", copy=False).tobytes()
    return (raw[i : i + 4 * n] for i in range(0, len(raw) - 4 * n + 1, 4))


def keep(train, valid, questions_ids, num):
    """Keep validation fixed, reject entire conflicting training windows."""
    reserve = {s for row in valid for s in pieces(row, 8)}
    qa = {s for row in questions_ids for s in pieces(row, 13)}
    if any(s in qa for row in valid for s in pieces(row, 13)):
        raise ValueError("QA prompt overlaps validation")
    ids = []
    for i, row in enumerate(train):
        if any(s in reserve for s in pieces(row, 8)) or any(
            s in qa for s in pieces(row, 13)
        ):
            continue
        ids.append(i)
        if len(ids) == num:
            return ids
    raise ValueError("Not enough independent training windows")


def fingerprint(a, origins):
    raw = json.dumps(origins, sort_keys=True, separators=(",", ":")).encode()
    return (
        sha256(a.astype("<i4", copy=False).tobytes()).hexdigest(),
        sha256(raw).hexdigest(),
    )


def read_arrays(folder, meta):
    arrays = {}
    for k in ("train", "valid"):
        p = folder / f"{k}.npy"
        if digest(p) != meta["splits"][k]["sha256"]:
            raise ValueError(f"Changed array {k}")
        a = np.load(p, allow_pickle=False)
        if a.dtype != np.dtype("<i4") or a.shape != (len(meta["accepted"][k]), 65):
            raise ValueError(f"Wrong shape or dtype for {k}")
        arrays[k] = a
    return arrays


def check(folder):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if (
        meta["tokenizer_sha256"] != data.TOKENIZER_SHA
        or meta["length"] != 64
        or meta["exclude_sha256"] != [SCREEN]
        or meta["source"]["revision"] != data.REVISION
        or meta["seed"] != 71
        or meta.get("recipe") != "dory-curve-v1"
    ):
        raise ValueError("Unexpected recipe")
    arrays = read_arrays(folder, meta)
    result = {}
    for k, expected in PIN.items():
        a = arrays[k] if k != "first_64k" else arrays["train"][:1000]
        rows = (
            meta["accepted"][k]
            if k != "first_64k"
            else meta["accepted"]["train"][:1000]
        )
        pair = fingerprint(a, rows)
        if pair != expected:
            raise ValueError(
                f"Token or provenance mismatch in {k}. Check source and package versions."
            )
        result[k] = {
            "targets": len(a) * 64,
            "opening_rows": sum(item["offset"] == 0 for item in rows),
            "token_bytes_sha256": pair[0],
            "rows_sha256": pair[1],
        }
    return result


def select(work, out, questions_ids):
    meta = json.loads((work / "manifest.json").read_text(encoding="utf8"))
    arrays = read_arrays(work, meta)
    ids = keep(arrays["train"], arrays["valid"], questions_ids, 15625)
    x = arrays["train"][ids]
    selected = [meta["accepted"]["train"][i] for i in ids]
    meta.update(
        recipe="dory-curve-v1",
        qa_sha256=questions.QUESTIONS_SHA,
        candidates=len(arrays["train"]),
        rejected_for_span=ids[-1] + 1 - len(ids),
    )
    meta["accepted"]["train"] = selected
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "final"
        dest.mkdir()
        for key, a in [("train", x), ("valid", arrays["valid"])]:
            f = dest / f"{key}.npy"
            np.save(f, a, allow_pickle=False)
            meta["splits"][key] = {
                "windows": len(a),
                "targets": len(a) * 64,
                "sha256": digest(f),
                "token_bytes_sha256": sha256(a.tobytes()).hexdigest(),
            }
        (dest / "manifest.json").write_bytes(
            (json.dumps(meta, indent=2) + "\n").encode()
        )
        report = check(dest)
        if out.exists():
            raise FileExistsError(out)
        dest.rename(out)
    return report


def prompts(items, model):
    tokenizer = model / "tokenizer.json"
    if digest(tokenizer) != data.TOKENIZER_SHA:
        raise ValueError("Expected the pinned tokenizer")
    tok = data.tokenizers.Tokenizer.from_file(str(tokenizer))
    qa = questions.prepare(items, tok)
    if sha256(questions.jsonl(qa)).hexdigest() != questions.QUESTIONS_SHA:
        raise ValueError("Changed tokenized questions")
    return [np.asarray(r["ids"], dtype="<i4") for r in qa]


def build(model, out, items_path=None):
    if out.exists():
        raise FileExistsError(f"Choose a new folder for the curve: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    import pyarrow as pa

    # Bound speculative reads on the laptop and release reader cycles before shutdown.
    pa.set_io_thread_count(2)
    items = get_items(items_path)
    qids = prompts(items, model)
    with TemporaryDirectory(dir=out.parent) as tmp:
        screen = Path(tmp) / "screen.jsonl"
        screen.write_bytes(questions.jsonl(fragments(items)))
        if digest(screen) != SCREEN:
            raise ValueError("QA screen mismatch")
        candidates = Path(tmp) / "candidates"
        data.main(
            [
                "build",
                "--model",
                str(model),
                "--out",
                str(candidates),
                "--fineweb",
                "--exclude",
                str(screen),
                "--length",
                "64",
                "--train-targets",
                "1008192",
                "--valid-targets",
                "8192",
                "--seed",
                "71",
            ]
        )
        gc.collect()
        return select(candidates, out, qids)


def worker(pipe, model, out, items):
    # Report success only after build() has closed all files and verified the
    # finished directory. Keep Arrow and any background downloads in this process.
    with pipe:
        try:
            build(model, out, items)
        except (OSError, RuntimeError, ImportError, ValueError, SystemExit):
            pipe.send(traceback.format_exc())
        else:
            pipe.send(None)


def prepare(model, out, items=None):
    if out.exists():
        raise FileExistsError(out)
    ctx = multiprocessing.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    child = ctx.Process(target=worker, args=(send, model, out, items))
    child.start()
    send.close()
    try:
        with receive:
            try:
                failure = receive.recv()
            except EOFError as err:
                raise RuntimeError("Reader exited before verifying data") from err
        if failure is not None:
            raise RuntimeError(f"Data preparation failed:\n{failure}")
        report = check(out)
        child.join(timeout=10)
        if child.is_alive():
            print(
                "Verified data. Closing the reader still waiting on Arrow teardown.",
                file=sys.stderr,
            )
        elif child.exitcode:
            raise RuntimeError(f"Reader exited with status {child.exitcode}")
        return report
    finally:
        if child.is_alive():
            child.terminate()
            child.join(timeout=5)
            if child.is_alive():
                child.kill()
        child.join()
        child.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument(
        "--items",
        type=Path,
        help="optional original QA items JSONL for offline prompt preparation",
    )
    parser.add_argument("--out", type=Path, default=Path("data/curve-v1"))
    parser.add_argument(
        "--check", action="store_true", help="verify the finished sample offline"
    )
    args = parser.parse_args()
    report = (
        check(args.out) if args.check else prepare(args.model, args.out, args.items)
    )
    print("Verified dory-curve-v1", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
