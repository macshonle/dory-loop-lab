"""Rebuild and verify the fixed Dory 4 × 96 next-letter evaluation."""

import argparse
import io
import json
import re
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer

from .fetch import DEFAULT, SPEC, digest

ITEMS_SHA = "fa35d87fd58f58f56bc111a6adc8aaab504e861de7de2eb4319ee45de528a2c7"
QUESTIONS_SHA = "98fdc5b720ee4d507d1304b11bbb057f560c52cee4d5a902cf76371f5994d44e"
TASKS = ("arc_easy", "arc_challenge", "boolq", "piqa")
LETTERS = "ABCDEFGH"
SOURCES = {
    "arc_challenge.parquet": (
        "https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet",
        "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    ),
    "arc_easy.parquet": (
        "https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/test-00000-of-00001.parquet",
        "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    ),
    "boolq.parquet": (
        "https://huggingface.co/datasets/google/boolq/resolve/8ab2d3e9ff5449d3957950129cea176fe214d884/data/validation-00000-of-00001.parquet",
        "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8",
    ),
    "piqa-labels.lst": (
        "https://yonatanbisk.com/piqa/data/valid-labels.lst",
        "b4192dc3a2a0363d9d60ccf79800cbbe2f32ebb17726efdde6970e0b8131bceb",
    ),
    "piqa.jsonl": (
        "https://yonatanbisk.com/piqa/data/valid.jsonl",
        "93503cc97c679e459b065c3d13e848282e44b2a25213985bed3e5d458abef72d",
    ),
}


def download(name, url, expected):
    links = [url]
    if name.startswith("piqa"):
        links.append(
            url.replace(
                "https://yonatanbisk.com/",
                "https://raw.githubusercontent.com/ybisk/ybisk.github.io/refs/heads/master/",
            )
        )
    for link in links:
        try:
            with urlopen(link, timeout=60) as response:
                blob = response.read(2_000_001)
            if sha256(blob).hexdigest() != expected:
                raise ValueError(f"Source checksum mismatch for {name}")
            return blob
        except OSError as exc:
            if link == links[-1]:
                raise OSError(f"Download of {name} failed at {link}") from exc


def public_files():
    try:
        import pyarrow.parquet as pq
    except ImportError as err:
        raise SystemExit(
            "Install pyarrow for --fetch or supply the original --items JSONL"
        ) from err
    blobs = {}
    for name, (url, expected) in SOURCES.items():
        blobs[name] = download(name, url, expected)
    for task in TASKS[:-1]:
        yield (
            task,
            pq.ParquetFile(io.BytesIO(blobs[task + ".parquet"])).read().to_pylist(),
        )
    rows = [json.loads(line) for line in blobs["piqa.jsonl"].splitlines()]
    for row, label in zip(rows, blobs["piqa-labels.lst"].splitlines(), strict=True):
        row["label"] = int(label)
    yield "piqa", rows


def select(task, rows):
    by_id = {
        f"{task}:{r['id'] if task.startswith('arc_') else i}": r
        for i, r in enumerate(rows)
    }
    if len(by_id) != len(rows):
        raise ValueError("Duplicate source IDs")
    for key in sorted(by_id, key=lambda s: sha256(f"20261226|{s}".encode()).digest())[
        :96
    ]:
        r = by_id[key]
        if task.startswith("arc_"):
            question = r["question"].strip()
            choices = [s.strip() for s in r["choices"]["text"]]
            labels = [str(s).strip() for s in r["choices"]["label"]]
            gold = labels.index(str(r["answerKey"]).strip())
        elif task == "boolq":
            q = r["question"].strip()
            question = f"Passage: {r['passage']}\n\nQuestion: {q}" + (
                "" if q.endswith("?") else "?"
            )
            choices, gold = ["No", "Yes"], int(r["answer"])
        else:
            question = r["goal"].strip()
            choices, gold = [r["sol1"].strip(), r["sol2"].strip()], r["label"]
        yield {
            "id": key,
            "task": task,
            "question": question,
            "choices": choices,
            "gold": gold,
        }


def prompt(item):
    body = (
        "Choose the best answer. Reply with only its letter.\n\n"
        + item["question"].strip()
    )
    body += "".join(f"\n{LETTERS[i]}. {s}" for i, s in enumerate(item["choices"]))
    return (
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n"
        + body
        + "<|im_end|>\n<|im_start|>assistant\n<think></think>\nAnswer:"
    )


def prepare(items, tok):
    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    ids = [encode(" " + c) for c in LETTERS]
    if any(len(v) != 1 for v in ids):
        raise ValueError("Expected one token per answer letter")
    rows = []
    for item in items:
        text = prompt(item)
        seq = encode(text)
        answers = ids[: len(item["choices"])]
        for i, suffix in enumerate(answers):
            if encode(text + " " + LETTERS[i]) != seq + suffix:
                raise ValueError("Letter changes prompt token boundary")
        rows.append(
            {
                "id": item["id"],
                "task": item["task"],
                "ids": seq,
                "letters": [v[0] for v in answers],
                "gold": item["gold"],
            }
        )
    return sorted(rows, key=lambda r: len(r["ids"]))


def exclusion_rows(items):
    for item in items:
        question = item["question"]
        if item["task"] == "boolq":
            passage, question = question.removeprefix("Passage: ").rsplit(
                "\n\nQuestion: ", 1
            )
            yield {"text": passage}
        yield {"text": question}
        for choice in item["choices"]:
            if len(re.findall(r"\w+", choice)) >= 5:
                yield {"text": choice}


def jsonl(rows):
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--fetch", action="store_true", help="Fetch five public files by checksum"
    )
    source.add_argument("--items", type=Path, help="Original 384-row Atlas items.jsonl")
    args = parser.parse_args(argv)
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Use a new or empty output directory")
    path = args.model / "tokenizer.json"
    tok_hash = digest(path)
    if tok_hash != SPEC["files"]["tokenizer.json"]["sha256"]:
        parser.error("Unexpected Dory tokenizer")
    if args.items:
        blob = args.items.read_bytes().replace(b"\r\n", b"\n")
    else:
        selected = (x for task, rows in public_files() for x in select(task, rows))
        blob = "".join(
            json.dumps(x, ensure_ascii=False) + "\n" for x in selected
        ).encode()
    if sha256(blob).hexdigest() != ITEMS_SHA:
        raise ValueError("Unexpected Atlas sample checksum")
    items = [json.loads(line) for line in blob.splitlines()]
    tok = Tokenizer.from_file(str(path))
    # The pinned tokenizer disables padding and truncation in its own JSON.
    questions = jsonl(prepare(items, tok))
    if sha256(questions).hexdigest() != QUESTIONS_SHA:
        raise ValueError("Tokenized prompts differ from the original pilot")
    exclude = jsonl(exclusion_rows(items))
    manifest = {
        "items_sha256": ITEMS_SHA,
        "questions_sha256": QUESTIONS_SHA,
        "tokenizer_sha256": tok_hash,
        "exclude_sha256": sha256(exclude).hexdigest(),
        "questions": len(items),
        "source": "items" if args.items else "fetch",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "questions.jsonl").write_bytes(questions)
    (args.out / "exclude.jsonl").write_bytes(exclude)
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
