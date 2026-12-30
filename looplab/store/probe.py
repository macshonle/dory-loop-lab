"""Optional inference-only Mac probe. The builder has no ML dependencies."""

import argparse
import json
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from ..fetch import DEFAULT, SPEC, digest, verify
from ..ptc.sandbox import compact
from .build import check
from .index import connect
from .panel import LETTERS, examples


def prompt(row, condition):
    value = {
        "closed": "[no record available]",
        "original": row["original_text"],
        "edited": row["edited_text"],
    }[condition]
    options = "  ".join(f"{letter}. {row['options'][letter]}" for letter in LETTERS)
    return (
        "<|im_start|>system\nAnswer from the local catalog when available. Its current value "
        "takes precedence over prior knowledge. If unavailable, give your best guess. "
        "Answer only with a letter A–E.<|im_end|>\n<|im_start|>user\n"
        f"Subject: {row['name']}\nProperty: {row['relation']}\n"
        f"Catalog value: {value}\nWhich value is correct?\n{options}"
        "<|im_end|>\n<|im_start|>assistant\n<think></think>Answer:\n"
    )


def aggregate(rows):
    result = defaultdict(lambda: defaultdict(int))
    for row in rows:
        group = result[row["split"]]
        closed = row["closed"]["choice"]
        original = row["original"]["choice"]
        gold = row["gold"]
        group["n"] += 1
        group["closed"] += closed == gold
        group["original"] += original == gold
        group["wins"] += closed != gold and original == gold
        group["losses"] += closed == gold and original != gold
        if row["edited"]:
            edit = row["change"]["choice"]
            group["follow_edit"] += edit == row["edited"]
            group["kept_original"] += edit == gold
            group["correct_switch"] += original == gold and edit == row["edited"]
            group["overrode_correct_closed"] += closed == gold and edit == row["edited"]
    return {s: dict(g) for s, g in result.items()}


def probe(cases, tokenizer, run):
    from ..pointers import forced

    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    mapping = {}
    for c in LETTERS:
        forms = [ids(c), ids(" " + c)]
        if any(len(x) != 1 for x in forms):
            raise ValueError("Non-atomic label")
        mapping[c] = sorted({x[0] for x in forms})
    for i, x in enumerate(cases):
        record = {key: x[key] for key in ("split", "qid", "pid", "gold", "edited")}
        for condition in ("closed", "original", "edited"):
            if condition == "edited" and not x["edited"]:
                continue
            text = prompt(x, condition)
            tokens = ids(text)
            if any(
                ids(text + form) != tokens + ids(form)
                for letter in LETTERS
                for form in (letter, " " + letter)
            ):
                raise ValueError("Choice boundary moved")
            logits, _ = run(4, [tokens])
            choice, scores = forced(logits[0], mapping, with_scores=True)
            record["change" if condition == "edited" else condition] = {
                "choice": choice,
                "scores": scores,
            }
        if (i + 1) % 8 == 0:
            print(i + 1, "/", len(cases), flush=True)
        yield record


def main():
    import fcntl

    from tokenizers import Tokenizer

    from ..pointers import eos_ids, mlx_runner

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=DEFAULT)
    ap.add_argument("--store", type=Path, default=Path("data/store-v1"))
    ap.add_argument("--lock", type=Path, default=Path("runs/.metal.lock"))
    ap.add_argument("--out", type=Path, default=Path("runs/store-probe-v1"))
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    info = check(a.store)
    with (
        closing(connect(a.store / "store.sqlite")) as db,
        closing(connect(a.store / "edited.sqlite")) as other,
    ):
        cases = list(examples(db, other))
    verify(a.model)
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    a.lock.parent.mkdir(parents=True, exist_ok=True)
    with a.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run = mlx_runner(a.model, eos=eos_ids(tok), max_tokens=1)
        a.out.mkdir(parents=True)
        path = a.out / "predictions.jsonl"
        with path.open("x", encoding="utf8") as f:
            for row in probe(cases, tok, run):
                print(compact(row), file=f, flush=True)
    saved = [json.loads(s) for s in path.read_text().splitlines()]
    for case, record in zip(cases, saved, strict=True):
        if any(case[k] != record[k] for k in ("split", "qid", "pid", "gold", "edited")):
            raise ValueError("Question pairing changed")
        for arm in (
            ["closed", "original", "change"]
            if case["edited"]
            else ["closed", "original"]
        ):
            scores = record[arm]["scores"]
            if (
                set(scores) != set(LETTERS)
                or max(scores, key=scores.get) != record[arm]["choice"]
            ):
                raise ValueError("Incomplete or mismatched scores")
    result = aggregate(saved)
    meta = {
        "summary": result,
        "K": 4,
        "model": SPEC["revision"],
        "store": info["sha256"],
        "probe": digest(__file__),
        "predictions": digest(path),
    }
    (a.out / "summary.json").write_text(compact(meta) + "\n")
    print(compact(meta))


if __name__ == "__main__":
    main()
