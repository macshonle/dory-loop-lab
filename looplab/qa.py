"""Paired forced-choice evaluation of frozen K1–K4 and trained K4 runs."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import torch

from .backbone import Dory
from .fetch import DEFAULT, SPEC, digest, verify
from .questions import QUESTIONS_SHA
from .train import positive
from .updates import Update


def questions(path, tiny=False):
    if not tiny:
        meta = json.loads(path.with_name("manifest.json").read_text(encoding="utf8"))
        if (
            meta["questions_sha256"] != digest(path)
            or meta["questions_sha256"] != QUESTIONS_SHA
            or meta["tokenizer_sha256"] != SPEC["files"]["tokenizer.json"]["sha256"]
        ):
            raise ValueError("Question file or tokenizer mismatch")
    rows = []
    seen = set()
    vocab = 128 if tiny else 131072
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        key = row["task"], row["id"]
        ids, letters, gold = row["ids"], row["letters"], row["gold"]
        if not (
            all(isinstance(s, str) and s.strip() for s in key)
            and key not in seen
            and isinstance(ids, list)
            and 0 < len(ids) <= 262144
            and isinstance(letters, list)
            and len(letters) >= 2
            and all(type(t) is int and 0 <= t < vocab for t in ids + letters)
            and len(set(letters)) == len(letters)
            and type(gold) is int
            and 0 <= gold < len(letters)
        ):
            raise ValueError("Invalid or duplicate question")
        seen.add(key)
        rows.append(row)
    if not rows:
        raise ValueError("Empty question file")
    return rows


def sample_indices(rows, per_task):
    """Stable, label-independent timing sample, returned in original file order."""
    if per_task is None:
        return list(range(len(rows)))
    chosen = []
    for task in sorted({r["task"] for r in rows}):
        ix = [i for i, r in enumerate(rows) if r["task"] == task]
        if len(ix) < per_task:
            raise ValueError(f"Task {task} has fewer than {per_task} items")
        ix.sort(
            key=lambda i: sha256(f"timing|{task}|{rows[i]['id']}".encode()).digest()
        )
        chosen.extend(ix[:per_task])
    return sorted(chosen)


def check_run(folder, tiny):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    cfg = summary["config"]
    if cfg.get("task") == "ptc-train-v1":
        from .ptc_train import check_summary

        check_summary(summary, tiny)
        return summary
    source = {
        name: digest(Path(__file__).with_name(name))
        for name in ("train.py", "backbone.py", "updates.py")
    }
    if (
        cfg["source"] != source
        or cfg["tiny"] is not tiny
        or cfg["revision"] != ("fixture-v1" if tiny else SPEC["revision"])
        or cfg["passes"] != 4
        or not cfg["data_sha256"]
        or min(summary["step"], cfg["batch"], cfg["length"]) < 1
        or summary["targets"] != summary["step"] * cfg["batch"] * cfg["length"]
    ):
        raise ValueError(f"Incompatible run or changed source for {folder.name}")
    return summary


def load_update(folder, summary, model, device):
    state = torch.load(
        folder / "last.pt", map_location="cpu", weights_only=True, mmap=True
    )
    if state["summary"] != summary:
        raise ValueError("Checkpoint and summary disagree")
    cfg = summary["config"]
    update = Update(
        cfg["mode"],
        model.width,
        model.hidden,
        seed=cfg["seed"],
        rank=cfg["rank"],
        site=cfg["site"],
        balance_mode=cfg.get("balance_mode", "loss"),
        bias_step=cfg.get("bias_step", 0.001),
        rslora=cfg.get("rslora", False),
        shape=getattr(model, "shape", None),
        s0=cfg.get("s0", False),
        attention_rank=cfg.get("attention_rank"),
    )
    if sum(p.numel() for p in update.parameters()) != summary["params"]:
        raise ValueError("Unexpected parameter count")
    update.load_state_dict(state["update"], strict=True)
    return update.to(device).eval()


@torch.inference_mode()
def score(model, rows, passes, batch=1, update=None):
    """Right-pad only after each full prompt and read its last real token."""
    device = model.lm_head.weight.device
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    predictions = [None] * len(rows)
    for start in range(0, len(rows), batch):
        ix = order[start : start + batch]
        seq = [rows[i]["ids"] for i in ix]
        width = len(seq[-1])
        tokens = torch.tensor([s + [0] * (width - len(s)) for s in seq], device=device)
        if update is not None:
            update.reset()
        states = model(tokens, passes=passes, intervention=update, hidden=True)
        ends = torch.tensor([len(s) - 1 for s in seq], device=device)
        final = states[torch.arange(len(ix), device=device), ends].float()
        # Project only candidate letters. Different tasks can have different
        # alphabets or numbers of options. Reuse each unique row once.
        alphabet = sorted({letter for i in ix for letter in rows[i]["letters"]})
        head = model.lm_head.weight[alphabet].float()
        scores = (final @ head.T).cpu()
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite answer logits")
        for i, logits in zip(ix, scores, strict=True):
            candidates = [alphabet.index(t) for t in rows[i]["letters"]]
            predictions[i] = int(logits[candidates].argmax())
        if (start + len(ix)) // 32 > start // 32:
            print(f"K{passes} {start + len(ix)}/{len(rows)}", flush=True)
    return predictions


def paired(rows, predictions):
    """Count answer changes and correctness flips at matching question indices."""
    if any(len(p) != len(rows) for p in predictions.values()):
        raise ValueError("Missing responses")

    def subset(indices):
        correct = {
            k: {i for i in indices if pred[i] == rows[i]["gold"]}
            for k, pred in predictions.items()
        }
        lost = correct["K2"] - correct["K4"]
        result = {}
        for name, hits in correct.items():
            row = {
                "correct": len(hits),
                "accuracy": len(hits) / len(indices),
                "recovered": len(hits & lost),
            }
            for k in ("K2", "K4"):
                row[f"vs_{k}"] = {
                    "gains": len(hits - correct[k]),
                    "losses": len(correct[k] - hits),
                    "answer_changes": sum(
                        predictions[k][i] != predictions[name][i] for i in indices
                    ),
                }
            result[name] = row
        return {
            "count": len(indices),
            "K2_correct_K4_wrong": len(lost),
            "scores": result,
        }

    tasks = sorted({r["task"] for r in rows})
    return {
        "total": subset(range(len(rows))),
        "tasks": {
            t: subset([i for i, r in enumerate(rows) if r["task"] == t]) for t in tasks
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions", type=Path, default=Path("data/qa/questions.jsonl")
    )
    parser.add_argument("--batch", type=positive, default=1)
    parser.add_argument(
        "--per-task",
        type=positive,
        help="small deterministic subset per task for timing",
    )
    parser.add_argument("--runs", type=Path, nargs="+", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument(
        "--tiny", action="store_true", help="synthetic CPU fixtures only"
    )
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    if len({p.name for p in args.runs}) != len(args.runs):
        raise ValueError("Run directory names must be unique")
    rows = questions(args.questions, args.tiny)
    indices = sample_indices(rows, args.per_task)
    rows = [rows[i] for i in indices]
    runs = {p: check_run(p, args.tiny) for p in args.runs}
    device = args.device or ("cpu" if args.tiny else "cuda")
    if args.tiny:
        if device != "cpu":
            raise ValueError("Tiny fixtures require CPU")
        torch.set_num_threads(1)
        model = Dory.tiny()
    else:
        verify(args.model)
        model = Dory.from_folder(args.model, device)
    timings = {}
    predictions = {}

    def evaluate(name, k, update=None):
        start = time.perf_counter()
        predictions[name] = score(model, rows, k, args.batch, update)
        timings[name] = time.perf_counter() - start
        print(
            f"{name} scored {len(rows)} questions in {timings[name]:.1f}s", flush=True
        )

    for k in range(1, 5):
        evaluate(f"K{k}", k)
    metadata = {}
    for path, summary in runs.items():
        name = f"adapted/{path.name}"
        print(name, flush=True)
        update = load_update(path, summary, model, device)
        evaluate(name, 4, update)
        del update
        metadata[name] = {
            "config": summary["config"],
            "targets": summary["targets"],
            "checkpoint_sha256": digest(path / "last.pt"),
        }
    report = dict(
        exploratory=True,
        tiny=args.tiny,
        device=device,
        batch=args.batch,
        revision="fixture-v1" if args.tiny else SPEC["revision"],
        questions_sha256=digest(args.questions),
        runs=metadata,
        timing_sample_per_task=args.per_task,
        file_indices=indices,
        predictions_in_file_order=predictions,
        scoring_seconds=timings,
        **paired(rows, predictions),
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["total"]))


if __name__ == "__main__":
    main()
