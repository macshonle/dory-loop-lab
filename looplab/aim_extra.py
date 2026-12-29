"""Stage A exploratory 513–1024 NLL on an unchanged-offset B3 subset.

Build from the verified local replay only. Never extend to another document,
shift an origin or write any tokens back to the training packs.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from . import aim_dory, aim_qwen, curve, data, paper_controls, paper_data, paper_fit
from . import ptc_decode, questions, qwen_data as qd, qwen_train as qt, train
from .fetch import DEFAULT, SPEC, digest, verify

PANEL = "870afe396b00acedd1fd3e61f31a7dbea5a212df6b124820f89e1a4f25a5783a"
NAMES = ("dory", "qwen")


def _read(path):
    return json.loads(path.read_bytes())


def _conflicts(candidates, training, qa):
    """Invert the B3 exclusions. Here training is fixed, so reject validation."""
    conflicts = set()
    lookup = {}
    for i, row in candidates.items():
        for span in curve.pieces(row, 8):
            lookup.setdefault(span, set()).add(i)
    for row in training:
        for span in curve.pieces(row, 8):
            if span in lookup:
                conflicts.update(lookup[span])
    questions_13 = {s for row in qa for s in curve.pieces(row, 13)}
    for i, row in candidates.items():
        if any(s in questions_13 for s in curve.pieces(row, 13)):
            conflicts.add(i)
    return conflicts


def _candidates(docs, tokenizers, original, meta):
    out = {n: {} for n in NAMES}
    for i, (d, q) in enumerate(zip(*meta, strict=True)):
        text = docs[q["row"]]
        if (d["valid_index"] != q["curve_index"] or d["offset"] != q["dory_offset"]
                or d["text_sha256"] != q["text_sha256"] or data.digest(text) != q["text_sha256"]):
            raise ValueError("B3 identities or offsets changed")
        windows = {}
        for name, tok, record in zip(NAMES, tokenizers, (d, q), strict=True):
            ids = tok.encode(text, add_special_tokens=False).ids
            start = record["offset"]
            row = np.asarray(ids[start:start+1025], dtype="<i4")
            if not np.array_equal(row[:513], original[name][i]):
                raise ValueError("Not the identical B3 prefix")
            windows[name] = row
        if (d["offset"] == d["original_offset"] and q["shifted_for_length"] == 0
                and all(len(row) == 1025 for row in windows.values())):
            for name in NAMES:
                out[name][i] = windows[name]
    return out


def panel():
    if not qd.CACHE.is_file():
        raise FileNotFoundError("Expected the pinned B5 document replay")
    records = qd._records()
    docs = qd.documents(qd.CACHE, records)  # checks full text, row IDs and URL uniqueness
    paper_data.check(qd.LONG)
    for path in qd.OUT.values():
        qd.check(path)
    dory = qd._tokenizer(DEFAULT / "tokenizer.json", data.TOKENIZER_SHA)
    qwen = qd._tokenizer(qd.MODEL / "tokenizer.json", qd.TOKENIZER)
    folders = (qd.LONG, qd.OUT[512])
    original = {n: np.load(f / "valid.npy", allow_pickle=False)
                for n, f in zip(NAMES, folders, strict=True)}
    meta = [_read(f / "manifest.json")["accepted"]["valid"] for f in folders]
    excluded = {r["text_sha256"] for r in _read(qd.CURVE / "manifest.json")["accepted"]["train"]}
    if any(r["text_sha256"] in excluded for r in meta[0]):
        raise ValueError("Training document in extended panel")
    candidates = _candidates(docs, (dory, qwen), original, meta)
    q_prompts = qd._qa(dory, qwen)
    d_prompts = [np.asarray(json.loads(line)["ids"], dtype="<i4")
                 for line in Path("data/qa/questions.jsonl").read_bytes().splitlines()]
    retained = set(candidates["dory"])
    for name, short, long, qa in zip(NAMES, (qd.CURVE, qd.OUT[64]), folders,
                                      (d_prompts, q_prompts), strict=True):
        training = (row for folder in (short, long)
                    for row in np.load(folder / "train.npy", allow_pickle=False))
        retained -= _conflicts(candidates[name], training, qa)
    keep = sorted(retained)
    arrays = {n: np.stack([candidates[n][i] for i in keep]) for n in NAMES}
    manifest = dict(
        dataset=data.FINEWEB, revision=data.REVISION, documents=qd.DOCUMENTS,
        b3=paper_data.MANIFEST, b52=qd.PIN[512], dory_curve=curve.PIN["train"][0],
        qwen_curve=qd.PIN[64], qa=questions.QUESTIONS_SHA, train_span=8, qa_span=13,
        candidates=len(candidates["dory"]), valid_indices=keep, targets=len(keep)*512,
        token_sha256={k: sha256(v.tobytes()).hexdigest() for k, v in arrays.items()},
    )
    raw = (json.dumps(manifest, indent=2) + "\n").encode()
    if sha256(raw).hexdigest() != PANEL:
        raise ValueError(f"Unexpected extended panel {sha256(raw).hexdigest()}")
    return arrays, manifest, raw


def _cached_hidden(model, edit, row):
    ids = train.inputs(row, True)
    cache = ptc_decode._Cache([ids.size(1)], ids.size(1), ids.device)
    with ptc_decode._cached(model, cache, getattr(edit, "offsets", None)):
        cache.begin()
        if edit is not None:
            edit.reset(bos=True)
        return model(ids, passes=4, intervention=edit, hidden=True)


def _dory(model, edit, tokens):
    prefix, tail = [], []
    for row in tokens:
        x = torch.tensor(row, device=model.lm_head.weight.device, dtype=torch.long)[None]
        # Validate the cache path at exactly the original B3 shape. A full
        # 1,024-target Dory window plus BOS exceeds the training scan's limit.
        short = x[:, :513]
        with aim_dory.mixers(model, edit):
            reference = paper_controls.predictors(model, edit, short)
        cached = model.lm_head(_cached_hidden(model, edit, short))[:, 1:]
        if not torch.equal(reference.view(torch.uint8), cached.view(torch.uint8)):
            raise ValueError("Dory cached prefill changed a B3 logit")
        prefix.append(paper_controls.nll(reference, short).cpu().mean(1).item())
        del reference, cached
        hidden = _cached_hidden(model, edit, x)
        logits = model.lm_head(hidden[:, 513:])
        tail.append(paper_controls.nll(logits, x[:, 512:]).cpu().mean(1).item())
    return prefix, tail


def _checkpoint(name, model, path):
    summary = _read(path.parent / "summary.json")
    c = summary["config"]
    task = c.get("task", c.get("regime"))
    if task not in ("long", "reset") or summary["targets"] != 64000:
        raise ValueError("Expected a matched-context 64k checkpoint")
    if name == "dory":
        if not c["bos"] or c["passes"] != 4:
            raise ValueError("Expected BOS at K4")
        edit = paper_fit.load(path.parent, model) if "regime" in c else aim_dory.load(model, path)
    else:
        if c["boundary"] is not None:
            raise ValueError("Expected bare Qwen")
        edit = aim_qwen.load(model, path)
    return edit, summary


@torch.no_grad()
def evaluate(name, fits, tokens, manifest):
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(0.84, 0)
    if name == "dory":
        verify(DEFAULT)
        model = aim_dory.Dory.from_folder(DEFAULT, "cuda")
        sources = {**aim_dory.source(), **{
            f: digest(Path(__file__).with_name(f)) for f in ("ptc_decode.py", "ptc_decode.cu")
        }}
    else:
        model = aim_qwen.Text()
        sources = aim_qwen.source()
    results = {}
    for label, folder in [("frozen", None), *fits]:
        edit, summary, stamp = None, None, None
        if folder:
            path = Path(folder) / "last.pt"
            stamp = digest(path)
            edit, summary = _checkpoint(name, model, path)
        start = time.perf_counter()
        if name == "dory":
            prefix, losses = _dory(model, edit, tokens)
        else:
            rows = torch.tensor(tokens[:, :513], dtype=torch.long)
            prefix = qt.validate(model, edit, rows, no_eot_boundary=True)["all"]
            losses = aim_qwen.extra_band(model, edit, tokens)
        if not np.isfinite([prefix, losses]).all():
            raise ValueError("Nonfinite evaluation")
        if summary and (prefix != [summary["valid"]["all"][i] for i in manifest["valid_indices"]]
                        or digest(path) != stamp):
            raise ValueError(f"{label} B3 prefix validation or checkpoint changed")
        results[label] = dict(checkpoint=stamp, metrics={"513-1024": losses},
                              means={"513-1024": statistics.mean(losses)},
                              prefix_512=prefix, seconds=time.perf_counter()-start)
        print(label, results[label]["means"], flush=True)
        del edit
    return dict(model=name, revision=SPEC["revision"] if name == "dory" else qt.REV,
                hardware=qt.hardware(), source={**sources, "aim_extra.py": digest(__file__)},
                panel=PANEL, manifest=manifest, results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", *NAMES))
    p.add_argument("--fit", action="append", nargs=2, metavar=("NAME", "DIR"), default=[])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (args.out.exists() or len(dict(args.fit)) != len(args.fit) or "frozen" in dict(args.fit)
            or (args.action == "check" and args.fit)):
        p.error("Need a fresh output, a distinct name per fit and no fits for check")
    arrays, manifest, raw = panel()
    print("Verified extended panel", PANEL, len(manifest["valid_indices"]), flush=True)
    if args.action != "check":
        result = evaluate(args.action, args.fit, arrays[args.action], manifest)
        raw = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        f.write(raw)


if __name__ == "__main__":
    main()
