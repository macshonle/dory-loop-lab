"""Stage B1. Keep Stage A's exact B4 prefix and screen it against all four panels."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from . import ctx_prompt, curve, paper_data, ptc_data, review_d422 as b4
from .fetch import DEFAULT
from .ptc import greedy, pack_audit, pack_tasks
from .store import index, panel

PACK = Path("data/ptc-train-v1")
TEXT = Path("data/paper-b-v1")
IGNORE = -100
SHIFT = 105


def _aligned(row):
    # BOS was added by ptc_data. Do not shift the prediction positions again.
    labels = [IGNORE] * len(row.ids)
    for pos, token in zip(row.positions, row.labels, strict=True):
        labels[pos] = token
    return list(row.ids), labels


def _documents():
    paper_data.check(TEXT)
    origins = json.loads((TEXT / "manifest.json").read_bytes())["accepted"]
    for key in ("url_sha256", "text_sha256"):
        if len({r[key] for split in origins.values() for r in split}) != 125 + 32:
            raise ValueError("Duplicate anchor or drift source")
    train, valid = (np.load(TEXT / f"{s}.npy", allow_pickle=False) for s in ("train", "valid"))
    reserved = {p for row in valid for p in curve.pieces(row, 8)}
    for row in train:
        _check_text(row, reserved)
    return train, reserved


def _check_text(tokens, reserved):
    if any(p in reserved for p in curve.pieces(np.asarray(tokens, dtype="<i4"), 8)):
        raise ValueError("Drift document overlap (8 consecutive tokens)")


def anchor_rows(n):
    """Bare text. Cycle through distinct training documents before taking later chunks."""
    if type(n) is not int or not 1 <= n <= 1000:
        raise ValueError("Expected 1–1000 anchor windows")
    train, _ = _documents()
    rows = []
    for i in range(n):
        segment, doc = divmod(i, len(train))
        row = train[doc, 64 * segment:64 * segment + 65].tolist()
        rows.append((row[:-1], row[1:]))
    return rows


def _panels():
    with closing(index.connect(b4.STORE / "store.sqlite")) as db, closing(
        index.connect(b4.STORE / "edited.sqlite")
    ) as edited:
        cases = list(panel.examples(db, edited))
        plans, data = b4.design(cases)
    # The same store prompt can be scored in two distinct database worlds.
    ptc = len(data["baseline"]) + sum(bool(r["edited"]) for r in cases)
    graphs = data["logic"]
    if (ptc, len(data["a1"])) != (172, 84) or Counter(
        g["family"] for g in graphs
    ) != {"reach": 40, "join": 40}:
        raise ValueError("Incomplete Stage A evaluation panels")
    # Compare the user messages independently of system context and BOS.
    questions = set()
    for plan, _ in plans.values():
        for _, _, _, prompts in plan:
            for prompt in prompts:
                message = prompt.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
                questions.add(message.split("\nRetrieved context\n", 1)[0])
    return graphs, questions, greedy.fingerprint(plans)


def _nodes(graph):
    return {node for edge in graph["dep"] + graph["owner"] for node in edge}


def _check_graph(row, seeds, nodes):
    if row["seed"] in seeds or nodes.intersection(row["sources"]):
        raise ValueError("LOGIC-V2 seed or graph node reused")
    graph = pack_tasks.graph(row["family"], row["index"], row["seed"])
    if (set(row["sources"]) != _nodes(graph) or row["subject"] != graph["start"]
            or graph["question"] not in row["text"]):
        raise ValueError("Training graph does not match its recorded identity")


def _check_questions(text, questions):
    if any(q in text for q in questions):
        raise ValueError("Held-out user question found in training or validation")


def _check_teacher(tokenizer, text, program):
    """Compare spliced teacher inputs with full re-tokenization including receipts."""
    teacher = ctx_prompt.teacher_ids(tokenizer, list(program.ids))
    full = [1, *tokenizer.encode(ctx_prompt.with_example(text), add_special_tokens=False).ids]
    shift = len(teacher) - len(program.ids)
    if teacher != full[:len(teacher)] or shift != SHIFT:
        raise ValueError("Unexpected worked-example prefix or token shift")
    # After BOS the token scored at hidden position i is input ID i+1.
    if tuple(full[i + shift + 1] for i in program.positions) != program.labels:
        raise ValueError("Teacher and student targets disagree")
    return len(teacher)


def load_pack():
    """Return (train, valid, audit). Only supervised positions have a nonnegative label."""
    # Verifies pinned file hashes, every transcript and mask, and the cut inside
    # the final program. The original file has 64,059 labels before truncation.
    train, valid = ptc_data.load(PACK, DEFAULT, 64000)
    meta = json.loads((PACK / "manifest.json").read_bytes())
    exclusions = pack_audit.Exclusions(b4.STORE)
    if exclusions.summary() != meta["excluded"] or any(meta["overlap"].values()):
        raise ValueError("B4 data exclusions changed")
    graphs, questions, panels = _panels()
    seeds = {g["seed"] for g in graphs}
    nodes = set().union(*map(_nodes, graphs))
    docs, reserved = _documents()
    tokenizer = Tokenizer.from_file(str(DEFAULT / "tokenizer.json"))
    for doc in docs:
        _check_questions(tokenizer.decode(doc.tolist(), skip_special_tokens=False), questions)

    audit = dict(
        manifest=ptc_data.MANIFEST, panels=panels, text_manifest=paper_data.MANIFEST,
        held_out=dict(reach=40, join=40, ptc=172, a1=84, documents=32),
        anchor=dict(split="train", documents=len(docs), labels_per_window=64,
                    order="segment then document", bos=False),
        graph_nodes=len(nodes), train_valid_overlap=meta["overlap"],
    )
    for split, programs in (("train", train), ("valid", valid)):
        lengths = []
        with (PACK / f"{split}.jsonl").open("rb") as f:
            for raw, program in zip(f, programs, strict=True):
                row = json.loads(raw)
                # Repeat B4's complete serialized-record check including tool
                # receipts. B4 predates LOGIC-V2, so check those worlds separately.
                exclusions.check(row)
                _check_questions(row["text"], questions)
                _check_text(row["input_ids"], reserved)
                if row["family"] in ("reach", "join"):
                    _check_graph(row, seeds, nodes)
                lengths.append(_check_teacher(tokenizer, row["text"], program))
        audit[split] = dict(rows=len(programs), targets=sum(len(r.labels) for r in programs),
                            families=dict(Counter(r.family for r in programs)),
                            teacher_shift=SHIFT, teacher_max_length=max(lengths),
                            teacher_over_1024=sum(n > 1024 for n in lengths),
                            sha256=meta["splits"][split]["sha256"])
    return list(map(_aligned, train)), list(map(_aligned, valid)), audit
