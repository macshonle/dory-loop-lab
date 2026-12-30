"""Offline 2,048-label extensions of the original Stage A drift documents."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from . import ctx_prompt, curve, decay_data, paper_data, ptc_data, questions
from .fetch import DEFAULT

SHA256 = "f7faf9e1314dd8242e0526a864f61714620915847599e7ba841ac25df555f733"
WIDTH = 2049  # one conditioning token, then 2,048 adjacent targets


def extend(origins, valid, documents):
    """Keep Stage A order and move left only as far as needed within the same document."""
    rows, indices, shifts = [], [], []
    exact = 0
    for i, (origin, old) in enumerate(zip(origins, valid, strict=True)):
        url, ids = documents[origin["valid_index"]]
        offset = origin["offset"]
        if url != origin["url_sha256"] or not np.array_equal(old, ids[offset:offset+513]):
            raise ValueError(f"Stage A source or window changed at row {i}")
        if len(ids) < WIDTH:
            exact += len(ids) == WIDTH - 1
            continue
        start = min(offset, len(ids) - WIDTH)
        shift = offset - start
        row = np.asarray(ids[start:start+WIDTH], dtype="<i4")
        if not np.array_equal(row[shift:shift+513], old):
            raise ValueError("Lost original labels in the extension")
        rows.append(row)
        indices.append(i)
        shifts.append(shift)
    if not rows:
        raise ValueError("No Stage A document can supply 2,048 labels")
    return np.stack(rows), dict(indices=indices, shifts=shifts, short=len(valid)-len(rows),
                               exactly_2048=exact)


def overlaps(rows, reference, size):
    """Count distinct shared token spans per candidate, never crossing a row boundary."""
    spans = [set(curve.pieces(row, size)) for row in rows]
    wanted = set().union(*spans)
    shared = wanted.intersection(p for x in reference
                                 for p in curve.pieces(np.asarray(x, dtype="<i4"), size))
    return [len(s & shared) for s in spans]


def _transcripts(folder, split, info, tokenizer):
    raw = ptc_data._checked(folder / f"{split}.jsonl", info["sha256"])
    for line in raw.splitlines():
        # Include masked prompts, tool receipts and the entire last training program.
        ids = [1, *json.loads(line)["input_ids"]]
        yield ids
        yield ctx_prompt.teacher_ids(tokenizer, ids)


def load():
    """Return paired little-endian int32 rows and a JSON-safe audit. No source downloads."""
    paper = Path("data/paper-b-v1")
    paper_data.check(paper)
    meta = json.loads((paper / "manifest.json").read_bytes())
    raw = ptc_data._checked(Path("data/decay-inputs/ids.json"), decay_data.DOCS)
    documents = {i: (url, ids) for i, url, ids in json.loads(raw)}
    valid = np.load(paper / "valid.npy", allow_pickle=False)
    rows, audit = extend(meta["accepted"]["valid"], valid, documents)
    if sha256(rows.tobytes()).hexdigest() != SHA256:
        raise ValueError("Changed long-horizon text panel")

    pack = Path("data/ptc-train-v1")
    b4 = json.loads(ptc_data._checked(pack / "manifest.json", ptc_data.MANIFEST))
    tok = Tokenizer.from_buffer(ptc_data._checked(DEFAULT / "tokenizer.json", meta["tokenizer_sha256"]))
    qa = Path("data/qa/questions.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if sha256(qa).hexdigest() != questions.QUESTIONS_SHA:
        raise ValueError("Unexpected QA prompts")
    checks = {
        split: sum(overlaps(rows, _transcripts(pack, split, b4["splits"][split], tok), 8))
        for split in ("train", "valid")
    }
    checks["paper_train"] = sum(overlaps(rows, np.load(paper / "train.npy", allow_pickle=False), 8))
    checks["qa"] = sum(overlaps(rows, (json.loads(q)["ids"] for q in qa.splitlines()), 13))
    if any(checks.values()):
        raise ValueError(f"Extended text overlap: {checks}")

    # The unrelated curve-v1 text fits are outside B1/B2. Flag matches for sensitivity.
    folder = Path("data/curve-v1")
    curve.check(folder)
    train = np.load(folder / "train.npy", allow_pickle=False)
    audit.update(sha256=SHA256, labels_sha256=sha256(rows[:, 1:].tobytes()).hexdigest(),
                 documents=len(rows), matches=checks, curve_hits=overlaps(rows, train, 8),
                 paper=paper_data.MANIFEST, b4=ptc_data.MANIFEST, source=decay_data.DOCS,
                 curve_train=curve.PIN["train"][0], qa=questions.QUESTIONS_SHA)
    return rows, audit


if __name__ == "__main__":
    print(json.dumps(load()[1], indent=2))
