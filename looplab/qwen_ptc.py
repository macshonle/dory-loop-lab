"""Render the pinned Sprint 04 programs with Qwen's native non-thinking template.

Preserve the original order, failed history, retrieval spans and offline
execution receipts. No panel, generation, or VM is run by this module.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import tokenizers

from . import ptc_data
from .fetch import digest
from .ptc.pack_masks import CONTEXT, END
from .ptc.sandbox import compact

MODEL = Path("checkpoints/qwen")
SOURCE = Path("data/ptc-train-v1")
DATA = Path("data/qwen-ptc-v1")
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
TEMPLATE = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
EOS = (248044, 248046)
MANIFEST = "2dd89616630653659cf9bdda1d4382b4b8afebb5d664f35989354550652ad67e"
START = "<|im_start|>"
ASSISTANT = START + "assistant\n"
DORY = ASSISTANT + "<think></think>"
QWEN = ASSISTANT + "<think>\n\n</think>\n\n"


def _messages(prompt):
    if not prompt.strip():
        raise ValueError("Empty prompt")
    if START not in prompt and END not in prompt:
        return [{"role": "user", "content": prompt}], ""
    turns = prompt.split(END + "\n")
    tail = turns.pop()
    if tail not in (DORY, DORY + "Answer:\n"):
        raise ValueError("Expected Dory generation boundary")
    messages = []
    for i, text in enumerate(turns):
        role, _, body = text.removeprefix(START).partition("\n")
        if (
            not text.startswith(START)
            or not body
            or role not in ("system", "user", "assistant")
            or (role == "system" and i)
            or START in body or END in body
        ):
            raise ValueError("Malformed ChatML message")
        if role == "assistant":
            if not text.startswith(DORY):
                raise ValueError("Unexpected historical assistant opening")
            body = text[len(DORY):]
        messages.append({"role": role, "content": body})
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Missing final user query")
    return messages, tail[len(DORY):]


class Chat:
    """One pinned tokenizer and text-only template for training and scoring."""

    def __init__(self, model=MODEL):
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        self.tokenizer = tokenizers.Tokenizer.from_buffer(
            ptc_data._checked(Path(model) / "tokenizer.json", TOKENIZER)
        )
        if tuple(self.tokenizer.token_to_id(t) for t in ("<|endoftext|>", END)) != EOS:
            raise ValueError("Wrong Qwen stop tokens")
        raw = ptc_data._checked(Path(model) / "chat_template.jinja", TEMPLATE)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        self.template = env.from_string(raw.decode("utf8"))

    def render(self, prompt):
        messages, cue = _messages(prompt)
        text = self.template.render(
            messages=messages, enable_thinking=False, add_generation_prompt=True
        ) + cue
        if prompt.startswith(START):
            head, _, _ = prompt.rpartition(DORY)
            if text != head.replace(DORY, ASSISTANT) + QWEN + cue:
                raise ValueError("Native template changed ChatML message content")
        return text

    def transcript(self, row):
        """Check both native generation and completed-turn renderings.

        Qwen omits the empty thinking region from earlier assistant turns.
        Transform only those framing characters so each original retrieval
        span (including tool responses before the target) remains identifiable.
        """
        parts = [
            (s["kind"], row["text"][s["start"]:s["end"]]) for s in row["segments"]
        ]
        (i,) = [i for i, (kind, _) in enumerate(parts) if kind == "program"]
        prefix = "".join(v for _, v in parts[:i])
        target = parts[i][1]
        if not prefix.endswith(DORY) or not target.endswith(END):
            raise ValueError("Program boundary changed")
        for j, (kind, v) in enumerate(parts[:i]):
            if kind == "prompt":
                parts[j] = kind, v.replace(DORY, QWEN if j == i - 1 else ASSISTANT)
        messages, _ = _messages(prefix)
        messages.append(dict(role="assistant", content=target.removesuffix(END)))
        completed = self.template.render(
            messages=messages, enable_thinking=False, add_generation_prompt=False
        )
        if self.render(prefix) != "".join(v for _, v in parts[:i]) or (
            completed != "".join(v for _, v in parts[:i + 1]) + "\n"
        ):
            raise ValueError("Native template changed message content")
        return {**row, **_encode(parts, self.tokenizer)}


def _encode(parts, tokenizer):
    """Build token masks from spans over one full-transcript tokenization."""
    text = "".join(v for _, v in parts)
    segments = []
    start = 0
    flags = bytearray(len(text))
    for kind, value in parts:
        end = start + len(value)
        if kind in CONTEXT:
            flags[start:end] = b"\x01" * len(value)
        segments.append(dict(kind=kind, start=start, end=end))
        start = end
    (program,) = [s for s in segments if s["kind"] == "program"]
    lo, hi = program["start"], program["end"]
    encoded = tokenizer.encode(text, add_special_tokens=False)
    loss, retrieved = [], []
    for a, b in encoded.offsets:
        if not 0 <= a < b <= len(text) or a < lo < b or a < hi < b:
            raise ValueError("Bad token offset or supervision boundary")
        loss.append(int(lo <= a and b <= hi))
        retrieved.append(int(any(flags[a:b])))
    # Check against independent encodings of the exact generation prompt
    # and completion. The trailing newline is never a target.
    prompt = tokenizer.encode(text[:lo], add_special_tokens=False).ids
    labels = tokenizer.encode(text[lo:hi], add_special_tokens=False).ids
    if (
        sum(loss) != len(labels) or loss.index(1) != len(prompt)
        or encoded.ids[:len(prompt) + len(labels)] != prompt + labels
        or labels[-1] != EOS[1] or labels.count(EOS[1]) != 1
        or tokenizer.decode(labels, skip_special_tokens=False) != text[lo:hi]
        or any(a and b for a, b in zip(loss, retrieved, strict=True))
    ):
        raise ValueError("Prompt, target or masks disagree")
    return dict(text=text, segments=segments, input_ids=encoded.ids,
                loss_mask=loss, retrieved_mask=retrieved)


def _program(row):
    ids, loss, retrieved = (row[k] for k in ("input_ids", "loss_mask", "retrieved_mask"))
    active = [i for i, m in enumerate(loss) if m]
    if (
        len(ids) != len(loss) or len(loss) != len(retrieved)
        or not active or active[0] == 0 or active[-1] >= 1024
        or active != list(range(active[0], active[-1] + 1))
        or any(retrieved[i] for i in active) or ids[active[-1]] != EOS[1]
    ):
        raise ValueError("Invalid Qwen program targets")
    # No extra BOS. Hidden position i-1 predicts original token i.
    return ptc_data.Program(
        row["family"], tuple(ids[:active[-1]]), tuple(i - 1 for i in active),
        tuple(ids[i] for i in active),
    )


def _prefix(rows, budget):
    train = []
    for p in rows:
        if budget <= len(p.labels):
            pos = p.positions[:budget]
            train.append(ptc_data.Program(
                p.family, p.ids[:pos[-1] + 1], pos, p.labels[:budget]
            ))
            return train
        train.append(p)
        budget -= len(p.labels)
    raise ValueError("Insufficient supervised labels")


def load(folder=DATA, budget=64000):
    """Return the exact supervised-token training prefix and full validation."""
    if type(budget) is not int or budget != 64000:
        raise ValueError("Expected 64k supervised tokens")
    folder = Path(folder)
    meta = json.loads(ptc_data._checked(folder / "manifest.json", MANIFEST))
    ptc_data._checked(folder / "LICENSES.md", meta["licenses_sha256"])

    def split(name):
        raw = ptc_data._checked(folder / f"{name}.jsonl", meta["splits"][name]["sha256"])
        return [_program(json.loads(line)) for line in raw.splitlines()]

    return _prefix(split("train"), budget), split("valid")


def _write(folder, source, chat):
    original = json.loads(ptc_data._checked(source / "manifest.json", ptc_data.MANIFEST))
    notice = original["licenses_sha256"]
    (folder / "LICENSES.md").write_bytes(ptc_data._checked(source / "LICENSES.md", notice))
    splits = {}
    for name in ("train", "valid"):
        info = original["splits"][name]
        raw = ptc_data._checked(source / f"{name}.jsonl", info["sha256"])
        dst = folder / f"{name}.jsonl"
        rows = []
        counts = Counter()
        with dst.open("xb") as stream:
            for line in raw.splitlines():
                row = chat.transcript(json.loads(line))
                p = _program(row)
                rows.append(p)
                counts.update(rows=1, tokens=len(row["input_ids"]),
                              supervised=len(p.labels), retrieved=sum(row["retrieved_mask"]))
                stream.write((compact(row) + "\n").encode())
        if len(rows) != info["rows"]:
            raise ValueError("Lost program during conversion")
        splits[name] = dict(counts, sha256=digest(dst), source_sha256=info["sha256"],
                            max_through_stop=max(len(p.ids) + 1 for p in rows))
        if name == "train":
            prefix = _prefix(rows, 64000)
            splits[name]["prefix"] = dict(
                targets=64000, rows=len(prefix), used_in_last=len(prefix[-1].labels)
            )
    meta = dict(schema="qwen-ptc-v1", source=ptc_data.MANIFEST, licenses_sha256=notice,
                tokenizer_sha256=TOKENIZER, template_sha256=TEMPLATE, enable_thinking=False,
                tokenizers=tokenizers.__version__, splits=splits)
    raw = (compact(meta) + "\n").encode()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError(f"Unexpected Qwen manifest {hashlib.sha256(raw).hexdigest()}")
    (folder / "manifest.json").write_bytes(raw)
    return meta


def run(source, model, out, check):
    if not check and out.exists():
        raise FileExistsError("Choose a fresh output directory")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "pack"
        stage.mkdir()
        meta = _write(stage, source, Chat(model))
        if check:
            # Compare a full, independent re-render, including both masks.
            for p in stage.iterdir():
                if p.read_bytes() != (out / p.name).read_bytes():
                    raise ValueError(f"Qwen pack changed at {p.name}")
        else:
            stage.rename(out)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--out", type=Path, default=DATA)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    print(compact(run(args.source, args.model, args.out, args.check)))
    print("manifest", MANIFEST)


if __name__ == "__main__":
    main()
