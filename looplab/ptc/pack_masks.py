"""Tokenize each complete transcript once. Never supervise a failed earlier turn."""

from .sandbox import compact

END = "<|im_end|>"
CONTEXT = {"page", "distractor", "observation", "result"}
KINDS = CONTEXT | {"program", "prompt", "history", "host"}


def encode(parts, tokenizer):
    text = "".join(v for _, v in parts)
    encoded = tokenizer.encode(text, add_special_tokens=False)
    spans = []
    start = 0
    for kind, chunk in parts:
        if not chunk or kind not in KINDS:
            raise ValueError("Invalid segment")
        end = start + len(chunk)
        spans.append({"kind": kind, "start": start, "end": end})
        start = end
    programs = [s for s in spans if s["kind"] == "program"]
    if len(programs) != 1:
        raise ValueError("One target program required")
    program = programs[0]
    lo, hi = program["start"], program["end"]
    if (
        not text[lo:hi].endswith(END)
        or text[lo:hi].count(END) != 1
        or not text[:lo].endswith("<|im_start|>assistant\n<think></think>")
    ):
        raise ValueError("Missing generation boundary")
    loss, retrieved = [], []
    i = 0
    for a, b in encoded.offsets:
        if not 0 <= a < b <= len(text):
            raise ValueError("Out-of-range token")
        while spans[i]["end"] <= a:
            i += 1
        j = i
        context = False
        while j < len(spans) and spans[j]["start"] < b:
            context |= spans[j]["kind"] in CONTEXT
            j += 1
        target = lo <= a and b <= hi
        if (a < hi and b > lo and not target) or (target and context):
            raise ValueError("Token straddles a supervision boundary")
        retrieved.append(int(context))
        loss.append(int(target))
    active = [i for i, v in enumerate(loss) if v]
    if (
        len(active) < 2
        or active != list(range(active[0], active[-1] + 1))
        or encoded.ids[active[-1]] != tokenizer.token_to_id(END)
        or tokenizer.decode(
            encoded.ids[active[0] : active[-1] + 1], skip_special_tokens=False
        )
        != text[lo:hi]
    ):
        raise ValueError("Target and supervised tokens disagree")
    return {
        "text": text,
        "segments": spans,
        "input_ids": encoded.ids,
        "loss_mask": loss,
        "retrieved_mask": retrieved,
    }


def record(prefix, code, trial, tokenizer, metadata):
    if (
        not trial["ok"]
        or not trial["score"]["passed"]
        or trial["score"]["minefields"]
        or not all(trial["score"]["milestones"].values())
        or not trial["events"]
        or any(not e["response"]["ok"] for e in trial["events"])
    ):
        raise ValueError("Unverified reference")
    parts = [*prefix, ("program", code + END)]
    for event in trial["events"]:
        parts.append(
            ("host", "\n" + compact({"name": event["name"], "args": event["args"]}))
        )
        parts.append(("observation", "\n" + compact(event["response"])))
    parts.append(("result", "\n" + compact({"ok": True, "value": trial["value"]})))
    return {
        **metadata,
        **encode(parts, tokenizer),
        "events": trial["events"],
        "reward": 1,
        "score": trial["score"],
    }


def validate(row, tokenizer):
    """Reconstruct token masks from serialized source. Check the full target and all receipts."""
    parts = []
    pos = 0
    for span in row["segments"]:
        if span["start"] != pos or span["end"] <= pos:
            raise ValueError("Non-contiguous transcript")
        pos = span["end"]
        parts.append((span["kind"], row["text"][span["start"] : pos]))
    if pos != len(row["text"]) or any(
        row[k] != v for k, v in encode(parts, tokenizer).items()
    ):
        raise ValueError("Transcript or token masks changed")
    end = next(i for i, p in enumerate(parts) if p[0] == "program")
    suffix = []
    for event in row["events"]:
        suffix.extend(
            [
                (
                    "host",
                    "\n" + compact({"name": event["name"], "args": event["args"]}),
                ),
                ("observation", "\n" + compact(event["response"])),
            ]
        )
    if (
        not row["events"]
        or parts[end + 1 : -1] != suffix
        or parts[-1][0] != "result"
        or row["reward"] != 1
        or not row["score"]["passed"]
        or row["score"]["minefields"]
        or not all(row["score"]["milestones"].values())
    ):
        raise ValueError("Invalid verification record")
    return "".join(v for _, v in parts[:end]), parts[end][1]
