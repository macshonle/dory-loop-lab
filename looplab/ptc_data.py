"""Teacher-forcing inputs for the pinned Sprint 04 program pack."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import tokenizers

from .ptc import pack_masks

MANIFEST = "c13ecded56c6843e314a9f8c06bceac88e1463611d692c96d21acf26384b649d"
MAX_LENGTH = 1024
STEPS = {16000: 176, 64000: 703}


@dataclass(frozen=True, slots=True)
class Program:
    """A single recurrent sequence and the hidden positions to score."""

    family: str
    ids: tuple[int, ...]
    positions: tuple[int, ...]
    labels: tuple[int, ...]


def _checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Wrong SHA-256 for {path.name}")
    return data


def _program(row, tokenizer):
    # Reconstruct both masks from the complete transcript, including receipts.
    pack_masks.validate(row, tokenizer)
    tokens = row["input_ids"]
    positions = tuple(i for i, active in enumerate(row["loss_mask"]) if active)
    if any(row["retrieved_mask"][i] for i in positions):
        raise ValueError("Retrieved tokens cannot be prediction targets")
    if positions[-1] + 1 > MAX_LENGTH:
        raise ValueError("Program exceeds the model input length limit")
    # After prepending BOS, hidden state i predicts original token i. Its
    # input includes all masked context up to and excluding that token.
    return Program(
        row["family"],
        (1, *tokens[: positions[-1]]),
        positions,
        tuple(tokens[i] for i in positions),
    )


def _split(folder, name, info, tokenizer):
    data = _checked(folder / f"{name}.jsonl", info["sha256"])
    programs = [_program(json.loads(line), tokenizer) for line in data.splitlines()]
    supervised = sum(len(p.labels) for p in programs)
    if len(programs) != info["rows"] or supervised != info["supervised"]:
        raise ValueError(f"Wrong counts for {name}")
    return programs


def load(folder: Path, model: Path, budget: int) -> tuple[list[Program], list[Program]]:
    """Return an exact ordered training prefix and the complete validation split."""
    if type(budget) is not int or budget not in STEPS:
        raise ValueError("Expected 16000 or 64000 supervised tokens")
    meta = json.loads(_checked(folder / "manifest.json", MANIFEST))
    _checked(folder / "LICENSES.md", meta["licenses_sha256"])
    if tokenizers.__version__ != meta["tokenizers"]:
        raise ValueError(f"Need tokenizers {meta['tokenizers']}")
    tokenizer = tokenizers.Tokenizer.from_buffer(
        _checked(model / "tokenizer.json", meta["tokenizer_sha256"])
    )
    splits = meta["splits"]
    train = _split(folder, "train", splits["train"], tokenizer)[: STEPS[budget]]
    valid = _split(folder, "valid", splits["valid"], tokenizer)

    # Keep the first remaining labels of the final program. Never append a
    # synthetic stop token, or let a later target enter the input as context.
    last = train[-1]
    remaining = budget - sum(len(p.labels) for p in train[:-1])
    prefix = splits["train"]["prefixes"][str(budget)]
    if (
        len(train) != prefix["row"]
        or not 0 < remaining <= len(last.labels)
        or remaining != prefix["targets_in_last"]
    ):
        raise ValueError("Training prefix disagrees with pinned manifest")
    positions = last.positions[:remaining]
    train[-1] = Program(
        last.family, last.ids[: positions[-1] + 1], positions, last.labels[:remaining]
    )
    return train, valid
