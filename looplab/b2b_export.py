"""CPU-only export of the three evaluated B1 adapters for MLX serving."""

import hashlib
from pathlib import Path

import numpy as np
from safetensors.numpy import load, save
import torch

from . import aim_dory, ctx_state
from .fetch import SPEC, digest
from .pointers import S0_SITES
from .ptc_parity import fingerprint

B1_COMMIT = "07256c1f618e9408bd4292330d41d11c9736b3b6"
OUT = Path("runs/exports")
EXPORTS = {
    "o": ("o_kl_3e-6", "O KL 3e-6", "s_offset"),
    "s0": ("s0_kl_1e-4", "S0 KL 1e-4", "s0"),
    "snapshot": ("s0_snapshot", "S0_snapshot", "s0"),
}
SHAPE = (96, 32, 64)


def path(name):
    return OUT / (EXPORTS[name][0] + ".safetensors")


def checkpoint(name):
    if name not in EXPORTS:
        raise ValueError("Unknown B1 adapter")
    src = ctx_state.ROOT / "fits" / name / "last.pt"
    receipt = ctx_state.read(ctx_state.ROOT / "eval" / name / "summary.json")
    if digest(src) != receipt["adapter"]:
        raise ValueError("B1 checkpoint differs from the evaluated adapter")
    return src


def arrays(name, update):
    """Rekey the GDP matrices without casting, transposing or merging visits."""
    prefix = "offsets." if name == "o" else "initial_states.p"
    if set(update) != {prefix + str(i) for i in S0_SITES}:
        raise ValueError("Wrong B1 sites or adapter type")
    states = {}
    for i in S0_SITES:
        t = update[prefix + str(i)]
        if t.dtype != torch.float32 or t.shape != SHAPE or not np.isfinite(t.numpy()).all():
            raise ValueError(f"Invalid B1 tensor at p{i}")
        states[f"p{i}"] = t.numpy()
    return states


def _source(name):
    src = checkpoint(name)
    saved = torch.load(src, map_location="cpu", weights_only=True)
    summary = ctx_state.read(src.with_name("summary.json"))
    c = summary["config"]
    expected = dict(stage="B1", arm="offset" if name == "o" else "s0", passes=4,
                    seed=421, revision=SPEC["revision"], source=aim_dory.source())
    if name == "snapshot":
        expected.update(loss="snapshot", visit=4, prefix_length=327)
    else:
        rates = {"offset": 3e-6} if name == "o" else {"s0": 1e-4}
        expected.update(name=name, loss="kl", rates=rates)
    if (saved["summary"] != summary or any(c.get(k) != v for k, v in expected.items())
            or summary["targets"] != (0 if name == "snapshot" else 64000)
            or summary["params"] != 2_162_688):
        raise ValueError("Wrong B1 fit or summary")
    states = arrays(name, saved["update"])
    if fingerprint(list(saved["update"].values())) != summary["weights"]:
        raise ValueError("B1 parameter fingerprint mismatch")
    _, arm, kind = EXPORTS[name]
    meta = dict(arm=arm, kind=kind, b1_commit=B1_COMMIT, source_checkpoint=src.as_posix(),
                source_sha256=digest(src), revision=c["revision"], sites=list(S0_SITES),
                shape=list(SHAPE), dtype="float32", count=summary["params"])
    return states, meta


def _compare(raw, source):
    """Use the same NumPy reader as serve_dory. Check signed zero as well."""
    states = load(raw)
    if states.keys() != source.keys() or any(
        x.shape != SHAPE or x.dtype != np.float32 or x.tobytes() != source[k].tobytes()
        for k, x in states.items()
    ):
        raise ValueError("Export changed B1 tensors")
    return max(float(np.abs(x - source[k]).max()) for k, x in states.items())


def verify(name):
    """Recheck existing exports against the evaluated B1 checkpoint and sidecar."""
    source, meta = _source(name)
    target = path(name)
    raw = target.read_bytes()
    meta.update(sha256=hashlib.sha256(raw).hexdigest(), max_abs_diff=_compare(raw, source))
    if ctx_state.read(target.with_suffix(".json")) != meta:
        raise ValueError("Export sidecar or SHA-256 mismatch")
    return meta


def export(name):
    target = path(name)
    sidecar = target.with_suffix(".json")
    if not target.exists() and not sidecar.exists():
        states, meta = _source(name)
        raw = save(states)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(raw)
        meta.update(sha256=hashlib.sha256(raw).hexdigest(), max_abs_diff=_compare(raw, states))
        ctx_state.write(sidecar, meta)
    return verify(name)


if __name__ == "__main__":
    for name in EXPORTS:
        result = export(name)
        print(path(name).resolve(), result["sha256"], "max_abs_diff", result["max_abs_diff"])
