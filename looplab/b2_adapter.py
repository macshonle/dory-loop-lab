"""K4 rank-eight D checkpoints and exact zero-training D + S0 composition."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from . import aim_dory, ctx_state, train
from .backbone import _Shape
from .ctx_state import read
from .fetch import SPEC, digest
from .ptc_parity import fingerprint

ROOT = Path("runs/aim2/b2")
STACKS = {"stack": "s0", "snapstack": "snapshot"}
RATES = {"": 1e-4, "low": 3e-5, "high": 3e-4}
FITS = {teacher + suffix: (teacher, rate) for teacher in ("o", "ctx")
        for suffix, rate in RATES.items()}
FITS["ce"] = (None, 1e-4)


def make(net):
    """Exactly the seed-421 Stage A projection and FFN adapter, without O or S0."""
    return aim_dory.make(net, "D", 421, 4)


def _spec(name):
    return dict(name=name, stage="B2", seed=421, passes=4, rank=8,
                arm="s0-D" if name in STACKS else "D", revision=SPEC["revision"],
                source={**aim_dory.source(), "b2_adapter.py": digest(Path(__file__))})


def _check_fit(name, summary):
    c = summary["config"]
    if name not in FITS:
        raise ValueError("Unknown B2 fit")
    teacher, rate = FITS[name]
    cache = None
    if teacher:
        root = ROOT if teacher == "o" else ctx_state.ROOT
        cache = read(root / "cache.json")["sha256"]
        if digest(root / "teacher.pt") != cache:
            raise ValueError("Changed teacher cache")
    if (name != c["name"] or (c["rate"], c["teacher"], c["loss"], c["cache"])
            != (rate, teacher, "kl" if teacher else "ce", cache)
            or (c["steps"], c["budget"], summary["targets"]) != (703, 64000, 64000)
            or len(summary["trace"]) != 703 or sum(t["labels"] for t in summary["trace"]) != 64000
            or (summary["valid"]["rows"], summary["valid"]["targets"]) != (78, 7068)):
        raise ValueError("Wrong D teacher, rate or budget")


def _parents(net, name, parent):
    if name not in STACKS or parent not in ("o", "olow", "ohigh"):
        raise ValueError("Stacks require a D trained from O and a B1 initial state")
    path = ROOT / "fits" / parent / "last.pt"
    d = load(net, path)
    state = STACKS[name]
    sp = ctx_state.ROOT / "fits" / state / "last.pt"
    sc = read(sp.with_name("summary.json"))["config"]
    sha = digest(sp)
    if (sha != read(ctx_state.ROOT / "eval" / state / "summary.json")["adapter"]
            or sc["arm"] != "s0" or sc["seed"] != 421):
        raise ValueError("Wrong B1 state checkpoint")
    if state == "snapshot":
        if (sc["loss"], sc["visit"], sc["prefix_length"]) != ("snapshot", 4, 327):
            raise ValueError("Wrong B1 snapshot")
    elif (sc["name"], sc["loss"], sc["rates"]) != ("s0", "kl", {"s0": 1e-4}):
        raise ValueError("Wrong B1 S0 KL fit")
    s0 = ctx_state.load(net, sp)
    parents = dict(d=parent, d_sha256=digest(path), s0=state, s0_sha256=sha)
    return parents, {**d.state_dict(), **s0.state_dict()}


def load(net, path):
    """Verify both the saved adapter and, for stacks, each original tensor."""
    path = Path(path)
    name = path.parent.name
    s = read(path.with_name("summary.json"))
    c = s["config"]
    if path.name != "last.pt" or any(c.get(k) != v for k, v in _spec(name).items()):
        raise ValueError("Wrong B2 checkpoint or changed source")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["summary"] != s or any(t.dtype != torch.float32 for t in saved["update"].values()):
        raise ValueError("Wrong B2 summary or precision")
    if name in STACKS:
        parents, tensors = _parents(net, name, c["parents"]["d"])
        if (c["parents"] != parents or (c["loss"], c["steps"], c["budget"], s["targets"])
                != ("stack", 0, 0, 0) or s["trace"]
                or any(not torch.equal(saved["update"][k], v.cpu()) for k, v in tensors.items())):
            raise ValueError("Stack no longer matches its frozen parents")
    else:
        _check_fit(name, s)
    edit = aim_dory.make(net, c["arm"], 421, 4)
    edit.load_state_dict(saved["update"], strict=True)
    if (fingerprint(list(edit.parameters())) != s["weights"]
            or sum(t.numel() for t in edit.parameters()) != s["params"]):
        raise ValueError("Wrong B2 adapter tensors")
    return edit.requires_grad_(False).eval()


def _persist(name, summary, edit):
    folder = ROOT / "fits" / name
    summary.update(weights=fingerprint(list(edit.parameters())),
                   params=sum(t.numel() for t in edit.parameters()))
    folder.mkdir(parents=True, exist_ok=False)
    train.persist(folder, dict(summary=summary, update=edit.state_dict()))
    return folder / "last.pt"


def save(net, name, edit, config, **details):
    if (name in STACKS or config["name"] != name or getattr(edit, "initial_states", None)
            or edit.offsets or edit.rank != 8 or edit.mode != "static"):
        raise ValueError("Only a standalone D fit can be saved here")
    summary = dict(config={**config, **_spec(name)}, targets=64000, **details)
    _check_fit(name, summary)
    load(net, _persist(name, summary, edit))
    return summary


def stack(net, name, parent):
    parents, tensors = _parents(net, name, parent)
    combined = aim_dory.make(net, "s0-D", 421, 4).requires_grad_(False).eval()
    combined.load_state_dict(tensors, strict=True)
    config = dict(**_spec(name), parents=parents, loss="stack", steps=0, budget=0)
    summary = dict(config=config, targets=0, trace=[], valid=None, train_seconds=0)
    return load(net, _persist(name, summary, combined))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=STACKS)
    ap.add_argument("--parent", required=True, choices=("o", "olow", "ohigh"))
    args = ap.parse_args()
    # aim_dory.make needs just the layout and target device for D and S0.
    shape = _Shape()
    layout = SimpleNamespace(shape=shape, width=shape.hidden_size, hidden=shape.intermediate_size,
                             lm_head=SimpleNamespace(weight=torch.empty(0)))
    stack(layout, args.name, args.parent)
