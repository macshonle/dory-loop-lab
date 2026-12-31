"""B3 K4 joint and ablated inference with the Stage A journals and CPU replay."""

import argparse
from contextlib import closing
from pathlib import Path

import torch

from . import aim_dory, aim_dory_eval as stage, b3_fit, ctx_eval, ctx_state
from .fetch import DEFAULT, SPEC, digest
from .paper_confirm import _pin
from .ptc_decode import CudaGreedy
from .ptc_panels import _bytes
from .ptc_parity import fingerprint
from .store import build, index, panel

ROOT = b3_fit.ROOT
HALVES = {"od_state": "offset", "od_d": "d", "j_state": "s0", "j_d": "d"}
NAMES = (*b3_fit.FITS, *HALVES)


def checkpoint(name):
    """Both solo evaluations refer to the same selected, already evaluated joint fit."""
    if name in b3_fit.FITS:
        return ROOT / "fits" / name / "last.pt"
    if name not in HALVES:
        raise ValueError("Unknown B3 endpoint")
    family = name.split("_")[0]
    choice = stage.read(ROOT / "selection.json")[family]
    parent = choice["name"]
    if (parent not in b3_fit.FITS or parent not in choice["candidates"]
            or b3_fit.FITS[parent][0] != b3_fit.FITS[family][0]):
        raise ValueError("Wrong selected B3 parent")
    path = checkpoint(parent)
    if digest(path) != stage.read(ROOT / "eval" / parent / "summary.json")["adapter"]:
        raise ValueError("Selected B3 checkpoint changed since joint evaluation")
    return path


def _active(name, tensors):
    if name in HALVES:
        return {k: x for k, x in tensors.items() if aim_dory.component(k) == HALVES[name]}
    return tensors


def load(model, name):
    """Create the actual single-surface architecture. Never write a second checkpoint."""
    joint = b3_fit.load(model, checkpoint(name))
    if name not in HALVES:
        return joint.eval().requires_grad_(False)
    arm = "D" if HALVES[name] == "d" else HALVES[name]
    edit = aim_dory.make(model, arm, 421, 4)
    edit.load_state_dict(_active(name, joint.state_dict()), strict=True)
    return edit.eval().requires_grad_(False)


def _identity(name, path, active):
    # The two solo evaluations share the same checkpoint SHA. Bind the precise
    # surviving tensors to each generation and each text receipt separately.
    return dict(name=name, parent=path.parent.name, component=HALVES.get(name, "joint"),
                fingerprint=fingerprint([active[k] for k in sorted(active)]),
                params=sum(p.numel() for p in active.values()))


def _sources():
    files = ("b3_eval.py", "b3_fit.py", "ctx_eval.py", "ctx_state.py", "aim_dory.py",
             "ptc_decode.py", "backbone.py", "updates.py", "gdp_cuda.py", "ptc_parity.py")
    return {f: digest(Path(__file__).with_name(f)) for f in files}


def verify(name, stamp):
    """Reconstruct the active tensor fingerprint on CPU for each independent replay."""
    path = checkpoint(name)
    info = stamp["decoder"]
    if (stamp["passes"] != 4 or stamp["archive"] is not None or info["owner_example"]
            or not info["deterministic"] or info["sources"] != _sources()
            or stamp["adapter"] != digest(path)):
        raise ValueError("Changed B3 endpoint")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    identity = _identity(name, path, _active(name, saved["update"]))
    text = stage.read(ROOT / "eval" / name / "text.json")
    if (saved["summary"] != stage.read(path.with_name("summary.json"))
            or text["checkpoint"] != stamp["adapter"]
            or any(info.get(k) != v or text.get(k) != v for k, v in identity.items())):
        raise ValueError("B3 text, generation and active checkpoint tensors disagree")


def run(args, tok, plans, cases):
    path = checkpoint(args.name)
    model, _ = ctx_state.setup()
    edit = load(model, args.name)
    identity = _identity(args.name, path, edit.state_dict())
    engine = CudaGreedy(model, tok, edit)
    stamp = stage._stamp(4, None, digest(path), plans)
    stamp["decoder"] = dict(
        **identity, owner_example=False, deterministic=True, torch=str(torch.__version__),
        cuda=torch.version.cuda, graph=engine.graph, micro=engine.micro, sources=_sources(),
    )
    _pin(args.out / "provenance.json", _bytes(stamp))
    for name, spec in plans.items():
        print("K4", args.name, name, flush=True)
        stage._journal(args.out, name, spec, stamp, cases, tok, engine)
    text = stage._text(model, edit, 4)
    text.update(**identity, checkpoint=stamp["adapter"], archive=None)
    _pin(args.out / "text.json", _bytes(text))
    _pin(args.out / "done.json", _bytes(stage._inventory(args.out, plans)))


def main():
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("run", "grade"))
    ap.add_argument("replay", type=int, choices=(1, 2), nargs="?")
    ap.add_argument("--name", required=True, choices=NAMES)
    args = ap.parse_args()
    if (args.action == "grade") != bool(args.replay):
        ap.error("Use run or grade {1,2}")
    args.out = ROOT / "eval" / args.name
    path = DEFAULT / "tokenizer.json"
    if digest(path) != SPEC["files"]["tokenizer.json"]["sha256"]:
        raise ValueError("Wrong tokenizer")
    tok = Tokenizer.from_file(str(path))
    store = stage.b4.STORE
    build.check(store)
    with closing(index.connect(store / "store.sqlite")) as db, closing(
        index.connect(store / "edited.sqlite")
    ) as edited:
        cases = list(panel.examples(db, edited))
        plans, data = ctx_eval.design(cases, teacher=False)
        if args.replay:
            verify(args.name, stage.read(args.out / "provenance.json"))
            stage._grade(args, tok, plans, data, cases, db, edited)
        else:
            run(args, tok, plans, cases)


if __name__ == "__main__":
    main()
