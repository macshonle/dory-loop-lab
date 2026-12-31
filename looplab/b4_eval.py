"""B4 K4 multiseed and SO ablation inference with the Stage A journals and CPU replay."""

import argparse
from contextlib import closing
from pathlib import Path

import torch

from . import aim_dory, aim_dory_eval as stage, b4_fit, ctx_eval, ctx_state
from .fetch import DEFAULT, SPEC, digest
from .paper_confirm import _pin
from .ptc_decode import CudaGreedy
from .ptc_panels import _bytes
from .ptc_parity import fingerprint
from .store import build, index, panel

ROOT = b4_fit.ROOT


def halves(parent):
    """SO has two inference-only endpoints. No ablations for O or OD controls."""
    if parent not in b4_fit.FITS:
        raise ValueError("Unknown B4 fit")
    if b4_fit.FITS[parent][0] == "s0-offset":
        return parent + "_s0", parent + "_o"
    return ()


HALVES = {half: "s0" if half.endswith("_s0") else "offset"
          for parent in b4_fit.FITS for half in halves(parent)}
NAMES = (*b4_fit.FITS, *HALVES)


def checkpoint(name):
    """Bind each solo run to its own SO fit, even before the joint CPU grades finish."""
    if name not in NAMES:
        raise ValueError("Unknown B4 endpoint")
    parent = name.rsplit("_", 1)[0] if name in HALVES else name
    path = ROOT / "fits" / parent / "last.pt"
    if name in HALVES:
        folder = ROOT / "eval" / parent
        stamp = stage.read(folder / "provenance.json")
        if (stage.read(folder / "done.json")["provenance.json"] != digest(folder / "provenance.json")
                or stamp["decoder"]["name"] != parent or stamp["adapter"] != digest(path)):
            raise ValueError("B4 SO parent changed since joint evaluation")
    return path


def _active(name, tensors):
    if name in HALVES:
        return {k: x for k, x in tensors.items() if aim_dory.component(k) == HALVES[name]}
    return tensors


def load(model, name):
    """Load the verified parent and strictly transfer just the requested surface."""
    path = checkpoint(name)
    edit = b4_fit.load(model, path)
    if name in HALVES:
        half = aim_dory.make(model, HALVES[name], b4_fit.FITS[path.parent.name][2], 4)
        half.load_state_dict(_active(name, edit.state_dict()), strict=True)
        edit = half
    return edit.eval().requires_grad_(False)


def _identity(name, path, active):
    # S0 and O have identical tensor shapes. Bind the parent, component name
    # and actual values to both text and program evaluation.
    parent = path.parent.name
    arm, _, seed = b4_fit.FITS[parent]
    component = HALVES.get(name, "offset" if arm == "offset" else "joint")
    return dict(name=name, parent=parent, seed=seed, component=component,
                fingerprint=fingerprint([active[k] for k in sorted(active)]),
                params=sum(p.numel() for p in active.values()))


def _sources():
    files = ("b4_eval.py", "b4_fit.py", "ctx_eval.py", "ctx_state.py", "aim_dory.py",
             "ptc_decode.py", "backbone.py", "updates.py", "gdp_cuda.py", "ptc_parity.py")
    return {f: digest(Path(__file__).with_name(f)) for f in files}


def verify(name, stamp):
    """Reconstruct the active tensor fingerprint on CPU for each independent replay."""
    path = checkpoint(name)
    info = stamp["decoder"]
    if (stamp["passes"] != 4 or stamp["archive"] is not None or info["owner_example"]
            or not info["deterministic"] or info["sources"] != _sources()
            or stamp["adapter"] != digest(path)):
        raise ValueError("Changed B4 endpoint")
    saved = b4_fit.saved(path)
    identity = _identity(name, path, _active(name, saved["update"]))
    text = stage.read(ROOT / "eval" / name / "text.json")
    if (text["checkpoint"] != stamp["adapter"]
            or any(info.get(k) != v or text.get(k) != v for k, v in identity.items())):
        raise ValueError("B4 text, generation and active checkpoint tensors disagree")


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
