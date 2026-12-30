"""Stage B2. Reuse unprefixed K4 plans, journals, document scoring and both CPU grades."""

import argparse
from contextlib import closing
from pathlib import Path

from . import aim_dory_eval as stage, ctx_eval
from .fetch import DEFAULT, SPEC, digest
from .paper_confirm import _pin
from .ptc_panels import _bytes
from .store import build, index, panel

ROOT = Path("runs/aim2/b2")
O_PATH = ctx_eval.ROOT / "fits/o/last.pt"
FITS = ("o", "olow", "ohigh", "ctx", "ctxlow", "ctxhigh", "ce")
NAMES = ("teacher", *FITS, "stack", "snapstack")


def checkpoint(name):
    if name == "teacher":
        config = stage.read(O_PATH.with_name("summary.json"))["config"]
        original = stage.read(ctx_eval.ROOT / "eval/o/summary.json")
        if (config["arm"] != "offset" or config["rates"] != {"offset": 3e-6}
                or config["loss"] != "kl" or config["seed"] != 421
                or config["cache"] != stage.read(ctx_eval.ROOT / "cache.json")["sha256"]
                or digest(O_PATH) != original["adapter"]):
            raise ValueError("Expected the evaluated B1 O KL 3e-6 checkpoint")
        return O_PATH
    if name not in NAMES:
        raise ValueError("Unknown B2 endpoint")
    return ROOT / "fits" / name / "last.pt"


def run(args, tok, plans, cases):
    import torch
    from . import ctx_state
    from .ptc_decode import CudaGreedy

    path = checkpoint(args.name)
    model, _ = ctx_state.setup()
    files = ["b2_eval.py", "ctx_eval.py", "ctx_state.py", "aim_dory.py", "ptc_decode.py",
             "backbone.py", "updates.py", "gdp_cuda.py"]
    if args.name == "teacher":
        edit = ctx_state.load(model, path)
    else:
        from . import b2_adapter
        edit = b2_adapter.load(model, path)
        files.append("b2_adapter.py")
    edit.eval().requires_grad_(False)
    engine = CudaGreedy(model, tok, edit)
    stamp = stage._stamp(4, None, digest(path), plans)
    stamp["decoder"] = dict(
        name=args.name, owner_example=False, deterministic=True, torch=str(torch.__version__),
        cuda=torch.version.cuda, graph=engine.graph, micro=engine.micro,
        sources={f: digest(Path(__file__).with_name(f)) for f in files},
    )
    _pin(args.out / "provenance.json", _bytes(stamp))
    for panel_name, spec in plans.items():
        print("K4", args.name, panel_name, flush=True)
        stage._journal(args.out, panel_name, spec, stamp, cases, tok, engine)
    text = stage._text(model, edit, 4)
    text.update(checkpoint=stamp["adapter"], archive=None)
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
            stamp = stage.read(args.out / "provenance.json")
            info = stamp["decoder"]
            if (stamp["passes"] != 4 or stamp["archive"] or info["owner_example"]
                    or info["name"] != args.name or not info["deterministic"]
                    or stamp["adapter"] != digest(checkpoint(args.name))
                    or any(digest(Path(__file__).with_name(k)) != v
                           for k, v in info["sources"].items())):
                raise ValueError("Changed B2 endpoint")
            stage._grade(args, tok, plans, data, cases, db, edited)
        else:
            run(args, tok, plans, cases)


if __name__ == "__main__":
    main()
