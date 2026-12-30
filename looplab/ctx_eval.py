"""B1 K4 evaluations. Generate once, then replay with the Stage A CPU graders twice.

The teacher appends the audited owner example to each task's system message.
On the B3 text panel only the teacher sees the A2 prefix, before the original
bare or BOS input. The 512 adjacent text targets are unchanged.
"""

import argparse
from contextlib import closing
from pathlib import Path
import re
from statistics import mean

from . import aim_dory_eval as stage, ctx_prompt
from .fetch import DEFAULT, SPEC, digest, verify
from .paper_confirm import _pin
from .ptc import greedy
from .ptc_panels import _bytes
from .store import build, index, panel

ROOT = Path("runs/aim2/b1")
CONTROLS = ("frozen", "teacher")
# K4 Stage A plans, then the same plans with the single insertion from
# ccfd0e0:looplab/ptc/aim_graph.py (example, original order, no retry).
PLANS = {
    False: "5472bb5603ce4dc3558577942206cfa1dc874ad07371e342ae43214203dbc6fc",
    True: "cc8d7caaafa7285a76a85529dcd4e50261f5d65bbeeaae541bbfc19ffdc6371d",
}


def design(cases, teacher):
    plans, data = stage.design(cases, 4)
    if teacher:
        plans = {
            key: ([(group, k, cap, list(map(ctx_prompt.with_example, texts)))
                   for group, k, cap, texts in plan], batch)
            for key, (plan, batch) in plans.items()
        }
        # The PTC grader looks up requests by text. A1 and LOGIC-V2 take
        # their prompts from the plan directly and pair by position.
        data["baseline"] = [(ident, ctx_prompt.with_example(text))
                            for ident, text in data["baseline"]]
    if greedy.fingerprint(plans) != PLANS[teacher]:
        raise ValueError("Unexpected B1 K4 prompts or generation settings")
    return plans, data


def _teacher_logits(model, context, row, bos):
    import torch
    from . import train

    ids = train.inputs(row, bos)
    hidden = model(torch.cat((context, ids), dim=1), passes=4, hidden=True)
    # Preserve the Stage A head GEMM shape, then skip the BOS prediction.
    return model.lm_head(hidden[:, -ids.size(1):])[:, int(bos):]


def _teacher_text(model, prefix):
    import torch
    from . import aim_dory, paper_controls, paper_fit

    _, valid, stamp = paper_fit.arrays(Path("data/paper-b-v1"), True)
    context = torch.tensor([prefix], device=model.lm_head.weight.device)
    result = dict(manifest=stamp, passes=4, bands={}, revision=SPEC["revision"],
                  prefix_tokens=len(prefix), prefix_sha256=greedy.fingerprint(prefix))
    with torch.no_grad(), aim_dory.mixers(model, None):
        for bos, name in ((False, "bare"), (True, "bos")):
            losses = []
            for row in valid.split(1):
                row = row.to(context.device)
                logits = _teacher_logits(model, context, row, bos)
                losses.append(paper_controls.nll(logits, row).cpu())
                del logits
            result["bands"][name] = paper_controls.bands(torch.cat(losses))
            result[name] = result["bands"][name]["all"]
            print(name, "NLL 1-512", mean(result[name]), flush=True)
    return result


def _run(args, tok, plans, cases):
    import torch
    from .backbone import Dory
    from .ptc_decode import CudaGreedy

    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(0.84, 0)
    verify(DEFAULT)
    model = Dory.from_folder(DEFAULT, "cuda")
    edit, adapter = None, None
    files = ["ctx_eval.py", "ctx_prompt.py", "aim_dory.py", "ptc_decode.py",
             "backbone.py", "updates.py", "gdp_cuda.py"]
    if args.updates is not None:
        from . import ctx_state

        adapter = digest(args.updates)
        edit = ctx_state.load(model, args.updates)
        files.append("ctx_state.py")
    engine = CudaGreedy(model, tok, edit)
    teacher = args.name == "teacher"
    stamp = stage._stamp(4, None, adapter, plans)
    stamp["decoder"] = dict(
        name=args.name, owner_example=teacher, deterministic=True,
        torch=str(torch.__version__), cuda=torch.version.cuda, graph=engine.graph, micro=engine.micro,
        sources={f: digest(Path(__file__).with_name(f)) for f in files},
    )
    _pin(args.out / "provenance.json", _bytes(stamp))
    for name, spec in plans.items():
        print("K4", args.name, name, flush=True)
        stage._journal(args.out, name, spec, stamp, cases, tok, engine)
    text = (_teacher_text(model, ctx_prompt.prefix(tok)) if teacher
            else stage._text(model, edit, 4))
    text.update(checkpoint=adapter, archive=None)
    _pin(args.out / "text.json", _bytes(text))
    _pin(args.out / "done.json", _bytes(stage._inventory(args.out, plans)))
    print("Peak bytes allocated / reserved", torch.cuda.max_memory_allocated(),
          torch.cuda.max_memory_reserved(), flush=True)


def _check_endpoint(name, stamp):
    decoder = stamp["decoder"]
    if (stamp["archive"] is not None or stamp["passes"] != 4
            or (stamp["adapter"] is None) != (name in CONTROLS)
            or decoder["name"] != name or decoder["owner_example"] != (name == "teacher")
            or not decoder["deterministic"]):
        raise ValueError("Wrong B1 endpoint")


def main():
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("run", "grade"))
    ap.add_argument("replay", type=int, choices=(1, 2), nargs="?")
    ap.add_argument("--name", required=True)
    ap.add_argument("--updates", type=Path)
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", args.name):
        ap.error("Use a single B1 endpoint name")
    if (args.action == "grade") != bool(args.replay):
        ap.error("Use run or grade {1,2}")
    args.out = ROOT / "eval" / args.name
    if args.replay or args.name in CONTROLS:
        if args.updates is not None:
            ap.error("Only snapshot and fitted generation accept --updates")
    else:
        path = ROOT / "fits" / args.name / "last.pt"
        if args.updates is None or args.updates.resolve() != path.resolve():
            ap.error(f"Expected --updates {path}")
    if args.replay:
        _check_endpoint(args.name, stage.read(args.out / "provenance.json"))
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
        plans, data = design(cases, args.name == "teacher")
        if args.replay:
            stage._grade(args, tok, plans, data, cases, db, edited)
        else:
            _run(args, tok, plans, cases)


if __name__ == "__main__":
    main()
