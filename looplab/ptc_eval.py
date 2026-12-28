"""Evaluate a frozen or adapted Dory on the fixed Sprint 03/04 execution panels."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from . import ptc_panels
from .backbone import Dory
from .fetch import DEFAULT, SPEC, digest, verify
from .gdp_cuda import fused
from .ptc_decode import CudaGreedy, _Cache, _cached
from .qa import check_run, load_update


@torch.inference_mode()
def audit(engine):
    """Compare cached continuation to full causal recomputation on identical prefixes.

    Include unequal lengths and forced continuation after each cached argmax.
    BF16 matmul and attention kernels can round differently at different widths.
    """
    prompts = ["Read this short entry. " * 10 + "What comes after " + s + "? Answer:"
               for s in ("9", "the first ten positive integers", "T", "Thursday", "December")]
    checks = []
    for k in (2, 4):
        seq = [engine.encode(s) for s in prompts]
        # Force enough steps to replay the graph even on an immediate EOS.
        def fixed(graph):
            decoder = CudaGreedy(engine.net, engine.tok, engine.update, graph=graph,
                                 micro=engine.micro)
            decoder.eos = ()
            return decoder.decode(k, seq, 8)[0]

        graph, eager = fixed(True), fixed(False)
        if graph != eager:
            raise ValueError("CUDA graph and eager greedy results differ")
        cached = []
        cache = _Cache(list(map(len, seq)), max(map(len, seq)) + 4, engine.device)
        with _cached(engine.net, cache):
            scores = engine._prefill(cache, k, seq)
            for t in range(4):
                cached.append(scores)
                if t < 3:
                    scores = engine._logits(cache, k, scores.argmax(-1, keepdim=True))
        with fused(engine.net):
            for t, scores in enumerate(cached):
                parts = []
                for start in range(0, len(seq), engine.micro):
                    rows = seq[start:start+engine.micro]
                    width = max(map(len, rows))
                    ids = torch.tensor([r + [0] * (width - len(r)) for r in rows],
                                       device=engine.device)
                    if engine.update is not None:
                        engine.update.reset()
                    h = engine.net(ids, passes=k, intervention=engine.update, hidden=True)
                    last = h[torch.arange(len(rows), device=engine.device), [len(r)-1 for r in rows]]
                    parts.append(engine.net.lm_head(last))
                full = torch.cat(parts)
                if not torch.isfinite(full).all() or not torch.isfinite(scores).all():
                    raise FloatingPointError("Nonfinite audit scores")
                diff = (full.float() - scores.float()).abs()
                if t == 0 and not torch.equal(full.argmax(-1), scores.argmax(-1)):
                    raise ValueError("Cached prefill changed the greedy choice")
                checks.append(dict(k=k, t=t, total=len(seq),
                                   match=int((scores.argmax(-1) == full.argmax(-1)).sum()),
                                   max_abs=diff.max().item(), mean_abs=diff.mean().item()))
                for row, token in zip(seq, scores.argmax(-1).tolist(), strict=True):
                    row.append(token)
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--updates", type=Path)
    p.add_argument("--store", type=Path, default=Path("data/store-v1"))
    p.add_argument("--controls", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    verify(args.model)
    model = Dory.from_folder(args.model, "cuda")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    update = None
    if args.updates:
        if args.updates.name != "last.pt":
            raise ValueError("Expected a last.pt checkpoint with adjacent summary")
        folder = args.updates.parent
        update = load_update(folder, check_run(folder, False), model, "cuda")
    engine = CudaGreedy(model, tok, update)
    provenance = dict(
        model=SPEC["revision"], adapter=digest(args.updates) if args.updates else None,
        torch=str(torch.__version__), cuda=torch.version.cuda, dtype="bfloat16",
        graph=engine.graph, micro=engine.micro,
        source={f: digest(Path(__file__).with_name(f)) for f in (
            "ptc_eval.py", "ptc_decode.py", "ptc_decode.cu", "gdp.cu", "gdp_cuda.py",
            "backbone.py", "updates.py", "qa.py", "pointers.py",
        )},
    )
    checks = audit(engine)
    print(json.dumps(dict(audit=checks)), flush=True)
    if args.audit_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as f:
            json.dump(dict(provenance=provenance, audit=checks), f, allow_nan=False)
        return
    ptc_panels.run(engine, args.out, args.store, provenance, controls=args.controls)
    (args.out / "audit.json").write_text(json.dumps(checks, allow_nan=False), encoding="utf8")
    print("Completed all execution panels", flush=True)


if __name__ == "__main__":
    main()
