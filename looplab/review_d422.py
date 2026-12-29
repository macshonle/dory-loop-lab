"""B4 replication. Greedy K4 programs for D-422, plus matched BOS text retention.

Use Python -X utf8. Run once on CUDA, then grade 1 and grade 2 as separate
CPU processes against identical generation journals. Score pointers separately.
"""

import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import re
import subprocess

from .fetch import DEFAULT, SPEC, digest, verify
from .paper_confirm import _check_output, _pin
from .ptc import baseline, baseline_scores, greedy, logic_v2, measure, protocol, sandbox
from .ptc import store_control, store_scores
from .ptc.logic_v2_scores import PROGRAM, ORDERS
from .ptc_panels import BASELINE, _bytes, _check_manifest, _check_workers, _manifest
from .store import build, index, panel

NAME = "D-64000-422"
PRIOR = ("D-64000-421", "s0-64000-421", "s0-D-64000-421", "s0-D-64000-422")
STORE = Path("data/store-v1")
A1 = "supplied_program"
SUPPLIED = "be70e2a1c5b451d0e806407e691ce71ffd28637406f5b985baa99325fdcd6cb7"
LOGIC = "c571fc8ae9fa42cdfb9efd70aac500662f9c392f05c0dfb41692ce1248c358b1"


def design(cases):
    """Verify the parent plans before selecting only the requested K4 rows."""
    plan, requests = baseline.design(cases)
    _check_manifest(_manifest(plan, baseline.manifest(STORE), 16), BASELINE)
    pairs, supplied = store_control.design(cases)
    graphs = logic_v2.cases()
    logic = [(a, 4, c, [logic_v2.prompt(g, a) for g in graphs])
             for a, c in logic_v2.CAPS.items()]
    if greedy.fingerprint(supplied) != SUPPLIED or greedy.fingerprint(logic) != LOGIC:
        raise ValueError("A1 or LOGIC-V2 plan changed")
    plans = {
        "baseline": ([p for p in plan if p[1] == 4 and p[0].endswith("-0")], 16),
        "a1": ([p for p in supplied if p[0] == A1], store_control.BATCH),
        "logic": ([p for p in logic if p[0] == PROGRAM], logic_v2.BATCH),
    }
    data = {
        "baseline": [(r, s) for r, k, shot, s in requests if k == 4 and shot == 0],
        "a1": pairs,
        "logic": graphs,
    }
    return plans, data


def _fit(folder):
    from .qa import check_run

    fit = check_run(folder, False)
    cfg = fit["config"]
    if (cfg.get("task") != "ptc-train-v1" or fit["targets"] != 64000
            or folder.name != f"{cfg['arm']}-64000-{cfg['seed']}"):
        raise ValueError("Expected the named B4 checkpoint")
    return fit


def _text(root, model, update, references):
    """Use B3's 32 held-out documents and K4 BOS. Bootstrap paired documents."""
    import numpy as np
    import torch
    from . import paper_controls, paper_fit, qa
    from .gdp_cuda import fused

    torch.use_deterministic_algorithms(True)
    _, valid, stamp = paper_fit.arrays(Path("data/paper-b-v1"), True)
    draw = np.random.default_rng(421).choice(32, (20000, 32))
    endpoints = {"frozen": None, NAME: root / "fits" / NAME}
    if references:
        endpoints.update({k: references / k for k in PRIOR})
    results = {}
    with fused(model):
        for name, path in endpoints.items():
            edit = None
            if path is not None:
                edit = update if name == NAME else qa.load_update(path, _fit(path), model, "cuda")
            bands = paper_controls.validate(model, edit, valid)
            if path is None:
                frozen = bands
            shifts = {}
            for band, values in bands.items():
                diff = np.subtract(values, frozen[band])
                shifts[band] = [float(diff.mean()), *np.quantile(
                    diff[draw].mean(1), [.025, .975]
                ).tolist()]
            results[name] = dict(
                checkpoint=digest(path / "last.pt") if path else None,
                metrics=bands, mean=paper_fit.describe(bands), drift=shifts,
            )
            print("K4 BOS 1-512", name, results[name]["mean"]["all"], shifts["all"], flush=True)
            del edit
    _pin(root / "text-d422.json", _bytes(dict(
        model=SPEC["revision"], data=stamp, sources=paper_fit.sources(), gdp=paper_fit.backend(),
        script=digest(__file__), passes=4, bos=True, results=results,
    )))


def _journal(folder, plan, batch, tok, stamp, engine):
    replay = engine is None
    manifest = folder / "manifest.json"
    if not manifest.exists() and any(folder.glob("batch-*.json")):
        raise ValueError("Unbound generation batches")
    _pin(manifest, _bytes(_manifest(plan, stamp, batch)), replay=replay)
    if not replay:
        greedy.generate(engine, folder, plan, stamp, batch=batch)
    outputs = greedy.read(folder, plan)
    for (k, cap, prompt), row in outputs.items():
        if k != 4:
            raise ValueError("Expected K4 only")
        _check_output(tok, prompt, cap, row)
    files = [folder / "manifest.json", folder / "done.json", *folder.glob("batch-*.json")]
    _pin(folder / "journal.json", _bytes({p.name: digest(p) for p in files}), replay=replay)
    return outputs


def _ptc(requests, outputs, by_id, db, edited):
    for ident, prompt in requests:
        gen = outputs[4, protocol.LIMITS[ident["family"]], prompt]
        for args in baseline_scores.instances(ident, by_id, db, edited):
            row = baseline_scores.score(ident, 4, 0, gen, *args)
            _check_workers([row["trial"]])
            del row["latency_s"]
            yield row


def _a1(pairs, outputs, prompts):
    for (case, world), prompt in zip(pairs, prompts, strict=True):
        gen = outputs[4, store_control.CAP, prompt]
        ok, trial = store_scores.supplied(A1, gen, case[world + "_text"])
        _check_workers([trial])
        yield dict(split=case["split"], qid=case["qid"], pid=case["pid"], world=world,
                   supplied_program=ok, supplied_program_trial=trial, stop=gen["stop"])


# Parse, never run, the extracted programs. Ignore strings and comments, and
# distinguish a call in source from a VM fault at that call's actual location.
_SITES = """
const {parse} = require("acorn");
const codes = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(codes.map(code => {
  if (!code) return [];
  let ast;
  try {
    ast = parse(code, {ecmaVersion:"latest", locations:true,
      allowReturnOutsideFunction:true, allowAwaitOutsideFunction:true});
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  }
  const sites = [];
  function visit(node) {
    if (!node?.type) return;
    if (node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
        !node.callee.computed && node.callee.property.name === "equals")
      sites.push([node.loc.start.line, node.loc.start.column + 1]);
    for (const child of Object.values(node)) {
      if (Array.isArray(child)) child.forEach(visit);
      else visit(child);
    }
  }
  visit(ast);
  return sites;
})));
"""


def _sites(codes):
    p = subprocess.run(
        [sandbox.runtime(), "--permission", f"--allow-fs-read={sandbox.ROOT}",
         "--max-old-space-size=128", "--no-warnings", "-e", _SITES],
        input=json.dumps(codes).encode(), cwd=sandbox.ROOT, timeout=10,
        env={"SystemRoot": os.environ["SystemRoot"]} if os.name == "nt" else {},
        check=True, capture_output=True,
    )
    return json.loads(p.stdout)


def _fault(trial, sites):
    err = trial.get("error", {})
    message = err.get("message", "")
    pos = re.search(r"<program>:(\d+):(\d+)", message)
    return bool(err.get("kind") == "ExecutionFailure" and pos
                and message.startswith("TypeError: The called value is not a function.")
                and list(map(int, pos.groups())) in sites)


def _logic(graphs, outputs, prompts):
    gens = [outputs[4, logic_v2.CAPS[PROGRAM], s] for s in prompts]
    # Same two-line preamble as logic_v2.evaluate, preserving source positions.
    codes = ["\n\n" + (protocol.extract(g["text"]) or "") for g in gens]
    for case, gen, sites in zip(graphs, gens, _sites(codes), strict=True):
        row = {k: case[k] for k in ("id", "family", "hop")}
        row["equals_sites"] = len(sites) if sites is not None else None
        for order in ORDERS:
            bucket, trial = logic_v2.evaluate(case, PROGRAM, gen, reverse=order == "reversed")
            _check_workers([trial])
            row[order] = dict(bucket=bucket, trial=trial, stop=gen["stop"])
            row["equals_fault_" + order] = _fault(trial, sites or [])
        yield row


def _counts(name, rows):
    if len(rows) != {"baseline": 172, "a1": 84, "logic": 80}[name]:
        raise ValueError("Incomplete replay")
    if name == "logic":
        joins = [r for r in rows if r["family"] == "join"]
        wins = Counter(r["family"] for r in rows if all(r[o]["bucket"] == "pass" for o in ORDERS))
        return dict(
            passed=sum(wins.values()), reach=wins["reach"], join=wins["join"],
            caps=sum(r["normal"]["stop"] == "cap" for r in rows),
            join_equals_programs=sum(bool(r["equals_sites"]) for r in joins),
            join_equals_sites=sum(r["equals_sites"] or 0 for r in joins),
            join_parse_errors=sum(r["equals_sites"] is None for r in joins),
            join_equals_faults={o: sum(r["equals_fault_" + o] for r in joins) for o in ORDERS},
            join_grounded={o: sum(bool(r[o]["trial"].get("score", {}).get("grounded"))
                                  for r in joins) for o in ORDERS},
        )
    caps = sum(r["stop"] == "cap" for r in rows)
    if name == "a1":
        return dict(passed=sum(r[A1] for r in rows), caps=caps)
    wins = [r for r in rows if r["bucket"] == "pass"]
    return dict(passed=len(wins), caps=caps, store=sum(r["family"] == "store" for r in wins),
                heldout=sum(r["split"] == "heldout" for r in wins))


def _panels(root, tok, checkpoint, engine=None, replay=None):
    if (engine is None) != (replay in (1, 2)):
        raise ValueError("Choose either CUDA generation or CPU replay")
    build.check(STORE)
    with closing(index.connect(STORE / "store.sqlite")) as db, closing(
        index.connect(STORE / "edited.sqlite")
    ) as edited:
        cases = list(panel.examples(db, edited))
        plans, data = design(cases)
        by_id = {(r["qid"], r["pid"]): r for r in cases}
        files = ("ptc_decode.py", "ptc_decode.cu", "backbone.py", "updates.py", "gdp.cu",
                 "gdp_cuda.py", "qa.py", "ptc/logic_v2.py", "ptc/baseline_scores.py",
                 "ptc/store_scores.py", "ptc/grading.py", "ptc/measure.py")
        stamp = dict(
            name=NAME, adapter=checkpoint, node=digest(sandbox.runtime()), script=digest(__file__),
            baseline=baseline.manifest(STORE), decoder=digest(root / "panels" / NAME / "decoder.json"),
            sources={f: digest(Path(__file__).parent / f) for f in files},
        )
        for name, (plan, batch) in plans.items():
            folder = root / ("confirm" if name == "logic" else "panels") / NAME / name
            print("K4", name, "grade" if replay else "generate", flush=True)
            outputs = _journal(folder, plan, batch, tok, stamp, engine)
            if not replay:
                continue
            if name == "baseline":
                rows = list(_ptc(data[name], outputs, by_id, db, edited))
            else:
                fn = _logic if name == "logic" else _a1
                rows = list(fn(data[name], outputs, plan[0][-1]))
            counts = _counts(name, rows)
            dest = folder / "trials.jsonl"
            _pin(dest, b"".join(map(_bytes, rows)), replay=replay == 2)
            if replay == 2:
                _pin(folder / "summary.json", _bytes(dict(
                    **counts, trials=digest(dest), journal=digest(folder / "journal.json"),
                    replays=2, n=len(rows), costs=measure.costs(plan, outputs),
                )))
            print(name, counts, digest(dest), flush=True)


def main():
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("run", "grade"))
    ap.add_argument("replay", type=int, choices=(1, 2), nargs="?")
    ap.add_argument("--root", type=Path, default=Path("runs/b08"))
    ap.add_argument("--reference-fits", type=Path, help="Include saved B4 fits for text only")
    args = ap.parse_args()
    if (args.action == "grade") != bool(args.replay) or (args.replay and args.reference_fits):
        ap.error("Use run [--reference-fits PATH] or grade {1,2}")
    path = args.root / "fits" / NAME
    ckpt = digest(path / "last.pt")
    tokenizer = DEFAULT / "tokenizer.json"
    if digest(tokenizer) != SPEC["files"]["tokenizer.json"]["sha256"]:
        raise ValueError("Wrong tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    if args.replay:
        _panels(args.root, tok, ckpt, replay=args.replay)
        return

    import torch
    from .backbone import Dory
    from .ptc_decode import CudaGreedy
    from .qa import load_update

    verify(DEFAULT)
    fit = _fit(path)
    print("Masked validation NLL", fit["valid"]["nll"], flush=True)
    model = Dory.from_folder(DEFAULT, "cuda")
    update = load_update(path, fit, model, "cuda")
    engine = CudaGreedy(model, tok, update)
    _pin(args.root / "panels" / NAME / "decoder.json", _bytes(dict(
        model=SPEC["revision"], adapter=ckpt, torch=str(torch.__version__), cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), graph=engine.graph, micro=engine.micro, dtype="bfloat16",
    )))
    _panels(args.root, tok, ckpt, engine=engine)
    _text(args.root, model, update, args.reference_fits)


if __name__ == "__main__":
    main()
