"""Aim 2 Dory program panel. Run greedy inference, then grade twice on CPU.

Archived K4 endpoints retain the original PTC and LOGIC-V2 journals.
Only D422 previously had the supplied-program control. Text comparisons
use the same B3 documents at both boundaries for every depth and arm.
"""

import argparse
from contextlib import closing
import json
from pathlib import Path
from statistics import mean

from . import review_d422 as b4, review_qwen as spacing
from .fetch import DEFAULT, SPEC, digest, verify
from .paper_confirm import _check_output, _pin
from .ptc import baseline, baseline_scores, greedy, logic_v2, measure, protocol, sandbox
from .ptc_panels import _bytes, _check_workers, _manifest
from .qwen_metrics import PTC_ID
from .store import build, index, panel

ARCHIVES = ("frozen", *b4.PRIOR, b4.NAME)
ROOT = Path("runs/aim2")
PTC04, B05, B08 = map(Path, ("runs/ptc04", "runs/b05", "runs/b08"))


def read(path):
    return json.loads(path.read_bytes())


def design(cases, passes):
    if passes not in (1, 4):
        raise ValueError("Expected K1 or K4")
    plans, data = b4.design(cases)
    return {
        name: ([(a, passes, c, s) for a, _, c, s in plan], batch)
        for name, (plan, batch) in plans.items()
    }, data


def checkpoint(path, archive, passes):
    if archive:
        if archive not in ARCHIVES or passes != 4:
            raise ValueError("Only original K4 endpoints can reuse journals")
        expected = None if archive == "frozen" else (
            (B08 if archive == b4.NAME else PTC04) / "fits" / archive / "last.pt"
        )
        if path is not None and (expected is None or path.resolve() != expected.resolve()):
            raise ValueError("Checkpoint conflicts with archived endpoint")
        path = expected
    if path is not None:
        cfg = read(path.with_name("summary.json"))["config"]
        if (cfg["passes"] != passes or cfg["budget"] != 64000
                or cfg["task"] not in ("ptc", "ptc-train-v1")):
            raise ValueError("Expected a depth-matched 64k PTC checkpoint")
    return path


def _archive(name, stamp, plan, cases):
    """Return the complete parent plan for hash checks, but reuse only its K4 programs."""
    archive = stamp["archive"]
    if not archive or (name == "a1" and archive != b4.NAME):
        return None
    if archive == b4.NAME:
        folder = B08 / ("confirm" if name == "logic" else "panels") / archive / name
        manifest = read(folder / "manifest.json")
        journal = folder / "journal.json"
        if (digest(journal) != read(folder / "summary.json")["journal"]
                or any(digest(folder / k) != h for k, h in read(journal).items())):
            raise ValueError("Archived B4 repeat journal changed")
        meta = manifest
    elif name == "baseline":
        folder = PTC04 / "panels" / archive / name
        plan, _ = baseline.design(cases)
        meta = read(folder.parent / "provenance.json")["decoder"]
        if digest(folder / "manifest.json") != read(folder / "summary.json")["manifest"]:
            raise ValueError("Archived baseline manifest changed")
    else:
        folder = B05 / "confirm" / archive / name
        plan = [(a, 4, c, [logic_v2.prompt(g, a) for g in logic_v2.cases()])
                for a, c in logic_v2.CAPS.items()]
        meta = read(folder.parent / "provenance.json")
        files = read(folder.parent / "complete.json")
        if any(digest(folder.parent / k) != h for k, h in files.items()
               if k.startswith("logic/") or k == "provenance.json"):
            raise ValueError("Archived LOGIC-V2 journal changed")
    if (meta["adapter"] != stamp["adapter"]
            or read(folder / "manifest.json")["model"] != SPEC["revision"]
            or digest(folder / "trials.jsonl") != read(folder / "summary.json")["trials"]):
        raise ValueError("Wrong archive, checkpoint or original trials")
    return folder, plan


def _journal(out, name, spec, stamp, cases, tok, engine):
    replay = engine is None
    plan, batch = spec
    folder = out / name
    saved = _archive(name, stamp, plan, cases)
    if saved:
        source, full = saved
    else:
        source, full = folder, plan
        manifest = folder / "manifest.json"
        if not manifest.exists() and any(folder.glob("batch-*.json")):
            raise ValueError("Unbound generation batches")
        _pin(manifest, _bytes(_manifest(plan, stamp, batch)), replay=replay)
        if not replay:
            greedy.generate(engine, folder, plan, stamp, batch=batch)
    all_rows = greedy.read(source, full)
    outputs = {(k, cap, p): all_rows[k, cap, p] for _, k, cap, texts in plan for p in texts}
    for (_, cap, prompt), row in outputs.items():
        _check_output(tok, prompt, cap, row)
    files = [source / "manifest.json", source / "done.json", *source.glob("batch-*.json")]
    if saved:
        files.append(source / "trials.jsonl")
    _pin(folder / "journal.json", _bytes({p.name: digest(p) for p in files}), replay=replay)
    return outputs, source if saved else None


def check_archive(name, saved, rows):
    if saved is None:
        return
    old = [json.loads(line) for line in (saved / "trials.jsonl").read_bytes().splitlines()]
    if name == "baseline":
        old = [r for r in old if (r["k"], r["shot"]) == (4, 0)]
        for row in old:
            row.pop("latency_s", None)
    if name == "logic":
        # Original B4 also scored two text formats. D422 added .equals() diagnostics.
        keys = ("id", "family", "hop", *b4.ORDERS)
        old, rows = ([{k: r[k] for k in keys} for r in side] for side in (old, rows))
    if _bytes(old) != _bytes(rows):
        raise ValueError(f"Archived {name} outcomes changed")


def _ptc(requests, outputs, passes, cases, db, edited):
    by_id = {(r["qid"], r["pid"]): r for r in cases}
    for ident, prompt in requests:
        gen = outputs[passes, protocol.LIMITS[ident["family"]], prompt]
        for args in baseline_scores.instances(ident, by_id, db, edited):
            row = baseline_scores.score(ident, passes, 0, gen, *args)
            _check_workers([row["trial"]])
            del row["latency_s"]
            yield row


def _score(name, outputs, plan, data, cases, db, edited):
    if name == "baseline":
        passes = plan[0][1]
        original = list(_ptc(data, outputs, passes, cases, db, edited))
        repaired = {k: dict(v, text=spacing.patch(v["text"])) for k, v in outputs.items()}
        scripts = sum(outputs[k]["text"] != v["text"] for k, v in repaired.items())
        if len(outputs) != 136:
            raise ValueError("Wrong PTC prompt count")
        # Apply uniformly before grading, independent of original pass status.
        diagnostic = list(_ptc(data, repaired, passes, cases, db, edited))
        counts = dict.fromkeys(("edited_trials", "gained", "lost", "reached", "accepted"), 0)
        counts.update(spacing.audit(original, diagnostic), scripts=scripts,
                      passed=sum(r["bucket"] == "pass" for r in diagnostic))
        return original, diagnostic, counts

    # B4's pure CPU graders use the literal 4 only to look up the generated
    # strings. Keep the actual K in the generation plan and every journal.
    lookup = {(4, cap, p): v for (_, cap, p), v in outputs.items()}
    grader = b4._logic if name == "logic" else b4._a1
    return list(grader(data, lookup, plan[0][-1])), None, None


def flags(name, rows, repaired=None):
    if name == "baseline":
        return [
            {k: a.get(k) for k in PTC_ID} | dict(
                passed=a["bucket"] == "pass", bucket=a["bucket"], stop=a["stop"],
                spacing_passed=b["bucket"] == "pass", spacing_bucket=b["bucket"],
                spacing_edited=a["script_sha256"] != b["script_sha256"],
            )
            for a, b in zip(rows, repaired, strict=True)
        ]
    if name == "a1":
        return [
            {k: r[k] for k in ("qid", "pid", "world", "split", "stop")}
            | dict(passed=r[b4.A1]) for r in rows
        ]
    result = []
    for row in rows:
        item = {k: row[k] for k in ("id", "family", "hop", "equals_sites")}
        for order in b4.ORDERS:
            item[order] = row[order]["bucket"]
            item["equals_fault_" + order] = row["equals_fault_" + order]
            score = row[order]["trial"].get("score", {})
            item["grounded_" + order] = bool(score.get("grounded"))
        item.update(stop=row["normal"]["stop"], passed=all(item[o] == "pass" for o in b4.ORDERS))
        result.append(item)
    return result


def _text(model, edit, passes):
    import torch
    from . import aim_dory, paper_controls, paper_fit, train

    torch.use_deterministic_algorithms(True)
    _, valid, stamp = paper_fit.arrays(Path("data/paper-b-v1"), True)
    result = dict(manifest=stamp, passes=passes, bands={}, revision=SPEC["revision"])
    with torch.no_grad(), aim_dory.mixers(model, edit, fast=True):
        for bos, name in ((False, "bare"), (True, "bos")):
            losses = []
            for row in valid.split(1):
                row = row.to("cuda")
                if edit is not None:
                    edit.reset(bos=bos)
                ids = train.inputs(row, bos)
                logits = model(ids, intervention=edit, passes=passes)[:, int(bos):]
                losses.append(paper_controls.nll(logits, row).cpu())
                del logits
            result["bands"][name] = paper_controls.bands(torch.cat(losses))
            result[name] = result["bands"][name]["all"]
            print(name, "NLL 1-512", mean(result[name]), flush=True)
    return result


def _stamp(passes, archive, adapter, plans):
    files = (
        "aim_dory_eval.py", "review_d422.py", "review_qwen.py", "ptc/greedy.py",
        "ptc/store_scores.py", "ptc/baseline_scores.py", "ptc/logic_v2.py", "ptc/grading.py",
        "ptc/measure.py", "ptc_decode.cu", "gdp.cu", "ptc/logic_probe.py",
    )
    return dict(
        passes=passes, archive=archive, adapter=adapter, revision=SPEC["revision"],
        node=digest(sandbox.runtime()), panels=greedy.fingerprint(plans),
        baseline=baseline.manifest(b4.STORE),
        sources={f: digest(Path(__file__).parent / f) for f in files},
    )


def _run(args, tok, plans, cases):
    import torch
    from . import aim_dory
    from .backbone import Dory
    from .ptc_decode import CudaGreedy

    path = checkpoint(args.updates, args.archive, args.passes)
    verify(DEFAULT)
    model = Dory.from_folder(DEFAULT, "cuda")
    edit = aim_dory.load(model, path)
    engine = CudaGreedy(model, tok, edit)
    stamp = _stamp(args.passes, args.archive, digest(path) if path else None, plans)
    files = ("aim_dory.py", "ptc_decode.py", "backbone.py", "updates.py", "gdp_cuda.py")
    stamp["decoder"] = dict(
        torch=str(torch.__version__), cuda=torch.version.cuda, graph=engine.graph, micro=engine.micro,
        sources={f: digest(Path(__file__).parent / f) for f in files},
    )
    _pin(args.out / "provenance.json", _bytes(stamp))
    for name, spec in plans.items():
        print("K", args.passes, name, flush=True)
        _journal(args.out, name, spec, stamp, cases, tok, engine)
    text = _text(model, edit, args.passes)
    text.update(checkpoint=stamp["adapter"], archive=stamp["archive"])
    _pin(args.out / "text.json", _bytes(text))
    _pin(args.out / "done.json", _bytes(_inventory(args.out, plans)))


def _inventory(out, plans):
    files = [out / "provenance.json", out / "text.json", *(out / n / "journal.json" for n in plans)]
    return {f.relative_to(out).as_posix(): digest(f) for f in files}


def _grade(args, tok, plans, data, cases, db, edited):
    out, second = args.out, args.replay == 2
    _pin(out / "done.json", _bytes(_inventory(out, plans)), replay=True)
    stamp = read(out / "provenance.json")
    current = _stamp(stamp["passes"], stamp["archive"], stamp["adapter"], plans)
    _pin(out / "provenance.json", _bytes(dict(current, decoder=stamp["decoder"])), replay=True)
    summary = dict(passes=stamp["passes"], archive=stamp["archive"], adapter=stamp["adapter"])
    decisions, hashes = {}, {}
    for name, (plan, batch) in plans.items():
        outputs, saved = _journal(out, name, (plan, batch), stamp, cases, tok, None)
        rows, repaired, info = _score(name, outputs, plan, data[name], cases, db, edited)
        check_archive(name, saved, rows)
        key = "ptc" if name == "baseline" else name
        decisions[key] = flags(name, rows, repaired)
        counts = b4._counts(name, rows)
        if name == "logic":
            for metric in ("equals_programs", "equals_sites", "equals_faults"):
                counts[metric] = counts.pop("join_" + metric)
        summary[key] = dict(**counts, n=len(rows), archived=saved is not None,
                            costs=measure.costs(plan, outputs))
        print(key, counts, flush=True)
        if info is not None:
            summary["spacing"] = info
            print("spacing", info, flush=True)
        for label, records in ((key, rows), ("spacing", repaired)):
            if records is None:
                continue
            path = out / f"{label}.jsonl"
            _pin(path, b"".join(map(_bytes, records)), replay=second)
            hashes[label] = digest(path)
    _pin(out / "flags.json", _bytes(decisions), replay=second)
    hashes["flags"] = digest(out / "flags.json")
    hashes["done"] = digest(out / "done.json")
    summary["sha256"] = hashes
    _pin(out / "replay-1.json", _bytes(summary), replay=second)
    if second:
        _pin(out / "summary.json", _bytes(summary))
    print("Verified replay", args.replay, hashes["flags"], flush=True)


def main():
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("run", "grade"))
    ap.add_argument("replay", type=int, choices=(1, 2), nargs="?")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--archive", choices=ARCHIVES)
    ap.add_argument("--passes", type=int, choices=(1, 4))
    ap.add_argument("--updates", type=Path)
    args = ap.parse_args()
    if (args.action == "grade") != bool(args.replay):
        ap.error("Use run or grade {1,2}")
    if not args.out.resolve().is_relative_to(ROOT.resolve()):
        ap.error("Use an endpoint under runs/aim2")
    if args.replay:
        if args.archive or args.passes or args.updates:
            ap.error("Grades use the pinned generation settings")
        passes = read(args.out / "provenance.json")["passes"]
    else:
        passes = args.passes or 4
        args.passes = passes
    path = DEFAULT / "tokenizer.json"
    if digest(path) != SPEC["files"]["tokenizer.json"]["sha256"]:
        raise ValueError("Wrong tokenizer")
    tok = Tokenizer.from_file(str(path))
    build.check(b4.STORE)
    with closing(index.connect(b4.STORE / "store.sqlite")) as db, closing(
        index.connect(b4.STORE / "edited.sqlite")
    ) as edited:
        cases = list(panel.examples(db, edited))
        plans, data = design(cases, passes)
        if args.replay:
            _grade(args, tok, plans, data, cases, db, edited)
        else:
            _run(args, tok, plans, cases)


if __name__ == "__main__":
    main()
