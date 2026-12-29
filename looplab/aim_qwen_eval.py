"""Qwen Stage A retention and B5.4b program replay. Keep diagnostics separate."""

import argparse
from pathlib import Path
from statistics import mean

from . import qwen_eval as ev, qwen_metrics as metrics, review_d422, review_qwen
from .fetch import digest
from .ptc import greedy, protocol, store_scores
from .qwen_fetch import MODEL, REV

PROGRAM = "supplied_program"
GROUPS = ("store-0", "knowledge-0", "workflow-0", "logic", PROGRAM)
ROOT = Path("runs/aim2")
HISTORY = review_qwen.endpoints(Path("runs/b08"))
STEMS = {
    "Frozen": None,
    "D": "b07/D-421",
    "S0": "b07/s0-421-1e-5",
    "Joint421": "b08/s0-D-421-1e-5",
    "Joint422": "b08/s0-D-422-1e-5",
}


def _engine(updates):
    import torch
    from . import aim_qwen

    torch.cuda.set_per_process_memory_fraction(0.84)
    return aim_qwen.engine(MODEL, updates)


def _archived_text(label, adapter, manifest):
    """Recover both 512-label panels for the identical archived checkpoint."""
    stem = STEMS[label]
    if stem:
        paths = [Path(f"runs/{stem}-{k}.json") for k in ("bare", "eot")]
        name = Path(stem).name
    else:
        paths = [Path("runs/b06") / f for f in ("bare.json", "drift.json")]
        name = "frozen"
    bare, eot = map(ev._read, paths)
    if (bare["revision"] != REV or eot["revision"] != REV or eot["eot"] != 248044
            or bare["data"]["long"] != manifest or eot["data"] != manifest
            or any(x["results"][name]["checkpoint"] != adapter for x in (bare, eot))):
        raise ValueError("Archived drift identity mismatch")
    return dict(bare=bare["results"][name]["long"], eot=eot["results"][name]["metrics"])


def text(out, adapter, engine=None, archive=None):
    from . import qwen_train

    manifest = qwen_train.manifest("long")
    if archive:
        bands = _archived_text(archive, adapter, manifest)
    else:
        valid = qwen_train.data("long", 64000)[1]
        bands = {k: qwen_train.validate(engine.net, engine.edit, valid, no_eot_boundary=k == "bare")
                 for k in ("bare", "eot")}
    values = {k: v["all"] for k, v in bands.items()}
    if any(len(v) != 32 for v in values.values()):
        raise ValueError("Expected all 32 validation documents")
    ev._record(out / "text.json", dict(**values, bands=bands, checkpoint=adapter, revision=REV,
                                       manifest=manifest, archive=archive))
    print("NLL 1-512", {k: mean(v) for k, v in values.items()}, flush=True)


def _plan(archive):
    plan = ev.Plan(MODEL, Path("data/store-v1"), 8)
    source = HISTORY[archive] if archive else HISTORY["Frozen"]
    if plan.seal(source.parent, False) != review_qwen.SEAL:
        raise ValueError("B5 program evaluation seal changed")
    if not archive:
        # Keep the B5 batch construction. Only omit the unrelated choice/free-form arms.
        plan.batches = [(g, ps) for g, ps in plan.batches if g in GROUPS]
        if sum(len(ps) for _, ps in plan.batches) != 300:
            raise ValueError("Changed program panel")
    return plan


def _inputs(out, plan, adapter, archive, *, check=False):
    folder = HISTORY[archive] if archive else out / "journal"
    info = ev._read(folder / "provenance.json")
    if info["adapter"] != adapter or info["seal"] != review_qwen.SEAL:
        raise ValueError("Wrong adapter or inference protocol")
    code = [Path(x) for x in (__file__, review_qwen.__file__, review_d422.__file__)]
    ev._record(out / "inputs.json", dict(
        checkpoint=adapter, archive=archive, provenance=digest(folder / "provenance.json"),
        journal=digest(folder / "generated.json"), text=digest(out / "text.json"),
        batch_plan=greedy.fingerprint(plan.batches), code={f.name: digest(f) for f in code},
        archived_trials=digest(folder / "complete.json") if archive else None,
    ), read_only=check)
    return folder


def run(out, updates, archive):
    plan = _plan(archive)
    adapter = digest(updates) if updates else None
    if archive:
        folder = HISTORY[archive]
        ev._verified(plan, folder, review_qwen.SEAL)
        if ev._read(folder / "provenance.json")["adapter"] != adapter:
            raise ValueError("Archive and requested checkpoint differ")
        text(out, adapter, archive=archive)
    else:
        if updates:
            summary = ev._read(updates.with_name("summary.json"))
            if summary["config"]["task"] != "ptc" or summary["targets"] != 64000:
                raise ValueError("Expected a 64k PTC fit")
        engine = _engine(updates)
        folder = out / "journal"
        ev._bind(folder, out.name, review_qwen.SEAL, adapter, engine.provenance)
        ev._journal(plan, folder, engine)
        text(out, adapter, engine)
    _inputs(out, plan, adapter, archive)


def _supplied(plan, results):
    for (case, world), prompt in zip(plan.pairs, plan.keys[PROGRAM], strict=True):
        gen = results[prompt]
        ok, receipt = store_scores.supplied(PROGRAM, gen, case[world + "_text"])
        ev._worker(receipt)
        yield dict(qid=case["qid"], pid=case["pid"], world=world, split=case["split"],
                   passed=ok, trial=receipt, stop=gen["stop"])


def _check_archive(raw, official):
    archived_a1 = [
        dict(qid=r["qid"], pid=r["pid"], world=r["world"], split=r["split"],
             passed=r[PROGRAM], trial=r[PROGRAM + "_trial"], stop=r["stop"][PROGRAM])
        for r in raw["a1"]
    ]
    if official != dict(ptc=raw["ptc"], logic=raw["logic"], a1=archived_a1):
        raise ValueError("Replay differs from B5 official receipts")


def _flags(plan, results, official, spaced):
    flags = dict(ptc=[], a1=[], logic=[])
    for r, s in zip(official["ptc"], spaced, strict=True):
        flags["ptc"].append(dict(
            **{k: r.get(k) for k in metrics.PTC_ID}, passed=r["bucket"] == "pass",
            bucket=r["bucket"], stop=r["stop"], spacing_passed=s["bucket"] == "pass",
            spacing_bucket=s["bucket"], spacing_edited=r["script_sha256"] != s["script_sha256"],
        ))
    for r in official["a1"]:
        flags["a1"].append({k: v for k, v in r.items() if k != "trial"})
    # LOGIC-V2 prepends a namespace and a choices declaration before the program.
    codes = ["\n\n" + (protocol.extract(results[s]["text"]) or "") for s in plan.keys["logic"]]
    for r, sites in zip(official["logic"], review_d422._sites(codes), strict=True):
        row = {k: r[k] for k in ("id", "family", "hop", "stop")}
        row["equals_sites"] = len(sites) if sites is not None else None
        for order in metrics.ORDERS:
            trial = r[order]["trial"]
            row[order] = r[order]["bucket"]
            row["equals_fault_" + order] = review_d422._fault(trial, sites or [])
            row["grounded_" + order] = bool(trial.get("score", {}).get("grounded"))
        row["passed"] = all(row[o] == "pass" for o in metrics.ORDERS)
        flags["logic"].append(row)
    return flags


def _summary(flags, spacing):
    if {k: len(v) for k, v in flags.items()} != dict(ptc=172, logic=80, a1=84):
        raise ValueError("Incomplete program panel")
    counts = {k: dict(n=len(rows), passed=sum(r["passed"] for r in rows),
                      caps=sum(r["stop"] == "cap" for r in rows)) for k, rows in flags.items()}
    joins = [r for r in flags["logic"] if r["family"] == "join"]
    if len(joins) != 40:
        raise ValueError("Expected 40 join worlds")
    counts["logic"].update(
        join=sum(r["passed"] for r in joins), equals_programs=sum(bool(r["equals_sites"]) for r in joins),
        equals_sites=sum(r["equals_sites"] or 0 for r in joins),
        equals_faults={o: sum(r["equals_fault_" + o] for r in joins) for o in metrics.ORDERS},
    )
    counts["spacing"] = dict(dict.fromkeys(("scripts", "edited_trials", "gained", "lost"), 0),
                             **spacing, passed=sum(r["spacing_passed"] for r in flags["ptc"]))
    return counts


def grade(out, replay):
    meta = ev._read(out / "inputs.json")
    archive = meta["archive"]
    plan = _plan(archive)
    folder = _inputs(out, plan, meta["checkpoint"], archive, check=True)
    results, costs = ev._journal(plan, folder)
    original = dict(ptc=list(ev._baseline(plan, results)), logic=list(ev._graphs(plan, results)),
                    a1=list(_supplied(plan, results)))
    if archive:
        _check_archive(ev._verified(plan, folder, review_qwen.SEAL)[1], original)
    repaired = {s: dict(results[s], text=review_qwen.patch(results[s]["text"]))
                for _, s in plan.requests}
    spaced = list(ev._baseline(plan, repaired))
    spacing = review_qwen.audit(original["ptc"], spaced)
    spacing["scripts"] = sum(repaired[s]["text"] != results[s]["text"] for s in repaired)
    flags = _flags(plan, results, original, spaced)
    counts = _summary(flags, spacing)
    path = out / "trials.json"
    ev._record(path, dict(**original, spaced=spaced), read_only=replay == 2)
    ev._record(out / "flags.json", flags, read_only=replay == 2)
    if replay == 2:
        ev._record(out / "summary.json", dict(
            **counts, costs={k: costs[k] for k in GROUPS}, replays=2,
            trials=digest(path), flags=digest(out / "flags.json"), inputs=digest(out / "inputs.json"),
        ))
    print("Replay", replay, counts, digest(path), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("text", "run", "grade"))
    ap.add_argument("replay", nargs="?", type=int, choices=(1, 2))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--updates", type=Path)
    ap.add_argument("--archive", type=Path, help="An existing B5 endpoint journal")
    args = ap.parse_args()
    if ROOT.resolve() not in args.out.resolve().parents:
        ap.error("Choose an endpoint under runs/aim2")
    if (args.action == "grade") != bool(args.replay) or (args.replay and args.updates):
        ap.error("Use run, text, or grade {1,2} without updates when grading")
    archive = None
    if args.archive:
        archive = next((k for k in STEMS if HISTORY[k].resolve() == args.archive.resolve()), None)
        if args.action != "run" or archive is None:
            ap.error("Only run can reuse a known B5 control")
    if args.action == "text":
        text(args.out, digest(args.updates) if args.updates else None, _engine(args.updates))
    elif args.action == "run":
        run(args.out, args.updates, archive)
    else:
        grade(args.out, args.replay)


if __name__ == "__main__":
    main()
