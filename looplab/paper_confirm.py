"""Serial CUDA confirmation of the locked Sprint 05 logic and page panels.

Run from the project root with Python -X utf8. The controls action is CPU
only. The run action shares the controls, resumes whole generation batches,
and requires a second, model-free execution of every journal before pairing.
"""

import argparse
import hashlib
import json
import locale
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

from .fetch import DEFAULT, SPEC, digest, verify
from .ptc import confirm, confirm_stats, greedy, hateoas, logic_v2, measure, page_panel
from .ptc import logic_v2_scores as scores
from .ptc import sandbox
from .ptc_panels import _bind, _bytes, _check_workers, _manifest, _rows, _save

NAMES = ("frozen", "s0-64000-421", "D-64000-421", "s0-D-64000-421", "s0-D-64000-422")
SEALS = {
    "logic": "447ffd0ab05999b6296da492a51784bdf75553891f6b4709f1c2e4189de15e68",
    "pages": "a9c4f650c15e5fdb11228bb952e9d70f9a5edbac4abb04f26a856e6e167979fc",
}
PAGE_CONTROLS = "3060ff13f24b2d7b910b640ed973906ec28bfe0e821229417d1bbada42908d5b"
PAGE_FIRST = "0040b5734edc7c0dd20cd1351f80478718dead5bd5982d5f5cda6e16a7864828"


def _pin(path, raw, *, replay=False):
    """Compare exact bytes on resume. Write canonical LF on Windows too."""
    if replay or path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Journal drift in {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def _design():
    data = logic_v2.cases()
    logic = [
        (arm, 4, cap, [logic_v2.prompt(x, arm) for x in data])
        for arm, cap in logic_v2.CAPS.items()
    ]
    worlds = page_panel.panel.worlds()
    _, pages = page_panel.schedule(worlds, {key: [] for key in worlds})
    return data, logic, pages


def _seal(folder, data, logic, pages, handles):
    designs = {
        "logic": ([logic_v2.__file__], logic, {
            "batch": logic_v2.BATCH, "panel": greedy.fingerprint(data),
            "protocol": logic_v2.v1.contract(),
        }),
        "pages": ([page_panel.panel.__file__, page_panel.__file__], pages, {
            "batch": page_panel.BATCH, "seeds": page_panel.panel.seeds(), "turns": 2,
            "pack": page_panel.PACK_HASH, "handles": handles,
            "protocol": page_panel.hateoas_v2.contract(),
        }),
    }
    for name, (files, plan, settings) in designs.items():
        raw = _bytes({
            "templates": {Path(f).name: digest(f) for f in files},
            "plan": greedy.fingerprint(plan), "driver": digest(greedy.__file__),
            "model": SPEC["revision"], "settings": settings,
        })
        if hashlib.sha256(raw).hexdigest() != SEALS[name]:
            raise ValueError(f"Mismatch with published {name} seal")
        _pin(folder / name / "freeze.json", raw)
        confirm.seal(folder / name, files, plan, settings)


def _ids(data):
    return {v for r in data for edge in r["dep"] + r["owner"] for v in edge}


def _disjoint(data):
    # The upstream page check also verifies the pack manifest and both splits.
    handles = page_panel.disjoint()
    names = _ids(data)
    seeds = {r["seed"] for r in data}
    if len(names) != 2500 or names & _ids(logic_v2.logic_panel.cases()):
        raise ValueError("Repeated graph identifiers")
    for split in ("train", "valid"):
        for row in _rows(page_panel.PACK / f"{split}.jsonl"):
            if row["seed"] in seeds or (
                row["family"] in ("reach", "join") and names.intersection(row["sources"])
            ):
                raise ValueError("Graph overlap with PTC pack")
    return handles


def controls(folder, data, logic, pages):
    _bind(folder, {"node": digest(sandbox.runtime()), "seals": SEALS})
    _seal(folder, data, logic, pages, _disjoint(data))
    # Serialize Node workers, including the reference and null controls.
    path = folder / "logic" / "controls.json"
    if not path.exists():
        print("Checking logic references and nulls in both orders", flush=True)
        if sum(map(logic_v2.check_case, data)) != 180:
            raise ValueError("Changed graph suffix controls")
    _pin(path, _bytes(dict(seal=SEALS["logic"], suffixes=180, references=160, null=0)))
    path = folder / "pages" / "controls.json"
    if path.exists():
        record = json.loads(path.read_bytes())
    else:
        print("Checking all page references and two-turn nulls", flush=True)
        traces = list(map(page_panel.controls, page_panel.panel.worlds()))
        record = dict(seal=SEALS["pages"], reference=len(traces), null_pass=0,
                      receipts=greedy.fingerprint(traces))
    if (
        record["reference"] != 180 or record["null_pass"] != 0
        or record["seal"] != SEALS["pages"]
        or PAGE_CONTROLS not in (record["receipts"], hashlib.sha256(_bytes(record)).hexdigest())
    ):
        raise ValueError(f"Changed page controls {record}")
    _pin(path, _bytes(record))


def _check_output(tok, prompt, cap, row):
    tokens = row["tokens"]
    if (
        row["stop"] not in ("cap", "eos")
        or not isinstance(tokens, list)
        or any(type(i) is not int or not 0 <= i < 131072 or i in (2, 11) for i in tokens)
        or len(tokens) + int(row["stop"] == "eos") != row["emitted"]
        or row["emitted"] > cap or (row["stop"] == "cap" and row["emitted"] != cap)
        or row["n_in"] != len(tok.encode(prompt, add_special_tokens=False).ids)
        or row["text"] != tok.decode(tokens, skip_special_tokens=False)
    ):
        raise ValueError("Invalid tokens, stop or prompt in generation journal")


def _results(folder, suite, plan, tok, engine):
    stamp = {"seal": SEALS[suite]}
    batch = logic_v2.BATCH if suite == "logic" else page_panel.BATCH
    manifest = folder / "manifest.json"
    if not manifest.exists() and any(folder.glob("batch-*.json")):
        raise ValueError("Orphaned generation batches")
    _pin(manifest, _bytes(_manifest(plan, stamp, batch)), replay=engine is None)
    if folder.name == "turn-1" and digest(manifest) != PAGE_FIRST:
        raise ValueError("Changed page first-turn plan")
    if engine is not None:
        greedy.generate(engine, folder, plan, stamp, batch=batch)
    result = confirm.dispatch("grade", folder, plan, stamp, batch)
    for (_, cap, prompt), row in result.items():
        _check_output(tok, prompt, cap, row)
    return result


def _logic(folder, data, plan, tok, engine):
    results = _results(folder, "logic", plan, tok, engine)
    # The upstream grader writes receipts directly. Stage them before
    # accepting a single byte so a failed VM cannot poison a resumed run.
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        report = scores.grade(data, plan, results, stage)
        # Close the file before raising so Windows can remove a failed stage.
        rows = list(_rows(stage / "trials.jsonl"))
        _check_workers(row[o]["trial"] for row in rows for o in scores.ORDERS)
        for name in ("trials.jsonl", "summary.json", "tables.md"):
            _pin(folder / name, (stage / name).read_bytes(), replay=engine is None)
    return report


def _pages(folder, tok, engine):
    # Keep the original scheduler, including exact prompt reuse and persistent
    # world state. Validate every receipt before the scheduler sees it.
    worlds = page_panel.panel.worlds()
    logs = {key: [] for key in worlds}
    costs = []
    for turn in (1, 2):
        requests, plan = page_panel.schedule(worlds, logs)
        dest = folder / f"turn-{turn}"
        if not requests:
            if dest.exists():
                raise ValueError("Unexpected retry journal")
            break
        results = _results(dest, "pages", plan, tok, engine)
        costs.append(measure.costs(plan, results))
        for key, prompt in requests.items():
            gen = results[4, hateoas.LIMIT, prompt]
            trial = hateoas.execute(worlds[key], key[1], gen)
            _check_workers([trial["outcome"]])
            logs[key].append({**trial, "stop": gen["stop"]})
    rows = [
        dict(family=k[0], seed=k[1], arm=k[2], goal=worlds[k].prompt,
             stage=getattr(worlds[k], "stage", None), turns=turns)
        for k, turns in logs.items()
    ]
    summary = confirm_stats.summarize(rows)
    report = dict(results=summary, costs=costs)
    for name, raw in (
        ("traces.jsonl", b"".join(map(_bytes, rows))),
        ("summary.json", _bytes(report)),
        ("tables.md", confirm_stats.tables(summary).encode()),
    ):
        _pin(folder / name, raw, replay=engine is None)
    return report


def _inventory(root):
    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in root.rglob("*") if p.suffix in (".json", ".jsonl", ".md")
        and p != root / "complete.json"
    }


def _read(root):
    """Read only twice-executed, unchanged journals. Recount the raw scores."""
    _pin(root / "complete.json", _bytes(_inventory(root)), replay=True)
    meta = json.loads((root / "provenance.json").read_bytes())
    if meta["name"] != root.name or (meta["adapter"] is None) != (root.name == "frozen"):
        raise ValueError("Wrong endpoint identity")
    logic = list(_rows(root / "logic" / "trials.jsonl"))
    pages = list(_rows(root / "pages" / "traces.jsonl"))
    if (
        [(r["id"], r["family"], r["hop"]) for r in logic]
        != [(r["id"], r["family"], r["hop"]) for r in logic_v2.cases()]
        or [(r["family"], r["seed"], r["arm"]) for r in pages]
        != list(page_panel.panel.worlds())
    ):
        raise ValueError("Missing, duplicated or reordered cases")
    _check_workers(r[o]["trial"] for r in logic for o in scores.ORDERS)
    _check_workers(t["outcome"] for r in pages for t in r["turns"])
    a = json.loads((root / "logic" / "summary.json").read_bytes())
    b = json.loads((root / "pages" / "summary.json").read_bytes())
    if (
        a["trials"] != digest(root / "logic" / "trials.jsonl")
        or any(a[k] != v for k, v in scores.summarize(logic).items())
        or b["results"] != confirm_stats.summarize(pages)
    ):
        raise ValueError("Published counts disagree with receipts")
    return meta, logic, pages


def _contrast(rows, clusters):
    n, wins, losses, p = confirm.paired(rows, "base", "fit")
    return dict(
        n=n, frozen=sum(r["base"] for r in rows), adapted=sum(r["fit"] for r in rows),
        wins=wins, losses=losses, p=p,
        clusters={
            k: confirm.paired(rows, "base", "fit", key) for k, key in clusters.items()
        },
    )


def _logic_pairs(base, fit):
    def passed(row, mode):
        keys = scores.ORDERS if mode == "both" else (mode,)
        return all(row[k]["bucket"] == "pass" for k in keys)

    clusters = {"family": itemgetter("family"), "family_hop": itemgetter("family", "hop")}
    return {
        mode: [
            dict(family=f, hop=h, **_contrast(part, clusters if f == "all" and not h else {}))
            for f, h, part in logic_v2.v1.group([
                dict(family=a["family"], hop=a["hop"], base=passed(a, mode), fit=passed(b, mode))
                for a, b in zip(base, fit, strict=True)
            ]) if part
        ]
        for mode in scores.SCORES
    }


def _page_pairs(base, fit):
    clusters = {
        "all": {"family": itemgetter("family")},
        "planner": {"goal": itemgetter("goal")},
        "partial": {"stage": itemgetter("stage")},
    }
    tables = []
    for arm in confirm_stats.ARMS:
        for turn, pos in (("first", 0), ("final", -1)):
            rows = [
                dict(family=a["family"], goal=a["goal"], stage=a["stage"],
                     base=a["turns"][pos]["bucket"] == "pass",
                     fit=b["turns"][pos]["bucket"] == "pass")
                for a, b in zip(base, fit, strict=True) if a["arm"] == arm
            ]
            for f in (*confirm_stats.FAMILIES, "all"):
                part = [r for r in rows if f == "all" or r["family"] == f]
                tables.append(dict(arm=arm, turn=turn, family=f,
                                   **_contrast(part, clusters.get(f, {}))))
    return tables


def aggregate(out):
    """Unadjusted exact tests for each adapted endpoint vs the same frozen GPU."""
    ref, logic, pages = _read(out / "frozen")
    pairs = {}
    for name in NAMES[1:]:
        meta, graph, worlds = _read(out / name)
        if meta != {**ref, "name": name, "adapter": meta["adapter"]}:
            raise ValueError("Cannot pair different decoder, source or control versions")
        pairs[name] = dict(logic=_logic_pairs(logic, graph), pages=_page_pairs(pages, worlds))
    _save(out / "paired.json", pairs)
    return pairs


def _endpoint(root, tok, data, plan, engine=None):
    logic = _logic(root / "logic", data, plan, tok, engine)
    pages = _pages(root / "pages", tok, engine)
    if engine is not None:
        print("Replaying both panels on CPU", flush=True)
        _logic(root / "logic", data, plan, tok, None)
        _pages(root / "pages", tok, None)
        _pin(root / "complete.json", _bytes(_inventory(root)))
    _read(root)
    print(root.name, logic["cells"][-1]["correct"],
          {k: v["pass"] for k, v in pages["results"]["counts"]["all"].items()}, flush=True)


def _run(args, names, tok, data, plan):
    import torch
    from . import ptc_eval, qa
    from .backbone import Dory
    from .ptc_decode import CudaGreedy

    verify(args.model)
    model = Dory.from_folder(args.model, "cuda")
    sources = (
        "paper_confirm.py", "ptc_decode.py", "ptc_decode.cu", "ptc_eval.py", "ptc_panels.py",
        "backbone.py", "updates.py", "gdp.cu", "gdp_cuda.py", "qa.py", "pointers.py",
        "ptc/logic_v2_scores.py", "ptc/confirm_stats.py", "ptc/confirm.py",
    )
    for name in names:
        folder = args.out / name
        update = adapter = None
        if name != "frozen":
            fit = args.fits / name
            summary = qa.check_run(fit, False)
            cfg = summary["config"]
            if cfg.get("task") != "ptc-train-v1" or name != f"{cfg['arm']}-{cfg['budget']}-{cfg['seed']}":
                raise ValueError("Wrong PTC checkpoint")
            adapter = digest(fit / "last.pt")
            update = qa.load_update(fit, summary, model, "cuda")
        decoder = CudaGreedy(model, tok, update)
        _bind(folder, dict(
            name=name, adapter=adapter, revision=SPEC["revision"], dtype="bfloat16",
            source={f: digest(Path(__file__).parent / f) for f in sources},
            controls=_inventory(args.out / "controls"),
            torch=str(torch.__version__), cuda=torch.version.cuda, graph=decoder.graph,
            micro=decoder.micro,
        ))
        if (folder / "complete.json").exists():
            _read(folder)
            print("Verified completed", name, flush=True)
            continue
        print("Starting", name, flush=True)
        _save(folder / "audit.json", ptc_eval.audit(decoder))
        _endpoint(folder, tok, data, plan, decoder)
        del decoder, update


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("controls", "run", "replay", "aggregate"))
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/paper-b"))
    p.add_argument("--fits", type=Path, default=Path("runs/ptc04/fits"))
    p.add_argument("--name", choices=NAMES, help="Run or replay just one endpoint")
    args = p.parse_args()
    if args.name and args.action not in ("run", "replay"):
        p.error("--name applies to run or replay")
    if args.action == "aggregate":
        aggregate(args.out)
        return
    if locale.getpreferredencoding(False).lower() not in ("utf-8", "utf8"):
        p.error("Use python -X utf8 for the generation journals")
    data, plan, pages = _design()
    folder = args.out / "controls"
    controls(folder, data, plan, pages)
    if args.action == "controls":
        print("Verified shared CPU controls", flush=True)
        return
    from tokenizers import Tokenizer

    path = args.model / "tokenizer.json"
    if digest(path) != SPEC["files"]["tokenizer.json"]["sha256"]:
        raise ValueError("Wrong tokenizer")
    tok = Tokenizer.from_file(str(path))
    names = (args.name,) if args.name else NAMES
    if args.action == "run":
        _run(args, names, tok, data, plan)
    else:
        for name in names:
            root = args.out / name
            if _read(root)[0]["controls"] != _inventory(folder):
                raise ValueError("Controls differ from original run")
            _endpoint(root, tok, data, plan)
    if not args.name:
        aggregate(args.out)


if __name__ == "__main__":
    main()
