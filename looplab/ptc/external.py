"""Sprint 06 paired frozen inference. Preserve all original prompt/ID joins."""

import argparse
import json
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

from ..fetch import SPEC, digest
from ..store import build, index, panel, probe
from . import (
    baseline,
    confirm,
    confirm_pages,
    decode_panel,
    external_pages,
    greedy,
    logic_v2,
    page_panel,
    store_control,
)
from . import external_model as model
from .sandbox import compact

ROOT = Path("runs/qwen35-4b-v1")
STORE = Path("data/store-v1")
SEALS = {
    "store-control-v1": "9560bba60a0f8d573d275c0ef5013d08c5b34e0a79239b7eb2f6b0c40f7eb1e3",
    "logic-v2": "447ffd0ab05999b6296da492a51784bdf75553891f6b4709f1c2e4189de15e68",
    "pages-confirm-v1": external_pages.SEAL,
    "decode-audit-v1": "046cc7f6483058f1ff4f0032bff581ab7697d02b81442529479b3ac9bf3524be",
}
BASE_HASH = "d03b5d67a110b1e0c5de2193ec4cc7e79999d08473d1de494c68f5651b3be31e"
PROBE_HASH = "213933fd2659aac76f62bfcaa572f079e8484388190764fd116f8b6a35d063b5"


def pinned(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Source archive changed: {path}")
    return json.loads(path.read_text())


def original(cases):
    base, _ = baseline.design(cases)
    _, supplied = store_control.design(cases)
    graphs = logic_v2.cases()
    logic = [
        (arm, 4, cap, [logic_v2.prompt(r, arm) for r in graphs])
        for arm, cap in logic_v2.CAPS.items()
    ]
    pool = confirm_pages.worlds()
    _, pages = page_panel.schedule(pool, {k: [] for k in pool})
    external_pages.verify_panel(pages)
    items = decode_panel.select(cases)
    modes = decode_panel.plans(items)
    source = pinned(Path("runs/ptc-baseline-v1/manifest.json"), BASE_HASH)
    if (
        source["plan"] != greedy.fingerprint(base)
        or digest(probe.__file__) != PROBE_HASH
        or any(source[k] != v for k, v in baseline.manifest(STORE).items())
    ):
        raise ValueError("Baseline plan mismatch")
    for (name, sha), plan in zip(
        SEALS.items(), (supplied, logic, pages, modes), strict=True
    ):
        info = pinned(Path("runs") / name / "freeze.json", sha)
        if info["plan"] != greedy.fingerprint(plan) or info["driver"] != digest(
            greedy.__file__
        ):
            raise ValueError(f"Prompt plan changed: {name}")
    forced = [
        probe.prompt(c, w)
        for c in cases
        for w in ("original", "edited")
        if w == "original" or c["edited"]
    ]
    autonomous = [r for r in base if r[1] == 4 and r[0].endswith("-1")]
    if (len(forced), len(autonomous)) != (84, 3):
        raise ValueError("Wrong panel dimensions")
    # Canonical lookup key is always the Dory thinking-off string. The
    # native wrapper adds the appropriate thinking suffix only at dispatch.
    subset = [
        (mode, 4, decode_panel.THINK_CAP if mode == "thinking" else cap, p)
        for mode in decode_panel.MODES
        for _, _, cap, p in modes["greedy"]
    ]
    return items, {
        "a1": [("forced", 4, 1, forced), *supplied, *autonomous],
        "a2": logic,
        "a3": pages,
        "a4": subset,
    }


def prepare(plan, name):
    return [
        (
            arm,
            model.DEPTH[name],
            cap,
            [model.native(p, name, arm == "thinking") for p in texts],
        )
        for arm, _, cap, texts in plan
    ]


def freeze(plans, write=False):
    """Check the original plan hashes and both native envelopes before the first run."""
    stamp = {
        "original": {**SEALS, "probe": PROBE_HASH, "baseline": BASE_HASH},
        "rendered": {
            m: {k: greedy.fingerprint(prepare(plan, m)) for k, plan in plans.items()}
            for m in model.DEPTH
        },
        "sources": {
            Path(p).name: digest(p)
            for p in (__file__, model.__file__, external_pages.__file__)
        },
        "qwen": {
            "source": model.REPO,
            "revision": model.REVISION,
            "files": model.FILES,
        },
        "dory2": SPEC["revision"],
    }
    path = ROOT / "freeze.json"
    if write:
        ROOT.mkdir(parents=True, exist_ok=True)
        if any(ROOT.iterdir()):
            raise FileExistsError(ROOT)
        if (
            digest(model.QWEN / "chat_template.jinja")
            != model.FILES["chat_template.jinja"]
        ):
            raise ValueError("Wrong template")
        for plan in plans.values():
            model.verify_template(
                (p, a == "thinking") for a, _, _, texts in plan for p in texts
            )
        with path.open("x") as f:
            f.write(compact(stamp) + "\n")
    if path.read_text() != compact(stamp) + "\n":
        raise ValueError("External run contract changed")
    return digest(path)


def write_once(path, data):
    raw = compact(data) + "\n"
    if path.exists():
        if path.read_text() != raw:
            raise ValueError(f"Journal changed: {path.name}")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(raw)
        tmp.replace(path)


def generate(folder, name, plan, engine, seal, batch):
    """Replay complete batches only. Seal realized retry text before generation."""
    native = prepare(plan, name)
    if engine is not None:
        folder.mkdir(parents=True, exist_ok=True)
        if name == "qwen":
            model.verify_template(
                (p, a == "thinking") for a, _, _, texts in plan for p in texts
            )
    config = {
        "model": name,
        "pass_count": model.DEPTH[name],
        "batch": batch,
        "seal": seal,
        "plan": greedy.fingerprint(plan),
        "native": greedy.fingerprint(native),
    }
    manifest = folder / "manifest.json"
    if engine is not None:
        write_once(
            manifest,
            {
                **config,
                "packages": {p: version(p) for p in ("mlx", "mlx-lm", "tokenizers")},
            },
        )
    info = json.loads(manifest.read_text())
    if any(info[k] != v for k, v in config.items()):
        raise ValueError("Journal does not match requested run")
    results = {}
    costs = []
    checks = []
    for arm, _, cap, strings in plan:
        for group in greedy.groups(strings, batch):
            serial = len(checks) + 1
            texts = [model.native(s, name, arm == "thinking") for s in group]
            request = greedy.fingerprint([name, arm, cap, texts, seal])
            file = folder / f"batch-{serial:03d}.json"
            if not file.exists() and engine is not None:
                print(
                    name,
                    folder.parent.name,
                    folder.name,
                    serial,
                    arm,
                    len(texts),
                    cap,
                    flush=True,
                )
                outputs, timing = engine.respond(arm, texts, cap)
                write_once(
                    file, {"request": request, "rows": outputs, "timing": timing}
                )
                print(
                    round(timing["wall_s"], 2),
                    "s",
                    timing.get("steps", 1),
                    "steps",
                    flush=True,
                )
            data = json.loads(file.read_text())
            if data["request"] != request:
                raise ValueError("Batch request drift")
            checks.append(digest(file))
            timing = data["timing"]
            for p, r in zip(group, data["rows"], strict=True):
                if (arm, p) in results:
                    raise ValueError("Duplicate response")
                results[arm, p] = {**r, **timing, "serial": serial, "batch": len(group)}
            costs.append(
                {
                    "arm": arm,
                    "n": len(group),
                    "input": sum(r["n_in"] for r in data["rows"]),
                    "caps": sum(r.get("stop") == "cap" for r in data["rows"]),
                    "emitted": sum(r.get("emitted", 0) for r in data["rows"]),
                    **timing,
                }
            )
    receipt = {"checks": checks, "costs": costs, "manifest": digest(manifest)}
    if engine is not None:
        write_once(folder / "done.json", receipt)
    if json.loads((folder / "done.json").read_text()) != receipt:
        raise ValueError("Completion receipts changed")
    return results


def run(section, name, plan, engine, seal, cases, items, db, edited):
    root = ROOT / name / section
    if section == "a3":

        def turn(number, current):
            return generate(root / f"turn-{number}", name, current, engine, seal, 10)

        external_pages.evaluate(root, turn)
        return
    if section == "a1" and name == "dory2":
        plan = plan[:3]  # K2 one-shot programs already exist.
    outputs = generate(
        root / "journal", name, plan, engine, seal, 16 if section == "a1" else 10
    )
    if engine is not None:
        return
    if section == "a1":
        from .external_store import grade

        forced = {p: row for (a, p), row in outputs.items() if a == "forced"}
        grade(
            root,
            cases,
            db,
            edited,
            {k: r for k, r in outputs.items() if k[0] != "forced"},
            forced,
        )
    elif section == "a2":
        from .external_logic import grade_graph

        grade_graph(root, outputs)
    else:
        from .external_logic import grade_decode

        grade_decode(root, items, outputs, cases, db, edited)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["freeze", "run", "grade"])
    ap.add_argument("--model", choices=model.DEPTH, default="qwen")
    ap.add_argument(
        "--panels",
        nargs="+",
        choices=["a1", "a2", "a3", "a4"],
        default=["a1", "a2", "a3", "a4"],
    )
    args = ap.parse_args()
    build.check(STORE)
    with (
        closing(index.connect(STORE / "store.sqlite")) as db,
        closing(index.connect(STORE / "edited.sqlite")) as edited,
    ):
        cases = list(panel.examples(db, edited))
        items, plans = original(cases)
        seal = freeze(plans, args.action == "freeze")
        print("Seal", seal, flush=True)
        if args.action == "freeze":
            return

        def process(engine):
            for section in args.panels:
                run(
                    section,
                    args.model,
                    plans[section],
                    engine,
                    seal,
                    cases,
                    items,
                    db,
                    edited,
                )

        if args.action == "run":
            with greedy.exclusive(confirm.LOCK):
                engine = model.Engine(args.model)
                parity = engine.check_batch()
                print("Cache check", parity, flush=True)
                if parity["greedy_matches"] != 4:
                    raise ValueError("Check singleton vs batch decisions")
                folder = ROOT / args.model
                folder.mkdir(parents=True, exist_ok=True)
                write_once(folder / "parity.json", parity)
                process(engine)
        else:
            process(None)


if __name__ == "__main__":
    main()
