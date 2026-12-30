"""Sprint 07. Immutable requests, one fresh frozen model per job, atomic batches."""

import argparse
import json
from contextlib import closing, contextmanager
from importlib.metadata import version
from pathlib import Path

from ..fetch import SPEC, digest
from ..store import build, index, panel
from . import confirm, decode_panel, external, external_model, greedy, lifted_ablate
from .sandbox import compact

ROOT = Path("runs/lifted-caps-v1")
PRIOR = "b794e53ee500357075e0b1a7b3442e028722b9b89e6aa024bbffe97d91dfb6db"
VERSIONS = {"mlx": "0.32.5", "mlx-lm": "0.32.2", "tokenizers": "0.23.3"}
BASE = ("K1", "K2", "K3", "K4", "Qwen")
ALL = (*BASE, *lifted_ablate.SCHEDULES)
JOBS = {"a2": ALL, "a1": ALL, "a4": ("K2", "K4", "Qwen")}
BATCH = {"a2": 10, "a1": 16, "a4": 10}
THINK_CURVE = (2048, 4096, 8192)
GRAPH_CURVE = (192, 512, 1024)
SHORT = {"forced": 1, "direct_8": 8}
CAPS = {**SHORT, "thinking": THINK_CURVE[-1]}
STACK = {v: "qwen" if v == "Qwen" else "dory2" for v in ALL}
PASSES = {
    "Qwen": 1,
    **{f"K{k}": k for k in range(1, 5)},
    **dict.fromkeys(lifted_ablate.SCHEDULES, 2),
}


def requests(plans, section, variant):
    """Preserve the canonical arm and prompt as the original grader's lookup key."""
    if variant not in JOBS[section]:
        raise ValueError("Unscheduled variant")
    for arm, _, old, strings in plans[section]:
        if variant in lifted_ablate.SCHEDULES and arm not in (
            "logic_ptc_192",
            "knowledge-1",
            "workflow-1",
            "store-1",
        ):
            continue
        cap = CAPS.get(arm, GRAPH_CURVE[-1])
        if old > cap or (arm in SHORT and old != cap):
            raise ValueError("Unexpected old budget")
        for group in greedy.groups(strings, BATCH[section]):
            native = [
                external_model.native(p, STACK[variant], arm == "thinking")
                for p in group
            ]
            yield arm, cap, group, native


@contextmanager
def inputs():
    store = external.STORE
    build.check(store)
    with (
        closing(index.connect(store / "store.sqlite")) as db,
        closing(index.connect(store / "edited.sqlite")) as edited,
    ):
        cases = list(panel.examples(db, edited))
        items, plans = external.original(cases)
        if external.freeze(plans) != PRIOR:
            raise ValueError("Sprint 06 seal changed")
        yield plans, (cases, items, db, edited)


def seal(plans, write=False):
    """Bind native prompts, ordering, batches, caps and conditioning before inference."""
    rendered = {}
    for section, variants in JOBS.items():
        rendered[section] = {}
        for variant in variants:
            batches = list(requests(plans, section, variant))
            if write and variant == "Qwen":
                external_model.verify_template(
                    (p, a == "thinking") for a, _, texts, _ in batches for p in texts
                )
            rendered[section][variant] = {
                "plan": greedy.fingerprint(batches),
                "n": sum(len(g) for _, _, g, _ in batches),
                "passes": PASSES[variant],
            }
    here = Path(__file__).parent
    data = {
        "base": "ecf47a51fc3515632d5200e0a08d388484d1c050",
        "prior": PRIOR,
        "versions": VERSIONS,
        "dory": SPEC["revision"],
        "qwen": external_model.REVISION,
        "rendered": rendered,
        "sources": {
            f.name: digest(f)
            for f in sorted(here.glob("*.py"))
            if not f.name.startswith("lifted")
            or f.name in ("lifted.py", "lifted_ablate.py", "lifted_grade.py")
        },
        "controls": lifted_ablate.SCHEDULES,
        "seed": decode_panel.SEED,
        "curve": {"graph": GRAPH_CURVE, "thinking": THINK_CURVE},
        "repetition": {"tail": 128, "ngram": 4, "threshold": 0.5},
    }
    path = ROOT / "freeze.json"
    if write:
        ROOT.mkdir(parents=True, exist_ok=True)
        if any(ROOT.iterdir()):
            raise FileExistsError(ROOT)
        with path.open("x") as f:
            f.write(compact(data) + "\n")
    if path.read_text() != compact(data) + "\n":
        raise ValueError("Lifted protocol changed")
    return digest(path)


def repetition(tokens):
    """Fraction of overlapping 4-gram occurrences beyond their first in the tail."""
    last = tokens[-128:]
    if len(last) != 128:
        raise ValueError("Expected a full capped tail")
    return 1.0 - len({tuple(last[i : i + 4]) for i in range(125)}) / 125


class LiftedEngine(external_model.Engine):
    def __init__(self, variant):
        super().__init__(STACK[variant])
        self.k = PASSES[variant]
        if variant in lifted_ablate.SCHEDULES:
            lifted_ablate.install(self.net, variant)

    def respond(self, arm, texts, cap):
        if arm != "thinking":
            rows, timing = super().respond(arm, texts, cap)
        else:
            seq = list(map(self.encode, texts))
            rows, timing = self.decode(self.k, seq, cap)
            for row, ids in zip(rows, seq, strict=True):
                row["n_in"] = len(ids)
                # Keep only the public answer. Calculate virtual closure before
                # discarding internal text, even when the answer itself capped.
                row["closure"] = [
                    decode_panel.finish(
                        {
                            "text": self.tok.decode(
                                row["tokens"][:b], skip_special_tokens=False
                            )
                        }
                    )["closed"]
                    for b in THINK_CURVE
                ]
        for i, row in enumerate(rows):
            if row.get("stop") == "cap" and cap >= 128:
                row["tail_repeat"] = repetition(row["tokens"])
            if arm == "thinking":
                rows[i] = decode_panel.finish(row)
        return rows, timing


def journal(plans, stamp, section, variant, engine=None):
    """An interrupted job reuses only complete, request-matched batches."""
    dest = ROOT / section / variant
    plan = list(requests(plans, section, variant))
    manifest = {
        "seal": stamp,
        "section": section,
        "variant": variant,
        "passes": PASSES[variant],
        "plan": greedy.fingerprint(plan),
        "batch": BATCH[section],
        "packages": VERSIONS,
    }
    path = dest / "manifest.json"
    if engine is not None:
        dest.mkdir(parents=True, exist_ok=True)
        external.write_once(path, manifest)
    if json.loads(path.read_text()) != manifest:
        raise ValueError("Wrong job")
    outputs = {}
    checks = []
    for serial, (arm, cap, group, texts) in enumerate(plan, 1):
        request = greedy.fingerprint([manifest, serial, arm, cap, texts])
        file = dest / f"batch-{serial:03d}.json"
        if engine is not None and not file.exists():
            print(section, variant, f"{serial}/{len(plan)}", arm, cap, flush=True)
            rows, timing = engine.respond(arm, texts, cap)
            raw = {
                "request": request,
                "arm": arm,
                "cap": cap,
                "rows": rows,
                "timing": timing,
            }
            external.write_once(file, {**raw, "hash": greedy.fingerprint(raw)})
            print(
                round(timing["wall_s"], 2),
                "seconds",
                timing.get("steps", 1),
                "steps",
                flush=True,
            )
        data = json.loads(file.read_text())
        check = data.pop("hash")
        if (
            check != greedy.fingerprint(data)
            or data["request"] != request
            or (data["arm"], data["cap"]) != (arm, cap)
        ):
            raise ValueError(f"Invalid receipt {file}")
        checks.append(digest(file))
        for prompt, row in zip(group, data["rows"], strict=True):
            if (arm, prompt) in outputs:
                raise ValueError("Duplicate response")
            outputs[arm, prompt] = {
                **row,
                **data["timing"],
                "serial": serial,
                "batch": len(group),
            }
    done = dest / "done.json"
    receipt = {"checks": checks, "manifest": digest(path), "n": len(outputs)}
    if engine is not None:
        external.write_once(done, receipt)
    if json.loads(done.read_text()) != receipt:
        raise ValueError("Incomplete journal")
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "run"))
    ap.add_argument("section", nargs="?", choices=JOBS)
    ap.add_argument("variant", nargs="?", choices=ALL)
    args = ap.parse_args()
    if args.action == "run" and args.variant not in JOBS.get(args.section, ()):
        ap.error("Provide a scheduled panel and model")
    if any(version(p) != v for p, v in VERSIONS.items()):
        raise ValueError("Unexpected MLX stack")
    with inputs() as (plans, _):
        stamp = seal(plans, args.action == "freeze")
        print("Seal", stamp, flush=True)
        if args.action == "run":
            with greedy.exclusive(confirm.LOCK):
                engine = LiftedEngine(args.variant)
                journal(plans, stamp, args.section, args.variant, engine)


if __name__ == "__main__":
    main()
