"""Serial, request-sealed Aim 1 A2 runs. Never write to the Sprint 07 archive."""

import argparse
import json
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

from ..fetch import SPEC, digest
from . import (
    aim_audit,
    aim_budget,
    confirm,
    external,
    greedy,
    lifted,
    logic_panel,
    logic_v2,
)
from .logic_v2_scores import COT, ORDERS, PROGRAM

ROOT = Path("runs/aim1-audit/a2")
BATCH = 5
LIMIT = 1024
PEAK = 12 * 1024**3
VARIANTS = ("K2", "K4", "B2")
ORDERS_IN = ("original", "flipped")
ARMS = ("base", "doc", "example", "both")
DOC = "For logic.run_rules, start is a single root package name (a string). The tool traverses dependencies internally."
DEMO = """Example: Willow→Marsh→Dune. Marsh belongs to Blue and Dune belongs to Red. Starting at Willow, which set owns all reached packages? A. {Blue, Green}  B. {Red, Blue}
Response:
const owners = await logic.run_rules({start:"Willow",relation:"owner"});
for (const key of Object.keys(choices)) {
  const option = choices[key];
  if (option.length === owners.length && option.every(t => owners.includes(t))) return key;
}"""
RETRY = "The program failed with the following error:\n{}\nReturn one corrected executable program only."


def load(f):
    return json.loads(f.read_bytes())


def write(f, obj):
    f.parent.mkdir(exist_ok=True, parents=True)
    external.write_once(f, obj)


def prompt(case, order, arm):
    """Hold choices, graph contents and the actual execution fixture fixed."""
    if order not in ORDERS_IN or arm not in (*ARMS, "written"):
        raise ValueError("Unknown condition")
    if arm not in ("written", "base") and case["family"] != "join":
        raise ValueError("Interventions are confined to joins")
    text = logic_v2.prompt(case, COT if arm == "written" else PROGRAM)
    if order == "flipped":
        for key in ("dep", "owner"):
            facts = case[key]
            if facts:
                old = "\n".join(logic_panel._rows(facts))
                if text.count(old) != 1:
                    raise ValueError("Missing graph table")
                text = text.replace(old, "\n".join(logic_panel._rows(facts[::-1])))
    if arm in ("doc", "both"):
        text = text.replace("\nExample:", f"\n{DOC}\nExample:", 1)
    if arm in ("example", "both"):
        text = text.replace("<|im_end|>", f"\n{DEMO}<|im_end|>", 1)
    return text


def retry(text, answer, normal):
    """Only the normal execution can request a retry, without any correctness signal."""
    trial = normal["trial"]
    err = trial.get("error") or {}
    if (
        trial.get("ok")
        or normal["stop"] == "cap"
        or not err.get("message")
        or err.get("kind")
        in (
            "ParseError",
            "WallTimeout",
            "WorkerFailure",
            "ProtocolError",
            "TimeoutExceeded",
        )
        or err.get("kind", "").endswith("LimitExceeded")
    ):
        return None
    return (
        text
        + answer
        + "<|im_end|>\n<|im_start|>user\n"
        + RETRY.format(err["message"])
        + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def grade(case, arm, row):
    mode = COT if arm == "written" else PROGRAM
    result = {}
    for order in ("normal",) if mode == COT else ORDERS:
        bucket, trial = logic_v2.evaluate(case, mode, row, reverse=order == "reversed")
        err = (trial.get("error") or {}).get("kind")
        if err in ("WallTimeout", "WorkerFailure", "ProtocolError"):
            raise RuntimeError(f"Infrastructure failure {err}")
        result[order] = {"bucket": bucket, "trial": trial, "stop": row["stop"]}
    return result


def freeze(create=False):
    cases = logic_v2.cases()
    if sum(logic_v2.verify_world(r) for r in cases) != 180:
        raise ValueError("Unexpected graph universe")
    archive = {}
    for name in ("K2", "K4"):
        out, rows = aim_audit.archive(aim_audit.ARCHIVE, name)
        archive[name] = greedy.fingerprint([rows, [out[k] for k in sorted(out)]])
    design = {
        "model": SPEC["revision"],
        "archive": archive,
        "versions": lifted.VERSIONS,
        "cases": greedy.fingerprint(cases),
        "order": ORDERS_IN,
        "conditions": ARMS,
        "rendered": {
            order: {
                arm: greedy.fingerprint(
                    [
                        prompt(r, order, arm)
                        for r in cases
                        if r["family"] == "join" or arm in ("base", "written")
                    ]
                )
                for arm in (*ARMS, "written")
            }
            for order in ORDERS_IN
        },
        "driver": digest(__file__),
        "audit": digest(aim_audit.__file__),
        "budget": digest(aim_budget.__file__),
        "schedule": list(map(list, aim_budget.SCHEDULE)),
        "retry": RETRY,
        "batch": BATCH,
        "cap": LIMIT,
        "peak": PEAK,
        "groups": "case order, family, then hop; frozen first attempts, normal runtime errors only",
    }
    path = ROOT / "freeze.json"
    if create:
        write(path, design)
    if greedy.fingerprint(load(path)) != greedy.fingerprint(design):
        raise ValueError("Changed A2 design")
    return digest(path)


def journal(folder, variant, items, seal, runner=None):
    """Request-checked writes. Hash even the realized adaptive prompts before decoding."""
    plan = [[r["id"], s] for r, s in items]
    k = 2 if variant == "K2" else 4
    if variant not in VARIANTS or len({i for i, s in plan}) != len(plan):
        raise ValueError("Invalid A2 plan")
    manifest = {
        "plan": greedy.fingerprint(plan),
        "n": len(plan),
        "variant": variant,
        "k": k,
        "seal": seal,
    }
    f = folder / "manifest.json"
    if runner is not None:
        write(f, manifest)
    if load(f) != manifest:
        raise ValueError("Plan mismatch")
    result = {}
    checks = []
    for j in range(0, len(plan), BATCH):
        part = plan[j : j + BATCH]
        req = greedy.fingerprint([manifest, j, part])
        path = folder / f"batch-{j // BATCH:02}.json"
        if runner is not None and not path.exists():
            import mlx.core as mx

            mx.reset_peak_memory()
            seq = [runner.encode(s) for key, s in part]
            rows, timing = runner.decode(k, seq, LIMIT)
            if timing["peak_bytes"] > PEAK:
                raise MemoryError("MLX exceeded A2 safety threshold")
            for row, s in zip(rows, seq, strict=True):
                row["n_in"] = len(s)
            raw = {"request": req, "rows": rows, "timing": timing}
            write(path, {**raw, "hash": greedy.fingerprint(raw)})
            print(
                "/".join(folder.parts[-3:]),
                j + len(part),
                len(plan),
                round(timing["wall_s"], 2),
                "s",
                round(timing["peak_bytes"] / 2**30, 2),
                "GiB",
                flush=True,
            )
        block = load(path)
        check = block.pop("hash")
        if check != greedy.fingerprint(block) or block["request"] != req:
            raise ValueError("Request or response drift")
        for (key, _), row in zip(part, block["rows"], strict=True):
            if (
                row["stop"] not in ("cap", "eos")
                or row["emitted"] != len(row["tokens"]) + int(row["stop"] == "eos")
                or not 1 <= row["emitted"] <= LIMIT
                or (row["stop"] == "cap" and row["emitted"] != LIMIT)
            ):
                raise ValueError("Stop or count mismatch")
            result[key] = row
        checks.append(digest(path))
    done = {"checks": checks, "manifest": digest(f)}
    if runner is not None:
        write(folder / "done.json", done)
    if done != load(folder / "done.json"):
        raise ValueError("Incomplete A2 journal")
    return result


def evaluate_arm(seal, variant, order, arm, cases, runner):
    folder = ROOT / variant / order / f"{arm}-{cases[0]['family']}"
    if arm == "archived":
        out, ref = aim_audit.archive(aim_audit.ARCHIVE, variant)
        first = {r["id"]: out[PROGRAM, prompt(r, order, "base")] for r in cases}
        original = {r["id"]: r for r in ref}
    else:
        first = journal(
            folder / "first",
            variant,
            [(r, prompt(r, order, arm)) for r in cases],
            seal,
            runner,
        )
    trials = []
    repairs = []
    for case in cases:
        key = case["id"]
        response = first[key]
        obj = grade(case, arm, response)
        if arm == "archived" and any(obj[o] != original[key][o] for o in ORDERS):
            raise ValueError("Archived execution drift")
        record = {"id": key, "hop": case["hop"], "family": case["family"], "first": obj}
        if case["family"] == "join" and variant != "B2" and arm != "written":
            base = prompt(case, order, "base" if arm == "archived" else arm)
            correction = retry(base, response["text"], obj["normal"])
            if correction:
                repairs.append((case, correction))
        trials.append(record)
    if repairs:
        attempt = journal(folder / "retry", variant, repairs, seal, runner)
        for r, case in zip(trials, cases, strict=True):
            if r["id"] in attempt:
                r["retry"] = grade(case, arm, attempt[r["id"]])
    return trials


def run(seal, runner=None):
    cases = logic_v2.cases()
    blocks = {}
    # Native join cells are shared between the factorial and budget controls.
    for phase in ("factorial", "budget"):
        for variant in VARIANTS:
            if phase == "factorial" and variant == "B2":
                continue
            ctx = (
                aim_budget.k4_budget2(runner.net)
                if variant == "B2" and runner is not None
                else nullcontext()
            )
            with ctx:
                for order in ORDERS_IN:
                    if phase == "factorial":
                        plan = [(a, "join") for a in ARMS]
                        if order == "original":
                            plan.append(("archived", "join"))
                    else:
                        plan = [
                            ("base", "reach"),
                            ("written", "reach"),
                            ("written", "join"),
                        ]
                        if variant == "B2":
                            plan.insert(0, ("base", "join"))
                    for arm, family in plan:
                        key = f"{variant}/{order}/{arm}-{family}"
                        subset = [c for c in cases if c["family"] == family]
                        # Distinguish the two families even for identical prompt arms.
                        rows = evaluate_arm(seal, variant, order, arm, subset, runner)
                        path = (
                            ROOT / variant / order / f"{arm}-{family}" / "trials.json"
                        )
                        if runner is not None:
                            write(path, rows)
                        if load(path) != rows:
                            raise ValueError(f"Execution replay drift {key}")
                        blocks[key] = digest(path)
    end = ROOT / "done.json"
    if runner is not None:
        write(end, blocks)
    if load(end) != blocks:
        raise ValueError("Incomplete A2 study")
    print("A2 blocks", len(blocks), digest(end), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "replay"))
    args = cli.parse_args()
    seal = freeze(args.action == "freeze")
    print("A2 seal", seal, flush=True)
    if args.action == "replay":
        run(seal)
    if args.action != "run":
        return
    if any(version(k) != v for k, v in lifted.VERSIONS.items()):
        raise RuntimeError("Unexpected inference stack")
    with greedy.exclusive(confirm.LOCK):
        import mlx.core as mx

        mx.set_memory_limit(PEAK)
        net = greedy.Greedy(confirm.MODEL)
        if net.net.model.embed_tokens.weight.dtype != mx.bfloat16:
            raise ValueError("BF16 only")
        mx.set_cache_limit(96 * 1024**2)
        run(seal, net)


if __name__ == "__main__":
    main()
