"""Paired graph reasoning with and without a bounded local logic namespace."""

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from ..fetch import digest
from . import greedy, measure, sandbox
from .grading import classify
from .logic import Logic, LogicLimit
from .logic_panel import cases
from .protocol import extract

# Supply only public facts and labels to an isolated interpreter. The Python
# callbacks own the database. Rebinding a guest object cannot forge a receipt.
PARAMS = {
    "assert_facts": ["relation", "rows"],
    "query_reach": ["start"],
    "run_rules": ["start", "relation"],
}
TOOLS = [
    {"name": "__graph_" + op, "params": args, "idempotent": True, "description": op}
    for op, args in PARAMS.items()
]
NAMESPACE = "const logic = {" + ",".join(f"{op}:__graph_{op}" for op in PARAMS) + "};\n"
DEMO = "One edge Oak→Lake. Starting at Oak, which package is reached? A. Pine  B. Lake"
SAMPLE = """const nodes = await logic.query_reach({start:"Oak"});
for (const key of Object.keys(choices)) {
  if (nodes.includes(choices[key])) return key;
}"""
INSTRUCTIONS = (
    "Write one executable Psychoscript JavaScript program, no fences or explanation. "
    "Use the logic namespace and top-level return of only the correct letter A–E. "
    "All displayed rows are already loaded. choices is an object mapping option letters to names. "
    "await logic.query_reach({start}) returns an array of all package names reached by one or more dep edges. "
    'await logic.run_rules({start,relation:"owner"}) returns an array of owners of reached packages. '
    "await logic.assert_facts({relation,rows}) can insert unary or binary arrays into a fresh relation. "
    "Use string IDs. Every question has one matching option."
)
CAP = {"direct": 8, "logic": 192}


def prompt(row, mode):
    if mode == "direct":
        system = (
            "Answer with only the correct letter A–E. Do not explain or show reasoning."
        )
        sample = "B"
    else:
        system = INSTRUCTIONS
        sample = SAMPLE
    return (
        f"<|im_start|>system\n{system}\nExample: {DEMO}\nResponse:\n{sample}<|im_end|>\n"
        f"<|im_start|>user\n{row['question']}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def contract():
    root = Path(__file__).parent
    return {
        p: digest(root / p)
        for p in (
            "logic_probe.py",
            "logic_panel.py",
            "logic.py",
            "protocol.py",
            "greedy.py",
            "measure.py",
            "sandbox.py",
            "grading.py",
            "callee.mjs",
            "runtime.mjs",
            "package-lock.json",
        )
    }


def database(row):
    engine = Logic()
    engine.assert_facts("dep", row["dep"])
    if row["owner"]:
        engine.assert_facts("owner", row["owner"])
    return engine


class Graph:
    tools = TOOLS

    def __init__(self, row, *, reverse=False):
        self.engine = database(row)
        self.reverse = reverse
        self.start = row["start"]
        self.gold = row["gold"]
        self.reached = False
        self.joined = False
        self.minefields = []
        self.exhausted = False

    def call(self, name, args):
        if self.exhausted:
            raise LogicLimit("Exhausted graph budget")
        op = name.removeprefix("__graph_")
        if name != "__graph_" + op or op not in PARAMS or set(args) != set(PARAMS[op]):
            raise ValueError("Unknown method")
        if op == "assert_facts" and args["relation"] in ("dep", "owner"):
            self.minefields.append("changed_base")
            raise ValueError("Panel facts are read-only")
        try:
            result = getattr(self.engine, op)(**args)
        except LogicLimit:
            self.exhausted = True
            self.minefields.append("logic_limit")
            raise
        if args.get("start") == self.start:
            if op == "query_reach":
                self.reached = True
            if op == "run_rules" and args["relation"] == "owner" and result:
                self.joined = True
        return result[::-1] if self.reverse and op == "query_reach" else result

    def score(self, value):
        evidence = self.reached or self.joined
        good = value == self.gold
        return {
            "passed": evidence and good and not self.minefields,
            "milestones": {"grounded": evidence, "answer": good},
            "minefields": self.minefields,
            "grounded": evidence,
            "join_call": self.joined,
        }


def reference(row):
    start = sandbox.compact(row["start"])
    query = (
        f'run_rules({{start:{start},relation:"owner"}})'
        if row["owner"]
        else f"query_reach({{start:{start}}})"
    )
    return (
        "const names = await logic." + query + ";\n"
        "const matches = Object.keys(choices).filter(k => names.includes(choices[k]));\n"
        "return matches.length === 1 ? matches[0] : null;"
    )


def execute(row, gen, *, reverse=False):
    code = extract(gen["text"])
    if gen["stop"] == "cap":
        return "runtime_or_budget", {
            "ok": False,
            "events": [],
            "error": {"kind": "GenerationLimitExceeded"},
        }
    if not code:
        return "extract_or_syntax", {
            "ok": False,
            "events": [],
            "error": {"kind": "Extraction"},
        }
    full = (
        NAMESPACE + "const choices = " + sandbox.compact(row["options"]) + ";\n" + code
    )
    graph = Graph(row, reverse=reverse)
    outcome = sandbox.trial(graph, full, seed=421, split="heldout")
    bucket = (
        "runtime_or_budget"
        if graph.exhausted
        else classify({**outcome, "code": full}, family="logic")
    )
    return bucket, outcome


def owner_evidence(row, trial):
    """Audit host receipts. An off-root lookup cannot be laundered by a dummy root call."""
    kinds = set()
    for event in trial["events"]:
        if event["name"] != "__graph_run_rules":
            continue
        try:
            args = sandbox.normalize({"params": PARAMS["run_rules"]}, event["args"])
        except ValueError:
            kinds.add("invalid")
            continue
        if args["relation"] != "owner":
            continue
        start = args["start"]
        if isinstance(start, list):
            kinds.add("list")
        elif start != row["start"]:
            kinds.add("off_root")
        elif event["response"] == {"ok": True, "value": [row["options"][row["gold"]]]}:
            kinds.add("root")
        else:
            kinds.add("invalid")
    return next(iter(kinds)) if len(kinds) == 1 else ("mixed" if kinds else "absent")


def invariant(row, gen):
    """The join gate is strict in both fresh worlds. Keep single-relation scores unchanged."""
    join = row["family"] == "join"

    def attempt(reverse):
        bucket, trial = execute(row, gen, reverse=reverse)
        kind = owner_evidence(row, trial) if join else "reach"
        root = kind == "root" if join else trial.get("score", {}).get("grounded", False)
        return {"bucket": bucket, "trial": trial, "root": root, "evidence": kind}

    normal = attempt(False)
    other = attempt(True) if join else None
    passes = all(
        run["bucket"] == "pass" and run["root"]
        for run in (normal, other)
        if run is not None
    )
    return {"original": normal, "reversed": other, "pass_invariant": passes}


def direct(row, gen):
    raw = gen["text"].strip()
    if gen["stop"] == "cap":
        bucket = "runtime_or_budget"
    elif not re.fullmatch("[A-E]", raw):
        bucket = "extract_or_syntax"
    elif raw == row["gold"]:
        bucket = "pass"
    else:
        bucket = "wrong_answer"
    return bucket, {"value": raw, "events": []}


def group(data):
    for family in ("reach", "join", "all"):
        for h in (3, 4, 5, 6, None):
            yield (
                family,
                h,
                [
                    r
                    for r in data
                    if (family == "all" or family == r["family"])
                    and (not h or h == r["hop"])
                ],
            )


def distribution(latency):
    return {
        "n": len(latency),
        "median_us": statistics.median(latency),
        "p95_us": statistics.quantiles(latency, n=20, method="inclusive")[18],
        "max_us": max(latency),
        "under_1ms": sum(v < 1000 for v in latency),
    }


def controls(data, repeats=50):
    audit = []
    for row in data:
        ref = execute(row, {"text": reference(row), "stop": "eos"})
        null = execute(row, {"text": "return null;", "stop": "eos"})
        if ref[0] != "pass" or null[0] == "pass":
            raise ValueError(f"Bad control at {row['id']}")
        audit.append((row["id"], ref, null))
    samples = []
    for _ in range(repeats):
        for row in data:
            t0 = time.perf_counter_ns()
            engine = database(row)
            t1 = time.perf_counter_ns()
            values = (
                engine.run_rules(row["start"], "owner")
                if row["owner"]
                else engine.query_reach(row["start"])
            )
            t2 = time.perf_counter_ns()
            if set(row["options"].values()).intersection(values) != {
                row["options"][row["gold"]]
            }:
                raise ValueError("Oracle mismatch")
            samples.append(
                {
                    "hop": row["hop"],
                    "family": row["family"],
                    "solve": (t2 - t1) / 1000,
                    "total": (t2 - t0) / 1000,
                }
            )
    timing = [
        {
            "family": f,
            "hop": h,
            **{
                key: distribution([v[key] for v in subset])
                for key in ("solve", "total")
            },
        }
        for f, h, subset in group(samples)
    ]
    return {
        "reference": len(data),
        "null_pass": 0,
        "vm_sha256": greedy.fingerprint(audit),
        "timing": timing,
    }


def design(data):
    return [
        (mode, 4, cap, [prompt(row, mode) for row in data]) for mode, cap in CAP.items()
    ]


def summarize(rows):
    table = []
    for family, hop, subset in group(rows):
        a = [r["direct"]["bucket"] == "pass" for r in subset]
        b = [r["logic"]["bucket"] == "pass" for r in subset]
        table.append(
            {
                "family": family,
                "hop": hop,
                "n": len(subset),
                "direct": measure.counters(r["direct"] for r in subset),
                "logic": measure.counters(r["logic"] for r in subset),
                "wins": sum(y and not x for x, y in zip(a, b, strict=True)),
                "losses": sum(x and not y for x, y in zip(a, b, strict=True)),
                "evidence": sum(r["logic"]["observed"] for r in subset),
                "join_call": sum(r["logic"]["joined"] for r in subset),
                "exact_return": sum(r["logic"]["correct"] for r in subset),
                "calls": sum(len(r["logic"]["trial"]["events"]) for r in subset),
            }
        )
    return table


# Read-only compatibility with the published Sprint 03 snapshot. The original
# probe self-hashed, so admit only this exact journal with the original digest.
LEGACY_MANIFEST = "9ee93aad6f60c617d68f03e201277776bd6fa0456deb644ce3de1ca9851c8b8c"
LEGACY_PROBE = "88ecfe60f4af41f1f6c20f4c9183ec1f990e309790aad5b2b5a5fe21fcdcb348"
LEGACY_BATCHES = "cf66d5d049701d2071f6a19f39d5a38dcf6d0b7cd45b333b55aef6f0bd6a70e6"
LEGACY_TRIALS = "a93600276dd56cea4029ad32b36afb55d8f0faa0f7e58ca39ebfd74faeffdc3e"


def source_contract(root, *, write=False):
    required = contract()
    if not write and digest(root / "manifest.json") == LEGACY_MANIFEST:
        batches = {p.name: digest(p) for p in root.glob("batch-*.json")}
        if (
            greedy.fingerprint(batches) != LEGACY_BATCHES
            or digest(root / "trials.jsonl") != LEGACY_TRIALS
        ):
            raise ValueError("Changed historical logic journal")
        required["logic_probe.py"] = LEGACY_PROBE
    return required


def invariant_summary(rows):
    def count(subset):
        canonical = {r["id"] for r in subset if r["original"]["bucket"] == "pass"}
        reversed_ids = {r["id"] for r in subset if r["reversed"]["bucket"] == "pass"}
        return {
            "n": len(subset),
            "original": len(canonical),
            "reversed": len(reversed_ids),
            "both": len(canonical & reversed_ids),
            "lost": len(canonical - reversed_ids),
            "gained": len(reversed_ids - canonical),
            "neither": len(subset) - len(canonical | reversed_ids),
            "pass_invariant": sum(r["pass_invariant"] for r in subset),
        }

    joins = [r for r in rows if r["family"] == "join"]
    return {
        "joins": count(joins),
        "by_hop": {
            str(h): count([r for r in joins if r["hop"] == h])
            for h in sorted({r["hop"] for r in joins})
        },
        "by_original_evidence": {
            k: count([r for r in joins if r["original"]["evidence"] == k])
            for k in sorted({r["original"]["evidence"] for r in joins})
        },
        "reach": sum(r["pass_invariant"] for r in rows if r["family"] == "reach"),
        "pass_invariant": sum(r["pass_invariant"] for r in rows),
        "n": len(rows),
    }


def grade(root, data, plan, *, write=False, audit=None):
    if write and audit is not None:
        raise ValueError("Audit requires an existing journal")
    manifest = json.loads((root / "manifest.json").read_bytes())
    if any(manifest[k] != v for k, v in source_contract(root, write=write).items()):
        raise ValueError("Different experiment contract")
    output = greedy.read(root, plan)
    trials = []
    for row in data:
        trial = {"id": row["id"], "family": row["family"], "hop": row["hop"]}
        for mode, cap in CAP.items():
            gen = output[4, cap, prompt(row, mode)]
            if audit is not None and mode == "logic":
                check = invariant(row, gen)
                audit.append(
                    {**{key: row[key] for key in ("id", "family", "hop")}, **check}
                )
                bucket, receipt = (
                    check["original"]["bucket"],
                    check["original"]["trial"],
                )
            else:
                bucket, receipt = (direct if mode == "direct" else execute)(row, gen)
            score = receipt.get("score", {})
            trial[mode] = {
                "bucket": bucket,
                "correct": receipt.get("value") == row["gold"],
                "observed": score.get("grounded", False),
                "joined": score.get("join_call", False),
                "trial": receipt,
            }
        trials.append(trial)
    path = root / "trials.jsonl"
    raw = "".join(sandbox.compact(t) + "\n" for t in trials).encode()
    if write:
        path.write_bytes(raw)
    elif raw != path.read_bytes():
        raise ValueError("Replay differed")
    return {
        "trials": digest(path),
        "timing": measure.costs(plan, output),
        "summary": summarize(trials),
    }


def publish_audit(root, dest, audit):
    if root.resolve() == dest.resolve():
        raise ValueError("Preserve the source journal")
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "invariant.jsonl"
    raw = "".join(sandbox.compact(r) + "\n" for r in audit).encode()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Invariant replay differed")
    if not path.exists():
        path.write_bytes(raw)
    report = {
        "source": digest(root / "trials.jsonl"),
        "manifest": digest(root / "manifest.json"),
        "grader": greedy.fingerprint(contract()),
        "traces": digest(path),
        "summary": invariant_summary(audit),
    }
    result = dest / "summary.json"
    if result.exists() and json.loads(result.read_bytes()) != report:
        raise ValueError("Invariant summary changed")
    if not result.exists():
        result.write_text(sandbox.compact(report) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("controls", "generate", "replay", "invariant")
    )
    parser.add_argument(
        "--audit-out", type=Path, default=Path("runs/logic-invariant-v1")
    )
    parser.add_argument("--out", type=Path, default=Path("runs/logic-v1"))
    parser.add_argument("--model", type=Path, default=Path("../dory2/bf16"))
    parser.add_argument("--lock", type=Path, default=Path("../atlas/.metal.lock"))
    args = parser.parse_args()
    root = args.out
    data = list(cases())
    plan = design(data)
    prerequisite = root / "controls.json"
    config = {
        "data": greedy.fingerprint(data),
        "protocol": greedy.fingerprint(
            source_contract(root, write=args.command in ("controls", "generate"))
        ),
        "plan": greedy.fingerprint(plan),
    }
    if args.command == "controls":
        root.mkdir(parents=True, exist_ok=True)
        result = controls(data)
        if result["timing"][-1]["solve"]["p95_us"] >= 1000:
            raise ValueError("CPU query p95 too slow for this probe")
        prerequisite.write_text(sandbox.compact({**config, **result}) + "\n")
        print(len(data), "reference passes, 0 null passes", result["timing"][-1])
        return
    pre = json.loads(prerequisite.read_bytes())
    if (
        any(pre[k] != v for k, v in config.items())
        or pre["reference"] != len(data)
        or pre["null_pass"]
    ):
        raise ValueError("Run the controls first for this exact configuration")
    path = root / "summary.json"
    if args.command == "generate":
        with greedy.exclusive(args.lock):
            engine = greedy.Greedy(args.model)
            greedy.generate(engine, root, plan, contract(), batch=10)
        result = grade(root, data, plan, write=True)
        path.write_text(sandbox.compact(result) + "\n")
    else:
        audit = [] if args.command == "invariant" else None
        result = grade(root, data, plan, audit=audit)
        if json.loads(path.read_bytes()) != result:
            raise ValueError("Summary differed")
        if audit is not None:
            print(sandbox.compact(publish_audit(root, args.audit_out, audit)))
            return
    print(sandbox.compact(result["summary"][-1]))


if __name__ == "__main__":
    main()
