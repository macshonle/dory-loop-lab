"""Read-only A2 trace audit and shared strict-owner check for the Aim 1 controls."""

import argparse
import json
from pathlib import Path

from ..fetch import digest
from . import greedy, lifted, lifted_audit, logic_probe, logic_v2, protocol, sandbox
from .grading import classify

ARCHIVE = Path("../dory-loop-lab/runs/lifted-caps-v1")
OUT = Path("runs/aim1-audit/audit")
SEAL = "f5a8061a45e558d4918ab3261eab1cebcee7d0b811d176a39085fec05d2d850b"
TAIL = "K2-as-K4-tail"
VARIANTS = ("K1", "K2", "K3", "K4", TAIL, "Qwen")
BUCKETS = ("owner_correct", "owner_wrong", "array", "syntax", "non_return", "other")
QUERY = "__graph_query_reach"
RULES = "__graph_run_rules"


def _require(test, message):
    if not test:
        raise ValueError(message)


def archive(root, variant):
    """Verify generated text, prompt association and dual replay pins without any write path."""
    root = Path(root)
    variant = TAIL if variant == "Tail" else variant
    _require(variant in lifted.JOBS["a2"], "Unexpected A2 variant")
    folder = root / "a2" / variant
    report = Path(__file__).resolve().parents[2] / "reports/LIFTED-CAPS-V1.md"
    pins = [
        s.strip(" `")
        for line in report.read_text().split("## Dual replay audit")[1].splitlines()
        if line.startswith(f"| A2 | {variant} |")
        for s in line.strip("|").split("|")
    ]
    _require(
        len(pins) == 6
        and pins[4] == digest(folder / "done.json")
        and pins[5] == digest(folder / "trials.jsonl"),
        "Changed A2 journal or trial file",
    )
    _require(digest(root / "freeze.json") == SEAL, "Wrong lifted archive")
    frozen = json.loads((root / "freeze.json").read_bytes())
    for filename, sha in frozen["sources"].items():
        _require(
            digest(Path(__file__).with_name(filename)) == sha,
            f"Changed original driver {filename}",
        )
    trials = lifted_audit.read(folder)
    cases = logic_v2.cases()
    _require([r["id"] for r in trials] == [r["id"] for r in cases], "Pairing drift")
    plans = {
        "a2": [
            (arm, 4, cap, [logic_v2.prompt(r, arm) for r in cases])
            for arm, cap in logic_v2.CAPS.items()
        ]
    }
    plan = list(lifted.requests(plans, "a2", variant))
    job = frozen["rendered"]["a2"][variant]
    manifest = json.loads((folder / "manifest.json").read_bytes())
    _require(
        manifest["seal"] == SEAL
        and manifest["plan"] == greedy.fingerprint(plan) == job["plan"],
        "Changed prompt plan",
    )
    receipts = json.loads((folder / "done.json").read_bytes())
    _require(
        receipts["manifest"] == digest(folder / "manifest.json")
        and len(receipts["checks"]) == len(plan),
        "Incomplete A2 batch list",
    )
    outputs = {}
    for i, (arm, cap, group, native) in enumerate(plan, 1):
        path = folder / f"batch-{i:03d}.json"
        _require(digest(path) == receipts["checks"][i - 1], "Changed batch")
        data = json.loads(path.read_bytes())
        fingerprint = data.pop("hash")
        _require(
            fingerprint == greedy.fingerprint(data)
            and data["request"] == greedy.fingerprint([manifest, i, arm, cap, native])
            and (arm, cap) == (data["arm"], data["cap"]),
            "Changed batch contents",
        )
        for p, r in zip(group, data["rows"], strict=True):
            _require((arm, p) not in outputs, "Duplicate A2 response")
            outputs[arm, p] = {**r, **data["timing"], "serial": i, "batch": len(group)}
    _require(
        len(outputs) == job["n"] == receipts["n"] == int(pins[2])
        and len(trials) == int(pins[3]),
        "Incomplete graph panel",
    )
    return outputs, trials


def arguments(event):
    """Resolve either supported calling convention. Never silently drop extra fields."""
    op = event["name"].removeprefix("__graph_")
    try:
        return sandbox.normalize({"params": logic_probe.PARAMS[op]}, event["args"])
    except (KeyError, ValueError, TypeError):
        return {}


def inspect_join(case, order):
    """Use successful host calls as evidence, irrespective of variable names or syntax."""
    trial = order["trial"]
    owner = reach = array = False
    for e in trial["events"]:
        req = arguments(e)
        if e["name"] == RULES:
            start = req.get("start")
            # Also diagnose rejected requests that carried an array plus unknown keys.
            args = e["args"]
            if len(args) == 1 and isinstance(args[0], dict):
                start = args[0].get("start")
            array |= isinstance(start, list) or bool(args and isinstance(args[0], list))
            owner |= bool(
                e["response"]["ok"]
                and req == {"start": case["start"], "relation": "owner"}
                and e["response"].get("value")
            )
        if e["name"] == QUERY:
            reach |= e["response"]["ok"] and req == {"start": case["start"]}
    passed = order["bucket"] == "pass"
    strict = passed and owner
    returned = trial["ok"]
    if owner and returned:
        bucket = "owner_correct" if strict else "owner_wrong"
    elif array:
        bucket = "array"
    elif order["bucket"] == "extract_or_syntax":
        bucket = "syntax"
    elif not returned or order["stop"] == "cap":
        bucket = "non_return"
    else:
        bucket = "other"
    err = trial.get("error") or {}
    return {
        "pass": passed,
        "strict": strict,
        "owner": owner,
        "bucket": bucket,
        "returned": returned,
        "array": array,
        "reach": reach,
        "error": err.get("message"),
        "kind": err.get("kind"),
    }


class RelaxedReach(logic_v2.World):
    """Only the observed extra object keys become admissible, with no semantic effect."""

    def __init__(self, case, extras, *, reverse):
        super().__init__(case, reverse=reverse)
        if case["family"] != "reach" or not set(extras) <= {
            "depth",
            "limit",
            "relation",
        }:
            raise ValueError("Only audited reachability errors are in scope")
        self.tools = [
            {**t, "params": ["start", *extras]} if t["name"] == QUERY else t
            for t in self.tools
        ]

    def call(self, name, args):
        if name == QUERY:
            args = {"start": args["start"]}
        return super().call(name, args)


def relaxed(case, generation, original, *, reverse):
    """Re-execute the unmodified guest. Fail closed if the one-call pattern changes."""
    trial = original["trial"]
    (e,) = trial["events"]
    (request,) = e["args"]
    extras = sorted(set(request) - {"start"})
    _require(
        original["bucket"] == "schema_or_grounding"
        and e["name"] == QUERY
        and not e["response"]["ok"]
        and trial["error"]["kind"] == "ToolError"
        and request["start"] == case["start"]
        and extras,
        "Unexpected original query",
    )
    script = protocol.extract(generation["text"])
    _require(
        script and generation["stop"] == "eos", "Cannot relax a syntax failure or cap"
    )
    full = (
        logic_probe.NAMESPACE
        + "const choices = "
        + sandbox.compact(case["options"])
        + ";\n"
        + script
    )
    world = RelaxedReach(case, extras, reverse=reverse)
    replay = sandbox.trial(world, full, seed=421, split="heldout")
    (actual,) = replay["events"]
    _require(
        actual["name"] == QUERY and actual["args"] == e["args"],
        "Replay request changed",
    )
    bucket = (
        "runtime_or_budget"
        if world.exhausted
        else classify({**replay, "code": full}, family="logic")
    )
    return {
        "bucket": bucket,
        "trial": replay,
        "stop": generation["stop"],
        "ignored": extras,
    }


def main():
    from . import aim_traces

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    _require(
        not OUT.resolve().is_relative_to(args.archive.resolve()),
        "Output overlaps the archive",
    )
    aim_traces.run(args.archive, OUT)


if __name__ == "__main__":
    main()
