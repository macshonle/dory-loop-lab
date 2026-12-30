"""CPU-only Stage B1 tables from dual K4 grades and paired document losses."""

import argparse
from collections import Counter
import json
import math
from statistics import mean

from . import aim_pairs as stage, ctx_eval, pointers, review_dory_pairs as paired
from .aim_schedule import ROOT, read
from .fetch import SPEC, digest
from .ptc.grading import BUCKETS

B1 = ctx_eval.ROOT
LABELS = {
    "frozen": "Frozen", "teacher": "Teacher", "snapshot": "Snapshot",
    "s0": "S0 KL 1e-4", "s0low": "S0 KL 3e-5", "s0high": "S0 KL 3e-4",
    "ce": "S0 CE", "o": "O KL 3e-6", "ohigh": "O KL 1e-5", "so": "SO KL",
    "anchor": "S0 KL + anchor",
    "S0": "Stage A S0", "J421": "Stage A J421", "O421-3e-6": "Stage A O 3e-6",
    "SO421": "Stage A SO421",
}
ARCHIVED = ("S0", "J421", "O421-3e-6", "SO421")
OPTIONAL = ("s0low", "s0high", "ohigh", "anchor")
BOUNDARIES = ("bare", "bos")
JOIN_BUCKETS = ("owner_right", "owner_wrong", "array", "equals", "syntax", "cap",
                "non_return", "other")


def _array(event):
    """Include rejected object calls with unexpected keys, as in Aim 1."""
    if event["name"] != "__graph_run_rules" or not event["args"]:
        return False
    first = event["args"][0]
    if len(event["args"]) == 1 and isinstance(first, dict):
        first = first.get("start")
    return isinstance(first, list)


def join_bucket(outcome, equals_fault):
    """Split Aim 1 non-returns into caps, observed .equals() faults and remainder."""
    trial = outcome["trial"]
    # Graph.score sets join_call only on a successful, nonempty root owner call.
    if trial.get("score", {}).get("join_call") and trial["ok"]:
        return "owner_right" if outcome["bucket"] == "pass" else "owner_wrong"
    if any(map(_array, trial["events"])):
        return "array"
    if outcome["bucket"] == "extract_or_syntax":
        return "syntax"
    if outcome["stop"] == "cap":
        return "cap"
    if equals_fault:
        return "equals"
    return "other" if trial["ok"] else "non_return"


def taxonomy(rows, flags):
    """Match raw executions to signed-off flags. Keep official and strict scores separate."""
    counts = {order: Counter() for order in stage.ORDERS}
    strict = 0
    for row, flag in zip(rows, flags, strict=True):
        if any(row[k] != flag[k] for k in (*paired.LOGIC_FIELDS, "equals_sites")):
            raise ValueError("Mismatched graph trials")
        success = True
        for order in stage.ORDERS:
            result = row[order]
            fault = row["equals_fault_" + order]
            if (result["bucket"] != flag[order] or result["stop"] != flag["stop"]
                    or fault != flag["equals_fault_" + order]):
                raise ValueError("Changed graph decisions")
            if row["family"] == "join":
                key = join_bucket(result, fault)
                counts[order][key] += 1
                success &= key == "owner_right"
        strict += row["family"] == "join" and success
    if any(c.total() != 40 or c.keys() - set(JOIN_BUCKETS) for c in counts.values()):
        raise ValueError("Incomplete join taxonomy")
    return dict(strict=strict, **{k: {b: c[b] for b in JOIN_BUCKETS} for k, c in counts.items()})


def generation(summary):
    """Count one generation per prompt, including shared Store worlds and order replays."""
    rows = []
    for panel, expected in (("logic", 80), ("ptc", 136), ("a1", 84)):
        group = summary[panel]["costs"]
        if sum(r["generations"] for r in group) != expected or any(r["k"] != 4 for r in group):
            raise ValueError("Incomplete K4 generation panel")
        rows.extend(group)
    costs = {k: sum(r[k] for r in rows) for k in (
        "generations", "input", "output", "caps", "prefill_s", "decode_s", "wall_s")}
    return dict(costs, peak_bytes=max(r["peak_bytes"] for r in rows))


def endpoint(name, path, archive=None):
    summary = read(path / "summary.json")
    adapter = summary["adapter"]
    supplied, text_sha = stage._receipts(path, "k4", summary, adapter)
    flags = stage._checked(path / "flags.json", summary["sha256"]["flags"])
    text = stage._checked(path / "text.json", text_sha)
    stamp = stage._checked(path / "provenance.json", read(path / "done.json")["provenance.json"])
    decoder = stamp["decoder"]
    if any(d["passes"] != 4 or d["revision"] != SPEC["revision"] for d in (stamp, text)):
        raise ValueError("Expected pinned K4 evaluations")
    if text["checkpoint"] != adapter or stamp["adapter"] != adapter:
        raise ValueError("Mismatched text and program checkpoints")
    if stamp["panels"] != ctx_eval.PLANS[name == "teacher"]:
        raise ValueError("Unexpected prompt panel")
    if archive is not None:
        if adapter != archive["checkpoint"] or stamp["archive"] != archive["archive"]:
            raise ValueError("Wrong Stage A checkpoint")
    else:
        ctx_eval._check_endpoint(name, stamp)
        if adapter and digest(B1 / "fits" / name / "last.pt") != adapter:
            raise ValueError("B1 checkpoint changed")

    stats, data = stage.program_data(flags, supplied, summary)
    rows = (json.loads(line) for line in (path / "logic.jsonl").read_bytes().splitlines())
    stats["joins"] = taxonomy(rows, flags["logic"])
    stats["checkpoint"] = adapter
    stats["generation"] = generation(summary)
    data.update(text={k: text[k] for k in BOUNDARIES}, manifest=text["manifest"],
                backend=(decoder["torch"], decoder["cuda"], decoder["micro"], decoder["graph"],
                         stamp["sources"]["ptc_decode.cu"], stamp["sources"]["gdp.cu"]))
    for values in data["text"].values():
        if len(values) != 32 or not all(map(math.isfinite, values)):
            raise ValueError("Expected 32 finite document losses")
    return stats, data


def drift(left, right):
    if left["manifest"] != right["manifest"]:
        raise ValueError("Changed document manifest")
    result = {}
    for k in BOUNDARIES:
        x, y = left["text"][k], right["text"][k]
        delta = pointers.paired_deltas([a - b for a, b in zip(x, y, strict=True)])
        result[k] = dict(nll=mean(x), mean=delta["mean"], ci95=delta["ci95"])
    return result


def contrasts(names, primary, best):
    students = [k for k in names if k not in (*ARCHIVED, "teacher", "frozen")]
    if primary not in names or primary not in ("s0", "s0low", "s0high") or best not in students:
        raise ValueError("Select a completed KL S0 arm and a B1 student")
    yield "teacher", "frozen"
    for k in students:
        yield k, "frozen"
        yield k, "teacher"
    yield "snapshot", primary
    yield primary, "ce"
    if "anchor" in names:
        yield "anchor", primary
    # Keep the validation winner and the highest-scoring execution arms
    # auditable even when the rankings disagree.
    for k in dict.fromkeys((best, *students)):
        yield k, "S0"
        yield k, "J421"
    for k in ("o", "ohigh", "so"):
        if k in names:
            yield k, primary
    yield "o", "O421-3e-6"
    yield "so", "SO421"


def analyze(primary, best):
    archived = read(ROOT / "a3.json")["k4"]["endpoints"]
    stats, data = {}, {}
    for name in LABELS:
        old = name in ARCHIVED
        folder = (ROOT / "eval" / "k4" if old else B1 / "eval") / name
        if name in OPTIONAL and not folder.exists():
            continue
        info, record = endpoint(name, folder, archived[name] if old else None)
        stats[name], data[name] = info, record
        ref = data["frozen"]
        if record["backend"] != ref["backend"]:
            raise ValueError("Changed CUDA environment")
        info["text"] = drift(record, ref)
        info["retained"] = stage.execution.safe({k: v["mean"] for k, v in info["text"].items()},
                                                info["a1"])
    pairs = {}
    for a, b in contrasts(data, primary, best):
        x, y = data[a], data[b]
        result = stage.compare(x, y)
        for k in ("train", "evaluation"):
            result[k] = paired.compare(x["primary"][k], y["primary"][k], "ptc")
        result["text"] = drift(x, y)
        pairs[f"{LABELS[a]} vs {LABELS[b]}"] = result
    return dict(primary=primary, best=best, endpoints=stats, pairs=pairs)


def tables(report):
    rows = {LABELS[n]: r for n, r in report["endpoints"].items()}
    pairs = report["pairs"]
    yield "## Execution and transfer"
    yield ("LOGIC-V2 requires one generated program to pass in both result orders. Strict joins "
           "also require a successful owner call at the root in both orders. Eval combines Held "
           "and Store. Switch requires both Store snapshots of a counterfactual to pass. "
           "A1 supplies the record. Stage A rows use the archived K4 seed 421 grades.")
    yield stage.table("Arm|Normal /80|Reversed /80|Both /80|Reach /40|Join /40|Strict joins /40",
                      ([n, *(r["orders"][o] for o in stage.ORDERS), r["logic"], r["reach"],
                        r["join"], r["joins"]["strict"]] for n, r in rows.items()))
    yield stage.table("Arm|PTC /172|Dev /48|Eval /124|Held /40|Store /84|Switch /20|A1 /84",
                      ([n, *(r[k] for k in ("ptc", "train", "evaluation", "heldout", "store",
                                            "switches", "a1"))] for n, r in rows.items()))
    yield "## Text retention"
    yield ("Δ is NLL in nats per label minus Frozen over the same 32 documents, 512 labels each. "
           "Intervals use 20,000 paired document bootstrap draws with NumPy `default_rng(421)` "
           "and the 2.5th and 97.5th percentiles. The Stage A gate requires both mean changes "
           "≤ +0.05 and A1 ≥ 75/84.")
    yield stage.table("Arm|Bare NLL|Δ bare [95%]|BOS NLL|Δ BOS [95%]|Gate",
                      ([n, *(v for k in BOUNDARIES for v in (
                          f"{r['text'][k]['nll']:.5f}",
                          "—" if n == "Frozen" else stage.interval(r["text"][k]))),
                        "Pass" if r["retained"] else "Fail"] for n, r in rows.items()))
    yield stage._details(
        "Paired differences in NLL between students and controls",
        "The first arm minus the second uses the same paired bootstrap. Negative favors the first.",
        stage.table("Contrast|Δ bare [95%]|Δ BOS [95%]",
                    ([n, *(stage.interval(r["text"][k]) for k in BOUNDARIES)]
                     for n, r in pairs.items() if not n.endswith((" vs Frozen", " vs Teacher")))),
    )
    yield "## Failure analysis"
    yield ("Each join column gives normal / reversed counts for 40 executions per order. "
           "Owner right and wrong require a successful root owner call and normal completion. "
           "Wrong includes null. Array counts array-valued starts to `run_rules`, including "
           "rejected calls. The `.equals()` column counts VM faults at parsed call sites. "
           "Syntax includes extraction failures. Non-return excludes caps and the preceding "
           "failures. Other covers remaining normal completions.")
    yield stage.table("Arm|Owner right|Owner wrong|Array|`.equals()`|Syntax|Cap|Non-return|Other",
                      ([n, *(" / ".join(str(r["joins"][o][k]) for o in stage.ORDERS)
                             for k in JOIN_BUCKETS)] for n, r in rows.items()))
    yield stage._details(
        "Stage A failure buckets by panel and order",
        "Caps also count toward runtime or budget. Schema includes grounding failures. "
        "State includes minefield violations.",
        stage.table("Arm|Panel|Caps|Syntax|Runtime|Schema|State|Wrong|Pass",
                    ([n, panel, counts["caps"], *(counts[k] for k in BUCKETS)]
                     for n, r in rows.items() for panel, counts in r["failure"].items())),
    )
    yield "## Paired program tests"
    yield ("Wins/losses (p) favor the first arm. Item tests use two-sided exact McNemar. "
           "Grouped tests use two-sided exact signs of net wins per group, dropping ties. "
           "All ties give p = 1. LOGIC-V2 uses eight family × hop groups, four per family. "
           "A1 groups by catalog property. PTC uses 12 procedure templates or five splits. "
           "Store shares one template and Switch uses one split. These exploratory tests "
           "have no multiplicity correction.")
    yield stage._details(
        "LOGIC-V2 and A1 by item and group",
        stage.table("Contrast|Both /80|Family × hop|Reach /40|Reach by hop|Join /40|Join by hop|"
                    "A1 /84|A1 property",
                    ([n, *(stage.wl(r[k][unit]) for k in ("logic", "reach", "join", "a1")
                           for unit in ("item", "property" if k == "a1" else "family_hop"))]
                     for n, r in pairs.items())),
    )
    for unit in ("item", "template", "split"):
        yield stage._details(
            f"PTC by {unit}",
            stage.table("Contrast|PTC /172|Dev /48|Eval /124|Held /40|Store /84|Switch /20",
                        ([n, *(stage.wl(r[k][unit]) for k in (
                            "ptc", "train", "evaluation", "heldout", "store", "switches"))]
                         for n, r in pairs.items())),
        )
    yield stage._details(
        "B1 generation costs on the three program panels",
        "Each arm generated 300 scripts across 80 graph prompts, 136 PTC prompts and 84 A1 "
        "prompts. Output counts include emitted EOS. Driver times include padding and batched "
        "decoding after individual sequences stopped. Counts omit that work. Peak is the "
        "PyTorch allocation high-water mark through generation, before text scoring.",
        stage.table("Arm|Input|Output|Caps|Prefill s|Decode s|Total s|Peak MiB",
                    ([LABELS[n], g["input"], g["output"], g["caps"],
                      *(f"{g[k]:.1f}" for k in ("prefill_s", "decode_s", "wall_s")),
                      f"{g['peak_bytes']/2**20:,.0f}"]
                     for n, r in report["endpoints"].items() if n not in ARCHIVED
                     for g in (r["generation"],))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", required=True, choices=("s0", "s0low", "s0high"))
    parser.add_argument("--best", required=True)
    args = parser.parse_args()
    report = analyze(args.primary, args.best)
    markdown = "\n\n".join(tables(report)) + "\n"
    (B1 / "stats.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                   encoding="utf8")
    (B1 / "tables.md").write_text(markdown, encoding="utf8")
    print(len(report["endpoints"]), "endpoints,", len(report["pairs"]), "contrasts")


if __name__ == "__main__":
    main()
