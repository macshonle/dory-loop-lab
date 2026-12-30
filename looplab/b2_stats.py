"""Aggregate the sealed K4 B2 journals. No model calls or rate selection."""

import argparse
import json

from . import aim_pairs as stage, b2_eval, ctx_stats as b1, review_dory_pairs as paired
from .aim_schedule import ROOT, read
from .fetch import digest

B2 = b2_eval.ROOT
A_ARCHIVE = ("D421", "J421")
B1_ARCHIVE = ("frozen", "s0", "snapshot")
O_RATES = ("o", "olow", "ohigh")
CTX_RATES = ("ctx", "ctxlow", "ctxhigh")
OPTIONAL = (*O_RATES[1:], *CTX_RATES[1:])
LABELS = {
    "frozen": "Frozen", "teacher": "O KL 3e-6", "s0": "S0 KL 1e-4",
    "snapshot": "S0 snapshot", "D421": "Stage A D421", "J421": "Stage A J421",
    "ce": "D CE", "o": "O → D 1e-4", "olow": "O → D 3e-5", "ohigh": "O → D 3e-4",
    "ctx": "Ctx → D 1e-4", "ctxlow": "Ctx → D 3e-5", "ctxhigh": "Ctx → D 3e-4",
    "stack": "D + S0 KL", "snapstack": "D + snapshot",
}


def _panel(path, name, checkpoint):
    # B1 called the *in-context* condition 'teacher'. Every B2 endpoint is
    # example-free, including the new replay of the B1 'o' state teacher.
    decoder = read(path / "provenance.json")["decoder"]
    if (decoder["name"] != name or decoder["owner_example"] or not decoder["deterministic"]):
        raise ValueError("Wrong B2 arm or prompt condition")
    expected = dict(archive=None, checkpoint=digest(checkpoint))
    return b1.endpoint("o" if name == "teacher" else name, path, expected)


def endpoint(name):
    if name in A_ARCHIVE:
        archive = read(ROOT / "a3.json")["k4"]["endpoints"][name]
        folder = ROOT / "eval/k4" / name
        info, data = b1.endpoint(name, folder, archive)
    elif name in B1_ARCHIVE:
        folder = b1.B1 / "eval" / name
        info, data = b1.endpoint(name, folder)
    else:
        folder = B2 / "eval" / name
        info, data = _panel(folder, name, b2_eval.checkpoint(name))
    # The B1 reader has already checked all trial digests and both CPU replays.
    data["flags_sha256"] = digest(folder / "flags.json")
    _join_flags(folder, info, data)
    return info, data


def _join_flags(folder, info, data):
    strict, no_fault = {}, {}
    for line in (folder / "logic.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row["family"] != "join":
            continue
        key = tuple(row[f] for f in paired.LOGIC_FIELDS)
        strict[key] = all(b1.join_bucket(row[o], row["equals_fault_" + o]) == "owner_right"
                          for o in stage.ORDERS)
        no_fault[key] = not any(row["equals_fault_" + o] for o in stage.ORDERS)
    if strict.keys() != data["primary"]["join"].keys() or sum(strict.values()) != info["joins"]["strict"]:
        raise ValueError("Mismatched strict join flags")
    data["primary"].update(strict=strict, no_fault=no_fault)
    info["equals"]["fault_either"] = len(no_fault) - sum(no_fault.values())


def parity(name):
    """Require identical decisions and all 64 paired document losses, not just totals."""
    if name not in ("teacher", "ce"):
        raise ValueError("Expected teacher or ce")
    info, data = endpoint(name)
    frozen = b1.endpoint("frozen", b1.B1 / "eval/frozen")[1]
    if name == "teacher":
        source = b1.B1 / "eval/o"
        _, reference = b1.endpoint("o", source)
        expected = (54, 37, 37, 0, 0)
    else:
        source = ROOT / "eval/k4/D421"
        _, reference = endpoint("D421")
        expected = (82, 5, 5, 35, 35)
    if (data["flags_sha256"] != digest(source / "flags.json")
            or data["text"] != reference["text"] or data["manifest"] != reference["manifest"]
            or data["backend"] != reference["backend"] or data["backend"] != frozen["backend"]):
        raise ValueError(f"{name} changed decisions, document losses or backend")
    a, b = (info["equals"]["equals_fault_" + order] for order in stage.ORDERS)
    strict = info["joins"]["strict"]
    if (info["ptc"], info["join"], strict, a, b) != expected:
        raise ValueError(f"{name} missed the reference scores")
    drift = b1.drift(data, frozen)
    return dict(ptc=info["ptc"], join=info["join"], strict=strict, a1=info["a1"],
                equals_normal=a, equals_reversed=b, flags_sha256=data["flags_sha256"],
                documents=32, bare=drift["bare"]["mean"], bos=drift["bos"]["mean"])


def contrasts(names, o, ctx):
    """Compare both selected and same-rate paths. Never select on these outcomes."""
    if o not in O_RATES or ctx not in CTX_RATES or o not in names or ctx not in names:
        raise ValueError("Missing selected O or context fit")
    yield "teacher", "frozen"
    yield "ce", "D421"
    yield "ce", "frozen"
    yield "ce", "teacher"
    for n in names:
        if n not in (*O_RATES, *CTX_RATES, "stack", "snapstack"):
            continue
        for control in ("frozen", "teacher", "ce", "J421"):
            yield n, control
    yield o, ctx
    for left, right in zip(O_RATES, CTX_RATES, strict=True):
        if left in names and right in names and (left, right) != (o, ctx):
            yield left, right
    for stack, state in (("stack", "s0"), ("snapstack", "snapshot")):
        yield stack, o
        yield stack, state
    yield "stack", "snapstack"


def stack_overlap(weights, state, stack):
    """Measure preservation of parent-specific successes on aligned items."""
    result = {}
    for key in ("strict", "ptc", "heldout", "store", "switches"):
        d, s, c = (x["primary"][key] for x in (weights, state, stack))
        if not d.keys() == s.keys() == c.keys():
            raise ValueError("Mismatched stack identities")
        parts = {}
        for label, pair in (("both", (True, True)), ("d", (True, False)),
                            ("state", (False, True)), ("neither", (False, False))):
            outcomes = [v for i, v in c.items() if (d[i], s[i]) == pair]
            parts[label] = dict(n=len(outcomes), passed=sum(outcomes))
        result[key] = parts
    return result


def compare(left, right):
    result = stage.compare(left, right)
    for k in ("train", "evaluation", "strict", "no_fault"):
        kind = "logic" if k in ("strict", "no_fault") else "ptc"
        result[k] = paired.compare(left["primary"][k], right["primary"][k], kind)
    result["text"] = b1.drift(left, right)
    return result


def verify_selection(report):
    """Bind the reported rates and both stacks to the completed selection record."""
    selected = read(B2 / "selection.json")
    arms = report["endpoints"]
    for teacher, names in (("o", O_RATES), ("ctx", CTX_RATES)):
        choice = selected[teacher]
        if (choice["name"] != report["selected"][teacher]
                or choice["candidates"].keys() != arms.keys() & set(names)):
            raise ValueError("Reported rates disagree with B2 selection")
        for n, point in choice["candidates"].items():
            summary = read(B2 / "fits" / n / "summary.json")
            if (point["kl"] != summary["valid"][teacher]
                    or point["rate"] != summary["config"]["rate"]
                    or point["retained"] != arms[n]["retained"]):
                raise ValueError("Changed B2 selection inputs")
    d = report["selected"]["o"]
    for stack, state in (("stack", "s0"), ("snapstack", "snapshot")):
        config = read(B2 / "fits" / stack / "summary.json")["config"]
        expected = dict(d=d, d_sha256=arms[d]["checkpoint"], s0=state,
                        s0_sha256=arms[state]["checkpoint"])
        if config["parents"] != expected or config["steps"]:
            raise ValueError("Wrong stack parent or nonzero training")


def analyze(o, ctx):
    checks = {k: parity(k) for k in ("teacher", "ce")}
    stats, data = {}, {}
    for name in LABELS:
        if name in OPTIONAL and not (B2 / "eval" / name).exists():
            continue
        info, record = endpoint(name)
        stats[name], data[name] = info, record
        frozen = data["frozen"]
        if record["backend"] != frozen["backend"]:
            raise ValueError("Changed K4 backend")
        info["text"] = b1.drift(record, frozen)
        info["retained"] = stage.execution.safe(
            {k: v["mean"] for k, v in info["text"].items()}, info["a1"])
    pairs = {f"{LABELS[a]} vs {LABELS[b]}": compare(data[a], data[b])
             for a, b in contrasts(data, o, ctx)}
    overlap = {k: stack_overlap(data[o], data[s], data[k])
               for k, s in (("stack", "s0"), ("snapstack", "snapshot"))}
    return dict(selected=dict(o=o, ctx=ctx), checks=checks, endpoints=stats,
                pairs=pairs, overlap=overlap)


def tables(report):
    rows = {LABELS[n]: r for n, r in report["endpoints"].items()}
    pairs = report["pairs"]
    o, ctx = (LABELS[report["selected"][k]] for k in ("o", "ctx"))
    yield "## Execution and transfer"
    yield (f"The selected fits are **{o}** and **{ctx}**. Both stacks use the former. "
           "O KL 3e-6 is the fresh state teacher replay. Frozen and the two standalone S0 "
           "rows use B1 records. D421 and J421 use Stage A records. LOGIC-V2 passes require "
           "one program to succeed in both result orders. Strict joins also require a successful "
           "root owner call in both. Eval combines Held and Store. Switch requires both Store "
           "worlds to pass. A1 supplies the record.")
    yield stage.table("Arm|Normal /80|Reversed /80|Both /80|Reach /40|Join /40|Strict joins /40",
                      ([n, *(r["orders"][order] for order in stage.ORDERS),
                        r["logic"], r["reach"], r["join"], r["joins"]["strict"]]
                       for n, r in rows.items()))
    yield stage.table("Arm|PTC /172|Dev /48|Eval /124|Held /40|Store /84|Switch /20|A1 /84",
                      ([n, *(r[k] for k in ("ptc", "train", "evaluation", "heldout", "store",
                                            "switches", "a1"))] for n, r in rows.items()))
    names = dict(strict="Strict joins", ptc="PTC", heldout="Held", store="Store", switches="Switch")
    yield stage._details(
        "Which parent successes survive stacking?",
        "Each cell gives stack passes / items in a disjoint group defined by the two "
        "standalone parents. A dash marks an empty group. The last column identifies "
        "new passes on items that neither parent solved.",
        stage.table("Stack|Panel|Both parents|D alone|S0 alone|Neither",
                    ([LABELS[n], names[k], *(f"{v['passed']}/{v['n']}" if v["n"] else "—"
                                            for v in groups.values())]
                     for n, panels in report["overlap"].items() for k, groups in panels.items())),
    )
    yield "## Text retention"
    yield ("Δ is NLL minus Frozen in nats per label over 32 documents with 512 labels each. "
           "95% intervals resample paired documents with replacement, taking percentiles "
           "2.5 and 97.5 over 20,000 draws with NumPy `default_rng(421)`. The Stage A gate "
           "requires both mean drifts ≤ +0.05 and A1 ≥ 75/84.")
    yield stage.table("Arm|Bare NLL|Δ bare [95%]|BOS NLL|Δ BOS [95%]|Gate",
                      ([n, *(v for k in b1.BOUNDARIES for v in (
                          f"{r['text'][k]['nll']:.5f}",
                          "—" if n == "Frozen" else stage.interval(r["text"][k]))),
                        "Pass" if r["retained"] else "Fail"] for n, r in rows.items()))
    yield stage._details(
        "Paired NLL differences between arms",
        "The first arm minus the second uses the same paired bootstrap. Negative favors the first.",
        stage.table("Contrast|Δ bare [95%]|Δ BOS [95%]",
                    ([n, *(stage.interval(r["text"][k]) for k in b1.BOUNDARIES)]
                     for n, r in pairs.items() if not n.endswith(" vs Frozen"))),
    )
    yield "## Join failure modes"
    yield ("Counts are normal / reversed, each over 40 joins. Owner right and wrong require "
           "a successful root owner call and normal completion. Wrong includes null. Array "
           "counts array-valued starts passed to `run_rules`, including rejected calls. "
           "Syntax includes extraction errors. Non-return covers remaining abnormal exits. "
           "Other covers remaining normal completions.")
    yield stage.table("Arm|Owner right|Owner wrong|Array|`.equals()` fault|Syntax|Cap|Non-return|Other",
                      ([n, *(" / ".join(str(r["joins"][order][k]) for order in stage.ORDERS)
                             for k in b1.JOIN_BUCKETS)] for n, r in rows.items()))
    yield stage.table("Arm|Programs with `.equals()`|Call sites|Fault normal|Fault reversed|"
                      "Fault either order|Unparsed",
                      ([n, *(r["equals"][k] for k in ("programs", "sites", "equals_fault_normal",
                         "equals_fault_reversed", "fault_either", "parse_errors"))]
                       for n, r in rows.items()))
    yield ("A parsed call site can exist without causing a runtime fault. Faults require a VM "
           "error at a parsed `.equals()` call. Unparsed counts include incomplete capped scripts.")
    yield "## Paired tests"
    yield ("Wins/losses (p) favor the first arm. Item tests use two-sided exact McNemar. "
           "Grouped tests use two-sided exact signs of the net change in each group, dropping "
           "ties. All ties give p = 1. LOGIC-V2 has eight family × hop groups, four per family. "
           "A1 groups by property. PTC uses 12 templates or five splits. Store has a single "
           "template and Switch a single split. P-values have no multiplicity correction.")
    yield stage._details(
        "LOGIC-V2 and A1 by item and group",
        stage.table("Contrast|Both /80|Family × hop|Reach /40|Reach by hop|Join /40|Join by hop|"
                    "A1 /84|A1 property",
                    ([n, *(stage.wl(r[k][unit]) for k in ("logic", "reach", "join", "a1")
                           for unit in ("item", "property" if k == "a1" else "family_hop"))]
                     for n, r in pairs.items())),
    )
    yield stage._details(
        "Strict join passes and avoidance of .equals() faults",
        "For fault avoidance, a win means the first arm avoided a fault in both orders "
        "and the second faulted in at least one. A script that failed for another reason "
        "can therefore win on fault avoidance.",
        stage.table("Contrast|Strict /40|Strict by hop|No fault /40|No fault by hop",
                    ([n, *(stage.wl(r[k][unit]) for k in ("strict", "no_fault")
                           for unit in ("item", "family_hop"))] for n, r in pairs.items())),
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
        "B2 generation costs",
        "Each fresh endpoint generated 300 scripts over 80 graph, 136 PTC and 84 A1 prompts. "
        "Outputs include EOS. Batch times include padding. Peak is the PyTorch allocation "
        "high-water mark through generation before text scoring.",
        stage.table("Arm|Input|Output|Caps|Prefill s|Decode s|Total s|Peak MiB",
                    ([LABELS[n], g["input"], g["output"], g["caps"],
                      *(f"{g[k]:.1f}" for k in ("prefill_s", "decode_s", "wall_s")),
                      f"{g['peak_bytes']/2**20:,.0f}"]
                     for n, r in report["endpoints"].items() if n in b2_eval.NAMES
                     for g in (r["generation"],))),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--o", required=True, choices=O_RATES)
    ap.add_argument("--ctx", required=True, choices=CTX_RATES)
    args = ap.parse_args()
    report = analyze(args.o, args.ctx)
    verify_selection(report)
    markdown = "\n\n".join(tables(report)) + "\n"
    (B2 / "stats.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                   encoding="utf8")
    (B2 / "tables.md").write_text(markdown, encoding="utf8")
    print(len(report["endpoints"]), "endpoints,", len(report["pairs"]), "contrasts")


if __name__ == "__main__":
    main()
