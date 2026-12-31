"""Stage B3 joint fits and their inference-only ablations. CPU-only paired analysis."""

import json
import math

from . import aim_pairs as stage, b2_stats as b2, ctx_stats as b1, pointers
from .aim_schedule import ROOT, read
from .ptc.grading import BUCKETS

B3 = ROOT / "b3"
CONTROLS = ("frozen", "o", "s0", "b2o", "stack", "J421", "OD421", "ctx")
HALVES = {"od": ("od_state", "od_d"), "j": ("j_state", "j_d")}
LABELS = {
    "frozen": "Frozen", "o": "O KL 3e-6", "s0": "S0 KL 1e-4",
    "b2o": "O → D 1e-4", "stack": "D + S0 KL", "ctx": "Ctx → D 1e-4",
    "J421": "Stage A J421", "OD421": "Stage A OD421",
    "od": "OD_KL", "odlow": "OD_KL (lower D)", "odhigh": "OD_KL (higher O)",
    "j": "J_KL", "jlow": "J_KL (lower both)", "jhigh": "J_KL (higher D)",
    "od_state": "O from OD_KL", "od_d": "D from OD_KL",
    "j_state": "S0 from J_KL", "j_d": "D from J_KL",
}


def endpoint(name):
    """The archived B1 offset and B2 student have the same on-disk name."""
    if name in ("b2o", "stack", "ctx"):
        return b2.endpoint("o" if name == "b2o" else name)
    if name in ("J421", "OD421"):
        folder = ROOT / "eval/k4" / name
        archive = read(ROOT / "a3.json")["k4"]["endpoints"][name]
        info, record = b1.endpoint(name, folder, archive)
    elif name in ("frozen", "o", "s0"):
        folder = b1.B1 / "eval" / name
        info, record = b1.endpoint(name, folder)
    else:
        from . import b3_eval

        folder = B3 / "eval" / name
        stamp = read(folder / "provenance.json")
        b3_eval.verify(name, stamp)
        info, record = b2._panel(folder, name, b3_eval.checkpoint(name))
        info.update({k: stamp["decoder"][k] for k in ("component", "parent", "fingerprint")})
    b2._join_flags(folder, info, record)
    return info, record


def contrasts(selection):
    """Include every tested rate, and compare the selected fits with their own halves."""
    for family, (state, d) in HALVES.items():
        choice = selection[family]
        for name in choice["candidates"]:
            for control in CONTROLS:
                yield name, control
            if name != family:
                yield name, family
        yield choice["name"], state
        yield choice["name"], d
        yield state, d
        yield state, "o" if family == "od" else "s0"
        yield d, "ctx"
    yield selection["od"]["name"], selection["j"]["name"]
    yield "od_d", "j_d"


def verify_selection(selection, endpoints):
    """Reconcile the selection ledger with dual grades, paired losses and fit receipts."""
    from .b3_stage import select

    for family, halves in HALVES.items():
        choice = selection[family]
        candidates = choice["candidates"]
        if select(family, candidates) != choice:
            raise ValueError("Reported B3 choice differs from the selection rule")
        for name, item in candidates.items():
            result = endpoints[name]
            summary = read(B3 / "fits" / name / "summary.json")
            if (item["kl"] != summary["valid"]["kl"]
                    or item["rates"] != summary["config"]["rates"]
                    or item["a1"] != result["a1"] or item["retained"] != result["retained"]
                    or any(not math.isclose(item["drift"][k], result["text"][k]["mean"],
                                            rel_tol=0, abs_tol=1e-12) for k in b1.BOUNDARIES)):
                raise ValueError("Changed B3 selection inputs")
        winner = choice["name"]
        for half in halves:
            result = endpoints[half]
            if result["parent"] != winner or result["checkpoint"] != endpoints[winner]["checkpoint"]:
                raise ValueError("Ablation from the wrong joint fit")


def interaction(joint, state, d, frozen):
    """Difference of paired differences on the additive NLL scale."""
    records = (joint, state, d, frozen)
    if any(x["manifest"] != frozen["manifest"] for x in records):
        raise ValueError("Changed document manifest")
    result = {}
    for mode in b1.BOUNDARIES:
        rows = zip(*(x["text"][mode] for x in records), strict=True)
        effect = pointers.paired_deltas([(both - s) - (w - base) for both, s, w, base in rows])
        result[mode] = dict(mean=effect["mean"], ci95=effect["ci95"])
    return result


def validation(endpoints):
    """Bind each calibration result to the same cache and adapter used for grading."""
    from . import b3_eval, b3_fit

    values = {}
    for group, names in (("controls", CONTROLS), ("halves", b3_eval.HALVES)):
        receipt = read(B3 / f"{group}.json")
        if receipt["cache"] != b3_fit.CACHE or set(receipt["arms"]) != set(names):
            raise ValueError("Wrong B3 validation cache or arms")
        for name, row in receipt["arms"].items():
            endpoint = endpoints[name]
            fields = ("checkpoint", "component", "fingerprint") if group == "halves" else ("checkpoint",)
            if any(row[k] != endpoint[k] for k in fields):
                raise ValueError("Validation and execution adapters disagree")
            values[name] = row["valid"]
    for name in endpoints.keys() & b3_fit.FITS.keys():
        summary = read(B3 / "fits" / name / "summary.json")
        b3_fit.check(summary, name)
        values[name] = summary["valid"]
    if set(values) != set(endpoints) or values["frozen"]["kl"] != b3_fit.FROZEN_KL:
        raise ValueError("Wrong validation baseline or missing endpoint")
    for v in values.values():
        if ((v["rows"], v["targets"]) != (78, 7068)
                or not all(0 <= v[k] < math.inf for k in ("kl", "ce"))
                or not all(0 <= v["calibration"][k] <= 1 for k in ("accuracy", "confidence", "ece"))):
            raise ValueError("Invalid masked validation metrics")
    return {n: values[n] for n in endpoints}


def calibration_table(values):
    from .b3_fit import CACHE

    def percentages(cal):
        return [f"{100 * cal[k]:.3f}" for k in ("accuracy", "confidence", "ece")]

    source = read(ROOT / "b2/fits/ctx/summary.json")
    valid = source["valid"]
    if source["config"]["cache"] != CACHE or (valid["rows"], valid["targets"]) != (78, 7068):
        raise ValueError("Wrong context teacher calibration panel")
    teacher = valid["calibration"]["ctx"]
    rows = [["Context teacher", "0", "0%", "—", *percentages(teacher)]]
    for name, v in values.items():
        left = v["kl"] / values["frozen"]["kl"]
        rows.append([LABELS[name], f"{v['kl']:.7f}", f"{left:.2%}", f"{v['ce']:.7f}",
                     *percentages(v["calibration"])])
    return stage.table("Arm|Masked KL|Frozen KL left|Gold CE|Top-1 %|Confidence %|ECE pp", rows)


def analyze():
    selection = read(B3 / "selection.json")
    if set(selection) != set(HALVES):
        raise ValueError("Missing joint selection")
    names = list(CONTROLS)
    for family, halves in HALVES.items():
        names.extend(selection[family]["candidates"])
        names.extend(halves)
    stats, data = {}, {}
    for name in names:
        info, record = endpoint(name)
        stats[name], data[name] = info, record
        frozen = data["frozen"]
        if (record["backend"] != frozen["backend"]
                or info["generation"]["input"] != stats["frozen"]["generation"]["input"]):
            raise ValueError("Changed K4 backend or prompts")
        info["text"] = b1.drift(record, frozen)
        for mode in b1.BOUNDARIES:
            info["text"][mode]["nll_ci95"] = pointers.paired_deltas(record["text"][mode])["ci95"]
        info["retained"] = stage.execution.safe(
            {k: v["mean"] for k, v in info["text"].items()}, info["a1"])
    verify_selection(selection, stats)
    selected = {family: item["name"] for family, item in selection.items()}
    pairs = {f"{LABELS[a]} vs {LABELS[b]}": b2.compare(data[a], data[b])
             for a, b in contrasts(selection)}
    overlap, effects = {}, {}
    for family, (state, d) in HALVES.items():
        name = selected[family]
        overlap[name] = b2.stack_overlap(data[d], data[state], data[name])
        effects[name] = interaction(data[name], data[state], data[d], data["frozen"])
    return dict(selected=selected, endpoints=stats, pairs=pairs, overlap=overlap,
                interaction=effects, validation=validation(stats))


def _overlap_rows(report):
    titles = dict(strict="Strict joins", ptc="PTC", heldout="Held", store="Store", switches="Switch")
    for fit, panels in report["overlap"].items():
        for key, title in titles.items():
            cells = [panels[key][k] for k in ("both", "state", "d", "neither")]
            yield [LABELS[fit], title,
                   *(f"{c['passed']}/{c['n']}" if c["n"] else "—" for c in cells)]


def _nll(value):
    lo, hi = value["nll_ci95"]
    return f"{value['nll']:.5f} [{lo:.5f}, {hi:.5f}]"


def tables(report):
    rows = {LABELS[n]: r for n, r in report["endpoints"].items()}
    pairs = report["pairs"]
    od, j = (LABELS[report["selected"][f]] for f in HALVES)
    yield "## Masked validation and calibration"
    yield ("All KL values use the same B1 context teacher and 7,068 validation targets. "
           "Top-1 and confidence are percentages against the gold tokens. ECE uses ten "
           "equal-width confidence bins and is in percentage points. The teacher row uses "
           "the archived B2 top-token measurements. Its residual bucket contributes to "
           "normalization and cannot be chosen as a token. Gold CE needs full logits.")
    yield calibration_table(report["validation"])
    yield "## Execution and ablations"
    yield (f"The ablations use **{od}** and **{j}** with one component active at a time. "
           "The O and S0 standalone fits and Frozen come from B1. The O → D and Ctx → D "
           "students and post-hoc D + S0 KL stack come from B2. All results use the original "
           "K4 prompts and two CPU replays. LOGIC-V2 requires the same program to pass in "
           "both result orders. Strict joins additionally require a successful root owner "
           "call in both. Eval combines Held and Store. Switch counts pairs with both Store "
           "worlds correct. A1 supplies the record.")
    yield stage.table("Arm|Normal /80|Reversed /80|Both /80|Reach /40|Join /40|Strict joins /40",
                      ([n, *(r["orders"][o] for o in stage.ORDERS), r["logic"], r["reach"],
                        r["join"], r["joins"]["strict"]] for n, r in rows.items()))
    yield stage.table("Arm|PTC /172|Dev /48|Eval /124|Held /40|Store /84|Switch /20|A1 /84",
                      ([n, *(r[k] for k in ("ptc", "train", "evaluation", "heldout", "store",
                                            "switches", "a1"))] for n, r in rows.items()))
    yield "### What requires both components?"
    yield ("Each cell gives joint passes / items in one disjoint group defined by the two "
           "ablations. State means O in OD_KL and S0 in J_KL. The final column counts new "
           "passes where both ablations failed. Losses in the first three columns show "
           "interference. A dash marks an empty group.")
    yield stage.table("Joint fit|Panel|Both halves pass|Only state passes|Only D passes|Neither passes",
                      _overlap_rows(report))
    yield "## Text retention at 512 labels"
    yield ("NLL is in nats per label. Δ subtracts Frozen. Brackets show percentile 95% "
           "intervals from 20,000 draws of 32 documents with replacement using NumPy "
           "`default_rng(421)`. Each draw uses the same document indices across arms and "
           "boundaries. The gate requires both mean changes ≤ +0.05 and A1 ≥ 75/84.")
    yield stage.table("Arm|Bare NLL [95%]|Δ bare [95%]|BOS NLL [95%]|Δ BOS [95%]|Gate",
                      ([n, *(v for k in b1.BOUNDARIES for v in (
                          _nll(r["text"][k]), "—" if n == "Frozen" else stage.interval(r["text"][k]))),
                        "Pass" if r["retained"] else "Fail"] for n, r in rows.items()))
    yield ("For each document the interaction is joint NLL − state-only NLL − D-only NLL "
           "+ Frozen NLL. We bootstrap that difference with the same paired draws. Negative "
           "means the joint NLL is lower than the sum of the two isolated changes would "
           "predict. This diagnostic measures non-additivity on the NLL scale only.")
    yield stage.table("Joint fit|Bare interaction [95%]|BOS interaction [95%]",
                      ([LABELS[n], *(stage.interval(v[k], places=6) for k in b1.BOUNDARIES)]
                       for n, v in report["interaction"].items()))
    yield stage._details(
        "Paired 512-label NLL differences",
        "Subtract the second arm from the first within each document. Negative favors the first.",
        stage.table("Contrast|Δ bare [95%]|Δ BOS [95%]",
                    ([n, *(stage.interval(r["text"][k]) for k in b1.BOUNDARIES)]
                     for n, r in pairs.items() if not n.endswith(" vs Frozen"))),
    )
    yield "## Join failure modes"
    yield ("Counts are normal / reversed over 40 joins per order. Owner right and wrong "
           "require a successful root owner call and normal completion. Wrong includes null. "
           "Array includes rejected array-valued starts to `run_rules`. Syntax includes "
           "extraction failures. Non-return and Other cover the remaining abnormal exits and "
           "normal completions respectively.")
    yield stage.table("Arm|Owner right|Owner wrong|Array|`.equals()` fault|Syntax|Cap|Non-return|Other",
                      ([n, *(" / ".join(str(r["joins"][o][k]) for o in stage.ORDERS)
                             for k in b1.JOIN_BUCKETS)] for n, r in rows.items()))
    yield stage._details(
        "Call sites, faults and full failure counts",
        "A fault requires a VM error at a parsed `.equals()` call. A parsed call need not run. "
        "Unparsed counts include incomplete capped scripts.",
        stage.table("Arm|Programs with `.equals()`|Sites|Fault normal|Fault reversed|"
                    "Fault either order|Unparsed",
                    ([n, *(r["equals"][k] for k in ("programs", "sites", "equals_fault_normal",
                       "equals_fault_reversed", "fault_either", "parse_errors"))]
                     for n, r in rows.items())),
        "Caps are also in runtime or budget. Schema includes grounding failures and State "
        "includes minefield violations.",
        stage.table("Arm|Panel|Caps|Syntax|Runtime|Schema|State|Wrong|Pass",
                    ([n, panel, counts["caps"], *(counts[k] for k in BUCKETS)]
                     for n, r in rows.items() for panel, counts in r["failure"].items())),
    )
    yield "## Paired tests"
    yield ("Wins/losses (p) favor the first arm. Item tests use two-sided exact McNemar. "
           "Grouped tests use two-sided exact signs of net pass changes within groups, dropping "
           "ties. All ties give p = 1. LOGIC-V2 has eight family × hop groups, four per family. "
           "A1 groups by property. PTC uses 12 templates or five splits. Store has one template "
           "and Switch one split. There is no adjustment for multiple comparisons.")
    yield stage._details(
        "LOGIC-V2 and A1 by item and group",
        stage.table("Contrast|Both /80|Family × hop|Reach /40|Reach by hop|Join /40|Join by hop|"
                    "A1 /84|A1 property",
                    ([n, *(stage.wl(r[k][unit]) for k in ("logic", "reach", "join", "a1")
                           for unit in ("item", "property" if k == "a1" else "family_hop"))]
                     for n, r in pairs.items())),
    )
    yield stage._details(
        "Strict joins and avoidance of .equals() faults",
        "Fault avoidance requires no such fault in either order. Other failures can still occur.",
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
        "B3 generation costs",
        "Each endpoint generated 300 scripts across 80 graph, 136 PTC and 84 A1 prompts. "
        "Outputs count EOS. Batch times include padding. Peak allocated memory covers "
        "generation through the final prompt, before text scoring.",
        stage.table("Arm|Input|Output|Caps|Prefill s|Decode s|Total s|Peak MiB",
                    ([LABELS[n], g["input"], g["output"], g["caps"],
                      *(f"{g[k]:.1f}" for k in ("prefill_s", "decode_s", "wall_s")),
                      f"{g['peak_bytes']/2**20:,.0f}"]
                     for n, r in report["endpoints"].items() if n not in CONTROLS
                     for g in (r["generation"],))),
    )


def main():
    report = analyze()
    markdown = "\n\n".join(tables(report)) + "\n"
    (B3 / "stats.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    (B3 / "tables.md").write_text(markdown, encoding="utf8", newline="\n")
    print(len(report["endpoints"]), "endpoints,", len(report["pairs"]), "contrasts")


if __name__ == "__main__":
    main()
