"""CPU-only Aim 2 program analysis from sealed dual replays, without model calls.

Read runs/aim2/a3.json, or select one completed system from a3-part.json.
Only aggregates and artifact digests leave the input reader.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

from . import aim_execution as execution, pointers, review_dory_pairs as paired
from .aim_schedule import ROOT, SYSTEMS, read
from .fetch import digest
from .ptc import confirm
from .ptc.grading import BUCKETS

TITLES = {"k4": "Dory K4", "qwen": "Qwen3.5-4B", "k1": "Dory K1"}
A1_ID = ("qid", "pid", "world", "split")
PTC = ("ptc", "heldout", "store", "switches")
ORDERS = ("normal", "reversed")
K1 = ("Frozen", "S0421", "D421", "J421")


def contrasts(system, selected, names):
    """Every offset arm including the screen vs the full control set."""
    controls = {"k4": tuple(execution.DORY), "qwen": tuple(execution.QWEN), "k1": K1}[system]
    expected = {*controls, f"O421-{selected}", "OD421"}
    if system != "k1":
        expected.update(("O422", "OD422"))
    if system == "k4":
        expected.update(("SO421", "SO422"))
    if set(names) != expected | {n for n in names if n.startswith("O421-")}:
        raise ValueError(f"Incomplete or unexpected {system} endpoint list")
    if system == "k1":
        for name in controls[1:]:
            yield name, "Frozen"
        yield "J421", "S0421"
        yield "J421", "D421"
        yield "S0421", "D421"
    for name in names:
        if name in controls:
            continue
        for base in controls:
            yield name, base
        if name.startswith(("SO", "OD")):
            yield name, f"O421-{selected}" if name.endswith("421") else "O422"


def _checked(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Changed {path.name}")
    return read(path)


def _receipts(path, system, summary, checkpoint):
    if system == "qwen":
        meta = _checked(path / "inputs.json", summary["inputs"])
        if summary["replays"] != 2 or meta["checkpoint"] != checkpoint:
            raise ValueError("Inconsistent Qwen grade")
        raw = _checked(path / "trials.json", summary["trials"])["a1"]
        return raw, meta["text"]
    hashes = summary["sha256"]
    done = _checked(path / "done.json", hashes["done"])
    if (read(path / "replay-1.json") != summary or summary["adapter"] != checkpoint
            or summary["passes"] != int(system[1])):
        raise ValueError("Inconsistent Dory grade")
    for key in ("a1", "logic", "ptc", "spacing"):
        if digest(path / (key + ".jsonl")) != hashes[key]:
            raise ValueError("Changed Dory trials")
    rows = [json.loads(x) for x in (path / "a1.jsonl").read_bytes().splitlines()]
    return rows, done["text.json"]


def _masked(system, name, item):
    if name == "Frozen":
        if item["checkpoint"] is not None:
            raise ValueError("Unexpected frozen weights")
        if system == "qwen":
            valid = read(Path("runs/b06/frozen.json"))["ptc"]
        else:
            valid = read(Path("runs/b05/depth/ptc-frozen.json"))["results"][system.upper()]
    else:
        fit = item["fit"]
        path = (Path(fit["path"]) / "last.pt" if fit
                else execution.control(system, name)[1])
        summary = read(path.with_name("summary.json"))
        valid = summary["valid"]
        if (summary["targets"] != 64000 or digest(path) != item["checkpoint"]
                or (fit and (fit["checkpoint"] != item["checkpoint"]
                             or fit["score"] != valid["nll"]))):
            raise ValueError("Mismatched PTC fit")
    if (valid["rows"], valid["targets"]) != (78, 7167 if system == "qwen" else 7068):
        raise ValueError("Wrong masked validation panel")
    return valid["nll"]


def _a1_bucket(row, saved):
    if tuple(row[k] for k in A1_ID) != tuple(saved[k] for k in A1_ID):
        raise ValueError("Misaligned supplied program")
    if row["passed"] != saved.get("passed", saved.get("supplied_program")):
        raise ValueError("A1 decision changed")
    if row["passed"]:
        return "pass"
    receipt = saved["trial"] if "trial" in saved else saved["supplied_program_trial"]
    if receipt.get("failure") == "extract" or receipt.get("error", {}).get("kind") == "ParseError":
        return "extract_or_syntax"
    return "wrong_answer" if receipt["ok"] else "runtime_or_budget"


def _failures(rows, buckets):
    counts = Counter(buckets)
    if counts.total() != len(rows) or set(counts) - set(BUCKETS):
        raise ValueError("Unknown failure or missing trial")
    return dict(caps=sum(r["stop"] == "cap" for r in rows), **{k: counts[k] for k in BUCKETS})


def _ptc(rows, prefix=""):
    flags = {tuple(r[f] for f in paired.PTC_FIELDS): r[prefix+"passed"] for r in rows}
    groups = paired.slices(flags, "ptc")
    expected = dict(ptc=172, store=84, popqa_tail=20, post_cutoff=24, switches=20,
                    train_knowledge=32, train_workflow=16, heldout_knowledge=24, heldout_workflow=16)
    if any(len(groups.get(k, ())) != n for k, n in expected.items()):
        raise ValueError("Incomplete PTC strata or duplicate identities")
    return groups


def program_data(flags, supplied, summary):
    ptc, graph, records = (flags[k] for k in ("ptc", "logic", "a1"))
    for name, rows, size in (("ptc", ptc, 172), ("logic", graph, 80), ("a1", records, 84)):
        if (len(rows) != size or summary[name]["n"] != size
                or any(type(r["passed"]) is not bool or r["stop"] not in ("eos", "cap")
                       or (r["stop"] == "cap" and r["passed"]) for r in rows)
                or summary[name]["passed"] != sum(r["passed"] for r in rows)):
            raise ValueError("Wrong program dimensions or flags")
    if any(r[f+"bucket"] not in BUCKETS or r[f+"passed"] != (r[f+"bucket"] == "pass")
           for r in ptc for f in ("", "spacing_")):
        raise ValueError("Wrong PTC outcomes")
    if any(r["passed"] != all(r[o] == "pass" for o in ORDERS) for r in graph):
        raise ValueError("Both result orders required")

    official, fixed = _ptc(ptc), _ptc(ptc, "spacing_")
    logic = paired.collect((dict(r, **{o: {"bucket": r[o]} for o in ORDERS}) for r in graph),
                           "logic")
    a1 = {tuple(r[k] for k in A1_ID): r["passed"] for r in records}
    if len(a1) != 84 or set(a1) != {
        tuple(r[k] for k in A1_ID) for r in ptc if r["family"] == "store"
    }:
        raise ValueError("Wrong A1 subjects or snapshots")
    details = dict(**official, **paired.slices(logic, "logic"), a1=a1)
    stats = {key: sum(rows.values()) for key, rows in details.items()}
    stats["failure"] = {
        "PTC": _failures(ptc, (r["bucket"] for r in ptc)),
        "A1": _failures(records, (_a1_bucket(r, s) for r, s in zip(records, supplied, strict=True))),
    }
    for family in ("reach", "join"):
        rows = [r for r in graph if r["family"] == family]
        for order in ORDERS:
            stats["failure"][family.title()+" "+order] = _failures(rows, (r[order] for r in rows))
    joins = [r for r in graph if r["family"] == "join"]
    stats["orders"] = {o: sum(r[o] == "pass" for r in graph) for o in ORDERS}
    stats["equals"] = dict(
        parse_errors=sum(r["equals_sites"] is None for r in joins),
        programs=sum(bool(r["equals_sites"]) for r in joins),
        sites=sum(r["equals_sites"] or 0 for r in joins),
        **{k: sum(r[k] for r in joins) for o in ORDERS
           for k in ("equals_fault_"+o, "grounded_"+o)},
    )
    audit = summary["spacing"]
    if (audit["passed"] != sum(fixed["ptc"].values())
            or audit["edited_trials"] != sum(r["spacing_edited"] for r in ptc)
            or audit["gained"] != sum(r["spacing_passed"] and not r["passed"] for r in ptc)
            or audit["lost"] != sum(not r["spacing_passed"] and r["passed"] for r in ptc)):
        raise ValueError("One-space replay mismatch")
    stats["spacing"] = dict(audit, totals={k: sum(v.values()) for k, v in fixed.items()})
    return stats, dict(primary=details, diagnostic=fixed)


def _pointer_data(folder, kind, checkpoint):
    summary = read(folder / "summary.json")
    spec = _checked(folder / "manifest.json", summary["manifest"])
    rows = _checked(folder / "trials.json", summary["trials"])
    if (spec["checkpoint"] != checkpoint or spec["kind"] != kind or len(rows) != 100
            or len({r["id"] for r in rows}) != 100
            or any(r["hop"] != 4 or r["k"] != spec["k"] for r in rows)):
        raise ValueError("Pointer provenance mismatch")
    for row in rows:
        pointers.check_answer(row)
    panel = {k: {(r["id"], r["gold"]): r[k] == r["gold"] for r in rows}
             for k in ("forced", "generated")}
    margins = {(r["id"], r["gold"]): pointers.margin(r) for r in rows}
    stats = {k: sum(v.values()) for k, v in panel.items()}
    stats.update(margin=mean(margins.values()), unparsed=sum(r["generated"] is None for r in rows))
    if any(summary[k] != v for k, v in stats.items()):
        raise ValueError("Pointer score mismatch")
    stats.update(caps=sum(r["capped"] for r in rows), refused=sum(r["refused"] for r in rows))
    return stats, dict(**panel, margin=margins)


def endpoint(system, name, item):
    path = Path(item["path"])
    summary = read(path / "summary.json")
    checkpoint = item["checkpoint"]
    flags = _checked(path / "flags.json", summary.get("sha256", summary)["flags"])
    supplied, text_hash = _receipts(path, system, summary, checkpoint)
    text = _checked(path / "text.json", text_hash)
    stats, data = program_data(flags, supplied, summary)
    stats.update(masked=_masked(system, name, item), checkpoint=checkpoint,
                 flags=digest(path / "flags.json"))
    if any(item["counts"][k] != stats[k] for k in ("a1", "logic", "ptc")):
        raise ValueError("Changed endpoint counts")
    if text["checkpoint"] != checkpoint:
        raise ValueError("Wrong text checkpoint")
    data["manifest"] = text["manifest"]
    data["text"] = {b: text[b] for b in ("bare", "eot" if system == "qwen" else "bos")}
    if any(len(v) != 32 or not all(map(math.isfinite, v)) for v in data["text"].values()):
        raise ValueError("Expected 32 finite document losses")
    if system != "k1":
        kind = "qwen" if system == "qwen" else "dory"
        stats["pointers"], data["pointers"] = _pointer_data(path / "pointers", kind, checkpoint)
    return stats, data


def _paired(left, right, key=None):
    if left.keys() != right.keys():
        raise ValueError("Mismatched endpoint identities")
    rows = [dict(id=k, left=v, right=right[k]) for k, v in left.items()]
    n, w, l, p = confirm.paired(rows, "right", "left", key)
    return dict(n=n, wins=w, losses=l, ties=n-w-l, p=p)


def margin(left, right):
    if left.keys() != right.keys():
        raise ValueError("Mismatched margin identities")
    return pointers.paired_deltas([v - right[k] for k, v in left.items()])


def compare(left, right):
    a, b = left["primary"], right["primary"]
    result = {k: paired.compare(a[k], b[k], "logic" if k in ("logic", "reach", "join") else "ptc")
              for k in (*PTC, "logic", "reach", "join")}
    result["a1"] = dict(item=_paired(a["a1"], b["a1"]),
                        property=_paired(a["a1"], b["a1"], lambda r: r["id"][1]))
    result["diagnostic"] = {
        k: paired.compare(left["diagnostic"][k], right["diagnostic"][k], "ptc") for k in PTC
    }
    if "pointers" in left and "pointers" in right:
        x, y = left["pointers"], right["pointers"]
        result["pointers"] = {k: _paired(x[k], y[k]) for k in ("forced", "generated")}
        result["pointers"]["margin"] = margin(x["margin"], y["margin"])
    return result


def analyze(system, block, cache=None):
    selected, screen = block["selected"], block["screening"]
    items = block["endpoints"]
    names = list(contrasts(system, selected, items))
    if {k for k in items if k.startswith("O421-")} != {"O421-"+k for k in screen}:
        raise ValueError("Missing offset screening arm")
    stats, data = {}, {}
    for name, item in items.items():
        stats[name], data[name] = endpoint(system, name, item)
    if cache is not None:
        cache[system] = data
    frozen = data["Frozen"]
    for name, info in stats.items():
        if data[name]["manifest"] != frozen["manifest"]:
            raise ValueError("Text validation changed")
        info["text"] = {}
        for b, v in data[name]["text"].items():
            shift = [a-z for a, z in zip(v, frozen["text"][b], strict=True)]
            if not math.isclose(mean(shift), items[name]["drift"][b], abs_tol=1e-12):
                raise ValueError("Wrong archived drift")
            # Positive margin is better, whereas positive NLL drift is worse.
            # Keep only the common interval fields from the pointer helper.
            delta = pointers.paired_deltas(shift)
            info["text"][b] = dict(nll=mean(v), mean=delta["mean"], ci95=delta["ci95"])
        info["retained"] = execution.safe(items[name]["drift"], info["a1"])
        if name.startswith("O421-") and info["retained"] != screen[name[5:]]:
            raise ValueError("Retention decision changed")
        if system != "k1":
            info["pointers"]["delta"] = margin(data[name]["pointers"]["margin"],
                                                 frozen["pointers"]["margin"])
    return dict(selected=selected, screening=screen, endpoints=stats, pairs={
        a+" vs "+b: compare(data[a], data[b]) for a, b in names
    })


def depth_pairs(index, data):
    """Compare separately trained, rate-matched K4 and K1 on shared tasks."""
    result = {}
    for name, right in data["k1"].items():
        if name == "OD421" and index["k4"]["selected"] != index["k1"]["selected"]:
            continue
        key = "S0" if name == "S0421" else name
        if key in data["k4"]:
            result[name] = compare(data["k4"][key], right)
    return result


def table(header, rows):
    fields = header.split("|")
    lines = [fields, ["---", *(["---:"] * (len(fields)-1))], *rows]
    if any(len(row) != len(fields) for row in lines):
        raise ValueError("Misaligned columns")
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def interval(v, places=5):
    bounds = ", ".join(f"{x:+.{places}f}" for x in v["ci95"])
    return f"{v['mean']:+.{places}f} [{bounds}]"


def wl(test):
    return f"{test['wins']}/{test['losses']} ({test['p']:.6g})"


def _details(label, *parts):
    return "\n\n".join((f"<details>\n<summary>{label}</summary>", *parts, "</details>"))


def _label(name):
    return name.replace("S0421", "S0-421").replace("O421-", "O421 at ")


def system_tables(system, results):
    rows = {_label(k): v for k, v in results["endpoints"].items()}
    pairs = {_label(k): v for k, v in results["pairs"].items()}
    second = "eot" if system == "qwen" else "bos"
    yield f"#### {TITLES[system]}"
    rate = results["selected"]
    decision = (f"Standalone O passed the retention gate at **{rate}**."
                if results["screening"][rate] else
                f"All standalone O rates failed retention. **{rate}** was the lowest tested rate.")
    uses = "OD421 uses" if system == "k1" else "O422 and the offset combinations use"
    yield f"{decision} {uses} this rate. Each O421 row lists its own screening rate."
    yield table("Fit|Masked NLL|PTC /172|Eval /124|Held /40|Store /84|Switch /20|A1 /84|"
                "Reach /40|Join /40|Both /80",
                ([n, f"{r['masked']:.8f}", *(r[k] for k in (
                    "ptc", "evaluation", "heldout", "store", "switches", "a1", "reach", "join", "logic"
                ))] for n, r in rows.items()))
    yield table(f"Fit|Bare NLL|Δ bare [95%]|{second.upper()} NLL|Δ {second.upper()} [95%]|Gate",
                ([n, *(cell for k in ("bare", second) for cell in (
                    f"{r['text'][k]['nll']:.5f}", "—" if n == "Frozen" else interval(r["text"][k])
                )), "Pass" if r["retained"] else "Fail"] for n, r in rows.items()))
    if system != "k1":
        yield table("Four hops /100|Forced|Generated|Unparsed|Refused|Caps|Gold margin|Δ vs Frozen [95%]",
                    ([n, p["forced"], p["generated"], p["unparsed"], p["refused"], p["caps"],
                      f"{p['margin']:.4f}", "—" if n == "Frozen" else interval(p["delta"], 4)]
                     for n, r in rows.items() for p in (r["pointers"],)))

    def order_counts(value, start):
        return " / ".join(str(value[start + o]) for o in ORDERS)

    yield _details(
        "PTC components, result orders and failure counts",
        table("Fit|Dev /48|Held lookup /24|Held flow /16|PopQA /20|USGS /24|Switch worlds /40",
              ([n, *(r[k] for k in ("train", "heldout_knowledge", "heldout_workflow", "popqa_tail",
                                     "post_cutoff", "counterfactual"))] for n, r in rows.items())),
        "The first two columns count LOGIC-V2 passes by result order. The rest cover only the "
        "40 joins. A program can contain an `.equals()` call and fail before reaching it. "
        "Sites count parsed call expressions. Faults require the unavailable-function VM error "
        "at a matching call location. Grounding and faults show normal / reversed order.",
        table("Fit|Normal /80|Reversed /80|Parse errors|Programs with call|Sites|Faults|Grounded",
              ([n, r["orders"]["normal"], r["orders"]["reversed"], e["parse_errors"],
                e["programs"], e["sites"], order_counts(e, "equals_fault_"),
                order_counts(e, "grounded_")] for n, r in rows.items() for e in (r["equals"],))),
        "Caps are included in runtime or budget. Syntax includes extraction failures. "
        "Schema includes grounding and state includes minefield violations. "
        "A1 uses the supplied-record grader. A completed incorrect return is a wrong answer.",
        table("Fit|Panel|Caps|Syntax|Runtime|Schema|State|Wrong|Pass",
              ([n, panel, counts["caps"], *(counts[k] for k in BUCKETS)]
               for n, r in rows.items() for panel, counts in r["failure"].items())),
    )

    def subset(key, source=pairs):
        return table("Contrast|PTC /172|Held /40|Store /84|Switch /20",
                     ([n, *(wl(r[k][key]) for k in PTC)] for n, r in source.items()))

    yield _details(
        "LOGIC-V2 and supplied-program paired tests",
        table("Contrast|Both /80|Family × hop|Reach /40|Join /40|Join by hop|A1 /84|A1 property",
              ([n, wl(r["logic"]["item"]), wl(r["logic"]["family_hop"]),
                wl(r["reach"]["item"]), wl(r["join"]["item"]), wl(r["join"]["family_hop"]),
                wl(r["a1"]["item"]), wl(r["a1"]["property"])] for n, r in pairs.items())),
    )
    yield _details("PTC paired tests by item, procedure template and split",
                   "**Items**", subset("item"), "**Procedure templates**", subset("template"),
                   "**Splits**", subset("split"))
    if system != "k1":
        yield _details(
            "Four-hop paired tests and gold-margin changes",
            table("Contrast|Forced /100|Generated /100|Δ margin [95%]",
                  ([n, wl(p["forced"]), wl(p["generated"]), interval(p["margin"], 4)]
                   for n, r in pairs.items() for p in (r["pointers"],))),
        )

    diagnostic = table(
        "Fit|Edited scripts /136|Edited trials|Reached|Accepted|Gain|Loss|Official|Replay|Held|Store|Switch",
        ([n, *(s.get(k, 0) for k in ("scripts", "edited_trials", "reached", "accepted", "gained", "lost")),
          r["ptc"], *(s["totals"][k] for k in PTC)] for n, r in rows.items() for s in (r["spacing"],)),
    )
    changed = {n: v["diagnostic"] for n, v in pairs.items()
               if any(v["diagnostic"][k] != v[k] for k in PTC)}
    if changed:
        diagnostic += "\n\n**Diagnostic only.** These item contrasts changed after replay.\n\n"
        diagnostic += subset("item", changed)
    yield _details("Uniform one-space diagnostic, separate from official scores", diagnostic)


def markdown(results):
    sections = [
        "### A3 · Program adaptation and retention",
        "O is a readout offset, SO adds S0 to O, OD adds D to O and J combines S0 with D. "
        "Numbers on fits denote seeds. Standalone S0 uses seed 421. Dory uses 1e-4 for S0 "
        "and D. Qwen uses 1e-5 for S0 and 1e-4 for D. Masked validation averages 7,068 "
        "Dory or 7,167 Qwen supervised targets over 78 programs. Frozen losses come from "
        "the archived evaluations at the corresponding depths.",
        "PTC counts 48 development and 124 evaluation trials. Evaluation includes 40 held-out "
        "lookups and workflows plus 84 Store trials. Switch requires both snapshots to pass on "
        "each of 20 counterfactuals already included in Store. A1 supplies the record for 84 "
        "programs. The Both column counts LOGIC-V2 programs that pass in both result orders.",
        "Text changes subtract the same system’s Frozen NLL over 512 labels per document. "
        "The retention gate requires both changes ≤ +0.05 and at least 75/84 on A1. "
        "Pointers use 100 four-hop questions. Unparsed generations include refusals. A cap can "
        "still yield a parsed letter. The gold margin subtracts the highest competing score. "
        "Intervals use 20,000 paired percentile bootstrap draws over 32 documents or 100 questions "
        "using NumPy default_rng(421). They condition on each fit.",
        "W/L (p) counts wins and losses of the first fit. Values use exact two-sided McNemar "
        "tests by item. Group tests sign each group’s net pass change, omit ties and use the "
        "exact two-sided sign test. All ties give p = 1. The tests are exploratory and unadjusted. "
        "LOGIC-V2 groups are eight family × hop cells. A1 groups use catalog property. "
        "PTC uses 12 procedure templates, including one for Store, or five splits. "
        "A single group always gives p = 1.",
        "Every endpoint was graded twice. The separate whitespace diagnostic inserts one ASCII "
        "space before `?value` after an adjacent `wdt:` property, using the uniform replay rule. "
        "Diagnostics leave all official counts intact.",
    ]
    for system, result in results.items():
        sections.extend(system_tables(system, result))
        if "depth" in result:
            sections.extend([
                "#### Independent K4 vs K1, seed 421",
                "Wins favor K4. The two depths use their own conditioning and trainable visits. "
                "LoRA capacity changes with depth. S0 and O keep the same parameter count. "
                "Each comparison uses the same rate at both depths.",
                table("Arm|PTC /172|By template|By split|Both /80|Family × hop|Join /40|A1 /84",
                      ([_label(n), *(wl(r["ptc"][k]) for k in ("item", "template", "split")),
                        wl(r["logic"]["item"]), wl(r["logic"]["family_hop"]),
                        wl(r["join"]["item"]), wl(r["a1"]["item"])]
                       for n, r in result["depth"].items())),
            ])
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=ROOT / "a3.json")
    parser.add_argument("--system", choices=SYSTEMS)
    args = parser.parse_args()
    index = read(args.index)
    systems = (args.system,) if args.system else SYSTEMS
    data = {}
    results = {system: analyze(system, index[system], data) for system in systems}
    if "k1" in data and "k4" in data:
        results["k1"]["depth"] = depth_pairs(index, data)
    stem = "a3-pairs" + ("-" + args.system if args.system else "")
    report = markdown(results)
    (ROOT / (stem + ".json")).write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                       encoding="utf8")
    (ROOT / (stem + ".md")).write_text(report, encoding="utf8")
    for system, data in results.items():
        print(system, len(data["endpoints"]), "endpoints,", len(data["pairs"]), "contrasts")


if __name__ == "__main__":
    main()
