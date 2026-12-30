"""Paired A1 and A2 comparisons across frozen Dory schedules and Qwen."""

from collections import Counter
from itertools import combinations
from operator import itemgetter

from . import confirm, depth_archive, external_store, store_scores
from .grading import BUCKETS
from .logic_v2_scores import COT, ORDERS, SHORT
from .store_control import ARMS

DEPTHS = ("K1", "K2", "K3", "K4")
ABLATIONS = ("K4@2", "K2-as-K4-tail")
NATIVE = (*DEPTHS, "Qwen")
MODELS = (*DEPTHS, *ABLATIONS, "Qwen")
CONTRASTS = (
    *combinations(DEPTHS, 2),
    *combinations(("K2", *ABLATIONS, "K4"), 2),
    *((model, "Qwen") for model in DEPTHS),
)


def _row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def _header(label, *columns):
    return _row(label, *columns) + "\n|---|" + "---:|" * len(columns)


def _match(data, models, key, size):
    """Join complete panels by identity, independent of execution order."""
    if data.keys() != set(models):
        raise ValueError("Unexpected model set")
    indices = {}
    for m in models:
        index = {key(r): r for r in data[m]}
        if len(index) != size or len(data[m]) != size:
            raise ValueError("Duplicate or incomplete panel")
        if indices and index.keys() != indices[models[0]].keys():
            raise ValueError("Unpaired trials")
        indices[m] = index
    return [{m: indices[m][i] for m in models} for i in indices[models[0]]]


def _check(trial):
    if trial["bucket"] not in BUCKETS or trial["stop"] not in ("cap", "eos"):
        raise ValueError("Unknown outcome")
    if trial["stop"] == "cap" and trial["bucket"] == "pass":
        raise ValueError("Capped answer received credit")


def _test(rows, left, right, group=None):
    key = itemgetter(group) if group else None
    return depth_archive.test_cell(confirm.paired(rows, left, right, key))


def _rate(n, total):
    return f"{n}/{total} ({n / total:.1%})" if total else "—"


def _contrasts(rows, label):
    """Use the total count difference and the overlap of individual new wins."""
    yield f"### {label} across schedules"
    yield ""
    yield "Wins favor the second configuration. The first test is exact McNemar on items. The second signs net changes within each template and drops ties. Both are two-sided and unadjusted."
    yield ""
    groups = len({r["template"] for r in rows})
    yield _header(
        "Change",
        "Net passes",
        f"Items ({len(rows)}) W/L, p",
        f"Templates ({groups}) W/L, p",
    )
    for a, b in dict.fromkeys(CONTRASTS):
        delta = sum(int(r[b]) - int(r[a]) for r in rows)
        yield _row(
            f"{a} → {b}",
            f"{delta:+d}",
            _test(rows, a, b),
            _test(rows, a, b, "template"),
        )
    yield ""
    yield "The net share divides each two-pass gain over K2 by the K4 gain over K2. It is undefined for a nonpositive K4 gain. The last column asks how many individual K4 wins over K2 the two-pass model also solved. These measures can differ when the schedules solve different items."
    yield ""
    yield _header("Configuration", "Gain over K2", "Net share", "K4 wins also solved")
    wins = [r for r in rows if r["K4"] and not r["K2"]]
    base = sum(r["K2"] for r in rows)
    gain = sum(r["K4"] for r in rows) - base
    for m in ABLATIONS:
        net = sum(r[m] for r in rows) - base
        share = f"{net / gain:.1%}" if gain > 0 else "—"
        yield _row(m, f"{net:+d}", share, _rate(sum(r[m] for r in wins), len(wins)))


def _one_shot(data):
    rows = []
    prompts = {}
    for group in _match(data, MODELS, external_store._key, 172):
        ref = group["K4"]
        family, split = ref["family"], ref["split"]
        if family == "store":
            template = (family, "catalog")
            prompt = (family, ref["qid"], ref["pid"])
        else:
            template = (family, split, ref["template"])
            # Adjacent workflow seeds change a hidden timeout outcome only.
            seed = ref["seed"] // 2 if family == "workflow" else ref["seed"]
            prompt = (*template, seed, ref["renamed"])
        row = {
            "family": family,
            "template": template,
            "split": split,
            "renamed": ref.get("renamed"),
        }
        for m, r in group.items():
            _check(r)
            sig = r["script_sha256"], r["stop"]
            if r["shot"] != 1 or prompts.setdefault((m, prompt), sig) != sig:
                raise ValueError("Inconsistent one-shot generation")
            row[m] = r["bucket"] == "pass"
            row[m, "bucket"] = r["bucket"]
            row[m, "cap"] = r["stop"] == "cap"
        rows.append(row)
    if (
        Counter(r["family"] for r in rows)
        != {"store": 84, "knowledge": 56, "workflow": 32}
        or len(prompts) != 136 * len(MODELS)
        or len({r["template"] for r in rows}) != 12
    ):
        raise ValueError("Unexpected one-shot strata")
    return rows, Counter(m for (m, _), (_, stop) in prompts.items() if stop == "cap")


def _evidence(supplied, autonomous):
    snapshots = {}
    switches = {}
    for m in NATIVE:
        success = {
            external_store.SUBJECT(r): r["bucket"] == "pass"
            for r in autonomous[m]
            if r["family"] == "store"
        }
        if {external_store.SUBJECT(r) for r in supplied[m]} != success.keys():
            raise ValueError("Supplied and autonomous snapshots differ")
        trials = []
        for r in supplied[m]:
            if any(r[a] and r[a + "_trial"].get("failure") == "cap" for a in ARMS):
                raise ValueError("Capped supplied answer received credit")
            trials.append({**r, "auto": success[external_store.SUBJECT(r)]})
        snapshots[m] = trials
        switches[m] = store_scores.switches(trials)
    matched = _match(snapshots, NATIVE, external_store.SUBJECT, 84)
    _match(switches, NATIVE, itemgetter("qid", "pid"), 20)
    yield "### Evidence and autonomous lookup"
    yield ""
    yield "Each cell gives correct snapshots out of 84 and correct switches out of 20. A switch requires both original and edited records to pass. Uniform choice guessing gives 20% per snapshot and 4% for two independent guesses. Free text and scripts have no uniform baseline. A constant answer without a lookup cannot pass the evidence check."
    yield ""
    yield _header(
        "Configuration",
        "Choice",
        "Free text",
        "Program",
        "Autonomous",
        "Free caps",
        "Program caps",
    )
    for m in NATIVE:
        scores = [
            f"{sum(r[a] for r in snapshots[m])} / {sum(r[a] for r in switches[m])}"
            for a in store_scores.LADDER
        ]
        caps = [
            _rate(
                sum(r[a + "_trial"].get("failure") == "cap" for r in snapshots[m]), 84
            )
            for a in ARMS
        ]
        yield _row(m, *scores, *caps)
    yield ""
    yield "Autonomous wins and losses against supplied programs use paired snapshots, then signs within subjects or properties. The final column pairs switches."
    yield ""
    yield _header(
        "Configuration",
        "Snapshots W/L, p",
        "Subjects W/L, p",
        "Properties W/L, p",
        "Switches W/L, p",
    )
    for m in NATIVE:
        tests = [
            _test(snapshots[m], ARMS[1], "auto", group)
            for group in (None, "qid", "pid")
        ]
        yield _row(m, *tests, _test(switches[m], ARMS[1], "auto"))
    yield ""
    yield "Within each format, wins favor the second configuration. Each cell shows exact McNemar on 84 snapshots, then the sign test on net changes by subject."
    yield ""
    yield _header("Change", "Choice", "Free text", "Program", "Autonomous")
    for a, b in combinations(NATIVE, 2):
        cells = []
        for arm in store_scores.LADDER:
            rows = [
                {a: pair[a][arm], b: pair[b][arm], "qid": pair[a]["qid"]}
                for pair in matched
            ]
            cells.append(_test(rows, a, b) + " · " + _test(rows, a, b, "qid"))
        yield _row(f"{a} → {b}", *cells)


def _strata(rows):
    yield "All one-shot", rows
    for name, part in depth_archive.strata(rows):
        if name == "All":
            continue
        yield name, part
        if name == "Store":
            for split, label in (
                ("popqa_tail", "PopQA tail"),
                ("post_cutoff", "USGS"),
                ("counterfactual", "Original and edited"),
            ):
                yield f"Store · {label}", [r for r in part if r["split"] == split]
        else:
            for split in ("train", "heldout"):
                for renamed, label in ((False, "original"), (True, "renamed")):
                    yield (
                        f"{name} · {split} · {label}",
                        [
                            r
                            for r in part
                            if r["split"] == split and r["renamed"] == renamed
                        ],
                    )


def a1_tables(a1):
    """Evidence-conditioned formats, autonomous programs, shared-prompt caps."""
    supplied = {m: [] for m in NATIVE}
    autonomous = {m: [] for m in a1}
    for m, records in a1.items():
        for r in records:
            if r["panel"] == "supplied" and m in NATIVE:
                supplied[m].append(r)
            elif r["panel"] == "autonomous":
                autonomous[m].append(r)
            else:
                raise ValueError("Unexpected A1 condition")
    rows, distinct_caps = _one_shot(autonomous)
    lines = [
        "## A1 · Store evidence and one-shot programs",
        "",
        *_evidence(supplied, autonomous),
        "",
        "### Verified one-shot passes",
        "",
        "Counts include the autonomous store once. The 12 templates comprise one catalog, seven knowledge templates and four workflows. Repeated worlds and renamed APIs stay together in template tests.",
        "",
        _header("Stratum", "N", *MODELS),
    ]
    for name, part in _strata(rows):
        lines.append(_row(name, len(part), *(sum(r[m] for r in part) for m in MODELS)))
    lines.extend(
        [
            "",
            "Each attempt has one outcome. Truncation also appears under runtime or budget. Reusing a script across snapshots or hidden timeout outcomes gives 172 scored attempts from 136 prompts.",
            "",
            _header(
                "Configuration",
                "Extract / syntax",
                "Runtime / budget",
                "Schema / grounding",
                "State / minefield",
                "Wrong",
                "Pass",
                "Capped attempts",
                "Capped prompts",
            ),
        ]
    )
    for m in MODELS:
        counts = Counter(r[m, "bucket"] for r in rows)
        caps = sum(r[m, "cap"] for r in rows)
        lines.append(
            _row(
                m,
                *(counts[k] for k in BUCKETS),
                _rate(caps, 172),
                _rate(distinct_caps[m], 136),
            )
        )
    return "\n".join([*lines, "", *_contrasts(rows, "One-shot PTC")])


def _graphs(a2):
    rows = []
    for group in _match(a2, MODELS, itemgetter("id"), 80):
        family, hop = itemgetter("family", "hop")(group["K4"])
        row = {"template": family, "hop": hop}
        for m, r in group.items():
            if (r["family"], r["hop"]) != (family, hop):
                raise ValueError("Graph stratum changed")
            if r["normal"]["stop"] != r["reversed"]["stop"]:
                raise ValueError("Graph replay changed the generation")
            for method in (*ORDERS, SHORT, COT):
                if m in ABLATIONS and method in (SHORT, COT):
                    if method in r:
                        raise ValueError("Unexpected direct arm on ablation")
                    continue
                _check(r[method])
                row[m, method] = r[method]["bucket"] == "pass"
                row[m, method, "cap"] = r[method]["stop"] == "cap"
            row[m] = all(row[m, order] for order in ORDERS)
        rows.append(row)
    if Counter((r["template"], r["hop"]) for r in rows) != {
        (f, h): 10 for f in ("reach", "join") for h in range(3, 7)
    }:
        raise ValueError("Unexpected graph strata")
    return rows


def a2_tables(a2):
    """Separate solver formulation, order sensitivity and response length."""
    rows = _graphs(a2)
    parts = {
        f.title(): [r for r in rows if r["template"] == f] for f in ("reach", "join")
    }
    lines = [
        "## A2 · Graph reasoning and programs",
        "",
        "Scores count passes on the same 80 graphs. Direct answers have a 20% uniform letter baseline. Programs must use qualifying evidence and pass in both result orders. A no-call answer has zero verified chance. W/L favors reversed order for the same program. Caps count each generation once.",
        "",
        _header(
            "Configuration",
            "Direct 8",
            "Reasoning",
            "Normal",
            "Reversed",
            "Both",
            "Order W/L, p",
            "Direct caps",
            "Reasoning caps",
            "Program caps",
        ),
    ]
    for m in MODELS:
        scores = [
            sum(r[m, a] for r in rows) if (m, a) in rows[0] else "—"
            for a in (SHORT, COT, *ORDERS)
        ]
        caps = [
            _rate(sum(r[m, a, "cap"] for r in rows), 80) if (m, a) in rows[0] else "—"
            for a in (SHORT, COT, "normal")
        ]
        lines.append(
            _row(
                m,
                *scores,
                sum(r[m] for r in rows),
                _test(rows, (m, "normal"), (m, "reversed")),
                *caps,
            )
        )
    lines.extend(
        [
            "",
            "Each family has 40 graphs. Score cells give passes / caps. The last two columns favor the verified program over reasoning in that family. The ablations only produced programs.",
            "",
            _header(
                "Configuration",
                "Reach reasoning",
                "Reach program",
                "Join reasoning",
                "Join program",
                "Reach W/L, p",
                "Join W/L, p",
            ),
        ]
    )
    for m in MODELS:
        cells, tests = [], []
        for part in parts.values():
            for score, method in (((m, COT), COT), (m, "normal")):
                if score not in part[0]:
                    cells.append("—")
                else:
                    passed = sum(r[score] for r in part)
                    capped = sum(r[m, method, "cap"] for r in part)
                    cells.append(f"{passed} / {capped}")
            tests.append(_test(part, (m, COT), m) if m in NATIVE else "—")
        lines.append(_row(m, *cells, *tests))
    lines.extend(
        [
            "",
            "The primary template grouping uses the two families. Family crossed with hop count provides eight descriptive groups, with shared task structure across depths.",
            "",
            _header(
                "Reasoning → program",
                "Items W/L, p",
                "Family W/L, p",
                "Family × hops W/L, p",
            ),
        ]
    )
    for m in NATIVE:
        pair = (m, COT), m
        by_hops = confirm.paired(rows, *pair, itemgetter("template", "hop"))
        lines.append(
            _row(
                m,
                _test(rows, *pair),
                _test(rows, *pair, "template"),
                depth_archive.test_cell(by_hops),
            )
        )
    lines.extend(
        [
            "",
            "### Direct answer controls",
            "",
            "Wins favor the second configuration, first by item and then by family.",
            "",
            _header(
                "Change",
                "Direct 8 W/L, p",
                "By family",
                "Reasoning W/L, p",
                "By family",
            ),
        ]
    )
    for a, b in combinations(NATIVE, 2):
        tests = [
            _test(rows, (a, method), (b, method), unit)
            for method in (SHORT, COT)
            for unit in (None, "template")
        ]
        lines.append(_row(f"{a} → {b}", *tests))
    lines.extend(
        [
            "",
            "### Programs passing both result orders",
            "",
            _header("Family", "Hops", "N", *MODELS),
        ]
    )
    for family, part in parts.items():
        for hop in range(3, 7):
            cut = [r for r in part if r["hop"] == hop]
            lines.append(
                _row(family, hop, len(cut), *(sum(r[m] for r in cut) for m in MODELS))
            )
    return "\n".join([*lines, "", *_contrasts(rows, "Graph programs")])


def tables(a1, a2):
    return a1_tables(a1) + "\n\n" + a2_tables(a2) + "\n"
