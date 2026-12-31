"""CPU-only paired analyses for Aim 2 B4 repeated fits on shared evaluation items."""

import json
import math
from statistics import mean, stdev

import numpy as np

from . import aim_pairs as stage, b2_stats, pointers
from .ptc.confirm import paired

SEEDS = (421, 422, 423)
SIZES = dict(logic=80, reach=40, join=40, strict=40, ptc=172, train=48, evaluation=124,
             heldout=40, store=84, switches=20, a1=84)
PANEL = dict(strict="Strict joins", ptc="PTC", heldout="Held", store="Store", switches="Switch")
BANDS = {"512": "1–512", "2048": "1–2048", "_late": "1025–2048"}
MODES = ("bare", "bos")
CONTRASTS = (("O", "SO"), ("O", "OD"), ("SO", "OD"), ("SO", "S0 only"), ("SO", "O only"))


def groups(selection):
    family, pilots = selection["family"], selection["pilots"]
    if pilots not in (["so421"], ["so421", "low421"]) or family + "421" not in pilots:
        raise ValueError("Invalid SO pilot selection")
    so = [f"{family}{seed}" for seed in SEEDS]
    return {"SO": so, "O": [f"o{s}" for s in SEEDS], "OD": [f"od{s}" for s in SEEDS],
            "S0 only": [n + "_s0" for n in so], "O only": [n + "_o" for n in so]}


def _test(rows, key=None):
    # paired counts wins for the second argument relative to the first.
    n, w, l, p = paired(rows, "right", "left", key)
    return dict(n=n, wins=w, losses=l, ties=n-w-l, p=p)


def compare(left, right):
    """Pair on item identity and seed, then sign each item's net change across seeds."""
    items = left[0].keys()
    result, pooled = {}, []
    for seed, a, b in zip(SEEDS, left, right, strict=True):
        if not a.keys() == b.keys() == items:
            raise ValueError("Mismatched paired item identities across fits")
        rows = [dict(item=k, left=a[k], right=b[k]) for k in items]
        result[str(seed)] = _test(rows)
        pooled.extend(rows)
    return dict(result, pooled=_test(pooled), shared=_test(pooled, lambda row: row["item"]))


def documents(record, losses):
    docs = {}
    for mode in MODES:
        short = np.asarray(record["text"][mode], dtype=float)
        long = np.asarray(losses[mode], dtype=float)
        if (short.shape != (32,) or long.shape != (8, 2048)
                or any(not np.isfinite(x).all() or (x < 0).any() for x in (short, long))):
            raise ValueError("Invalid B4 document losses")
        docs[mode + "512"] = short
        docs[mode + "2048"] = long.mean(axis=1)
        docs[mode + "_late"] = long[:, 1024:].mean(axis=1)
    return docs


def _ci(x):
    result = pointers.paired_deltas(x)
    return {k: result[k] for k in ("n", "mean", "ci95")}


def _average(docs, names):
    return {k: np.mean([docs[n][k] for n in names], axis=0) for k in docs["frozen"]}


def _spread(x):
    return dict(mean=mean(x), sd=stdev(x), min=min(x), max=max(x))


def _metrics(info, record, ref, kl, base):
    result = {k: info[k] for k in SIZES if k != "strict"}
    result.update(strict=info["joins"]["strict"], equals=info["equals"]["fault_either"],
                  normal=info["orders"]["normal"], reversed=info["orders"]["reversed"])
    for key, size in SIZES.items():
        flags = record["primary"][key]
        if (len(flags) != size or flags.keys() != ref["primary"][key].keys()
                or sum(flags.values()) != result[key]):
            raise ValueError(f"Changed B4 {key} panel")
    if record["manifest"] != ref["manifest"] or record["backend"] != ref["backend"]:
        raise ValueError("Different text manifest or decoder backend")
    if not (0 <= kl < math.inf and base > 0):
        raise ValueError("Invalid validation KL")
    return dict(result, kl=kl, kl_pct=100 * kl / base)


def summarize(selection, endpoint, measure):
    arms = groups(selection)
    joints = [*selection["pilots"], *arms["SO"][1:]]
    names = ["frozen", *arms["O"], *arms["OD"], *joints]
    names.extend(n + suffix for suffix in ("_s0", "_o") for n in joints)
    stats, data, docs, text = {}, {}, {}, {}
    for name in names:
        info, record = endpoint(name)
        valid, losses = measure(name)
        if name == "frozen":
            base = valid["kl"]
        data[name] = record
        stats[name] = _metrics(info, record, data["frozen"], valid["kl"], base)
        docs[name] = documents(record, losses)
        for mode in MODES:
            k = mode + "512"
            delta = (docs[name][k] - docs["frozen"][k]).mean()
            if not math.isclose(delta, info["text"][mode]["mean"], abs_tol=1e-12, rel_tol=0):
                raise ValueError("Changed 512-label text drift")
    for group, members in arms.items():
        docs[group] = _average(docs, members)
    for name, values in docs.items():
        text[name] = {}
        for k, x in values.items():
            ci = dict(nll=_ci(x), delta=_ci(x - docs["frozen"][k]))
            text[name][k] = ci
            if name in stats:
                stats[name][k] = ci["nll"]["mean"]
                stats[name]["delta_" + k] = ci["delta"]["mean"]
    seeds = {g: {k: _spread([stats[n][k] for n in members]) for k in stats["frozen"]}
             for g, members in arms.items()}

    def flags(group, panel):
        return [data[n]["primary"][panel] for n in arms[group]]

    pairs = {f"{a} vs {b}": {k: compare(flags(a, k), flags(b, k)) for k in ("strict", "ptc")}
             for a, b in CONTRASTS}
    deltas = {f"{a} vs {b}": {k: _ci(x - docs[b][k]) for k, x in docs[a].items()}
              for a, b in CONTRASTS}
    overlap, interaction = {}, {}
    for joint in [*joints, "SO"]:
        s, o = ("S0 only", "O only") if joint == "SO" else (joint + "_s0", joint + "_o")
        interaction[joint] = {k: _ci((x - docs[s][k]) - (docs[o][k] - docs["frozen"][k]))
                              for k, x in docs[joint].items()}
        if joint != "SO":
            parts = b2_stats.stack_overlap(data[o], data[s], data[joint])
            overlap[joint] = {k: dict(both=p["both"], s0=p["state"], o=p["d"], neither=p["neither"])
                              for k, p in parts.items()}
    return dict(groups=arms, endpoints=stats, seeds=seeds, text=text, pairs=pairs, deltas=deltas,
                overlap=overlap, interaction=interaction)


def analyze():
    from .b4_measure import measure
    from .b4_stage import endpoint, verify_selection

    return summarize(verify_selection(), endpoint, measure)


def _label(name):
    if name == "frozen":
        return "Frozen"
    arm, _, half = name.partition("_")
    prefix, seed = arm[:-3], arm[-3:]
    title = "SO low" if prefix == "low" else prefix.upper()
    return f"{title} {seed}" + (f" · {half.upper()} only" if half else "")


LOGIC = dict(normal="Normal /80", reversed="Reversed /80", logic="Both /80", reach="Reach /40",
             join="Join /40", strict="Strict /40", equals=".equals() /40")
PTC = dict(ptc="PTC /172", train="Dev /48", evaluation="Eval /124", heldout="Held /40",
           store="Store /84", switches="Switch /20", a1="A1 /84")
LABELS = dict(**LOGIC, **PTC, kl="KL", kl_pct="KL left %")


def _spread_rows(seeds):
    labels = LABELS.copy()
    for suffix, band in BANDS.items():
        for mode in MODES:
            k = mode + suffix
            labels[k] = f"{mode.upper()} {band}"
            labels["delta_" + k] = "Δ " + labels[k]
    for key, label in labels.items():
        places = 7 if key == "kl" else 2 if key in LABELS else 5
        cells = []
        for row in seeds.values():
            v = row[key]
            cells.append(f"{v['mean']:.{places}f} ± {v['sd']:.{places}f} "
                         f"[{v['min']:.{places}f}, {v['max']:.{places}f}]")
        yield [label, *cells]


def _text_rows(report, suffix):
    for name, cols in report["text"].items():
        row = [name if name in report["groups"] else _label(name)]
        for mode in MODES:
            cell = cols[mode + suffix]
            lo, hi = cell["nll"]["ci95"]
            row.extend([f"{cell['nll']['mean']:.5f} [{lo:.5f}, {hi:.5f}]",
                        "—" if name == "frozen" else stage.interval(cell["delta"])])
        yield row


def _overlap_rows(report):
    for name, panels in report["overlap"].items():
        for key, title in PANEL.items():
            cells = [panels[key][c] for c in ("both", "s0", "o", "neither")]
            yield [_label(name), title, *(f"{v['passed']}/{v['n']}" if v["n"] else "—" for v in cells)]


def tables(report):
    rows = report["endpoints"]
    yield "## Per-seed execution and validation"
    chosen = ", ".join(map(_label, report["groups"]["SO"]))
    yield (f"The three-seed SO series uses {chosen}. S0 only and O only use the corresponding "
           "joint fit with its other surface disabled. O 421 and OD 421 are archived controls. "
           "The Both column counts LOGIC-V2 passes in both orders. Strict joins require the "
           "correct root owner call in both. The .equals() column counts joins with that "
           "fault in either order.")
    for panel in (LOGIC, PTC):
        yield stage.table("Arm|" + "|".join(panel.values()),
                          ([_label(n), *(r[k] for k in panel)] for n, r in rows.items()))
    yield ("KL left is 100 × masked validation KL / Frozen KL. The historical 512-label "
           "screen requires mean drift ≤ +0.05 nats on both boundaries and A1 ≥ 75/84. "
           "The SO pilot uses a separate +0.010 BOS budget.")
    yield stage.table("Arm|KL|KL left %|Δ bare|Δ BOS|Prior screen",
                      ([_label(n), f"{r['kl']:.7f}", f"{r['kl_pct']:.2f}", f"{d['bare']:+.5f}",
                        f"{d['bos']:+.5f}", "Pass" if stage.execution.safe(d, r["a1"]) else "Fail"]
                       for n, r in rows.items()
                       for d in ({m: r["delta_" + m + "512"] for m in MODES},)))

    yield "## Variation across seeds"
    yield ("Each cell gives mean ± sample SD [min, max] across the three fits. Repeated "
           "deterministic outcomes can have zero spread. The seeds reuse the same evaluation items.")
    yield stage.table("Metric|" + "|".join(report["seeds"]), _spread_rows(report["seeds"]))
    yield "### Totals over three seed–item pairs per item"
    yield stage.table("Arm|Strict /120|PTC /516|Held /120|Store /252|.equals() /120|A1 /252",
                      ([group, *(sum(rows[n][key] for n in members)
                                 for key in ("strict", "ptc", "heldout", "store", "equals", "a1"))]
                       for group, members in report["groups"].items()))

    yield "## Paired execution tests"
    yield ("Cells show first-arm wins/losses (two-sided exact p) on the same items. "
           "McNemar tests use discordances within each seed and in the pooled seed–item "
           "pairs. The pooled counts repeat each item three times, so their nominal p-values "
           "can overstate the evidence. The shared-item sensitivity test sums the three pass "
           "differences per item, then applies an exact sign test. Zero sums are ties. "
           "P-values are unadjusted.")
    yield stage.table("Pair|Sample · joins/PTC|Strict joins|PTC",
                      ([label, sample, *(stage.wl(pair[k][key]) for k in ("strict", "ptc"))]
                       for label, pair in report["pairs"].items()
                       for key, sample in (("421", "421 · 40/172"), ("422", "422 · 40/172"),
                                           ("423", "423 · 40/172"), ("pooled", "Pooled · 120/516"),
                                           ("shared", "Shared · 40/172"))))

    yield "## SO component overlap"
    yield ("Each cell gives joint passes / items classified by which isolated halves pass. "
           "The last column shows joint-only gains. Failures in the other columns count "
           "lost successes. A dash marks an empty set.")
    yield stage.table("Joint fit|Panel|Both|Only S0|Only O|Neither", _overlap_rows(report))
    yield "## Paired document retention"
    yield ("NLL is in nats per label. Δ subtracts Frozen. Brackets give percentile 95% intervals "
           "from 20,000 paired document resamples with NumPy `default_rng(421)`. The last five "
           "rows average each document across the three fits before resampling. These intervals "
           "describe document variation conditional on the fits.")
    for suffix, band in BANDS.items():
        size = 32 if suffix == "512" else 8
        yield f"### Labels {band} on {size} documents"
        yield stage.table("Arm|Bare NLL [95%]|Δ bare [95%]|BOS NLL [95%]|Δ BOS [95%]",
                          _text_rows(report, suffix))
    yield "### Paired differences between three-seed averages"
    yield ("Subtract the second arm from the first within each document after averaging "
           "over seeds. Negative favors the first arm.")
    yield stage.table("Pair|Labels|Δ bare [95%]|Δ BOS [95%]",
                      ([pair, band, *(stage.interval(values[m + suffix], places=6) for m in MODES)]
                       for pair, values in report["deltas"].items()
                       for suffix, band in BANDS.items()))
    yield "### Non-additivity of the two components"
    yield ("Each paired interaction is joint NLL − S0-only NLL − O-only NLL + Frozen NLL. "
           "Negative values mean the two components together incur lower NLL than their "
           "separate changes predict.")
    yield stage.table("Fit|Labels|Bare interaction [95%]|BOS interaction [95%]",
                      (["SO" if n == "SO" else _label(n), band,
                        *(stage.interval(values[m + suffix], places=6) for m in MODES)]
                       for n, values in report["interaction"].items()
                       for suffix, band in BANDS.items()))


def main():
    from .b4_stage import ROOT

    report = analyze()
    markdown = "\n\n".join(tables(report)) + "\n"
    (ROOT / "stats.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    (ROOT / "tables.md").write_text(markdown, encoding="utf8", newline="\n")
    print(len(report["endpoints"]), "endpoints,", len(report["pairs"]), "contrasts")


if __name__ == "__main__":
    main()
