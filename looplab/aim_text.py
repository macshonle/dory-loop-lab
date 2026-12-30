"""Reconstruct Stage A text tables from matched seed-by-document losses."""

import argparse
from pathlib import Path

import numpy as np

from .aim_schedule import BASE, NEW, ROOT, SEEDS, SYSTEMS, read, save
from .fetch import digest
from .pointers import paired_deltas

SHORT = ("rest", "last32")
LONG = ("rest", "65-128", "129-256", "257-512")
NAMES = {"frozen": "Frozen", "s0": "S0", "D": "D", "s0-D": "J",
         "offset": "O", "s0-offset": "SO", "offset-D": "OD", "decoupled": "J*"}
COMPARISONS = (
    ("offset", "s0"), ("offset", "D"), ("offset-D", "D"), ("offset-D", "s0-D"),
    ("s0-offset", "s0"), ("s0-offset", "offset"), ("offset-D", "offset"),
    ("offset-D", "decoupled"),
)


def samples(records, keys, count):
    if [row["seed"] for row in records] != list(SEEDS):
        raise ValueError("Incorrect seed order")
    valid = []
    for row in records:
        folder = Path(row.get("path") or row["folder"])
        if digest(folder / "last.pt") != (row.get("checkpoint") or row["digest"]):
            raise ValueError("Checkpoint changed")
        s = read(folder / "summary.json")
        if s["targets"] != 64000 or s["config"]["seed"] != row["seed"]:
            raise ValueError("Bad budget or seed")
        valid.append([s["valid"][k] for k in keys])
    x = np.asarray(valid, dtype=np.float64)
    if x.shape != (3, len(keys), count) or not np.isfinite(x).all():
        raise ValueError("Incomplete text validation")
    return x


def stats(sample):
    # Rows are seeds. The unit of resampling is a matched window/document.
    x = np.asarray(sample)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected seed by item matrix")
    result = paired_deltas(x.mean(0))
    return dict(mean=result["mean"], ci95=result["ci95"], n=result["n"],
                seeds=x.mean(1).tolist())


def paired(x):
    return [stats(b) for b in x.transpose(1, 0, 2)]


def table(header, body):
    def line(row):
        if len(row) != len(header):
            raise ValueError("Mismatched columns")
        return "| " + " | ".join(map(str, row)) + " |"
    return "\n".join([line(header), line(["---"] + ["---:"]*(len(header)-1)),
                      *[line(row) for row in body]])


def ci(d):
    lo, hi = d["ci95"]
    return f"{d['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}]"


def short_refs(system, block):
    if system == "k4":
        b1 = read(Path("runs/b05/b1.json"))
        prior = {k: b1[k]["final"] for k in BASE}
        frozen = read(Path(prior["D"][0]["folder"]) / "summary.json")["frozen"]
    elif system == "qwen":
        prior = read(Path("runs/b07/curve.json"))["main"]
        frozen = read(Path("runs/b07/frozen.json"))["curve"]
    else:
        prior = block
        frozen = read(Path(block["frozen"]["path"]) / "summary.json")["valid"]
    return dict(frozen=np.asarray([[frozen[k] for k in SHORT]]),
                **{a: samples(prior[a], SHORT, 128) for a in BASE})


def short():
    data = read(ROOT / "a1.json")
    out, curves, points, contrasts, seeds = {}, [], [], [], []
    for sys in SYSTEMS:
        item = data[sys]
        name = sys.upper() if sys != "qwen" else "Qwen"
        for rate, rec in sorted(item["sweep"].items(), key=lambda x: float(x[0])):
            if digest(Path(rec["path"]) / "last.pt") != rec["checkpoint"]:
                raise ValueError("Sweep identity")
            curves.append([name, rate, f"{rec['score']:.5f}", f"{rec['last']:.5f}",
                           "selected" if rate == item["best"] else ""])
        x = short_refs(sys, item)
        x["offset"] = samples(item["offset"], SHORT, 128)
        stats_by_arm = out[sys] = {}
        for k, v in x.items():
            a = stats_by_arm[k] = paired(v)
            points.append([name, NAMES[k], *[f"{i['mean']:.5f}" for i in a]])
            if k != "frozen":
                seeds.append([name, NAMES[k], *[f"{u:.5f}" for b in a for u in b["seeds"]]])
            if k != "offset":
                diffs = stats_by_arm["offset-" + k] = paired(x["offset"] - v)
                contrasts.append([name, "O − " + NAMES[k], *map(ci, diffs)])
    save("a1-stats", out)
    return dict(
        sweep=table(["Model", "Rate", "5–64", "33–64", "Selection"], curves),
        main=table(["Model", "Arm", "5–64", "33–64"], points),
        pairs=table(["Model", "Contrast", "5–64 [95%]", "33–64 [95%]"], contrasts),
        seeds=table(["Model", "Arm", "5+ 421", "422", "423", "33+ 421", "422", "423"], seeds))


def persistence(x):
    """Loss of gain vs frozen. Positive means the advantage faded by the late band."""
    baseline = x["frozen"]
    drops = {}
    for k in ("s0", "offset"):
        early = baseline[:, 0] - x[k][:, 0]
        late = baseline[:, 3] - x[k][:, 3]
        drops[k] = early - late
    a, b = drops["offset"], drops["s0"]
    return {k: stats(v) for k, v in (("O", a), ("S0", b), ("O-S0", a-b))}


def long(extra=True):
    data = read(ROOT / "a2-controls.json")
    out, tables = {}, {}
    cols = ["5–64", "65–128", "129–256", "257–512"] + (["513–1,024"] if extra else [])
    drop, abs_rows, seed_rows = [], [], []
    for sys, backbone in (("k4", "dory"), ("qwen", "qwen")):
        meta = data[sys]
        ix = []
        if extra:
            z = read(ROOT / "extra" / (backbone + ".json"))
            ix = z["manifest"]["valid_indices"]
            tail = z["results"]
        base = (read(Path(meta["frozen"]["path"]) / "summary.json")["valid"] if sys == "k4" else
                read(Path("runs/b06/bare.json"))["results"]["frozen"]["long"])
        results = out[sys] = {}
        by_arm = {}
        diffs = []
        arms = ["frozen", *BASE, *(["decoupled"] if sys == "k4" else []), *NEW]
        for m in ("long", "reset"):
            label = ("K4" if sys == "k4" else "Qwen") + " " + m
            x = {"frozen": np.asarray([[base[k] for k in LONG]])}
            more = {}
            if extra:
                more["frozen"] = np.asarray([tail["frozen"]["metrics"]["513-1024"]])
            for k in arms[1:]:
                x[k] = samples(meta[m][k], LONG, 32)
                if extra:
                    last = []
                    for rec in meta[m][k]:
                        a = tail[f"{m}-{k}-{rec['seed']}"]
                        if a["checkpoint"] != rec["checkpoint"] or len(a["prefix_512"]) != len(ix):
                            raise ValueError("Wrong optional endpoint")
                        last.append(a["metrics"]["513-1024"])
                    more[k] = np.asarray(last)
            by_arm[m] = x, more
            screen = results[m] = {}
            for k in arms:
                a = screen[k] = paired(x[k]) + ([stats(more[k])] if extra else [])
                if k == "frozen" and m == "reset":
                    continue
                abs_rows.append([label if k != "frozen" else label.split()[0],
                                 NAMES[k], *[f"{v['mean']:.5f}" for v in a]])
                if k != "frozen":
                    for i, seed in enumerate(SEEDS):
                        seed_rows.append([label, NAMES[k], seed, *[f"{v['seeds'][i]:.5f}" for v in a]])
            for a, b in COMPARISONS:
                if b not in x:
                    continue
                delta = paired(x[a]-x[b])
                if extra:
                    delta.append(stats(more[a]-more[b]))
                screen[f"{a} vs {b}"] = delta
                diffs.append([m, f"{NAMES[a]} − {NAMES[b]}", *map(ci, delta)])
            d = screen["drop"] = persistence(x)
            drop.append([label, ci(d["O"]), ci(d["S0"]), ci(d["O-S0"])])
        tables[sys] = table(["Train", "Contrast", *cols], diffs)
        interactions = results["long-reset"] = {}
        for k in arms[1:]:
            delta = paired(by_arm["long"][0][k] - by_arm["reset"][0][k])
            if extra:
                delta.append(stats(by_arm["long"][1][k] - by_arm["reset"][1][k]))
            interactions[k] = delta
        tables[sys + "-change"] = table(["Arm", *cols],
                                         [[NAMES[k], *map(ci, v)] for k, v in interactions.items()])
    save("a2-stats", out)
    tables["abs"] = table(["Model", "Arm", *cols], abs_rows)
    tables["drop"] = table(["Model", "O drop", "S0 drop", "O drop − S0 drop"], drop)
    tables["seeds"] = table(["Model", "Arm", "Seed", *cols], seed_rows)
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", choices=("a1", "a2"))
    p.add_argument("--no-extra", action="store_true")
    args = p.parse_args()
    save(args.table + "-tables", short() if args.table == "a1" else long(not args.no_extra))


if __name__ == "__main__":
    main()
