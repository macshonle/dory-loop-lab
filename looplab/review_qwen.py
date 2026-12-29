"""CPU-only B5.4b PTC spacing sensitivity. Never overwrite official trials."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

from . import qwen_eval as ev, qwen_metrics as metrics
from .ptc import greedy, sandbox

SEAL = "4fbd5e80aeaf6846502c45147b81389af5864d3e7dbd966ee9d9dbaeb55bdcc3"
# Identical to RAZER-UPDATE-07-SPACING-UNIFORM. Never inspect pass flags to edit.
GAP = re.compile(r"""(?:wdt:P[0-9]+|wdt:["']\s*\+\s*[\w$]+\.pid\s*\+\s*["'])(?=\?value\b)""")
QUERY = re.compile(r"wdt:P[0-9]+(?=\?value\b)")


def patch(text):
    return GAP.sub(lambda m: m[0] + " ", text)


def audit(before, after):
    counts = Counter()
    for a, b in zip(before, after, strict=True):
        if (any(a.get(k) != b.get(k) for k in metrics.PTC_ID)
                or a["stop"] != b["stop"]):
            raise ValueError("Changed PTC identity or stop")
        old, new = a["trial"]["events"], b["trial"]["events"]
        hits = [i for i, e in enumerate(old) if QUERY.search(sandbox.compact(e["args"]))]
        if any(QUERY.search(sandbox.compact(e["args"])) for e in new):
            raise ValueError("Missed missing separator")
        if a["script_sha256"] == b["script_sha256"]:
            if a != b:
                raise ValueError("Unmodified trial changed")
            continue
        counts["edited_trials"] += 1
        if hits:
            i = hits[0]
            expected = QUERY.sub(lambda m: m[0] + " ", sandbox.compact(old[i]["args"]))
            if (old[:i] != new[:i] or old[i]["name"] != new[i]["name"]
                    or expected != sandbox.compact(new[i]["args"])):
                raise ValueError("Unexpected change before or at query")
            counts["reached"] += 1
            counts["accepted"] += int(new[i]["response"]["ok"])
            counts[a["family"]] += 1
        elif old != new or a["bucket"] != b["bucket"]:
            raise ValueError("Unreached query affected trial")
        counts["gained"] += int(a["bucket"] != "pass" and b["bucket"] == "pass")
        counts["lost"] += int(a["bucket"] == "pass" and b["bucket"] != "pass")
    return dict(counts)


def replay(plan, folder, raw):
    sources, _ = ev._journal(plan, folder)
    prompts = {s for _, s in plan.requests}
    original = {s: dict(text=sources[s]["text"], stop=sources[s]["stop"]) for s in prompts}
    edited = {s: dict(row, text=patch(row["text"])) for s, row in original.items()}
    if len(original) != 136 or list(ev._baseline(plan, original)) != raw["ptc"]:
        raise ValueError("Official PTC checksum or count mismatch")
    trials = list(ev._baseline(plan, edited))
    if sandbox.compact(trials) != sandbox.compact(list(ev._baseline(plan, edited))):
        raise ValueError("Spacing replays disagree")
    counts = audit(raw["ptc"], trials)
    counts.update(scripts=sum(original[s] != edited[s] for s in prompts))
    return dict(raw, ptc=trials), counts


def endpoints(root):
    b6, b7 = Path("runs/b06/eval"), Path("runs/b07")
    return {
        "Frozen": b6 / "frozen", "D": b6 / "D-421",
        "S0": b7 / "eval-1e-5/s0-421", "S0low": b7 / "eval-3e-6/s0-421",
        **{f"low{s}": b7 / f"eval-3e-6/s0-D-{s}" for s in (421, 422)},
        **{f"Joint{s}": root / f"eval-1e-5/s0-D-{s}" for s in (421, 422)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/b08"))
    args = parser.parse_args()
    folders = endpoints(args.root)
    plan = ev.Plan(ev.qwen_fetch.MODEL, Path("data/store-v1"), 8)
    if any(plan.seal(p, False) != SEAL for p in {f.parent for f in folders.values()}):
        raise ValueError("Wrong panel seal")
    official, diagnostic, counts = {}, {}, {}
    for name, folder in folders.items():
        decoder, data = ev._verified(plan, folder, SEAL)
        if name == "Frozen":
            baseline = decoder
        elif decoder != baseline:
            raise ValueError("Decoder changed")
        official[name] = data

    out = args.root / "spacing"
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {n: pool.submit(replay, plan, f, official[n]) for n, f in folders.items()}
        for name, future in futures.items():
            fixed, info = future.result()
            ev._record(out / (name + ".json"), fixed["ptc"])
            diagnostic[name] = fixed
            counts[name] = info
            print(name, info, greedy.fingerprint(fixed["ptc"]), flush=True)
    ev._record(out / "counts.json", counts)
    for key, group in (("official", official), ("diagnostic", diagnostic)):
        summary = {name: metrics.summarize(data) for name, data in group.items()}
        pairs = {
            name: {ref: metrics.paired(base, group[name]) for ref, base in group.items()
                   if ref != name}
            for name in ("Joint421", "Joint422")
        }
        ev._record(out / (key + ".json"), dict(summary=summary, pairs=pairs))
    for name, folder in folders.items():
        if ev._verified(plan, folder, SEAL)[1] != official[name]:
            raise ValueError("Official data changed")


if __name__ == "__main__":
    main()
