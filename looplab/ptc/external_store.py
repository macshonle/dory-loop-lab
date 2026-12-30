"""CPU-only A5 scoring on the locked evidence and one-shot program panels."""

import json
import math
from operator import itemgetter

from ..fetch import digest
from ..store import probe
from . import (
    baseline,
    baseline_scores,
    confirm,
    depth_archive,
    greedy,
    measure,
    store_control,
    store_scores,
)
from .grading import BUCKETS
from .sandbox import compact

SUPPLIED = "be70e2a1c5b451d0e806407e691ce71ffd28637406f5b985baa99325fdcd6cb7"
BASELINE = "7e26358d1fc3d3b025eea0bbe67cfcc956cd1044c6d4070d39ac824509b32fdd"
DORY_TRIALS = "40c985a2cbec578f2c03c8cddab7eb82925f6d437c5778944d01dac6616bc59a"
MODELS = ("K2", "K4", "Qwen")
LABELS = dict(
    zip(
        store_scores.LADDER,
        ("Five choices", "Free-form", "Program", "Autonomous"),
        strict=True,
    )
)
SUBJECT = itemgetter("split", "qid", "pid", "world")


def _store_trials(pairs, plan, outputs, forced):
    prompts = [probe.prompt(c, w) for c, w in pairs]
    if len(set(prompts)) != len(pairs) or set(prompts) != forced.keys():
        raise ValueError("Missing, duplicate or extra forced-choice inputs")
    for i, (case, world) in enumerate(pairs):
        decision = forced[prompts[i]]
        scores = decision["scores"]
        if (
            set(scores) != set(probe.LETTERS)
            or not all(map(math.isfinite, scores.values()))
            or max(probe.LETTERS, key=scores.get) != decision["choice"]
        ):
            raise ValueError("Invalid forced-choice decision")
        target = case["gold"] if world == "original" else case["edited"]
        row = {key: case[key] for key in ("split", "qid", "pid")}
        row.update(
            world=world,
            forced=decision["choice"] == target,
            choice=decision["choice"],
            scores=scores,
        )
        for arm, _, _, texts in plan:
            row[arm], row[arm + "_trial"] = store_scores.supplied(
                arm, outputs[arm, texts[i]], case[world + "_text"]
            )
        yield row


def _one_shot(requests, cases, db, edited, outputs):
    by_id = {(case["qid"], case["pid"]): case for case in cases}
    # The two K plans have the same text. Traverse only one copy. The
    # single-pass model has no configured loop count.
    for ident, k, shot, text in requests:
        if (k, shot) != (4, 1):
            continue
        generated = outputs[ident["family"] + "-1", text]
        for instance in baseline_scores.instances(ident, by_id, db, edited):
            row = baseline_scores.score(ident, None, 1, generated, *instance)
            del row["latency_s"]
            yield row


def _save(path, rows):
    raw = "".join(compact(row) + "\n" for row in rows).encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Execution replay changed for {path.name}")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)
    return digest(path)


def grade(root, cases, db, edited, outputs, forced):
    """Align by canonical pre-template prompt. Replays must reproduce receipts."""
    pairs, supplied = store_control.design(cases)
    plan, requests = baseline.design(cases)
    if greedy.fingerprint(supplied) != SUPPLIED or greedy.fingerprint(plan) != BASELINE:
        raise ValueError("Unmatched Sprint 03 or A1 panel")
    autonomous = any(arm not in store_control.ARMS for arm, _ in outputs)
    expected = {(arm, s) for arm, _, _, texts in supplied for s in texts}
    if autonomous:
        expected.update(
            (arm, s)
            for arm, k, _, texts in plan
            if k == 4 and arm.endswith("-1")
            for s in texts
        )
    if outputs.keys() != expected or any(
        x["stop"] not in ("eos", "cap") for x in outputs.values()
    ):
        raise ValueError("Missing, extra or invalid one-shot generations")
    root.mkdir(parents=True, exist_ok=True)
    hashes = {
        "supplied": _save(
            root / "supplied.jsonl", _store_trials(pairs, supplied, outputs, forced)
        )
    }
    if autonomous:
        hashes["autonomous"] = _save(
            root / "autonomous.jsonl", _one_shot(requests, cases, db, edited, outputs)
        )
    return hashes


def _key(row):
    if row["family"] == "store":
        return ("store", *SUBJECT(row))
    return tuple(
        row[k] for k in ("family", "split", "template", "seed", "renamed", "world")
    )


def _align(groups, key, n):
    """Align on trial identity, never the iteration order of the journals."""
    indices = [{key(row): row for row in group} for group in groups]
    if (
        len(groups) != 3
        or any(len(g) != n for g in groups)
        or any(len(i) != n or i.keys() != indices[0].keys() for i in indices)
    ):
        raise ValueError("Duplicate or unpaired panel items")
    return [dict(zip(MODELS, (i[k] for i in indices), strict=True)) for k in indices[0]]


def _test(rows, left="K4", right="Qwen", group=None):
    return depth_archive.test_cell(
        confirm.paired(rows, left, right, itemgetter(group) if group else None),
        clustered=group == "template",
    )


def _rate(n, d):
    return f"{n}/{d} ({n / d:.1%})"


def _comparison(name, rows, group=None):
    counts = " | ".join(str(sum(r[m] for r in rows)) for m in MODELS)
    return f"| {name} | {len(rows)} | {counts} | {_test(rows, group=group)} |"


def _evidence(groups):
    controls = _align(groups, SUBJECT, 84)
    switches = _align(
        [store_scores.switches(g) for g in groups], itemgetter("qid", "pid"), 20
    )
    originals = [r for r in controls if r["K4"]["world"] == "original"]
    if len(originals) != 64:
        raise ValueError("Unexpected number of original subjects")
    cuts = (
        ("All snapshots", controls),
        ("Originals", originals),
        ("Switches", switches),
    )
    yield "### Supplied evidence and autonomous lookup"
    yield ""
    yield "The same 64 subjects supply 84 snapshots. A switch requires success on both the base and edited records of one subject. Each autonomous script is executed unchanged in both worlds. Supplied responses receive the current record in the prompt. Exact strings retain whitespace, punctuation and case. Program scores require a working return. Autonomous scores also require ordered, trace-verified evidence."
    yield ""
    yield "A uniform letter guess has probability 20% per forced decision and two independent guesses have probability 4% of a correct switch. Free text and programs have no uniform guessing distribution. An autonomous constant return without tool evidence has zero verified chance."
    yield ""
    yield "Cells give passes out of N. W/L favors Qwen over Dory K4 with a two-sided exact p-value. The 84-snapshot rows sign net changes within 64 subjects. Originals and switches use exact McNemar on subjects."
    yield ""
    yield "| Slice and format | N | K2 | K4 | Qwen | W/L, p |"
    yield "|---|---:|---:|---:|---:|---:|"
    for label, cut in cuts:
        for arm, kind in LABELS.items():
            values = [
                {"qid": r["K4"]["qid"], **{m: r[m][arm] for m in MODELS}} for r in cut
            ]
            yield _comparison(f"{label} · {kind}", values, "qid")
    yield ""
    yield "Within Qwen, W/L favors autonomous lookup. The final column signs the net difference for each property."
    yield ""
    yield "| Qwen comparison | 84 snapshots by subject | 64 originals | 20 switches | 84 snapshots by property |"
    yield "|---|---:|---:|---:|---:|"
    for arm in store_scores.LADDER[:-1]:
        tests = [_test([r["Qwen"] for r in cut], arm, "auto", "qid") for _, cut in cuts]
        tests.append(_test([r["Qwen"] for r in controls], arm, "auto", "pid"))
        yield f"| {LABELS[arm]} → autonomous | " + " | ".join(tests) + " |"
    yield ""
    yield "Forced scoring uses the first answer position and cannot truncate. The other supplied formats allow 256 generated tokens."
    yield ""
    yield "| Supplied caps | K2 | K4 | Qwen |"
    yield "|---|---:|---:|---:|"
    for arm in store_control.ARMS:
        caps = [
            _rate(sum(r[arm + "_trial"].get("failure") == "cap" for r in g), len(g))
            for g in groups
        ]
        yield f"| {LABELS[arm]} | " + " | ".join(caps) + " |"


def _programs(pairs):
    rows = []
    for pair in pairs:
        source = pair["K4"]
        valid = {
            m: depth_archive.stage(r) in ("runtime", "complete")
            for m, r in pair.items()
        }
        complete = {m: r["trial"]["ok"] for m, r in pair.items()}
        rows.append(
            {
                "family": source["family"],
                "template": (source["family"], source.get("template")),
                "renamed": source.get("renamed"),
                "split": source["split"],
                "valid": valid,
                "complete": complete,
                **{m: r["bucket"] == "pass" for m, r in pair.items()},
            }
        )
    yield "### One-shot programs"
    yield ""
    yield "The 84 autonomous store attempts above contribute once to the 172 attempts here. The other 88 test knowledge and workflow fixtures. Each row pairs the same split, task, API naming and hidden world. W/L favors Qwen over K4, followed by unadjusted two-sided exact McNemar p. The final checks group correlated trials."
    yield ""
    yield "| Slice | N | K2 | K4 | Qwen | W/L, p |"
    yield "|---|---:|---:|---:|---:|---:|"
    for family, part in depth_archive.strata(rows):
        yield _comparison(family, part)
        if family == "Store":
            for split, name in (
                ("popqa_tail", "PopQA tail"),
                ("post_cutoff", "USGS"),
                ("counterfactual", "Counterfactual worlds"),
            ):
                yield _comparison(
                    f"Store · {name}", [r for r in part if r["split"] == split]
                )
        if family in ("Knowledge", "Workflow"):
            for split in ("train", "heldout"):
                for renamed, name in [(False, "original"), (True, "renamed")]:
                    yield _comparison(
                        f"{family} · {split} · {name}",
                        [
                            r
                            for r in part
                            if r["split"] == split and r["renamed"] == renamed
                        ],
                    )
    yield ""
    yield "One primary outcome per attempt follows the original six-bucket taxonomy. Caps are already in the runtime or budget column. The 136 distinct prompts count a reused script once, including when two timeout outcomes or both catalog snapshots are graded."
    yield ""
    yield "| Model | Extract / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong value | Pass | Capped attempts | Capped prompts |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for m in MODELS:
        outcomes = [p[m] for p in pairs]
        counts = measure.counters(outcomes)
        prompts = {}
        for row in outcomes:
            key = _key(row)
            if row["family"] == "workflow":
                key = (*key[:3], row["seed"] // 2, row["renamed"])
            elif row["family"] == "store":
                key = key[:-1]
            value = (row["script_sha256"], row["stop"])
            if prompts.setdefault(key, value) != value:
                raise ValueError("Shared prompt produced different scripts")
        if len(prompts) != 136:
            raise ValueError("Unexpected number of public prompts")

        capped = _rate(sum(r["stop"] == "cap" for r in outcomes), len(outcomes))
        distinct = _rate(sum(s == "cap" for _, s in prompts.values()), len(prompts))
        yield (
            f"| {m} | "
            + " | ".join(str(counts[k]) for k in BUCKETS)
            + f" | {capped} | {distinct} |"
        )
    yield ""
    yield "The following breakdown isolates autonomous store attempts. A normal VM return can still fail verification. Both the cap count and the normal-return count overlap the six primary outcomes."
    yield ""
    yield "| Store only | Extract / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong value | Pass | Capped | Normal VM return |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for m in MODELS:
        store = [p[m] for p in pairs if p[m]["family"] == "store"]
        if store:
            counts = measure.counters(store)
            caps = _rate(sum(r["stop"] == "cap" for r in store), len(store))
            normal = _rate(sum(r["trial"]["ok"] for r in store), len(store))
            cells = [m, *[str(counts[k]) for k in BUCKETS], caps, normal]
            yield "| " + " | ".join(cells) + " |"
    yield ""
    yield "Valid means uncapped, extractable and parsed. Completed additionally requires a normal VM return. Each conditional row filters on both compared models, so the rows can have different denominators. These selected subsets describe failures and cannot establish a causal effect of depth. Template tests sign the net change per template, treating all catalog trials as one group."
    yield ""
    yield "| Comparison | Paired cohort | N | Left passes | Right passes | Right W/L, p | By template W/L, p |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for left, right in (("K2", "K4"), ("K4", "Qwen")):
        for gate in ("all", "valid", "complete"):
            part = [
                r for r in rows if gate == "all" or (r[gate][left] and r[gate][right])
            ]
            tests = [_test(part, left, right), _test(part, left, right, "template")]
            yield (
                f"| {left} → {right} | {gate} | {len(part)} | {sum(r[left] for r in part)} | {sum(r[right] for r in part)} | "
                + " | ".join(tests)
                + " |"
            )


def tables(qwen_root, k2_root):
    def read(path):
        return [json.loads(s) for s in path.read_bytes().splitlines()]

    supplied = store_control.OUT / "trials.jsonl"
    if digest(supplied) != DORY_TRIALS:
        raise ValueError("Unexpected A1 receipts")
    archive = depth_archive.verified(depth_archive.SOURCE)
    groups = [[r for r in archive if r["k"] == k and r["shot"] == 1] for k in (2, 4)]
    groups.append(read(qwen_root / "autonomous.jsonl"))
    pairs = _align(groups, _key, 172)
    evidence = [
        read(k2_root / "supplied.jsonl"),
        read(supplied),
        read(qwen_root / "supplied.jsonl"),
    ]
    for model, group in zip(MODELS, evidence, strict=True):
        store = {
            SUBJECT(r[model]): r[model]["bucket"] == "pass"
            for r in pairs
            if r[model]["family"] == "store"
        }
        for row in group:
            hit = store.pop(SUBJECT(row))
            if row.setdefault("auto", hit) != hit:
                raise ValueError("Inconsistent autonomous score")
        if store:
            raise ValueError("Store snapshots missing")
    return "\n".join([*_evidence(evidence), "", *_programs(pairs)]) + "\n"
