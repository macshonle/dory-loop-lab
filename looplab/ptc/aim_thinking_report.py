"""CPU-only aggregate A4 report. Read paired receipts without rerunning any generation."""

import argparse
import json
from collections import Counter
from operator import itemgetter
from pathlib import Path

from ..fetch import digest
from . import aim_thinking as a
from . import confirm, decode_panel, lifted_audit
from .grading import BUCKETS
from .lifted_depth import _header, _rate, _row

LABELS = {
    "sampled": "K4 sampled thinking",
    "k4_thinking": "K4 greedy thinking",
    "k4_pass4": "K4 oracle pass@4",
    "qwen_greedy_thinking": "Qwen greedy thinking",
}
RAZER = "https://github.com/macshonle/dory-loop-lab/blob/81ca9688477a7fbab97fb66e8355d6c5729e1401/reports/QWEN-THINKING-A4.md"
PINS = {
    "K4": "f5596dd58363f8e8d55b4f03b050ab3acdafda7d565f4db788eae3c8ea6cebed",
    "Qwen": "a9612af4061e2794027b0af1402f156c783a278d5cbe98d75968e32b3f18e930",
}


def groups(rows):
    for family in decode_panel.FAMILIES:
        yield (
            "Joins" if family == "logic" else family.title(),
            [r for r in rows if r["family"] == family],
        )
    yield "All", rows


def outcome(row, trial):
    """One mutually exclusive primary outcome per item, including multi-world items."""
    draw = trial["sampled"]
    checks = draw["attempts"]
    buckets = {b for b, _ in checks}
    if (
        any(row[k] != trial[k] for k in ("id", "family", "cluster"))
        or any(row[k] != draw[k] for k in ("emitted", "closed", "stop"))
        or len(checks) != (2 if row["family"] in ("counterfactual", "logic") else 1)
        or not buckets.issubset(BUCKETS)
        or draw["passed"] != row["sampled"]
        or draw["passed"] != (buckets == {"pass"})
    ):
        raise ValueError("Unmatched A4 world checks")
    if row["sampled"]:
        if not row["closed"] or row["stop"] != "eos":
            raise ValueError("Unfinished A4 pass")
        return "pass"
    if row["stop"] == "cap":
        return "cap"
    if not row["closed"]:
        return "unclosed"
    errors = buckets - {"pass"}
    return errors.pop() if len(errors) == 1 else "mixed"


def paired_cell(w, l, p):
    return f"{w}/{l}, {p:.9g}"


def archived_cost(model, arms):
    """Charge each original batch once, including repeated prompt work at pass@4."""
    dest = a.ARCHIVE / "a4" / model
    done = dest / "done.json"
    if digest(done) != PINS[model]:
        raise ValueError("Changed A4 timing journal")
    draws = []
    seconds = 0.0
    for i, pin in enumerate(json.loads(done.read_bytes())["checks"], 1):
        file = dest / f"batch-{i:03}.json"
        if digest(file) != pin:
            raise ValueError("Changed timing batch")
        data = json.loads(file.read_bytes())
        if data["arm"] in arms:
            draws.extend(data["rows"])
            seconds += data["timing"]["wall_s"]
    if len(draws) != 40 * len(arms):
        raise ValueError("Incomplete timing panel")
    return draws, seconds


def sections(rows, replays):
    tagged = [
        dict(r, outcome=outcome(r, t)) for r, t in zip(rows, replays, strict=True)
    ]
    yield "## A4 · Dory K4 sampled thinking"
    yield ""
    yield 'Dory 2.0 4B used one BF16 draw per item with thinking enabled, temperature 1.0, top-p 0.95 and an 8,192-token cap. We kept the literal `{reasoning effort: efficient}` marker from Sprint 07 and did not run a marker-free arm. The 40 native prompts match the archive. For each singleton the seed is the first 32 bits of the canonical SHA-256 of `[50421, "thinking", [prompt_token_ids]]`.'
    yield ""
    yield "Every pass requires a unique thinking closure, a native stop by the cap and success in every required world. The 60 checks include both catalog versions for counterfactuals and both result orders for joins. The original A4 grader applies throughout. Five choices give a 20% random letter baseline on joins, but a bare guess fails grounding. Other strata have no uniform chance rate."
    yield ""
    yield _header(
        "Stratum",
        "Sampled K4",
        "Greedy-thinking K4",
        "K4 pass@4",
        "Greedy-thinking Qwen",
        "Sampled caps",
        "Closed",
        "Input",
        "Emitted",
        "Wall s",
        "Peak GiB",
    )
    for family, g in groups(rows):
        yield _row(
            family,
            *(_rate(sum(r[k] for r in g), len(g)) for k in LABELS),
            _rate(sum(r["stop"] == "cap" for r in g), len(g)),
            _rate(sum(r["closed"] for r in g), len(g)),
            *(f"{sum(r[k] for r in g):,}" for k in ("n_in", "emitted")),
            f"{sum(r['wall_s'] for r in g):,.2f}",
            f"{max(r['peak_bytes'] for r in g) / 2**30:.3f}",
        )
    yield ""
    yield "### Sampled outcomes"
    yield ""
    yield "Each item counts once. A cap takes precedence over closure. Missing or ambiguous thinking boundaries at EOS count separately. With two worlds, one failure type determines the diagnosis even if the other world passes. Mixed means two distinct failure types."
    yield ""
    yield _header(
        "Stratum",
        "Cap",
        "Invalid closure",
        "Extraction or syntax",
        "Other runtime or budget",
        "Schema or grounding",
        "State or minefield",
        "Wrong answer",
        "Mixed",
        "Pass",
    )
    for family, g in groups(tagged):
        counts = Counter(r["outcome"] for r in g)
        yield _row(
            family,
            *(counts[k] for k in ("cap", "unclosed", *BUCKETS[:-1], "mixed", "pass")),
        )
    yield ""
    yield "### Cost on the Mac"
    yield ""
    yield "Input includes every prefill. Emitted tokens include EOS. Seconds include prefill and decoding, excluding model loading, I/O and grading. The new arm used batch one with an 11 GiB MLX allocation guard. Archived batches of ten include padding and waiting for the longest answer. Heavy swap affected the original Qwen timing. The oracle requires a verifier and charges all four non-thinking draws at 1,024 tokens each, temperature 0.6 and top-p 0.95."
    yield ""
    yield _header(
        "Policy",
        "Draws",
        "Cap / draws",
        "Closed / draws",
        "Input",
        "Emitted",
        "Total tokens",
        "Wall s",
    )
    for key, model, arms in (
        ("sampled", None, None),
        ("k4_thinking", "K4", ("thinking",)),
        ("k4_pass4", "K4", decode_panel.MODES[2:]),
        ("qwen_greedy_thinking", "Qwen", ("thinking",)),
    ):
        draws, s = (
            (rows, sum(r["wall_s"] for r in rows))
            if not model
            else archived_cost(model, arms)
        )
        i, o = (sum(r[k] for r in draws) for k in ("n_in", "emitted"))
        yield _row(
            LABELS[key],
            len(draws),
            _rate(sum(r["stop"] == "cap" for r in draws), len(draws)),
            "—"
            if key == "k4_pass4"
            else _rate(sum(r["closed"] for r in draws), len(draws)),
            f"{i:,}",
            f"{o:,}",
            f"{i + o:,}",
            f"{s:,.2f}",
        )
    yield ""
    yield "### Paired Mac comparisons"
    yield ""
    yield "Wins favor sampled K4 and losses favor the comparator. Item p-values are two-sided exact McNemar tests. Grouped tests sign the net change within each group and omit ties. Template grouping pools both store strata as one catalog. Cluster grouping separates catalog properties. Both retain workflow templates and one join group. All tests are exploratory and unadjusted."
    yield ""
    yield _header(
        "Stratum",
        "Comparator",
        "Item W/L, p",
        "Templates",
        "Template W/L, p",
        "Clusters",
        "Cluster W/L, p",
    )
    for family, g in groups(rows):
        for key in tuple(LABELS)[1:]:
            item, t, c = (
                confirm.paired(g, key, "sampled", group)
                for group in (None, itemgetter("template"), itemgetter("cluster"))
            )
            yield _row(
                family,
                LABELS[key],
                paired_cell(*item[1:]),
                t[0],
                paired_cell(*t[1:]),
                c[0],
                paired_cell(*c[1:]),
            )


def model_card(rows, flags=None, qwen_only=None):
    if qwen_only is not None:
        if flags is not None or len(qwen_only) != 2:
            raise ValueError("Expected just two Qwen-only counts")
        joins = [r for r in rows if r["family"] == "logic"]
        # General at 32k adds one of the nine greedy K4 hits plus its lone miss.
        extra = sum(not r["sampled"] and not r["k4_thinking"] for r in joins)
        if qwen_only[1] - qwen_only[0] not in (extra, extra + 1):
            raise ValueError("Incompatible Qwen-only counts across cutoffs")
    if flags is not None and (
        set(flags) != {"8192", "32768"}
        or any(type(v) is not list for v in flags.values())
        or any(x and not y for x, y in zip(flags["8192"], flags["32768"], strict=True))
    ):
        raise ValueError("Expected nested 8192 and 32768 flags")
    if {r["cluster"] for r in rows if r["family"] == "logic"} != {"logic/join"}:
        raise ValueError("Joins must form a single cluster")
    yield "### Qwen model-card sampling on the Razer"
    yield ""
    yield f"The [Razer general preset, commit 81ca968]({RAZER}) used one CUDA draw with temperature 1.0, top-p 0.95, top-k 20 and presence penalty 1.5. Both models used their recommended samplers. The backend, tokenizer, effort framing and extra filters differ. The matched 8,192-token cutoff gave Qwen 4/40 with five caps and 37 closed spans. Its longer 32,768-token budget gave 6/40 with no caps and all spans closed. These are two cutoffs of the same responses. Dory remains at 8,192 in both comparisons."
    yield ""
    yield "All Qwen general passes were joins. At 8,192 it solved four of the nine joins solved by K4 greedy thinking. At 32,768 it solved five of those nine and the one remaining join. All joins share one template and one cluster, so these totals identify both grouped tests."
    yield ""
    if qwen_only is not None:
        yield "The two Razer counts of Qwen passes among sampled K4's missed joins give the Qwen-only losses at each cutoff. We checked consistency with the published totals, greedy K4 overlap and nesting. The per-item Razer replays remained on that machine."
    elif flags is None:
        yield "The published totals leave individual join identities unspecified. We enumerate every compatible item-level W/L and exact p per cutoff. The bounds quantify uncertainty about the missing overlap. They exclude sampling uncertainty. The two cutoffs can constrain one another, so their extremes may occur in different pairings."
    else:
        yield "The ten ordered join flags per cutoff supplied from the Razer replay resolve the item-level comparisons. We checked the published totals, overlap with K4 greedy thinking and nesting across cutoffs."
    yield ""
    yield _header(
        "Qwen cap",
        "Sampled K4 /40",
        "Qwen /40",
        "Item W range",
        "Item L range",
        "Item p range",
        "Templates",
        "Template W/L, p",
        "Clusters",
        "Cluster W/L, p",
    )
    detail = []
    for index, cap in enumerate((8192, 32768)):
        q = a.qwen_pairs(rows, cap, flags[str(cap)] if flags is not None else None)
        delta = Counter()
        for r in rows:
            delta[r["cluster"]] += int(r["sampled"])
        delta["logic/join"] -= q["count"]
        w = sum(v > 0 for v in delta.values())
        l = sum(v < 0 for v in delta.values())
        pairs = q["items"]
        if qwen_only is not None:
            pairs = [p for p in pairs if p[1] == qwen_only[index]]
            if len(pairs) != 1:
                raise ValueError("Impossible Qwen-only count")
        ranges = [
            f"{min(v):.9g}–{max(v):.9g}" if min(v) != max(v) else f"{min(v):.9g}"
            for v in zip(*pairs, strict=True)
        ]
        yield _row(
            f"{cap:,}",
            sum(r["sampled"] for r in rows),
            q["count"],
            *ranges,
            q["n_group"],
            paired_cell(*q["grouped"]),
            len(delta),
            paired_cell(w, l, confirm.exact(w, l)),
        )
        for gain, loss, p in pairs:
            detail.append(_row(f"{cap:,}", q["count"] - loss, gain, loss, f"{p:.9g}"))
    yield ""
    yield _header("Qwen cap", "Both correct", "K4 only", "Qwen only", "Exact item p")
    yield from detail
    yield ""
    yield "For exact pairing from the original replays, use the audit branch on the Razer. Run `python -B -m looplab.ptc.aim_thinking export-flags --general runs/qwen-thinking-a4/general` in the checkout with the two local general replays. The command verifies both hashes. Save only the printed JSON locally in `runs/aim1-audit/a4/qwen-flags.json` on the Mac, preserving selector order. Rebuild with `python -B -m looplab.ptc.aim_thinking_report --flags runs/aim1-audit/a4/qwen-flags.json`. Keep flags and replays out of Git."


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--flags", type=Path)
    group.add_argument("--qwen-only", nargs=2, type=int, metavar=("AT8192", "AT32768"))
    args = ap.parse_args()
    flags = json.loads(args.flags.read_bytes()) if args.flags else None
    rows = a.observations()
    trials = lifted_audit.read(a.ROOT)
    result = [*sections(rows, trials), "", *model_card(rows, flags, args.qwen_only)]
    result.extend(
        [
            "",
            f"A4 input seal SHA-256 `{digest(a.ROOT / 'freeze.json')}`. Both CPU replays agreed on trial SHA-256 `{digest(a.ROOT / 'trials.jsonl')}`.",
        ]
    )
    print("\n".join(result))


if __name__ == "__main__":
    main()
