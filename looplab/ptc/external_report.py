"""Render the Sprint 06 aggregate appendix from matched local receipts."""

import json
from collections import Counter

from ..fetch import digest
from . import external_logic, external_pages, external_store, external_timing
from .external import ROOT
from .grading import BUCKETS
from .greedy import fingerprint

SECTIONS = {
    "a1": ("Supplied records and autonomous programs", external_store.tables),
    "a2": ("Hardened graph reasoning", external_logic.graph_tables),
    "a3": ("Stateful interfaces", external_pages.tables),
    "a4": ("Sensitivity to decoding", external_logic.decode_tables),
}


def receipts(folder):
    """Cover only execution receipts. Timing varies between runs."""
    records = {
        str(p.relative_to(folder)): digest(p) for p in sorted(folder.glob("*.jsonl"))
    }
    if not records:
        raise ValueError(f"No receipts under {folder}")
    return fingerprint(records)


def page_failures(qwen, k2):
    """Descriptive post-hoc audit of the last observed attempt on each page task."""
    yield "#### Page outcomes after retries"
    yield ""
    yield "Each task contributes its last attempt, including first-turn successes. The final column counts runtime failures reporting access to a variable before initialization. This post-hoc diagnostic overlaps the runtime column. No outputs were repaired or rescored."
    yield ""
    yield "| Interface | Model | Extract / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong value | Pass | Before initialization |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    sources = (("K2", k2), ("K4", external_pages.page_panel.OUT), ("Qwen", qwen))
    scores = {}
    for model, folder in sources:
        rows, _ = external_pages._load(folder, historical=model == "K4")
        if model != "Qwen":
            for key, turns in rows.items():
                family, seed, arm = key[:3]
                row = scores.setdefault((family, seed), {"template": family})
                row[model, external_pages.ARMS[arm]] = turns[-1]["bucket"] == "pass"
        for arm, label in external_pages.ARMS.items():
            last = [v[-1] for key, v in rows.items() if key[2] == arm]
            totals = Counter(t["bucket"] for t in last)
            if len(last) != 60 or totals.keys() - set(BUCKETS):
                raise ValueError("Unexpected page outcome")
            early = sum(
                t["bucket"] == "runtime_or_budget"
                and "before initialization"
                in t["outcome"].get("error", {}).get("message", "")
                for t in last
            )
            counts = [str(totals[k]) for k in BUCKETS]
            yield "| " + " | ".join([label, model, *counts, str(early)]) + " |"
    yield ""
    yield from external_logic.budget_tests(
        list(scores.values()), external_pages.ARMS.values()
    )


def render():
    lines = []
    timed = json.loads((ROOT / "k4-timing.json").read_text())
    for number, (section, (header, table)) in enumerate(SECTIONS.items(), 1):
        roots = [ROOT / name / section for name in ("qwen", "dory2")]
        lines += [f"## {number}. {header}", "", table(*roots).strip(), ""]
        if section == "a3":
            lines += [*page_failures(*roots), ""]
    lines += [
        "## Amortized generation time",
        "",
        "Seconds per unit include prefill, padding and waiting for the longest member of a batch. Output is the mean number of emitted tokens including EOS, with zero for a forced decision. The page rows charge both turns to the original 60 tasks per arm, sharing identical prompts in the driver. Their token counts here reflect actual generation work. Section 3 charges each prompt exposure separately. Four-draw costs cover all attempts, even when the first succeeded.",
        "",
        "Prompt rows give the unique generation count in parentheses. One autonomous program can be scored in both original and edited worlds. Timing excludes model load, tokenization, disk I/O, grading and the execution of generated programs.",
        "",
        f"K4 and one-shot K2 times come from earlier sessions except for the untimed K4 forced choices. We timed these separately with the A5 driver and reproduced {timed['matched']}/{timed['n']} decisions. The accuracy table uses the original archive. Background load, different tokenizers and different realized lengths make these descriptive measurements.",
        "",
        external_timing.timing_table().strip(),
        "",
        "## Execution receipt hashes",
        "",
        "Each SHA-256 covers a canonical JSON map from the panel's relative JSONL filenames to their SHA-256 digests. For K2 in Panel 1 this covers the three new supplied formats. The autonomous K2 archive is covered by the original Sprint 03 receipt hash.",
        "",
        "| Panel | K2 | Qwen |",
        "|---|---|---|",
    ]
    for name in SECTIONS:
        values = [receipts(ROOT / arm / name) for arm in ("dory2", "qwen")]
        lines.append(
            f"| {name.upper()} | " + " | ".join(f"\x60{v}\x60" for v in values) + " |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
