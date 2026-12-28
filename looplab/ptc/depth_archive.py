"""A4 matched depth tables for the archived baseline and a separate CPU replay."""

import json
from operator import itemgetter
from pathlib import Path

from ..fetch import digest
from . import confirm, greedy, paired

SOURCE = Path("runs/ptc-baseline-v1")
REPLAY = Path("runs/s05-a4-replay")
# Timing-independent pins from reports/PTC-BASELINE.md.
MANIFEST = "d03b5d67a110b1e0c5de2193ec4cc7e79999d08473d1de494c68f5651b3be31e"
RECEIPTS = "f01370e67994001163622fa6c038c71f93c24cb6e17381dae4d273f05406b9f9"


def receipt_hash(rows):
    hashes = [
        greedy.fingerprint({k: v for k, v in row.items() if k != "latency_s"})
        for row in rows
    ]
    return greedy.fingerprint(sorted(hashes))


def verified(folder):
    summary = json.loads((folder / "summary.json").read_bytes())
    done = json.loads((folder / "done.json").read_bytes())
    log = folder / "trials.jsonl"
    if (
        digest(folder / "manifest.json") != MANIFEST
        or summary["manifest"] != MANIFEST
        or done["manifest"] != MANIFEST
        or digest(log) != summary["trials"]
    ):
        raise ValueError("Unexpected archive or trial hash")
    rows = [json.loads(x) for x in log.read_bytes().splitlines()]
    if len(rows) != 688 or receipt_hash(rows) != RECEIPTS:
        raise ValueError("Archived execution receipts changed")
    if any(summary[k] != v for k, v in paired.summarize(rows).items()):
        raise ValueError("Inconsistent paired scores")
    return rows


def stage(row):
    """Use the VM outcome directly. Primary grading categories mix failure stages."""
    trial = row["trial"]
    error = trial.get("error", {}).get("kind")
    capped = row["stop"] == "cap"
    if (
        row["stop"] not in ("eos", "cap")
        or capped != (error == "GenerationLimitExceeded")
        or trial["ok"] != (error is None)
        or (row["bucket"] == "pass" and not trial["ok"])
    ):
        raise ValueError("Inconsistent stop or VM outcome")
    if capped:
        return "cap"
    if error == "Extraction":
        return "extract"
    if error == "ParseError":
        return "syntax"
    if trial["ok"]:
        return "complete"
    if error not in (
        "ToolError",
        "ExecutionFailure",
        "InvalidDataValue",
        "CallLimitExceeded",
    ):
        raise ValueError("Unrecognized VM failure stage")
    return "runtime"


def pairs(rows, shot):
    """Pair independently of order. Cluster renamed schemas and repeated worlds."""
    for (family, split, item), cells in paired._index(rows).items():
        if family == "store":
            qid, pid = item
            task = (family, qid)
            template = (family, "catalog")
            relation = (family, pid)
        else:
            name, seed = item
            template = relation = (family, split, name)
            # Adjacent workflow seeds differ only in the hidden timeout outcome.
            task = (*template, seed // 2 if family == "workflow" else seed)
        for renamed, world, k, s in cells:
            if k != 2 or s != shot:
                continue
            result = {
                "family": family,
                "task": task,
                "template": template,
                "relation": relation,
                "prompt": (*task, renamed),
            }
            for depth in paired.K:
                row = cells[renamed, world, depth, shot]
                step = stage(row)
                result[depth] = {
                    "cap": step == "cap",
                    "extract": step == "extract",
                    "syntax": step == "syntax",
                    "valid": step in ("runtime", "complete"),
                    "runtime": step == "runtime",
                    "complete": step == "complete",
                    "pass": row["bucket"] == "pass",
                    "error": row["trial"].get("error", {}).get("kind"),
                    "bucket": row["bucket"],
                    "script": row["script_sha256"],
                }
            yield result


def distinct(pairs):
    """Collapse identical public prompts only for generation-stage outcomes."""
    seen = {}
    for pair in pairs:
        old = seen.setdefault(pair["prompt"], pair)
        if any(
            pair[k][name] != old[k][name]
            for k in paired.K
            for name in ("script", "cap", "extract", "syntax")
        ):
            raise ValueError("Mismatched generation across repeated worlds")
    return list(seen.values())


def compare(rows, field="pass", group=None):
    data = [{**pair, 2: pair[2][field], 4: pair[4][field]} for pair in rows]
    return confirm.paired(data, 2, 4, itemgetter(group) if group else None)


def count(rows, k, field):
    return sum(r[k][field] for r in rows)


def rate(rows, k, field):
    n = count(rows, k, field)
    return f"{n} ({n / len(rows):.1%})" if rows else "—"


def test_cell(stats, clustered=False):
    n, w, l, p = stats
    prefix = f"N={n}, " if clustered else ""
    return f"{prefix}{w}/{l}, {p:.6g}" if n else "—"


def strata(rows):
    for name in ("store", "knowledge", "workflow"):
        yield name.title(), [row for row in rows if row["family"] == name]
    yield "All", rows


def tables(rows):
    by_shot = {s: list(pairs(rows, s)) for s in (1, 0)}
    yield "### Completion stages by depth"
    yield ""
    yield "All percentages use N exposures. Valid includes both VM failures after parsing and programs that completed. Distinct rows collapse identical public prompts and only report generation stages."
    yield ""
    yield "| Shots | Family | K | N | Cap | Extraction failure | Parse error | Valid | VM failure | Completed |"
    yield "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for shot, sample in by_shot.items():
        for family, group in [*strata(sample), ("Distinct", distinct(sample))]:
            for k in paired.K:
                fields = ("cap", "extract", "syntax", "valid", "runtime", "complete")
                rates = [
                    "—"
                    if family == "Distinct" and f in fields[-2:]
                    else rate(group, k, f)
                    for f in fields
                ]
                yield (
                    f"| {shot} | {family} | {k} | {len(group)} | "
                    + " | ".join(rates)
                    + " |"
                )
    yield ""
    yield "### Passes on the same paired attempts"
    yield ""
    yield "W/L gives K4-only and K2-only successes, followed by the two-sided exact McNemar p-value. Ties drop out. A dash means no eligible pairs."
    yield ""
    yield "| Shots | Family | Cohort | N | K2 | K4 | W/L, p |"
    yield "|---:|---|---|---:|---:|---:|---:|"
    for shot, sample in by_shot.items():
        for family, group in strata(sample):
            for key in (None, "valid", "complete"):
                selected = [r for r in group if not key or (r[2][key] and r[4][key])]
                label = "All" if not key else "Both " + key
                yield f"| {shot} | {family} | {label} | {len(selected)} | {rate(selected, 2, 'pass')} | {rate(selected, 4, 'pass')} | {test_cell(compare(selected))} |"
    yield ""
    yield "### What failed at K2 on one-shot K4 wins?"
    yield ""
    yield "The first four outcome columns partition the wins using the K2 VM status. The last column counts completed K2 scripts classified as schema or grounding failures."
    yield ""
    yield "| Family | Wins | ExecutionFailure | ToolError | Other failure | Completed | Completed with schema or grounding failure |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for family, group in strata(by_shot[1]):
        failed = [r[2] for r in group if r[4]["pass"] and not r[2]["pass"]]
        execution = sum(x["error"] == "ExecutionFailure" for x in failed)
        tool = sum(x["error"] == "ToolError" for x in failed)
        complete = [x for x in failed if x["complete"]]
        other = len(failed) - execution - tool - len(complete)
        grounding = sum(x["bucket"] == "schema_or_grounding" for x in complete)
        yield f"| {family} | {len(failed)} | {execution} | {tool} | {other} | {len(complete)} | {grounding} |"
    yield ""
    yield "### Dependence and stage checks"
    yield ""
    yield "The first three columns after family test the indicated event directly. For caps, a K4-only event is worse. The last columns test passes by signing the net gain in each cluster. Tests are unadjusted."
    yield ""
    yield "| Shots | Family | Capped W/L, p | Valid W/L, p | Completed W/L, p | Task groups | Template groups | Templates with store by relation |"
    yield "|---:|---|---:|---:|---:|---:|---:|---:|"
    for shot, sample in by_shot.items():
        for family, group in strata(sample):
            tests = [test_cell(compare(group, f)) for f in ("cap", "valid", "complete")]
            tests += [
                test_cell(compare(group, group=g), True)
                for g in ("task", "template", "relation")
            ]
            yield f"| {shot} | {family} | " + " | ".join(tests) + " |"


def main():
    original = verified(SOURCE)
    replay = verified(REPLAY)
    if len(distinct(list(pairs(original, 1)))) != 136:
        raise ValueError("Unexpected number of distinct public prompts")
    if list(tables(original)) != list(tables(replay)):
        raise ValueError("Offline replay differs")
    print("\n".join(tables(replay)))


if __name__ == "__main__":
    main()
