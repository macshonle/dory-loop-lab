"""A5 latency audit and isolated timing for the untimed K4 store probe."""

import json
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from ..fetch import digest
from ..store import index, panel, probe
from . import confirm, decode_panel, external, external_model, greedy

ROOT = external.ROOT
ARCHIVE = Path("runs")
PROBE = ARCHIVE / "store-probe-v1/predictions.jsonl"


def measure_k4():
    """Keep archived scores. Time their prompts with the A5 batch driver."""
    with (
        closing(index.connect(external.STORE / "store.sqlite")) as db,
        closing(index.connect(external.STORE / "edited.sqlite")) as edited,
    ):
        cases = list(panel.examples(db, edited))
    _, plans = external.original(cases)
    seal = external.freeze(plans)
    if (
        digest(PROBE)
        != "2a658c3e3322feb8d147721494516efffef3631a42d193d86f6d0293e3e8ca5f"
    ):
        raise ValueError("Wrong archive")
    old = list(map(json.loads, PROBE.read_text().splitlines()))
    choices = {}
    for row, record in zip(cases, old, strict=True):
        if any(row[k] != record[k] for k in ("qid", "pid", "split")):
            raise ValueError("Identity mismatch")
        choices[probe.prompt(row, "original")] = record["original"]["choice"]
        if row["edited"]:
            choices[probe.prompt(row, "edited")] = record["change"]["choice"]
    if list(choices) != plans["a1"][0][-1]:
        raise ValueError("Changed order")
    path = ROOT / "k4-timing.json"
    if path.exists():
        raise FileExistsError(path)
    batches = []
    matched = 0
    with greedy.exclusive(confirm.LOCK):
        net = external_model.Engine("dory2")
        net.k = 4
        for group in greedy.groups(list(choices), 16):
            rows, timing = net.respond("forced", group, 1)
            matched += sum(
                r["choice"] == choices[p] for r, p in zip(rows, group, strict=True)
            )
            batches.append(
                {
                    **timing,
                    "arm": "forced",
                    "n": len(rows),
                    "input": sum(r["n_in"] for r in rows),
                    "emitted": 0,
                }
            )
    result = {"seal": seal, "matched": matched, "n": len(choices), "batches": batches}
    external.write_once(path, result)
    print(result)


def old_batches(folder, k=4, mode=None):
    done = json.loads((folder / "done.json").read_text())
    if digest(folder / "manifest.json") != done["manifest"]:
        raise ValueError("Archive timing mismatch")
    for i in range(1, done["count"] + 1):
        data = json.loads((folder / f"batch-{i:04d}.json").read_text())
        if data["k"] != k:
            continue
        rows = data["rows"]
        yield {
            **data["timing"],
            "arm": mode or data["group"],
            "n": len(rows),
            "input": sum(r["n_in"] for r in rows),
            "emitted": sum(r["emitted"] for r in rows),
        }


def new_batches(folder):
    done = json.loads((folder / "done.json").read_text())
    if digest(folder / "manifest.json") != done["manifest"]:
        raise ValueError("Timing manifest changed")
    if len(done["checks"]) != len(done["costs"]):
        raise ValueError("Incomplete timing record")
    for i, (sha, cost) in enumerate(zip(done["checks"], done["costs"], strict=True), 1):
        path = folder / f"batch-{i:03d}.json"
        if digest(path) != sha:
            raise ValueError("Timing batch changed")
        batch = json.loads(path.read_text())
        rows = batch["rows"]
        expected = {
            **batch["timing"],
            "n": len(rows),
            "input": sum(r["n_in"] for r in rows),
            "emitted": sum(r.get("emitted", 0) for r in rows),
            "caps": sum(r.get("stop") == "cap" for r in rows),
        }
        if any(cost[k] != v for k, v in expected.items()):
            raise ValueError("Inconsistent batch accounting")
        yield cost


def batches(name):
    if name == "K4":
        record = json.loads((ROOT / "k4-timing.json").read_text())
        if record["seal"] != digest(ROOT / "freeze.json"):
            raise ValueError("Unexpected K4 timing seal")
        yield from record["batches"]
        for old in (
            "store-control-v1",
            "logic-v2",
            "pages-confirm-v1/turn-1",
            "pages-confirm-v1/turn-2",
        ):
            yield from old_batches(ARCHIVE / old)
        for mode in decode_panel.MODES:
            yield from old_batches(decode_panel.ROOT / mode, mode=mode)
    else:
        folder = ROOT / ("dory2" if name == "K2" else "qwen")
        for key in ("a1/journal", "a2/journal", "a3/turn-1", "a3/turn-2", "a4/journal"):
            if key == "a3/turn-2" and not (folder / key).exists():
                continue
            yield from new_batches(folder / key)
    if name in ("K2", "K4"):
        for batch in old_batches(ARCHIVE / "ptc-baseline-v1", k=int(name[-1])):
            if batch["arm"].endswith("-1"):
                yield batch


def group(arm):
    if arm.startswith("sample"):
        return "pass@4"
    if arm.startswith(("planner-", "pipeline-", "partial-")):
        return arm.split("-", 1)[1]
    return arm


def costs(data):
    total = defaultdict(lambda: defaultdict(float))
    for b in data:
        for k in ("n", "wall_s", "prefill_s", "input", "emitted"):
            total[group(b["arm"])][k] += b[k]
    return total


def timing_table():
    labels = {
        "forced": "Supplied choice",
        "supplied_freeform": "Supplied free-form",
        "supplied_program": "Supplied program",
        "store-1": "Autonomous store",
        "knowledge-1": "Knowledge",
        "workflow-1": "Workflow",
        "direct_8": "Direct 8",
        "direct_cot_192": "Direct reasoning",
        "logic_ptc_192": "Logic program",
        "flat": "Flat",
        "page_no_hints": "Page",
        "page_with_index": "Index",
        "greedy": "Subset greedy",
        "thinking": "Subset thinking",
        "pass@4": "Subset four draws",
    }
    names = ("K2", "K4", "Qwen")
    groups = [costs(batches(m)) for m in names]
    if not all(g.keys() == labels.keys() for g in groups):
        raise ValueError("Unexpected arm")
    lines = [
        "| Arm | Unit | K2 s | K4 s | Qwen s | K2 output | K4 output | Qwen output |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in labels.items():
        x = [g[arm] for g in groups]
        denom = x[0]["n"]
        if arm in ("flat", "page_no_hints", "page_with_index"):
            unit = "task"
            denom = 60
        elif arm == "pass@4":
            if any(b["n"] != 160 for b in x):
                raise ValueError("Expected 160 draws")
            unit = "four draws"
            denom = 40
        else:
            if any(b["n"] != denom for b in x) or denom <= 0:
                raise ValueError("Different sample counts")
            unit = f"prompt ({int(denom)})"
        cells = (
            [label, unit]
            + [f"{b['wall_s'] / denom:.2f}" for b in x]
            + [f"{b['emitted'] / denom:.1f}" for b in x]
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    measure_k4()
