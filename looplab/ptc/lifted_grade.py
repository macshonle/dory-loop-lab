"""CPU replay for Sprint 07. Only generation limits change from A5.

Archive arm names (including the old 192 suffix) are prompt and grader keys.
The journal supplies the emitted count including EOS and the original stop
reason. Never infer success from the text of a capped generation.
"""

from ..store import probe
from . import (
    baseline,
    decode_panel,
    decode_scores,
    external_logic,
    external_store,
    greedy,
    logic_v2,
    store_control,
)
from .logic_v2_scores import ORDERS, PROGRAM, SHORT

ABLATIONS = ("K4@2", "K2-as-K4-tail")
STANDARD = ("K1", "K2", "K3", "K4", "Qwen")
LIMIT = 1024
THINK_LIMIT = 8192


def _check(outputs, keys, count):
    expected = set(keys)
    if len(expected) != count or outputs.keys() != expected:
        raise ValueError(f"Expected exactly {count} distinct matching prompt keys")
    caps = {SHORT: 8, "thinking": THINK_LIMIT}
    for (arm, _), row in outputs.items():
        if arm == "forced":
            continue  # Score vectors and boundaries are checked by _store_trials.
        cap = caps.get(arm, LIMIT)
        if (
            row["stop"] not in ("eos", "cap")
            or type(row["emitted"]) is not int
            or not 1 <= row["emitted"] <= cap
            or (row["stop"] == "cap" and row["emitted"] != cap)
            or (arm == "thinking") != ("closed" in row)
            or type(row.get("closed", True)) is not bool
            or (row.get("closed") is False and row["text"])
        ):
            raise ValueError("Inconsistent lifted budget or thinking boundary")


def _store(outputs, cases, db, edited, ablated):
    pairs, supplied = store_control.design(cases)
    plan, requests = baseline.design(cases)
    if (
        greedy.fingerprint(supplied) != external_store.SUPPLIED
        or greedy.fingerprint(plan) != external_store.BASELINE
    ):
        raise ValueError("Store or one-shot prompt drift")
    # Reuse each public workflow prompt in both timeout worlds and each
    # counterfactual subject's script in both versions of the catalog.
    keys = {
        (arm, p)
        for arm, k, _, texts in plan
        if k == 4 and arm.endswith("-1")
        for p in texts
    }
    if not ablated:
        keys.update(("forced", probe.prompt(c, w)) for c, w in pairs)
        keys.update((arm, p) for arm, _, _, texts in supplied for p in texts)
    _check(outputs, keys, 136 if ablated else 388)
    rows = []
    if not ablated:
        choices = {p: g for (a, p), g in outputs.items() if a == "forced"}
        rows.extend(
            {"panel": "supplied", **r}
            for r in external_store._store_trials(pairs, supplied, outputs, choices)
        )
    rows.extend(
        {"panel": "autonomous", **r}
        for r in external_store._one_shot(requests, cases, db, edited, outputs)
    )
    if len(rows) != (172 if ablated else 256):
        raise ValueError("Incomplete store or autonomous program panel")
    return rows


def _graph(outputs, ablated):
    data = logic_v2.cases()
    plan = [
        (arm, 4, cap, [logic_v2.prompt(r, arm) for r in data])
        for arm, cap in logic_v2.CAPS.items()
    ]
    if greedy.fingerprint(plan) != external_logic.GRAPH_PLAN:
        raise ValueError("Graph prompt drift")
    arms = {a: texts for a, _, _, texts in plan if not ablated or a == PROGRAM}
    _check(
        outputs, ((a, p) for a, texts in arms.items() for p in texts), 80 * len(arms)
    )
    trials = []
    for i, case in enumerate(data):
        row = {k: case[k] for k in ("id", "family", "hop")}
        for arm, prompts in arms.items():
            gen = outputs[arm, prompts[i]]
            for label in ORDERS if arm == PROGRAM else (arm,):
                bucket, trial = logic_v2.evaluate(
                    case, arm, gen, reverse=label == "reversed"
                )
                row[label] = {"bucket": bucket, "trial": trial, "stop": gen["stop"]}
        trials.append(row)
    return trials


def _decode(outputs, cases, items, db, edited):
    if greedy.fingerprint(decode_panel.plans(items)) != external_logic.DECODE_PLAN:
        raise ValueError("Decoding prompt drift")
    modes = decode_panel.MODES
    _check(outputs, ((m, i["prompt"]) for i in items for m in modes), 240)
    by_id = {(r["qid"], r["pid"]): r for r in cases}
    trials = []
    for item in items:
        greedy_draw, thought, *samples = [
            decode_scores.evaluate(item, outputs[m, item["prompt"]], by_id, db, edited)
            for m in modes
        ]
        trials.append(
            {
                "id": item["id"],
                "family": item["family"],
                "cluster": item["cluster"],
                "greedy": greedy_draw,
                "thinking": thought,
                "samples": samples,
            }
        )
    return trials


def grade(panel, variant, outputs, cases, items, db, edited):
    """Return deterministic, timing-free trial rows in the original panel order."""
    ablated = variant in ABLATIONS
    if variant in STANDARD or ablated:
        if panel == "a2":
            return _graph(outputs, ablated)
        if panel == "a1":
            return _store(outputs, cases, db, edited, ablated)
        if panel == "a4" and variant in ("K2", "K4", "Qwen"):
            return _decode(outputs, cases, items, db, edited)
    raise ValueError(f"Unscheduled panel or variant {panel} {variant}")
