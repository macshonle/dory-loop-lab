"""Paired two-turn controls. Only public counters and grading fields are needed.

'pass' counts strict successes by the end of the budget. 'state' drops the
answer milestone only. Per-pass token costs charge the full panel, including
failed attempts. 'solved_calls' and 'solved_turns' cover solved cases only.
The forced partial-workspace failure precedes turn one and contributes no
voluntary calls. Its feedback is already included in prompt token counts.
"""

from collections import Counter

from .grading import BUCKETS
from .hateoas import ARMS, SEEDS
from .measure import counters

C1 = ("planner", "pipeline")
PANEL = {"planner": SEEDS, "pipeline": SEEDS, "partial": range(1200, 1209)}
COSTS = ("calls", "blocked", "illegal", "why", "commits", "n_in", "emitted")


def _passed(turn):
    return turn["bucket"] == "pass"


def _state(turn):
    score = turn["score"]
    return not score["minefields"] and all(
        done for k, done in score["milestones"].items() if k != "answer"
    )


def _validate(turns, arm):
    if (
        not isinstance(turns, list)
        or len(turns) not in (1, 2)
        or (len(turns) == 1) != _passed(turns[0])
    ):
        raise ValueError("Exactly one retry required after a failed first turn")
    for t in turns:
        if t["bucket"] not in BUCKETS or any(
            type(t[k]) is not int or t[k] < 0 for k in COSTS
        ):
            raise ValueError("Invalid outcome or cost")
        if (
            t["illegal"] + t["blocked"] + t["commits"] > t["calls"]
            or t["why"] > t["calls"]
            or (arm == "flat" and t["why"])
        ):
            raise ValueError("Inconsistent tool counts")
        m = t["score"]["milestones"]
        if (
            not isinstance(m, dict)
            or "answer" not in m
            or len(m) < 2
            or any(type(v) is not bool for v in m.values())
            or not isinstance(t["score"]["minefields"], list)
            or (_passed(t) and not (_state(t) and m["answer"]))
        ):
            raise ValueError("Invalid milestones for this outcome")


def _index(rows):
    """Require full C1, full C2, or both, including both arms of every seed."""
    trials = {}
    try:
        for row in rows:
            family, seed, arm = row["family"], row["seed"], row["arm"]
            key = family, seed, arm
            if (
                key in trials
                or type(seed) is not int
                or family not in PANEL
                or seed not in PANEL[family]
                or arm not in ARMS
            ):
                raise ValueError("Duplicate or unexpected trial key")
            _validate(row["turns"], arm)
            trials[key] = row["turns"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed trial record") from exc
    families = {f for f, _, _ in trials}
    if families not in (set(C1), {"partial"}, set(PANEL)) or len(trials) != sum(
        len(PANEL[f]) * len(ARMS) for f in families
    ):
        raise ValueError("Incomplete paired panel")
    return trials


def _ratio(num, denom):
    return num / denom if denom else None


def _group(items, partial):
    turns = [t for trial in items for t in trial]
    solved = [trial for trial in items if _passed(trial[-1])]
    first = sum(_passed(trial[0]) for trial in items)
    first_state = sum(_state(trial[0]) for trial in items)
    state = sum(_state(trial[-1]) for trial in items)
    successes = len(solved)
    failed = len(items) - first
    costs = {k: sum(t[k] for t in turns) for k in COSTS}
    return {
        "n": len(items),
        "first": first,
        "pass": successes,
        "failed_first": failed,
        "recovered": successes - first,
        "recovery_rate": _ratio(successes - first, failed),
        "first_state": first_state,
        "first_state_without_pass": first_state - first,
        "state": state,
        "state_without_pass": state - successes,
        "turns": len(turns),
        "solved_turns": sum(map(len, solved)),
        "solved_calls": sum(t["calls"] for trial in solved for t in trial),
        "forced_blocked": len(items) if partial else 0,
        **costs,
        **{
            f"{k}_cases": sum(any(t[k] for t in trial) for trial in items)
            for k in ("blocked", "illegal", "why")
        },
        "n_in_per_pass": _ratio(costs["n_in"], successes),
        "tokens_per_pass": _ratio(costs["n_in"] + costs["emitted"], successes),
        "first_buckets": counters(trial[0] for trial in items),
        "final_buckets": counters(trial[-1] for trial in items),
        "turn_buckets": counters(turns),
    }


def _pairs(pairs):
    """Wins favor the second arm or newer version. Pair recovery on joint failures only."""

    def counts(rows, at, metric):
        table = Counter((metric(a[at]), metric(b[at])) for a, b in rows)
        return {
            "n": len(rows),
            "wins": table[False, True],
            "losses": table[True, False],
            "both": table[True, True],
            "neither": table[False, False],
        }

    retries = [(a, b) for a, b in pairs if len(a) == len(b) == 2]
    return {
        **counts(pairs, -1, _passed),
        "first_pairs": counts(pairs, 0, _passed),
        "state_pairs": counts(pairs, -1, _state),
        "first_state_pairs": counts(pairs, 0, _state),
        "recovery_pairs": counts(retries, -1, _passed),
    }


def _groups(trials):
    for group in (*C1, "all", "partial"):
        keys = [
            (family, seed)
            for family in (C1 if group == "all" else (group,))
            for seed in PANEL[family]
            if (family, seed, "flat") in trials
        ]
        if keys:
            yield group, keys


def summarize(rows):
    """Compare Flat → Page. 'all' pools planner and pipeline, excluding C2."""
    trials = _index(rows)
    result = {}
    for group, keys in _groups(trials):
        flat, page = ([trials[f, s, arm] for f, s in keys] for arm in ARMS)
        result[group] = {
            "flat": _group(flat, group == "partial"),
            "page": _group(page, group == "partial"),
            **_pairs(list(zip(flat, page, strict=True))),
        }
    return result


def compare(previous, current):
    """Compare V1 → V2 within each arm on C1 using paired raw trace rows."""
    old, new = _index(previous), _index(current)
    if any(("planner", SEEDS[0], "flat") not in panel for panel in (old, new)):
        raise ValueError("Both versions require the complete C1 panel")
    return {
        group: {
            arm: _pairs([(old[f, s, arm], new[f, s, arm]) for f, s in keys])
            for arm in ARMS
        }
        for group, keys in _groups(old)
        if group != "partial"
    }
