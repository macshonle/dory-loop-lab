"""Endpoint counts and paired comparisons for the three B5.3 panels."""

from collections import Counter
from operator import itemgetter

from .ptc import confirm, measure
from .ptc.store_control import ARMS

FORMATS = ("forced", *ARMS)
ORDERS = ("normal", "reversed")
PTC_ID = ("family", "split", "template", "seed", "renamed", "qid", "pid", "world")


def _key(row, fields):
    return tuple(row.get(f) for f in fields)


def _ptc_slices(row):
    family, split = row["family"], row["split"]
    yield "all"
    yield family
    yield f"{family}/{split}"
    yield "development" if split == "train" else "evaluation"
    if family == "store":
        if split == "counterfactual":
            yield split + "/" + row["world"]
    else:
        yield f"{family}/{split}/" + ("renamed" if row["renamed"] else "original")


def _logic_slices(row):
    yield "all"
    yield row["family"]
    yield "hop" + str(row["hop"])
    yield f"{row['family']}/hop{row['hop']}"


def _a1_slices(row):
    yield "all"
    yield row["world"]
    if row["world"] == "original":
        yield row["split"]


def _partition(rows, slices):
    groups = {}
    for row in rows:
        for name in slices(row):
            groups.setdefault(name, []).append(row)
    return groups


def _attempt(row):
    return row["bucket"] == "pass"


def _logic(row, mode):
    orders = ORDERS if mode == "both" else (mode,)
    return all(_attempt(row[k]) for k in orders)


def _switches(rows, formats):
    worlds = {}
    for row in rows:
        if row["split"] != "counterfactual":
            continue
        key = row["qid"], row["pid"]
        pair = worlds.setdefault(key, {})
        if row["world"] in pair:
            raise ValueError("Repeated counterfactual snapshot")
        pair[row["world"]] = row
    result = []
    for (q, p), pair in worlds.items():
        if set(pair) != {"original", "edited"}:
            raise ValueError("Missing counterfactual snapshot")
        result.append(dict(qid=q, pid=p, **{
            name: all(success(r) for r in pair.values()) for name, success in formats.items()
        }))
    return result


def _groups(data):
    ptc, graph, supplied = data["ptc"], data["logic"], data["a1"]
    groups = {}
    for rows, fields, n in (
        (ptc, PTC_ID, 172), (graph, ("id",), 80), (supplied, ("qid", "pid", "world"), 84)
    ):
        if len(rows) != n or len({_key(r, fields) for r in rows}) != n:
            raise ValueError("Incomplete or duplicate panel")
    groups["ptc"] = _partition(ptc, _ptc_slices)
    groups["logic"] = _partition(graph, _logic_slices)
    groups["a1"] = _partition(supplied, _a1_slices)
    groups["switch"] = {
        "ptc": _switches(ptc, {"auto": _attempt}),
        "a1": _switches(supplied, {k: itemgetter(k) for k in FORMATS}),
    }
    expected = (
        ("ptc", {"store": 84, "workflow": 32, "knowledge": 56, "evaluation": 124}),
        ("logic", {"join": 40, "reach": 40}),
        ("a1", {"original": 64, "edited": 20}),
        ("switch", {"ptc": 20, "a1": 20}),
    )
    for panel, counts in expected:
        if any(len(groups[panel].get(k, [])) != n for k, n in counts.items()):
            raise ValueError(f"Unexpected {panel} strata")
    return groups


def _pass_counts(rows, formats):
    return {name: sum(r[name] for r in rows) for name in formats}


def summarize(data):
    groups = _groups(data)
    ptc = {
        name: dict(
            n=len(rows), buckets=measure.counters(rows), passed=sum(map(_attempt, rows)),
            calls=sum(r["calls"] for r in rows), caps=sum(r["stop"] == "cap" for r in rows),
            hazards=dict(Counter(
                h for r in rows for h in set(r["trial"].get("score", {}).get("minefields", ()))
            )),
        )
        for name, rows in groups["ptc"].items()
    }
    logic = {
        name: dict(
            n=len(rows), caps=sum(r["stop"] == "cap" for r in rows),
            buckets={k: measure.counters(r[k] for r in rows) for k in ORDERS},
            changes=sum(_attempt(r["normal"]) != _attempt(r["reversed"]) for r in rows),
            **{k: sum(_logic(r, k) for r in rows) for k in (*ORDERS, "both")},
        )
        for name, rows in groups["logic"].items()
    }
    a1 = {
        name: dict(n=len(rows), **_pass_counts(rows, FORMATS),
                   caps={k: sum(r["stop"][k] == "cap" for r in rows) for k in ARMS})
        for name, rows in groups["a1"].items()
    }
    switches = dict(n=20, **_pass_counts(groups["switch"]["ptc"], ("auto",)),
                    **_pass_counts(groups["switch"]["a1"], FORMATS))
    return dict(ptc=ptc, logic=logic, a1=a1, switches=switches)


def _contrast(base, fitted, fields, passed, clusters=None):
    rows = []
    for a, b in zip(base, fitted, strict=True):
        if _key(a, fields) != _key(b, fields):
            raise ValueError("Mismatched trial identities")
        rows.append(dict(source=a, frozen=passed(a), adapted=passed(b)))
    n, wins, losses, p = confirm.paired(rows, "frozen", "adapted")
    out = dict(n=n, frozen=sum(row["frozen"] for row in rows),
               adapted=sum(row["adapted"] for row in rows), wins=wins, losses=losses, p=p)
    for name, key in (clusters or {}).items():
        out[name] = confirm.paired(rows, "frozen", "adapted", lambda r: key(r["source"]))
    return out


def paired(base, fitted):
    """Exact unadjusted discordance tests. Cluster tests sign within-group net changes."""
    a, b = _groups(base), _groups(fitted)
    ptc = {
        key: _contrast(rows, b["ptc"][key], PTC_ID, _attempt,
                       {"template": lambda r: (r["family"], r.get("template"))})
        for key, rows in a["ptc"].items()
    }
    logic = {
        key: {
            mode: _contrast(
                rows, b["logic"][key], ("id", "family", "hop"),
                lambda row, mode=mode: _logic(row, mode),
                {"family": itemgetter("family"), "family_hop": itemgetter("family", "hop")},
            )
            for mode in (*ORDERS, "both")
        }
        for key, rows in a["logic"].items()
    }
    a1 = {
        key: {
            mode: _contrast(
                rows, b["a1"][key], ("split", "qid", "pid", "world"), itemgetter(mode),
                {"subject": itemgetter("qid"), "property": itemgetter("pid")},
            )
            for mode in FORMATS
        }
        for key, rows in a["a1"].items()
    }
    switches = {
        mode: _contrast(a["switch"][key], b["switch"][key], ("qid", "pid"), itemgetter(mode))
        for key, modes in (("ptc", ("auto",)), ("a1", FORMATS)) for mode in modes
    }
    return dict(ptc=ptc, logic=logic, a1=a1, switches=switches)
