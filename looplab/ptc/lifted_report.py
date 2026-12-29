"""Rebuild all Sprint 07 aggregate tables from the two CPU grading receipts."""

from . import lifted, lifted_audit, lifted_compute, lifted_curves, lifted_depth
from .lifted_depth import MODELS, _header, _row
from .logic_v2_scores import COT, SHORT


def headline(data, decode):
    lines = [
        _header("Verified successes", *MODELS),
    ]

    def score(section, label, fn):
        lines.append(
            _row(
                label,
                *(
                    sum(fn(t) for t in data[section][v]) if v in data[section] else "—"
                    for v in MODELS
                ),
            )
        )

    def native(label, fn):
        lines.append(_row(label, *(fn(v) if v in lifted.BASE else "—" for v in MODELS)))

    for arm, label in (
        ("forced", "Supplied choice"),
        ("supplied_freeform", "Supplied free-form"),
        ("supplied_program", "Supplied program"),
    ):
        native(
            label + " /84",
            lambda v, arm=arm: sum(
                r[arm] for r in data["a1"][v] if r["panel"] == "supplied"
            ),
        )
    score(
        "a1",
        "Autonomous store /84",
        lambda t: t.get("family") == "store" and t["bucket"] == "pass",
    )
    score(
        "a1",
        "One-shot including store /172",
        lambda t: t["panel"] == "autonomous" and t["bucket"] == "pass",
    )
    for arm, label in ((SHORT, "Direct 8"), (COT, "Written reasoning")):
        native(
            label + " /80",
            lambda v, arm=arm: sum(r[arm]["bucket"] == "pass" for r in data["a2"][v]),
        )
    score(
        "a2",
        "Program in both orders /80",
        lambda t: t["normal"]["bucket"] == t["reversed"]["bucket"] == "pass",
    )
    for method in lifted_compute.METHODS:
        lines.append(
            _row(
                method + " /40",
                *(
                    sum(r[v, method] for r in decode)
                    if v in lifted_compute.MODELS
                    else "—"
                    for v in MODELS
                ),
            )
        )
    return "\n".join(lines)


def load():
    data = {}
    outputs = {}
    with lifted.inputs() as (plans, (_, items, _, _)):
        stamp = lifted.seal(plans)
        for section, variants in lifted.JOBS.items():
            data[section] = {}
            outputs[section] = {}
            for v in variants:
                dest = lifted.ROOT / section / v
                outputs[section][v] = lifted.journal(plans, stamp, section, v)
                data[section][v] = lifted_audit.read(dest)
    return data, outputs, items


def render():
    data, outputs, items = load()
    decode = lifted_compute.observations(data["a4"], outputs["a4"], items)
    hashes = [
        "## Dual replay audit",
        "",
        "Each row covers a sealed inference journal and both independent CPU scoring passes. Each pair of trial files was compared byte for byte. The SHA-256 values below cover the batch completion manifest and the corresponding canonical JSONL trials.",
        "",
        _header(
            "Panel",
            "Configuration",
            "Decodes",
            "Trials",
            "Journal SHA-256",
            "Trials SHA-256",
        ),
    ]
    for panel, vs in data.items():
        for v, rows in vs.items():
            folder = lifted.ROOT / panel / v
            hashes.append(
                _row(
                    panel.upper(),
                    v,
                    len(outputs[panel][v]),
                    len(rows),
                    f"\x60{lifted.digest(folder / 'done.json')}\x60",
                    f"\x60{lifted.digest(folder / 'trials.jsonl')}\x60",
                )
            )
    sections = [
        headline(data, decode),
        lifted_depth.a2_tables(data["a2"]),
        lifted_depth.a1_tables(data["a1"]),
        lifted_curves.curves(data, outputs, items),
        lifted_compute.tables(decode),
        lifted_curves.tails(outputs),
        "\n".join(hashes),
    ]
    return "\n\n".join(s.strip() for s in sections) + "\n"


if __name__ == "__main__":
    print(render(), end="")
