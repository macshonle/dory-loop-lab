"""Run the published PTC panels with a caller-supplied greedy decoder.

The decoder implements encode(text) and decode(k, seq, limit) as in
ptc.greedy.Greedy. Use an independent output folder per checkpoint. On
Windows, launch Python with -X utf8 for the original text journals.
"""

import hashlib
import json
import locale
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from .fetch import SPEC, digest
from .ptc import baseline, baseline_scores, greedy, hateoas_v2, logic_probe, sandbox
from .store import build, index, panel

# Canonical UTF-8 + LF digests in PTC-BASELINE.md and HATEOAS-V2.md.
# The logic driver changed for the invariant audit. Pin its ordered plan.
BASELINE = "d03b5d67a110b1e0c5de2193ec4cc7e79999d08473d1de494c68f5651b3be31e"
FIRST_TURN = "957ff198d73e9e258cdd8c0d441c2bbcee8e59d5d6093666a3044a5a8973a35a"
LOGIC_PLAN = "1cef231d492ef38cd58ade20cb9d1d848e43ce7a64965d0452fb7bbca0a54716"


def _bytes(value):
    return (sandbox.compact(value) + "\n").encode()


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(_bytes(value))
    tmp.replace(path)


def _bind(out, provenance):
    path = out / "provenance.json"
    if path.exists():
        if path.read_bytes() != _bytes(provenance):
            raise ValueError("Changed decoder, checkpoint or panel provenance")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Refusing to adopt a journal without provenance")
    else:
        _save(path, provenance)


def _manifest(plan, contract, batch):
    return {
        **contract,
        "model": SPEC["revision"],
        "greedy": digest(greedy.__file__),
        "batch": batch,
        "plan": greedy.fingerprint(plan),
    }


def _check_manifest(info, expected):
    if hashlib.sha256(_bytes(info)).hexdigest() != expected:
        raise ValueError("Published generation plan or source changed")


def _controls(folder, node, data, plan):
    """Share CPU reference and null checks only across identical protocols."""
    path = folder / "controls.json"
    protocol = {
        "data": greedy.fingerprint(data),
        "plan": greedy.fingerprint(plan),
        "protocol": greedy.fingerprint(logic_probe.contract()),
    }
    if path.exists():
        record = json.loads(path.read_bytes())
    else:
        record = {
            "node": node,
            "hateoas": hateoas_v2.controls(),
            "logic": {**protocol, **logic_probe.controls(data)},
        }
    h, l = record["hateoas"], record["logic"]
    if (
        record["node"] != node
        or h["contract"] != greedy.fingerprint(hateoas_v2.contract())
        or h["reference"] != 54 or h["replays"] != 54 or h["null_pass"]
        or any(l[k] != v for k, v in protocol.items())
        or l["reference"] != len(data) or l["null_pass"]
        or l["timing"][-1]["solve"]["p95_us"] >= 1000
    ):
        raise ValueError("CPU controls failed or changed")
    if not path.exists():
        _save(path, record)
    return record


def _check_workers(receipts):
    for receipt in receipts:
        kind = receipt.get("error", {}).get("kind")
        if kind in ("WorkerFailure", "ProtocolError", "WallTimeout"):
            raise RuntimeError(f"Inspect sandbox infrastructure before scoring {kind}")


def _rows(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def _baseline(folder, store, plan, requests, cases, contract):
    # SQLite connections belong to the CPU grading thread.
    with (
        closing(index.connect(store / "store.sqlite")) as db,
        closing(index.connect(store / "edited.sqlite")) as edited,
    ):
        baseline_scores.grade(folder, plan, requests, cases, db, edited, contract)
    _check_workers(row["trial"] for row in _rows(folder / "trials.jsonl"))
    return json.loads((folder / "summary.json").read_bytes())


def _logic(engine, out, data, plan):
    folder = out / "logic"
    greedy.generate(engine, folder, plan, logic_probe.contract(), batch=10)
    result = logic_probe.grade(folder, data, plan, write=True)
    audit = []
    if logic_probe.grade(folder, data, plan, audit=audit) != result:
        raise ValueError("Canonical logic replay changed")
    _check_workers(
        r[order]["trial"] for r in audit
        for order in ("original", "reversed") if r[order] is not None
    )
    _save(folder / "summary.json", result)
    return result, logic_probe.publish_audit(folder, out / "invariant", audit)


def _hateoas(engine, folder):
    result = hateoas_v2.evaluate(folder, engine)
    info = json.loads((folder / "turn-1" / "manifest.json").read_bytes())
    _check_manifest(info, FIRST_TURN)
    # Retry prompts depend on the first response and the resulting public state.
    _check_workers(
        turn["outcome"] for row in _rows(folder / "traces.jsonl") for turn in row["turns"]
    )
    _save(folder / "summary.json", result)
    return result


def run(engine, out: Path, store: Path, provenance: dict, *, controls: Path | None = None):
    """Generate or resume one checkpoint. Return the four aggregate reports.

    Include decoder source hashes, numerical options and checkpoint hash (or
    frozen identity) in provenance. An optional shared controls directory
    avoids repeating the same CPU preflight for each checkpoint.
    """
    if not isinstance(provenance, dict) or not provenance or engine is None:
        raise ValueError("Need a decoder and explicit provenance")
    if locale.getpreferredencoding(False).lower() not in ("utf-8", "utf8"):
        raise ValueError("Use Python -X utf8 for the PTC generation journals")
    build.check(store)
    with (
        closing(index.connect(store / "store.sqlite")) as db,
        closing(index.connect(store / "edited.sqlite")) as edited,
    ):
        cases = list(panel.examples(db, edited))
    plan, requests = baseline.design(cases)
    contract = baseline.manifest(store)
    info = _manifest(plan, contract, 16)
    _check_manifest(info, BASELINE)
    data = list(logic_probe.cases())
    logic = logic_probe.design(data)
    if greedy.fingerprint(logic) != LOGIC_PLAN:
        raise ValueError("Changed logic prompt plan")

    node = digest(sandbox.runtime())
    identity = {
        "decoder": provenance,
        "node": node,
        "driver": digest(__file__),
        "baseline": info,
        "grader": digest(baseline_scores.__file__),
        "paired": digest(Path(baseline_scores.__file__).with_name("paired.py")),
        "logic": _manifest(logic, logic_probe.contract(), 10),
        "hateoas": hateoas_v2.contract(),
    }
    _bind(out, identity)
    checks = _controls(controls or out, node, data, logic)
    for name in ("hateoas", "logic"):
        _save(out / name / "controls.json", checks[name])

    folder = out / "baseline"
    greedy.generate(engine, folder, plan, contract, batch=16)
    # Only the caller thread uses the model. All programs run through the
    # original restricted sandbox. Fresh VM processes dominate CPU grading.
    with ThreadPoolExecutor(max_workers=1) as pool:
        grading = pool.submit(_baseline, folder, store, plan, requests, cases, contract)
        h = _hateoas(engine, out / "hateoas")
        l, invariant = _logic(engine, out, data, logic)
        result = dict(baseline=grading.result(), hateoas=h, logic=l, invariant=invariant)
    _save(out / "summary.json", result)
    return result
