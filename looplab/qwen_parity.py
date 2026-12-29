"""Required B5 parity gate on the actual checkpoint and real curve rows."""

import argparse
import json
from pathlib import Path
import time

import torch

from . import qwen_train as qt
from .qwen_decode import Engine
from .ptc_parity import fingerprint


def pair(model, arm, rows, seed, fast):
    edit = qt.Adapter(model.c, arm, seed).to(model.device)
    opt = qt.train.optimizer(edit, 1e-4, 1)
    proof = []
    for i, row in enumerate(rows[:2], 1):
        start = time.perf_counter()
        rec = qt.step(model, edit, opt, row, "curve", i, 1000, 1e-4, fast=fast, audit=True)
        proof.append(rec)
        print(arm, fast, i, rec["nll"], rec["norm"], time.perf_counter()-start, flush=True)
    with torch.no_grad():
        proof.append(dict(readout=fingerprint(qt.forward(model, edit, rows[2], fast)[0])))
    return edit, proof


def gate(model, folder):
    rows, _ = qt.data("curve", 16000)
    result = dict(revision=qt.REV, source=qt.source(), hardware=qt.hardware(),
                  params=qt.counts(model.c), dtypes=model.dtypes, text_parameters=model.parameters,
                  manifest=qt.manifest("curve"), arms={}, audit={})
    print(result, flush=True)
    with torch.no_grad():
        frozen = fingerprint(qt.forward(model, None, rows[0], False)[0])
        if frozen != fingerprint(qt.forward(model, None, rows[0])[0]):
            raise ValueError("Frozen logits changed")
        result["frozen"] = frozen
    edits = {"frozen": None}
    for arm in qt.ARMS:
        _, ref = pair(model, arm, rows, 421, False)
        del _
        edit, fast = pair(model, arm, rows, 421, True)
        if fast[0]["logits"] != frozen:
            raise ValueError(f"Zero adapter changes logits in {arm}")
        if fast != ref:
            for index, (a, b) in enumerate(zip(fast, ref, strict=True)):
                print(arm, index, [key for key in a if a[key] != b[key]], flush=True)
            raise ValueError("Fused/reference mismatch")
        result["arms"][arm] = fast
        edit.zero_grad(set_to_none=True)
        edits[arm] = edit
        print("BITWISE", arm, flush=True)
    for name, edit in edits.items():
        audit = Engine(folder, net=model, edit=edit).audit()
        result["audit"][name] = audit
        print("AUDIT", name, sum(q["match"] for q in audit), "/", sum(q["n"] for q in audit),
              max(q["max_abs"] for q in audit), flush=True)
    if sum(q["n"] for a in result["audit"].values() for q in a) != 360:
        raise ValueError("Incomplete audit")
    result["peak_bytes"] = torch.cuda.max_memory_allocated()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=qt.MODEL)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    result = gate(qt.Text(args.model), args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("VERIFIED", flush=True)
