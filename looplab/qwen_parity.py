"""Required B5 parity gate on the actual checkpoint and real curve rows."""

import argparse
import json
from pathlib import Path
import time

import torch

from . import qwen_train as qt
from .qwen_decode import Engine
from .ptc_parity import fingerprint


def pair(model, arm, rows, seed, fast, decoupled=False):
    edit = qt.Adapter(model.c, arm, seed).to(model.device)
    rates = {"lr_s0": 1e-5, "lr_d": 3e-4} if decoupled else {}
    opt = qt.optimizer(edit, 1e-4, **rates)
    proof = []
    for i, row in enumerate(rows[:2], 1):
        start = time.perf_counter()
        rec = qt.step(model, edit, opt, row, "curve", i, 1000, 1e-4, fast=fast,
                      audit=True, no_eot_boundary=decoupled)
        factor = qt.train.lr_factor(i, 1000, "cosine", 0, 0)
        if any(rec[k] != rate * factor for k, rate in rates.items()):
            raise ValueError("Unexpected group learning rate")
        proof.append(rec)
        print(arm, fast, i, rec["nll"], rec["norm"], time.perf_counter()-start, flush=True)
    with torch.no_grad():
        proof.append(dict(readout=fingerprint(qt.forward(model, edit, rows[2], fast, decoupled)[0])))
    return edit, proof


def gate(model, folder, decoupled=False):
    rows, _ = qt.data("curve", 16000)
    result = dict(revision=qt.REV, source=qt.source(), hardware=qt.hardware(),
                  params=qt.counts(model.c), dtypes=model.dtypes, text_parameters=model.parameters,
                  manifest=qt.manifest("curve"), arms={}, audit={}, no_eot_boundary=decoupled)
    print(result, flush=True)
    with torch.no_grad():
        frozen = fingerprint(qt.forward(model, None, rows[0], False, decoupled)[0])
        if frozen != fingerprint(qt.forward(model, None, rows[0], True, decoupled)[0]):
            raise ValueError("Frozen logits changed")
        result["frozen"] = frozen
    edits = {"frozen": None}
    for arm in (("s0-D",) if decoupled else qt.ARMS):
        _, ref = pair(model, arm, rows, 421, False, decoupled)
        del _
        edit, fast = pair(model, arm, rows, 421, True, decoupled)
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
    if decoupled:
        result["peak_bytes"] = torch.cuda.max_memory_allocated()
        return result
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
    p.add_argument("--decoupled", action="store_true",
                   help="B5.4 no-EOT Joint two-step gate only, S0 1e-5 and D 3e-4")
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    result = gate(qt.Text(args.model), args.model, args.decoupled)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("VERIFIED", flush=True)
