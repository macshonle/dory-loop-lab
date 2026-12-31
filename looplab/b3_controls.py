"""Score validation calibration on the common B1 cache and fill missing long controls."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import aim_dory, aim_execution, b2_adapter, b2_eval, b2b_panel
from . import b3_eval, b3_fit, b3_horizon, b3_stats, ctx_pack, ctx_state
from .b3_fit import ROOT
from .ctx_state import read
from .fetch import digest


def archived(name):
    """Return the loader, weights and text receipt for the actual graded comparator."""
    if name in ("J421", "OD421"):
        row = read(aim_execution.ROOT / "a3.json")["k4"]["endpoints"][name]
        path = (Path(row["fit"]["path"]) / "last.pt" if row["fit"]
                else aim_execution.control("k4", name)[1])
        folder = Path(row["path"])
        loader = aim_dory.load
    elif name in ("b2o", "ctx", "stack"):
        key = "o" if name == "b2o" else name
        path = b2_eval.checkpoint(key)
        folder = b2_eval.ROOT / "eval" / key
        loader = b2_adapter.load
    elif name in ("frozen", "o", "s0"):
        path = None if name == "frozen" else ctx_state.ROOT / "fits" / name / "last.pt"
        folder = ctx_state.ROOT / "eval" / name
        loader = ctx_state.load
    else:
        raise ValueError("Unknown B3 reference")
    text = read(folder / "text.json")
    sha = digest(path) if path else None
    if text["checkpoint"] != sha or b3_stats.endpoint(name)[0]["checkpoint"] != sha:
        raise ValueError("Wrong B3 reference checkpoint")
    return loader, path, text


def check_valid(name, path, values):
    if name == "frozen":
        expected = read(ctx_state.ROOT / "cache.json")["frozen"]
    elif name == "stack":
        return  # No standalone validation was run on the B2 stack.
    else:
        expected = read(path.with_name("summary.json"))["valid"]
    if values["ce"] != expected.get("ce", expected.get("nll")):
        raise ValueError(f"{name} gold-token NLL changed")
    if "kl" in expected and values["kl"] != expected["kl"]:
        raise ValueError(f"{name} context KL changed")
    if "ctx" in expected and (values["kl"] != expected["ctx"]
                              or values["calibration"] != expected["calibration"]["student"]):
        raise ValueError(f"{name} B2 validation changed")


def run(group):
    controls = group == "controls"
    names = b3_stats.CONTROLS if controls else b3_eval.HALVES
    dest = ROOT / f"{group}.json"
    if dest.exists():
        raise FileExistsError(dest)
    _, valid, audit = ctx_pack.load_pack()
    net, _ = ctx_state.setup()
    _, targets = b3_fit.cache(audit)
    result = dict(cache=b3_fit.CACHE, arms={})
    extra = {}
    if controls:
        rows, panel = b2b_panel.load()
        rows = torch.as_tensor(rows, device="cuda", dtype=torch.long)
        result["panel"] = panel
    for name in names:
        start = time.monotonic()
        if controls:
            loader, path, text = archived(name)
            edit = loader(net, path).eval().requires_grad_(False) if path else None
        else:
            path = b3_eval.checkpoint(name)
            edit = b3_eval.load(net, name)
            folder = ROOT / "eval" / name
            b3_eval.verify(name, read(folder / "provenance.json"))
            text = read(folder / "text.json")
        values = b3_fit.validate(net, edit, valid, targets)
        record = dict(checkpoint=text["checkpoint"], valid=values)
        if controls:
            check_valid(name, path, values)
            if name in b3_horizon.EXTRA:
                losses, replay = b3_horizon.score_rows(net, edit, rows, panel, text)
                extra.update({f"{name}_{mode}": x for mode, x in losses.items()})
                record["prefix"] = replay
        else:
            record["component"] = text["component"]
            record["fingerprint"] = text["fingerprint"]
        del edit
        record["seconds"] = time.monotonic()-start
        result["arms"][name] = record
        print(name, values, flush=True)
    if controls:
        archive = b3_horizon.ROOT / "controls.npz"
        with archive.open("xb") as stream:
            np.savez(stream, **extra)
        result["losses"] = digest(archive)
    ctx_state.write(dest, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("controls", "halves"))
    run(parser.parse_args().group)
