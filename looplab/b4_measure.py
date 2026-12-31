"""Stage B4. Matched validation and full 2,048-label prefills for each evaluated arm."""

import argparse
import math
import time

import numpy as np
import torch

from . import b2b_panel, b3_controls, b3_fit, b3_horizon, b4_eval, b4_fit
from . import ctx_cache, ctx_pack, ctx_state
from .b2b_stats import MODES
from .ctx_state import read, write
from .fetch import SPEC, digest

ROOT = b4_fit.ROOT / "horizon"
ARCHIVED = {"frozen": "frozen", "o421": "o", "od421": "od"}


def _panel():
    if digest(ctx_cache.CACHE) != b3_fit.CACHE:
        raise ValueError("Changed B1 context teacher cache")
    rows, panel = b2b_panel.load()
    return rows, panel, b3_horizon.references(panel)


def _inputs(name, panel):
    """Accept a sealed GPU journal without waiting for the independent CPU replays."""
    folder = b4_fit.ROOT / "eval" / name
    stamp = read(folder / "provenance.json")
    text = read(folder / "text.json")
    done = read(folder / "done.json")
    b4_eval.verify(name, stamp)
    if (any(done[k] != digest(folder / k) for k in ("provenance.json", "text.json"))
            or text["revision"] != SPEC["revision"] or text["passes"] != 4
            or text["manifest"] != panel["paper"]):
        raise ValueError("Wrong B4 short text evaluation")
    identity = dict(name=name, panel=panel, revision=SPEC["revision"], passes=4,
                    checkpoint=text["checkpoint"], fingerprint=text["fingerprint"],
                    cache=b3_fit.CACHE, text=done["text.json"], provenance=done["provenance.json"],
                    scorer=digest(__file__), horizon=digest(b3_horizon.__file__),
                    validator=digest(b3_fit.__file__), torch=str(torch.__version__),
                    cuda=torch.version.cuda)
    # verify() checked the parent summary against its fitted tensors. Only the
    # complete model can reuse that validation, never either isolated surface.
    valid = None
    if name in b4_fit.FITS:
        valid = read(b4_eval.checkpoint(name).with_name("summary.json"))["valid"]
    return text, identity, valid


def _validation(net, edit, saved):
    if saved is not None:
        return saved
    _, rows, audit = ctx_pack.load_pack()
    _, targets = b3_fit.cache(audit)
    return b3_fit.validate(net, edit, rows, targets)


def _check(valid, losses):
    calibration = valid["calibration"]
    if ((valid["rows"], valid["targets"]) != (78, 7068)
            or any(not 0 <= valid[k] < math.inf for k in ("kl", "ce"))
            or any(not 0 <= calibration[k] <= 1 for k in ("accuracy", "confidence", "ece"))):
        raise ValueError("Invalid masked validation or calibration")
    if set(losses) != set(MODES) or any(
        a.shape != (8, 2048) or not np.isfinite(a).all() or (a < 0).any() for a in losses.values()
    ):
        raise ValueError("Invalid B2b long-panel losses")
    return valid, losses


def run(name):
    start = time.perf_counter()
    if name not in b4_eval.NAMES:
        raise ValueError("Expected a new B4 evaluation")
    folder = ROOT / name
    if folder.exists():
        raise FileExistsError(folder)
    rows, panel, _ = _panel()
    text, identity, saved = _inputs(name, panel)
    net, _ = ctx_state.setup()
    edit = b4_eval.load(net, name)
    with torch.inference_mode():
        valid = _validation(net, edit, saved)
        rows = torch.as_tensor(rows, device="cuda", dtype=torch.long)
        losses, prefix = b3_horizon.score_rows(net, edit, rows, panel, text)
    torch.cuda.synchronize()
    _check(valid, losses)
    folder.mkdir(parents=True)
    np.savez(folder / "losses.npz", **losses)
    summary = dict(identity=identity, losses=digest(folder / "losses.npz"), prefix=prefix,
                   valid=valid, seconds=time.perf_counter()-start, gpu=torch.cuda.get_device_name(),
                   allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    write(folder / "run.json", summary)
    write(folder / "done.json", {"run.json": digest(folder / "run.json")})
    print(name, valid, prefix, summary["seconds"], flush=True)


def _long(folder, identity, saved):
    info = read(folder / "run.json")
    if (info["identity"] != identity or info["losses"] != digest(folder / "losses.npz")
            or any(info["prefix"][m]["replayed"] != 8 for m in MODES)):
        raise ValueError("Changed long-panel identity, losses or replay")
    if "valid" in info:
        if saved is not None and info["valid"] != saved:
            raise ValueError("Full-fit validation changed")
        saved = info["valid"]
    with np.load(folder / "losses.npz", allow_pickle=False) as values:
        return _check(saved, {m: values[m] for m in MODES})


def measure(name):
    """Read and revalidate scores only. Keep the B1 O and B3 OD archives distinct."""
    if name not in ARCHIVED and name not in b4_eval.NAMES:
        raise ValueError("Unknown B4 measurement")
    _, panel, refs = _panel()
    if name in ("frozen", "o421"):
        key = ARCHIVED[name]
        prior = read(b3_fit.ROOT / "controls.json")
        item = prior["arms"][key]
        _, path, text = b3_controls.archived(key)
        if (prior["cache"] != b3_fit.CACHE or prior["panel"] != panel
                or item["checkpoint"] != text["checkpoint"]):
            raise ValueError("Changed B3 reference")
        b3_controls.check_valid(key, path, item["valid"])
        return _check(item["valid"], refs[key])
    if name == "od421":
        path, _, identity = b3_horizon.inputs("od", panel)
        summary = read(path.with_name("summary.json"))
        b3_fit.check(summary, "od")
        return _long(b3_horizon.ROOT / "od", identity, summary["valid"])
    folder = ROOT / name
    if read(folder / "done.json")["run.json"] != digest(folder / "run.json"):
        raise ValueError("Changed B4 measurement receipt")
    _, identity, saved = _inputs(name, panel)
    return _long(folder, identity, saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, choices=b4_eval.NAMES)
    run(parser.parse_args().name)
