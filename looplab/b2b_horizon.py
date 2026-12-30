"""Score all six K4 checkpoints with unbroken causal prefills and a fresh cache per row."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import b2_adapter, b2_eval, b2b_export, b2b_panel, b2b_stats, ctx_state
from . import paper_controls, paper_data, train
from .ctx_state import read, write
from .fetch import SPEC, digest
from .paper_confirm import _pin
from .ptc_decode import _Cache, _cached

ROOT = Path("runs/aim2/b2b")


def endpoint(name):
    """Bind each model to its evaluated weights and original per-document text scores."""
    stage_b2 = name in ("b2o", "ce")
    base = b2_eval.ROOT if stage_b2 else ctx_state.ROOT
    key = "o" if name == "b2o" else name
    folder = base / "eval" / key
    if name == "frozen":
        path = None
    elif stage_b2:
        path = b2_eval.checkpoint(key)
    else:
        path = b2b_export.checkpoint(name)
    sha = digest(path) if path else None
    receipt = read(folder / "summary.json")
    text = read(folder / "text.json")
    if (receipt["adapter"] != sha or text["checkpoint"] != sha
            or receipt["sha256"]["done"] != digest(folder / "done.json")
            or read(folder / "done.json")["text.json"] != digest(folder / "text.json")
            or text["revision"] != SPEC["revision"] or text["passes"] != 4
            or text["manifest"] != paper_data.MANIFEST):
        raise ValueError("Wrong original K4 endpoint or drift panel")
    return path, text


@torch.no_grad()
def losses(net, edit, row, bos):
    """Use the existing inference recurrence, which supports long prompts in one pass."""
    ids = train.inputs(row, bos)
    width = ids.size(1)
    cache = _Cache([width], width, ids.device)
    cache.begin()
    if edit is not None:
        edit.reset(bos=bos)
    with _cached(net, cache, getattr(edit, "offsets", None)):
        logits = net(ids, passes=4, intervention=edit)
    # The extra logit after BOS predicts the conditioning token, never a scored label.
    return paper_controls.nll(logits[:, int(bos):], row).cpu()


def score(net, name, rows, audit):
    torch.cuda.synchronize()
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    path, original = endpoint(name)
    edit = None
    if path:
        load = b2_adapter.load if name in ("b2o", "ce") else ctx_state.load
        edit = load(net, path).eval().requires_grad_(False)
    result, prefix = {}, {}
    for mode in b2b_stats.MODES:
        bos = mode == "bos"
        full, short, gaps = [], [], []
        for row, shift in zip(rows, audit["shifts"], strict=True):
            row = row[None].to("cuda")
            # Replay even the shifted documents from their original Stage A boundary.
            short.append(losses(net, edit, row[:, shift:shift+513], bos))
            full.append(losses(net, edit, row, bos))
            if shift == 0:
                gaps.append((full[-1][:, :512] - short[-1]).double().mean().abs().item())
        check = paper_controls.bands(torch.cat(short))
        for band, values in check.items():
            if values != [original["bands"][mode][band][i] for i in audit["indices"]]:
                raise ValueError(f"{name} {mode} short replay changed at {band}")
        result[mode] = torch.cat(full).numpy()
        if not np.isfinite(result[mode]).all():
            raise ValueError("Nonfinite full-context NLL")
        prefix[mode] = dict(replayed=len(short), same_start=len(gaps),
                            max_abs_mean_gap=max(gaps, default=None))
        print(name, mode, "checked", len(short), "short and long rows", flush=True)
    torch.cuda.synchronize()
    return result, dict(checkpoint=original["checkpoint"], prefix=prefix,
                        seconds=time.perf_counter()-start, allocated=torch.cuda.max_memory_allocated(),
                        reserved=torch.cuda.max_memory_reserved())


def run():
    if ROOT.exists():
        raise FileExistsError("B2b results already exist, use --analyze to recompute statistics")
    rows, audit = b2b_panel.load()
    rows = torch.from_numpy(rows).long()
    net, _ = ctx_state.setup()
    results, jobs = {}, {}
    for arm in b2b_stats.LABELS:
        losses_by_mode, jobs[arm] = score(net, arm, rows, audit)
        for mode, values in losses_by_mode.items():
            results[f"{arm}_{mode}"] = values
    ROOT.mkdir(parents=True)
    np.savez(ROOT / "losses.npz", **results)
    files = ("b2b_panel.py", "b2b_horizon.py", "ptc_decode.py", "ptc_decode.cu",
             "gdp.cu", "backbone.py", "updates.py", "paper_controls.py", "train.py")
    write(ROOT / "run.json", dict(panel=audit, jobs=jobs, revision=SPEC["revision"],
          torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
          passes=4, losses=digest(ROOT / "losses.npz"),
          sources={f: digest(Path(__file__).with_name(f)) for f in files}))


def analyze():
    run_info = read(ROOT / "run.json")
    panel = run_info["panel"]
    archive = ROOT / "losses.npz"
    if (digest(archive) != run_info["losses"] or panel != b2b_panel.load()[1]
            or run_info["revision"] != SPEC["revision"] or run_info["passes"] != 4):
        raise ValueError("Changed horizon panel, losses or model")
    data = {}
    with np.load(archive, allow_pickle=False) as values:
        for arm in b2b_stats.LABELS:
            if run_info["jobs"][arm]["checkpoint"] != endpoint(arm)[1]["checkpoint"]:
                raise ValueError("Changed checkpoint")
            data[arm] = {m: values[f"{arm}_{m}"] for m in b2b_stats.MODES}
    report = b2b_stats.analyze(data)
    if report["documents"] != panel["documents"]:
        raise ValueError("Incomplete document pairing")
    _pin(ROOT / "stats.json", (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    _pin(ROOT / "tables.md", ("\n\n".join(b2b_stats.tables(report)) + "\n").encode())
    print("Checked", report["documents"], "paired documents across", len(data), "K4 endpoints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze", action="store_true", help="Recheck saved results without CUDA")
    if not parser.parse_args().analyze:
        run()
    analyze()
