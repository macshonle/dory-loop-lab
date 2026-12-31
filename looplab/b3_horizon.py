"""Stage B3. Full-prefill K4 retention on the eight paired B2b documents."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import b2b_horizon as previous, b2b_panel, b3_eval, b3_fit, ctx_state, paper_controls, pointers
from .aim_pairs import interval, table
from .b2b_stats import BANDS, DRAWS, LATE, MODES, SEED
from .ctx_state import read
from .fetch import SPEC, digest
from .paper_confirm import _pin

ROOT = b3_fit.ROOT / "horizon"
CONTROLS = ("frozen", "o", "s0", "b2o")
EXTRA = ("stack", "J421", "OD421", "ctx")


def references(panel):
    """Load the original losses in place, with the exact same panel and scoring code."""
    folder = previous.ROOT
    info = read(folder / "run.json")
    if (info["panel"] != panel or panel["documents"] != 8 or info["passes"] != 4
            or info["revision"] != SPEC["revision"] or info["torch"] != str(torch.__version__)
            or info["cuda"] != torch.version.cuda or info["losses"] != digest(folder / "losses.npz")
            or any(digest(Path(__file__).with_name(k)) != v for k, v in info["sources"].items())):
        raise ValueError("B2b panel, model, backend or archive changed")
    data = {}
    with np.load(folder / "losses.npz", allow_pickle=False) as values:
        for arm in CONTROLS:
            if info["jobs"][arm]["checkpoint"] != previous.endpoint(arm)[1]["checkpoint"]:
                raise ValueError("Wrong B2b reference checkpoint")
            data[arm] = {mode: values[f"{arm}_{mode}"] for mode in MODES}
    return data


def inputs(name, panel):
    """The GPU journals are complete before CPU program replays finish."""
    if name not in b3_fit.FITS:
        raise ValueError("Expected a joint fit")
    path = b3_eval.checkpoint(name)
    folder = b3_fit.ROOT / "eval" / name
    text = read(folder / "text.json")
    stamp = read(folder / "provenance.json")
    done = read(folder / "done.json")
    b3_eval.verify(name, stamp)
    if (any(done[k] != digest(folder / k) for k in ("provenance.json", "text.json"))
            or text["revision"] != SPEC["revision"] or text["passes"] != 4
            or text["manifest"] != panel["paper"]):
        raise ValueError("Changed 512-label evaluation or joint checkpoint")
    identity = dict(name=name, panel=panel, checkpoint=text["checkpoint"], text=done["text.json"],
                    revision=SPEC["revision"], passes=4, scorer=digest(__file__),
                    b2b=digest(previous.ROOT / "run.json"))
    return path, text, identity


def score_rows(net, edit, rows, panel, text):
    """A fresh short replay at the original offset, then a single unbroken long prefill."""
    data, replay = {}, {}
    for mode in MODES:
        short, full, gaps = [], [], []
        for row, shift in zip(rows.split(1), panel["shifts"], strict=True):
            short.append(previous.losses(net, edit, row[:, shift:shift+513], mode == "bos"))
            full.append(previous.losses(net, edit, row, mode == "bos"))
            if not shift:
                gaps.append((full[-1][:, :512] - short[-1]).double().mean().abs().item())
        bands = paper_controls.bands(torch.cat(short))
        for band, values in bands.items():
            if values != [text["bands"][mode][band][i] for i in panel["indices"]]:
                raise ValueError(f"Changed {mode} replay of 512 labels at {band}")
        data[mode] = torch.cat(full).numpy()
        if data[mode].shape != (8, 2048) or not np.isfinite(data[mode]).all():
            raise ValueError("Incomplete or nonfinite long panel")
        replay[mode] = dict(replayed=len(short), same_start=len(gaps), max_abs_mean_gap=max(gaps))
    return data, replay


def run(name):
    start = time.perf_counter()
    folder = ROOT / name
    if folder.exists():
        raise FileExistsError(folder)
    rows, panel = b2b_panel.load()
    references(panel)
    path, text, identity = inputs(name, panel)
    net, _ = ctx_state.setup()
    edit = b3_fit.load(net, path).eval().requires_grad_(False)
    rows = torch.as_tensor(rows, device="cuda", dtype=torch.long)
    data, replay = score_rows(net, edit, rows, panel, text)
    torch.cuda.synchronize()
    folder.mkdir(parents=True)
    np.savez(folder / "losses.npz", **data)
    summary = dict(identity=identity, losses=digest(folder / "losses.npz"), prefix=replay,
                   seconds=time.perf_counter()-start, allocated=torch.cuda.max_memory_allocated(),
                   reserved=torch.cuda.max_memory_reserved(), gpu=torch.cuda.get_device_name())
    ctx_state.write(folder / "run.json", summary)
    print(name, "verified short replays and 2048 labels per document", replay, summary["seconds"])


def summarize(data, selected):
    """Resample each paired document difference with B2b's fixed seed and draw count."""
    means = {}
    for arm, record in data.items():
        for mode in MODES:
            x = np.asarray(record[mode], dtype=np.float64)
            if x.shape != (8, 2048) or not np.isfinite(x).all() or (x < 0).any():
                raise ValueError("Expected eight paired 2048-label losses")
            for band, (i, j) in BANDS.items():
                means[arm, mode, band] = x[:, i:j].mean(1)

    def estimate(x):
        point = pointers.paired_deltas(x)
        return dict(mean=point["mean"], ci95=point["ci95"])

    def difference(a, b, mode, band):
        return estimate(means[a, mode, band] - means[b, mode, band])

    arms = {a: {m: {k: dict(nll=estimate(means[a, m, k]), delta=difference(a, "frozen", m, k))
                     for k in BANDS} for m in MODES} for a in data}
    pairs = [(a, b) for a in data if a in b3_fit.FITS
             for b in (*CONTROLS[1:], *EXTRA) if b in data]
    pairs.append((selected["od"], selected["j"]))
    contrasts = {f"{a}-{b}": {m: {k: difference(a, b, m, k) for k in BANDS} for m in MODES}
                 for a, b in pairs}
    return dict(selected=selected, documents=8, seed=SEED, draws=DRAWS, arms=arms, contrasts=contrasts)


def analyze():
    from .b3_controls import archived

    _, panel = b2b_panel.load()
    data = references(panel)
    controls = read(b3_fit.ROOT / "controls.json")
    archive = ROOT / "controls.npz"
    if controls["panel"] != panel or digest(archive) != controls["losses"]:
        raise ValueError("Changed B3 long control panel")
    with np.load(archive, allow_pickle=False) as values:
        for name in EXTRA:
            receipt = controls["arms"][name]
            if (receipt["checkpoint"] != archived(name)[2]["checkpoint"]
                    or any(receipt["prefix"][m]["replayed"] != 8 for m in MODES)):
                raise ValueError("Changed long control checkpoint or replay")
            data[name] = {mode: values[f"{name}_{mode}"] for mode in MODES}
    selected = {}
    selection = read(b3_fit.ROOT / "selection.json")
    for family in ("od", "j"):
        choice = selection[family]
        selected[family] = choice["name"]
        names = choice["candidates"]
        if family not in names or selected[family] not in names:
            raise ValueError("Missing primary or selected joint arm")
        for name in names:
            if name not in b3_fit.FITS or b3_fit.FITS[name][0] != b3_fit.FITS[family][0]:
                raise ValueError("Wrong joint family")
            _, _, identity = inputs(name, panel)
            folder = ROOT / name
            info = read(folder / "run.json")
            if (info["identity"] != identity or info["losses"] != digest(folder / "losses.npz")
                    or any(info["prefix"][m]["replayed"] != 8 for m in MODES)):
                raise ValueError("Changed B3 panel, weights or horizon losses")
            with np.load(folder / "losses.npz", allow_pickle=False) as values:
                data[name] = {m: values[m] for m in MODES}
    report = summarize(data, selected)
    prior = read(previous.ROOT / "stats.json")
    if any(prior["arms"][a] != report["arms"][a] for a in CONTROLS):
        raise ValueError("B2b estimates did not reproduce")
    return report


def tables(report):
    from .b3_stats import LABELS

    yield "## Retention through 2,048 labels"
    yield ("All fits use the same eight [B2b documents](AIM2-STAGE-B2B-HORIZON.md#which-documents-qualified) "
           "and one full K4 prefill per boundary and document. The 512-label replays at the original starts "
           "matched every archived band mean. Only long prefills contribute here. Δ subtracts the archived "
           "B2b Frozen NLL within each document. Both boundaries score identical targets. The full row "
           "includes labels 1–4. Intervals use 20,000 paired document draws with NumPy `default_rng(421)` "
           "and percentiles 2.5 and 97.5. No long-panel results entered selection.")
    for mode, title in zip(MODES, ("Bare", "BOS-prefixed"), strict=True):
        rows = []
        for band in BANDS:
            for name, arm in report["arms"].items():
                if name in CONTROLS[1:]:
                    continue
                value = arm[mode][band]
                nll = value["nll"]
                low, high = nll["ci95"]
                rows.append([band.replace("-", "–"), LABELS[name],
                             f"{nll['mean']:.6f} [{low:.6f}, {high:.6f}]",
                             interval(value["delta"], 6)])
        yield f"### {title} long-panel NLL"
        yield table("Labels|Arm|Nats per label [95%]|Δ vs Frozen [95%]", rows)
    yield "### Late and full-window paired contrasts"
    yield "Differences subtract the second arm from the first. Negative favors the first."
    rows = []
    for pair, values in report["contrasts"].items():
        left, right = pair.split("-")
        for band in (*LATE, "1-2048"):
            rows.append([f"{LABELS[left]} vs {LABELS[right]}", band.replace("-", "–"),
                         *(interval(values[m][band], 6) for m in MODES)])
    yield table("Contrast|Labels|Δ bare [95%]|Δ BOS [95%]", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--name", choices=b3_fit.FITS)
    action.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.analyze:
        report = analyze()
        _pin(ROOT / "stats.json", (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
        _pin(ROOT / "tables.md", ("\n\n".join(tables(report)) + "\n").encode())
        print("Checked eight paired documents, selected", report["selected"])
    else:
        run(args.name)
