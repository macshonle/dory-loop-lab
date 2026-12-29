"""Paper B3. Independently replay the curve or program validation panel at K1–K4."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import curve, ptc_data, ptc_train, qa, train, train_gdp
from .backbone import Dory
from .fetch import DEFAULT, SPEC, digest, verify
from .gdp_cuda import fused

DATA = {"curve": Path("data/curve-v1"), "ptc": Path("data/ptc-train-v1")}
BANDS = ("all", "first4", "rest", "last32")
# Earlier curve fits used 542e9f3. The PTC implementation changed backward
# scratch allocation and its training length guard, preserving forward.
CURVE_BACKEND = {
    "implementation": "serial-fp32-nvrtc",
    "source": {
        "train_gdp.py": "058cfa1e483f738b817ce0551874befb7e176e6caace39cd926c94472ab5b772",
        "gdp_cuda.py": "dbe2190e68723c9c5ab2254443d85bd5f040cdcf972e8dcfa8b4425c26bdfdb4",
        "gdp.cu": "7990ab69055016eaea52a99bee2c64cdd86ce6b8e380571c88585e8f93e17ad9",
    },
}
# Canonical hashes cover the complete frozen validation objects in the
# original curve-s0-421 and PTC s0-16000-421 summaries. Only aggregates
# are copied here, so replay of frozen Dory needs no adapter files.
FROZEN = {
    "curve": (
        "91496951d58bbc493bc483337c4950f8d70986bfb9ecd2e345027b72cb67d7f0",
        dict(all=3.3101786505430937, first4=5.419141999445856,
             rest=3.1695810733363032, last32=2.898334984667599),
    ),
    "ptc": (
        "39a0e28c59db35c277ea8a2ac1d35ac4a3206785d3b7c2937cff30cbdb722cb0",
        dict(nll=0.6850919994364213, cwe=0.9219653177349115, docs=1.0299767537894557,
             entity=0.6504300983022598, join=0.8425934989947325, partial=0.8905082696918639,
             pipeline=0.3280574132707767, planner=0.43775870502964387,
             reach=0.8446091227633453, workflow=0.5113340725887353),
    ),
}


def validation(task, folder, model):
    if task == "curve":
        curve.check(folder)
        _, rows, manifest = train.data_arrays(folder, None)
        if rows.shape != (128, 65):
            raise ValueError("Expected all 128 curve-v1 validation windows")
        return rows, manifest
    _, rows = ptc_data.load(folder, model, 64000)
    if len(rows) != 78 or sum(len(r.labels) for r in rows) != 7068:
        raise ValueError("Expected the complete PTC validation split")
    return rows, ptc_data.MANIFEST


def check_fit(path, task, manifest):
    if path.name != "last.pt":
        raise ValueError("Expected a last.pt file with an adjacent summary")
    # Also checks PTC's versioned trainer, backend and exact cosine horizon.
    summary = qa.check_run(path.parent, False)
    cfg = summary["config"]
    if (
        summary["targets"] != 64000
        or cfg["data_sha256"] != manifest
        or cfg.get("task") != ("ptc-train-v1" if task == "ptc" else None)
    ):
        raise ValueError("Expected a matching 64k checkpoint and task")
    if task == "ptc":
        return summary, cfg["arm"]

    architecture = (cfg["mode"], cfg["rank"], cfg["attention_rank"], cfg["s0"])
    arms = {
        ("s0", None, None, True): "s0",
        ("static", 8, 8, False): "D",
        ("static", 8, 8, True): "s0-D",
    }
    expected = dict(
        bos=True, mask_first=0, batch=1, length=64, valid_windows=128,
        schedule="cosine", schedule_steps=1000, warmup_steps=0, min_lr_ratio=0.0,
        checkpoint=True, rslora=False, balance_mode="none", lora_plus_ratio=1.0,
    )
    if (
        architecture not in arms
        or any(cfg.get(k) != v for k, v in expected.items())
        or summary["step"] != 1000
        or summary["supervised_targets"] != 64000
        or summary["hardware"]["gdp_cuda"] not in (CURVE_BACKEND, train_gdp.backend())
        or any(len(summary["valid"][k]) != 128 for k in BANDS)
    ):
        raise ValueError("Incompatible curve-v1 fit or GDP backend")
    return summary, arms[architecture]


class _AtDepth:
    """Reuse both trainers' validation math, changing only Dory's budget."""

    def __init__(self, model, k):
        self.model = model
        self.lm_head = model.lm_head
        self.k = k

    def __call__(self, ids, *, passes, **options):
        if passes != 4:
            raise ValueError("Expected the original K4 validation protocol")
        return self.model(ids, passes=self.k, **options)


def evaluate(model, update, task, rows, k):
    if type(k) is not int or not 1 <= k <= 4:
        raise ValueError("Expected integer K1 through K4")
    net = _AtDepth(model, k)
    if task == "ptc":
        return ptc_train.validate(net, update, rows)
    return train.validate(net, update, rows, 1, net.lm_head.weight.device, bos=True)


def metrics(task, valid):
    if task == "curve":
        return {name: float(np.mean(valid[name])) for name in BANDS}
    return {"nll": valid["nll"], **{k: v["nll"] for k, v in valid["families"].items()}}


def fingerprint(valid):
    data = json.dumps(valid, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def replay(task, valid, original=None):
    if original is None:
        reference, expected = FROZEN[task]
    else:
        reference, expected = fingerprint(original), metrics(task, original)
    actual = fingerprint(valid)
    observed = metrics(task, valid)
    if observed.keys() != expected.keys():
        raise ValueError("Validation groups changed")
    diffs = {key: abs(observed[key] - expected[key]) for key in expected}
    check = dict(
        exact=reference == actual, expected_sha256=reference, actual_sha256=actual,
        abs_diff=diffs, max_abs=max(diffs.values()),
        mean_abs=math.fsum(diffs.values()) / len(diffs),
    )
    if task == "curve" and original is not None:
        delta = np.abs([np.subtract(valid[k], original[k]) for k in BANDS])
        check.update(row_max_abs=float(delta.max()), row_mean_abs=float(delta.mean()))
    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--task", choices=DATA, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--updates", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    task = args.task
    torch.use_deterministic_algorithms(task == "ptc")
    rows, manifest = validation(task, args.data or DATA[task], args.model)
    summary, arm = (check_fit(args.updates, task, manifest)
                    if args.updates else (None, "frozen"))
    verify(args.model)
    hw = train.hardware("cuda")
    model = Dory.from_folder(args.model, "cuda")
    update = None
    if summary is not None:
        update = qa.load_update(args.updates.parent, summary, model, "cuda")
    report = dict(
        task=task, arm=arm, data_sha256=manifest, model=SPEC["revision"],
        config=summary["config"] if summary else None,
        adapter_sha256=digest(args.updates) if args.updates else None,
        fit_backend=summary["hardware"]["gdp_cuda"] if summary else None,
        hardware=hw, backend=train_gdp.backend(), bos=True, batch=1, dtype="bfloat16",
        deterministic=torch.are_deterministic_algorithms_enabled(),
        source={name: digest(Path(__file__).parent / name) for name in (
            "paper_depth.py", "qa.py", "curve.py", "ptc/pack_masks.py", *ptc_train.SOURCES
        )},
        results={}, seconds={},
    )
    with fused(model):
        for k in range(1, 5):
            key = f"K{k}"
            start = time.perf_counter()
            valid = evaluate(model, update, task, rows, k)
            report["seconds"][key] = time.perf_counter() - start
            if task == "curve":
                report.setdefault("curve_rows", {})[key] = valid
                result = dict(rows=len(rows), targets=len(rows) * 64, **metrics(task, valid))
            else:
                result = valid
            report["results"][key] = result
            print(json.dumps({key: result}, allow_nan=False), flush=True)
    report["k4_replay"] = replay(task, valid, summary["valid"] if summary else None)
    print(json.dumps({"k4_replay": report["k4_replay"]}, allow_nan=False), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
