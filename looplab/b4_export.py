"""Serve one selected SO fit as two lossless GDP exports and matched B2b traces."""

import json
from pathlib import Path

from safetensors.numpy import save
from safetensors.torch import load_file
import torch

from . import aim_dory, b2b_export, b2b_parity, b4_eval, b4_fit, b4_stage, ctx_state
from .fetch import SPEC, digest
from .paper_confirm import _pin

OUT = Path("runs/exports")
PARTS = {"s0": "s0", "o": "s_offset"}
PARITY = OUT / "so_kl_cuda_parity.json"


def path(part):
    if part not in PARTS:
        raise ValueError("Unknown SO component")
    return OUT / f"so_kl_{part}.safetensors"


def split(update):
    """Require exactly two site-complete FP32 state surfaces and no LoRA parameters."""
    states = {}
    for key, component in (("s0", "s0"), ("o", "offset")):
        tensors = {n: x for n, x in update.items() if aim_dory.component(n) == component}
        states[key] = b2b_export.arrays(key, tensors)
    if len(update) != sum(map(len, states.values())):
        raise ValueError("Unexpected non-state parameters in SO export")
    return states


def export(name):
    if name not in b4_fit.FITS or b4_fit.FITS[name][0] != "s0-offset":
        raise ValueError("Expected a trained B4 SO fit")
    src = b4_eval.checkpoint(name)
    info, _ = b4_stage.endpoint(name)
    saved = b4_fit.saved(src)
    config = saved["summary"]["config"]
    if info["checkpoint"] != digest(src):
        raise ValueError("Wrong SO parent")
    OUT.mkdir(exist_ok=True, parents=True)
    result = {}
    for key, arrays in split(saved["update"]).items():
        target = path(key)
        _pin(target, save(arrays))
        meta = dict(arm="SO_KL", kind=PARTS[key], seed=config["seed"], rates=config["rates"],
                    source_checkpoint=src.as_posix(), source_sha256=digest(src),
                    sha256=digest(target), revision=config["revision"], sites=list(aim_dory.SITES),
                    shape=list(b2b_export.SHAPE), dtype="float32", count=2_162_688,
                    max_abs_diff=b2b_export._compare(target.read_bytes(), arrays))
        sidecar = target.with_suffix(".json")
        _pin(sidecar, (json.dumps(meta, indent=2, allow_nan=False) + "\n").encode())
        if ctx_state.read(sidecar) != meta:
            raise ValueError("SO sidecar mismatch")
        result[key] = meta
    return result


def load_export(net, seed, part):
    arm = {"so": "s0-offset", "s0": "s0", "o": "offset"}[part]
    edit = aim_dory.make(net, arm, seed, 4)
    tensors = {}
    for key in (PARTS if part == "so" else [part]):
        for site, x in load_file(path(key)).items():
            tensors["initial_states." + site if key == "s0" else "offsets." + site[1:]] = x
    edit.load_state_dict(tensors, strict=True)
    return edit.requires_grad_(False).eval()


@torch.no_grad()
def parity(name, meta):
    """Keep B2b's frozen and o entries. Add s0 and so for the second surface and the pair."""
    net, tok = ctx_state.setup()
    if tok.token_to_id("<s>") != 1:
        raise ValueError("Unexpected BOS")
    seed = meta["s0"]["seed"]
    saved = b4_eval.load(net, name)
    edits = {k: load_export(net, seed, k) for k in ("s0", "o", "so")}
    for key, tensor in saved.state_dict().items():
        if not torch.equal(tensor, edits["so"].state_dict()[key]):
            raise ValueError("Reloaded SO tensor differs from checkpoint")
    prompts = {}
    for label, text in b2b_parity.PROMPTS.items():
        bos = label == "tool"
        ids = ([1] if bos else []) + tok.encode(text, add_special_tokens=False).ids
        runs = {}
        for k in (4, 2):
            traces = {part: b2b_parity.reference(net, tok, edit, k, ids)
                      for part, edit in {"frozen": None, **edits}.items()}
            if b2b_parity.reference(net, tok, saved, k, ids) != traces["so"]:
                raise ValueError("SO checkpoint and paired exports generated different traces")
            runs[f"K{k}"] = traces
        prompts[label] = dict(text=text, bos=bos, input_ids=ids, runs=runs)
    return dict(revision=SPEC["revision"], tokenizer_sha256=SPEC["files"]["tokenizer.json"]["sha256"],
                adapter_sha256=meta["o"]["sha256"], s0_sha256=meta["s0"]["sha256"],
                checkpoint_sha256=meta["o"]["source_sha256"], arm="SO_KL", seed=seed,
                dtype="float32", top10_source="native BF16 head promoted to FP32",
                fp32_head_top10_source="FP32 projection of last BF16 hidden state",
                tie_break="lowest token ID", stop_on_eos=False, steps=b2b_parity.STEPS, prompts=prompts)


if __name__ == "__main__":
    chosen = b4_stage.export_choice()
    exports = export(chosen)
    traces = parity(chosen, exports)
    _pin(PARITY, (json.dumps(traces, allow_nan=False, separators=(",", ":")) + "\n").encode())
    print("SO export", chosen)
    for key in PARTS:
        print(path(key), exports[key]["sha256"], "max_abs_diff", exports[key]["max_abs_diff"])
    print(PARITY, digest(PARITY))
