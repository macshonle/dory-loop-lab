"""Exact CUDA fixtures for a fresh-cache, unpadded Mac serving comparison."""

import json

import torch
from safetensors.torch import load_file

from . import aim_dory, b2b_export, ctx_state
from .fetch import SPEC, digest
from .paper_confirm import _pin
from .ptc_decode import CudaGreedy, _Cache, _cached

OUT = b2b_export.OUT / "o_kl_3e-6_cuda_parity.json"
PROMPTS = {
    "bare": "The capital of France is",
    "tool": (
        "<|im_start|>system\nWrite JavaScript. Use await logic.query_reach({start}) "
        "and return the list of packages.<|im_end|>\n"
        "<|im_start|>user\nWhich packages can I reach from Cedar?<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    ),
}
STEPS = 16


def top10(scores):
    """Use lowest token ID first for exact ties, consistent with argmax."""
    x = scores.flatten().float().cpu()
    if x.numel() < 10 or not x.isfinite().all():
        raise ValueError("Invalid next-token logits")
    ids = x.argsort(descending=True, stable=True)[:10]
    return dict(ids=ids.tolist(), logits=x[ids].tolist())


def trace(engine, k, ids):
    """Like CudaGreedy.decode, but always collect 16 IDs, including any EOS."""
    cache = _Cache([len(ids)], len(ids) + STEPS, engine.device)
    with _cached(engine.net, cache, getattr(engine.update, "offsets", None)):
        first = engine._prefill(cache, k, [ids])
        scores = [first]
        for _ in range(1, STEPS):
            last = scores[-1].argmax(-1, keepdim=True)
            scores.append(engine._logits(cache, k, last))
    scores = torch.cat(scores)
    if not scores.isfinite().all():
        raise ValueError("Nonfinite greedy logits")
    return first, scores.argmax(-1).tolist()


@torch.no_grad()
def reference(net, tok, edit, k, ids):
    first, tokens = trace(CudaGreedy(net, tok, edit, graph=False), k, ids)
    # Cross-check prefill with Stage A's uncached recurrence and the same
    # last-row projection. Include a separate FP32 head for higher precision
    # comparisons, without changing the serving model's native greedy choices.
    with aim_dory.mixers(net, edit):
        if edit is not None:
            edit.reset()
        x = torch.tensor([ids], device=first.device)
        last = net(x, passes=k, intervention=edit, hidden=True)[:, -1]
        if not torch.equal(first, net.lm_head(last)):
            raise ValueError("Cached and full prefill disagree")
        fp32 = torch.nn.functional.linear(last.float(), net.lm_head.weight.float())
    return dict(top10=top10(first), fp32_head_top10=top10(fp32), greedy_ids=tokens)


def build():
    meta = b2b_export.verify("o")
    net, tok = ctx_state.setup()
    if tok.token_to_id("<s>") != 1:
        raise ValueError("Unexpected BOS")
    edit = aim_dory.make(net, "offset", 421, 4).requires_grad_(False).eval()
    matrices = load_file(b2b_export.path("o"))
    edit.load_state_dict({"offsets." + key[1:]: x for key, x in matrices.items()}, strict=True)
    saved = ctx_state.load(net, b2b_export.checkpoint("o")).requires_grad_(False)
    prompts = {}
    for name, text in PROMPTS.items():
        bos = name == "tool"
        ids = ([1] if bos else []) + tok.encode(text, add_special_tokens=False).ids
        runs = {}
        for k in (4, 2):
            frozen = reference(net, tok, None, k, ids)
            offset = reference(net, tok, edit, k, ids)
            if reference(net, tok, saved, k, ids) != offset:
                raise ValueError("Reloaded O generation differs from checkpoint")
            runs[f"K{k}"] = dict(frozen=frozen, o=offset)
        prompts[name] = dict(text=text, bos=bos, input_ids=ids, runs=runs)
    return dict(revision=SPEC["revision"], tokenizer_sha256=SPEC["files"]["tokenizer.json"]["sha256"],
                adapter_sha256=meta["sha256"], checkpoint_sha256=meta["source_sha256"],
                dtype="float32", top10_source="native BF16 head promoted to FP32",
                fp32_head_top10_source="FP32 projection of last BF16 hidden state",
                tie_break="lowest token ID", stop_on_eos=False, steps=STEPS, prompts=prompts)


if __name__ == "__main__":
    result = build()
    _pin(OUT, (json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n").encode())
    print(OUT, digest(OUT))
