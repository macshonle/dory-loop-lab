"""Frozen B5 development baselines and an optional independent HF forward check.

Run --transformers in a separate Transformers 5.5.0 environment with the
same CUDA torch build. This check never loads remote code or another model.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import qwen_gdn, qwen_ptc, qwen_train
from .fetch import digest


def _chronological(query, key, value, g, beta, initial_state, output_final_state,
                   use_qk_l2norm_in_kernel):
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    if initial_state is not None or output_final_state or not use_qk_l2norm_in_kernel:
        raise ValueError("Unexpected HF GatedDeltaNet arguments")
    q, k = (l2norm(x, dim=-1, eps=1e-6).float() for x in (query, key))
    y = qwen_gdn.reference(q * (q.shape[-1]**-0.5), k, value.float(), g.exp(), beta.float())
    return y.to(value.dtype), None


@torch.no_grad()
def independent(model, folder):
    import transformers
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    if (transformers.__version__ != "5.5.0" or hf.causal_conv1d_fn is not None
            or hf.chunk_gated_delta_rule is not None or hf.FusedRMSNormGated is not None):
        raise ValueError("Use Transformers 5.5.0 without optional fused kernels")
    cfg = hf.Qwen3_5TextConfig.from_dict(dict(model.c))
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        net = hf.Qwen3_5TextModel(cfg)
    state = {"embed_tokens.weight": model.embed, "norm.weight": model.norm}
    for i, layer in enumerate(model.layers):
        state.update({f"layers.{i}.{k}": w for k, w in layer.items()})
    net.load_state_dict(state, strict=True, assign=True)
    net.rotary_emb = hf.Qwen3_5TextRotaryEmbedding(cfg, device=model.device)
    net.requires_grad_(False).eval()
    chat = qwen_ptc.Chat(folder)
    prompt = chat.render("What is the capital of France? Answer with just the city name.")
    ids = torch.tensor([chat.tokenizer.encode(prompt, add_special_tokens=False).ids],
                       device=model.device)
    ref = model.logits(model.hidden(ids, fast=False))
    results = dict(positions=ids.size(1), logits=ref.numel(), source=digest(hf.__file__))
    for label, scan in (
        ("fused", None),
        ("chunk", hf.torch_chunk_gated_delta_rule),
        ("recurrent", hf.torch_recurrent_gated_delta_rule),
        ("aligned", _chronological),
    ):
        if scan is None:
            actual = model.logits(model.hidden(ids))
        else:
            for layer in net.layers:
                if hasattr(layer, "linear_attn"):
                    layer.linear_attn.chunk_gated_delta_rule = scan
            h = net(input_ids=ids, use_cache=False).last_hidden_state
            actual = F.linear(h, net.embed_tokens.weight)
        delta = (actual.float() - ref.float()).abs()
        exact = torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
        if not delta.isfinite().all() or (label in ("fused", "aligned") and not exact):
            raise ValueError(f"Unexpected Qwen reference result: {label}")
        results[label] = dict(exact=exact, max_abs=delta.max().item(), mean_abs=delta.mean().item(),
                              matches=(actual.argmax(-1) == ref.argmax(-1)).sum().item())
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=qwen_train.MODEL)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--transformers", action="store_true")
    p.add_argument("--no-eot-boundary", action="store_true",
                   help="Score the curve panel without its leading delimiter")
    args = p.parse_args()
    if args.no_eot_boundary and args.transformers:
        p.error("--no-eot-boundary is for curve evaluation only")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.use_deterministic_algorithms(True)
    model = qwen_train.Text(args.model)
    results = dict(revision=qwen_train.REV, source=qwen_train.source())
    if args.transformers:
        results["independent"] = independent(model, args.model)
        print(results["independent"])
    else:
        results["no_eot_boundary"] = args.no_eot_boundary
        for task in (("curve",) if args.no_eot_boundary else ("curve", "ptc")):
            _, rows = qwen_train.data(task, 64000)
            results[task] = qwen_train.validate(model, None, rows, args.no_eot_boundary)
            print(task, results[task].get("nll", "complete"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
