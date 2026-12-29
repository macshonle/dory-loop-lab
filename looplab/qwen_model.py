"""Single-pass Qwen3.5-4B text path. The backbone always stays frozen.

The pure PyTorch path uses the chronological delta update, with state storage
transposed relative to Transformers. Text-only M-RoPE has identical positions
on all axes. The CUDA path only replaces the serial FP32 scan.
"""

from collections import Counter
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import qwen_fetch as pin, qwen_gdn
from .fetch import digest
from .updates import _normal, _zero

ARMS = ("s0", "D", "s0-D")
RANK = 8
EOT = 248044
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def sources():
    return {f: digest(Path(__file__).with_name(f)) for f in (
        "qwen_fetch.py", "qwen_model.py", "qwen_gdn.py", "qwen_gdn.cu", "updates.py"
    )}


def counts(config):
    n = config["layer_types"].count("linear_attention")
    if config["num_hidden_layers"] != len(config["layer_types"]):
        raise ValueError("Inconsistent layer count")
    states = (n * config["linear_num_value_heads"] * config["linear_value_head_dim"]
              * config["linear_key_head_dim"])
    mlp = (config["num_hidden_layers"] * len(PROJECTIONS) * RANK
           * (config["hidden_size"] + config["intermediate_size"]))
    return dict(zip(ARMS, (states, mlp, states + mlp), strict=True))


class Adapter(nn.Module):
    """FP32 zero initial states and/or independent unscaled rank-eight factors."""

    def __init__(self, c, arm, seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.states = nn.ParameterDict()
        self.a = nn.ParameterDict()
        self.b = nn.ParameterDict()
        for i, kind in enumerate(c["layer_types"]):
            if arm != "D" and kind == "linear_attention":
                self.states[str(i)] = _zero(c["linear_num_value_heads"],
                                            c["linear_value_head_dim"], c["linear_key_head_dim"])
            if arm != "s0":
                for j, key in enumerate(PROJECTIONS):
                    name = f"{i}_{key}"
                    x, y = c["hidden_size"], c["intermediate_size"]
                    if key == "down_proj":
                        x, y = y, x
                    self.a[name] = _normal(seed + (i + 1)*100 + j, x, x, RANK)
                    self.b[name] = _zero(RANK, y)
        if sum(t.numel() for t in self.parameters()) != counts(c)[arm]:
            raise ValueError("Wrong adapter size")

    def project(self, x, base, name):
        return base + (x.float() @ self.a[name] @ self.b[name]).to(base.dtype)


def _norm(x, weight):
    v = x.float()
    v = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)
    return (v * (1 + weight.float())).to(x.dtype)


def _rotate(x, angles):
    cos, sin = angles
    first, second, rest = x.split((32, 32, 192), -1)
    return torch.cat((first*cos - second*sin, second*cos + first*sin, rest), -1)


def _qk(x):
    return (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)).float()


def _attention(x, weights, angles, cache, layer):
    def linear(key):
        return F.linear(x, weights[f"self_attn.{key}_proj.weight"])

    def rotate(tensor, name):
        norm = _norm(tensor, weights[f"self_attn.{name}_norm.weight"])
        return _rotate(norm, angles).transpose(1, 2)

    q, gate = linear("q").unflatten(-1, (16, 512)).chunk(2, -1)
    q = rotate(q, "q")
    k = rotate(linear("k").unflatten(-1, (4, 256)), "k")
    v = linear("v").unflatten(-1, (4, 256)).transpose(1, 2)
    if cache is not None:
        k, v = cache.attention(layer, k, v)
    if cache is None or cache.prefill:
        y = F.scaled_dot_product_attention(
            q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), is_causal=True,
        ).transpose(1, 2)
    else:
        y = F.scaled_dot_product_attention(
            q.reshape(len(x), 4, 4, 256), k, v, attn_mask=cache.mask,
        ).reshape(len(x), 1, 16, 256)
    return F.linear((y * gate.sigmoid()).flatten(2), weights["self_attn.o_proj.weight"])


def _delta(x, weights, initial, fast, cache, layer):
    def w(name):
        return weights["linear_attn." + name]

    def linear(name):
        return F.linear(x, w(f"in_proj_{name}.weight"))

    mixed = linear("qkv")
    if cache is None:
        mixed = F.pad(mixed.transpose(1, 2), (3, 0))
    else:
        mixed = cache.convolution(layer, mixed).transpose(1, 2)
    mix = F.silu(F.conv1d(mixed, w("conv1d.weight"), groups=8192))
    q, k, v = mix.transpose(1, 2).split((2048, 2048, 4096), -1)
    q, k = (_qk(t.unflatten(-1, (16, 128)).repeat_interleave(2, 2)) for t in (q, k))
    v = v.unflatten(-1, (32, 128)).float()
    beta = linear("b").sigmoid().float()
    dt = F.softplus(linear("a").float() + w("dt_bias"))
    decay = torch.exp(-w("A_log").float().exp() * dt)
    fn = qwen_gdn.scan if fast else qwen_gdn.reference
    options = {} if cache is None else cache.state(layer)
    out = fn(q * (128**-0.5), k, v, decay, beta, initial, **options).to(x.dtype)
    normed = out.float() * torch.rsqrt(out.float().square().mean(-1, keepdim=True) + 1e-6)
    gated = (w("norm.weight") * normed.to(x.dtype)).flatten(2) * F.silu(linear("z").float())
    return F.linear(gated.to(x.dtype), w("out_proj.weight"))


class Text:
    """Only the 426 language tensors, in their original on-disk dtypes."""

    def __init__(self, folder=pin.MODEL, device="cuda"):
        folder = Path(folder)
        pin.verify(folder)
        self.c = json.loads((folder / "config.json").read_bytes())["text_config"]
        if (counts(self.c) != {"s0": 12582912, "D": 9043968, "s0-D": 21626880}
                or not self.c["tie_word_embeddings"]):
            raise ValueError("Unexpected Qwen architecture")
        index = json.loads((folder / "model.safetensors.index.json").read_bytes())
        named = {}
        prefix = "model.language_model."
        for shard in sorted(set(index["weight_map"].values())):
            if shard not in pin.FILES:
                raise ValueError(shard)
            with safe_open(folder / shard, framework="pt", device="cpu") as tensors:
                for key in tensors.keys():
                    if key.startswith(prefix):
                        if index["weight_map"][key] != shard:
                            raise ValueError(key)
                        named[key[len(prefix):]] = tensors.get_tensor(key).to(device)
        self.dtypes = dict(Counter(str(t.dtype) for t in named.values()))
        self.parameters = sum(t.numel() for t in named.values())
        if len(named) != 426 or self.dtypes != {"torch.bfloat16": 378, "torch.float32": 48}:
            raise ValueError("Incomplete text checkpoint")
        for key, tensor in named.items():
            full = key.endswith(("linear_attn.A_log", "linear_attn.norm.weight"))
            if (tensor.dtype == torch.float32) != full:
                raise ValueError(f"Unexpected dtype for {key}")
        self.embed = named.pop("embed_tokens.weight")
        self.norm = named.pop("norm.weight")
        self.layers = [{} for _ in self.c["layer_types"]]
        for name, tensor in named.items():
            kind, idx, suffix = name.split(".", 2)
            if kind != "layers":
                raise ValueError(name)
            self.layers[int(idx)][suffix] = tensor
        self.device = self.embed.device
        self.inv = 1 / (1e7 ** (torch.arange(0, 64, 2, device=device).float() / 64))

    def angles(self, positions):
        freq = positions.float().unsqueeze(-1) * self.inv
        return tuple(f.unsqueeze(-2).to(self.embed.dtype) for f in (freq.cos(), freq.sin()))

    def _block(self, x, i, edit, fast, angles, cache):
        w = self.layers[i]
        z = _norm(x, w["input_layernorm.weight"])
        if self.c["layer_types"][i] == "linear_attention":
            s = edit.states[str(i)] if edit is not None and str(i) in edit.states else None
            x = x + _delta(z, w, s, fast, cache, i)
        else:
            x = x + _attention(z, w, angles, cache, i)
        z = _norm(x, w["post_attention_layernorm.weight"])

        def project(t, key):
            base = F.linear(t, w[f"mlp.{key}.weight"])
            if edit is not None and len(edit.a):
                return edit.project(t, base, f"{i}_{key}")
            return base

        act = F.silu(project(z, "gate_proj")) * project(z, "up_proj")
        return x + project(act, "down_proj")

    def hidden(self, ids, edit=None, *, fast=True, recompute=False, cache=None):
        if cache is not None and (not fast or recompute or torch.is_grad_enabled()):
            raise ValueError("Caching is inference only")
        x = F.embedding(ids, self.embed)
        pos = (torch.arange(ids.size(1), device=x.device)[None, :]
               if cache is None or cache.prefill else cache.positions())
        angles = self.angles(pos)
        for i in range(len(self.layers)):
            fn = partial(self._block, i=i, edit=edit, fast=fast, angles=angles, cache=cache)
            x = checkpoint(fn, x, use_reentrant=False, preserve_rng_state=False) if recompute else fn(x)
        return _norm(x, self.norm)

    def logits(self, h):
        return F.linear(h, self.embed)

    @contextmanager
    def merged(self, edit):
        """Temporarily fold each trained FP32 product into one BF16 weight."""
        if not len(edit.a) or torch.is_grad_enabled():
            raise ValueError("Expected a LoRA adapter in inference mode")
        original = {}
        try:
            for key in edit.a:
                i, name = key.split("_", 1)
                index, field = int(i), f"mlp.{name}.weight"
                base = self.layers[index][field]
                original[index, field] = base
                self.layers[index][field] = (
                    base.float() + (edit.a[key] @ edit.b[key]).T
                ).to(base.dtype)
            if len(edit.states):
                only = Adapter(self.c, "s0", 421)
                only.states = edit.states
                yield only
            else:
                yield None
        finally:
            for (i, field), weight in original.items():
                self.layers[i][field] = weight
