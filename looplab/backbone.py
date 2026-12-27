"""Differentiable PyTorch reference for NVIDIA Nemotron-Labs Dory 2.0 4B.

Architecture and tensor layout follow NetProjects' MLX dory2.py
(Copyright (c) 2026 NetProjects, MIT). Full causal sequences only, one
independent row per example. If right-padding, mask its loss externally.
This portable implementation prioritizes inspectability over throughput.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute

# Physical sites P1–14, P15–38 and P39–52. A visit to the middle section
# reuses the same modules and starts with fresh causal attention/GDP states.
_LAYOUT = "DFDFDAFDFDFDAFDFDFDAFDFDFDAFDFDFDAFDFDFDFDAFDFDFDFDF"
_KINDS = {"D": "linear_attention", "F": "mlp", "A": "full_attention"}
_EPS = 1e-5


@dataclass(frozen=True)
class _Shape:
    vocab_size: int = 131072
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    linear_num_key_heads: int = 8
    linear_num_value_heads: int = 96
    linear_key_head_dim: int = 64
    linear_value_head_dim: int = 32
    loop_conditioning_hidden_size: int = 256
    loop_adapter_rank: int = 256


def _rms(x, eps=_EPS):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


class _Norm(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return (_rms(x.float()) * self.weight).to(x.dtype)


class _GDP(nn.Module):
    """Three gated delta updates per token. Keep the state in float32."""

    def __init__(self, shape):
        super().__init__()
        self.hk = shape.linear_num_key_heads
        self.hv = shape.linear_num_value_heads
        self.dk = shape.linear_key_head_dim
        self.dv = shape.linear_value_head_dim
        k = self.hk * self.dk
        v = self.hv * self.dv
        w = shape.hidden_size
        self.v_proj = nn.Linear(w, 3 * v, bias=False)
        self.k_proj = nn.Linear(w, 3 * k, bias=False)
        self.q_proj = nn.Linear(w, k, bias=False)
        self.a_proj = nn.Linear(w, self.hv, bias=False)
        self.b_proj = nn.Linear(w, 3 * self.hv, bias=False)
        self.z_proj = nn.Linear(w, v, bias=False)
        self.out_proj = nn.Linear(v, w, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.hv))
        self.dt_bias = nn.Parameter(torch.ones(self.hv))
        channels = 3 * v + 4 * k
        self.conv1d = nn.Conv1d(channels, channels, 4, groups=channels, bias=False)
        self.norm = _Norm(v)  # The learned scale spans all groups.

    def forward(self, x, initial=None):
        batch, length, _ = x.shape
        hk, hv, dk, dv = self.hk, self.hv, self.dk, self.dv
        mixed = torch.cat((self.v_proj(x), self.k_proj(x), self.q_proj(x)), -1)
        causal = F.pad(mixed.transpose(1, 2), (3, 0))
        conv = F.silu(self.conv1d(causal).transpose(1, 2))
        v, k, q = conv.split((3 * hv * dv, 3 * hk * dk, hk * dk), -1)
        v = v.reshape(batch, length, 3, hv, dv).float()
        k = k.reshape(batch, length, 3, hk, dk)
        q = q.reshape(batch, length, hk, dk)
        # Normalize keys and queries to unit length, then scale queries
        # by 1/sqrt(dk). Match the BF16 rounding point of MLX normalize_qk.
        k = _rms(k.float(), 1e-6 / dk).to(x.dtype) * (dk**-0.5)
        q = _rms(q.float(), 1e-6 / dk).to(x.dtype) / dk
        k = k.repeat_interleave(hv // hk, -2).float()
        q = q.repeat_interleave(hv // hk, -2).float()
        interval = F.softplus(self.a_proj(x).float() + self.dt_bias)
        decay = torch.exp(-self.A_log.float().exp() * interval)
        beta = self.b_proj(x).sigmoid().reshape(batch, length, 3, hv, 1).float()
        state = (
            x.new_zeros((batch, hv, dv, dk), dtype=torch.float32)
            if initial is None else initial.expand(batch, -1, -1, -1)
        )
        outputs = []
        for t in range(length):
            state = state * decay[:, t, :, None, None]
            for step in range(3):
                key = k[:, t, step, :, None, :]
                residual = v[:, t, step] - (state * key).sum(-1)
                state = state + (residual * beta[:, t, step]).unsqueeze(-1) * key
            outputs.append((state * q[:, t, :, None, :]).sum(-1))
        out = torch.stack(outputs, dim=1).flatten(2).to(x.dtype)
        gated = out.float() * F.silu(self.z_proj(x).float())
        grouped = _rms(gated.reshape(batch, length, hk, -1))
        return self.out_proj((grouped.flatten(2) * self.norm.weight).to(x.dtype))


class _Attention(nn.Module):
    def __init__(self, shape):
        super().__init__()
        w, d = shape.hidden_size, shape.head_dim
        self.d = d
        self.groups = shape.num_attention_heads // shape.num_key_value_heads
        self.q_proj = nn.Linear(w, d * shape.num_attention_heads, bias=False)
        self.k_proj = nn.Linear(w, d * shape.num_key_value_heads, bias=False)
        self.v_proj = nn.Linear(w, d * shape.num_key_value_heads, bias=False)
        self.o_proj = nn.Linear(d * shape.num_attention_heads, w, bias=False)

    def forward(self, x, adapters=None):
        def apply(name, layer, inputs):
            base = layer(inputs)
            if adapters is None:
                return base
            return base + adapters[name](inputs).to(base.dtype)

        def project(name, layer):
            return apply(name, layer, x).unflatten(-1, (-1, self.d)).transpose(1, 2)

        q = project("q", self.q_proj)
        k = project("k", self.k_proj).repeat_interleave(self.groups, 1)
        v = project("v", self.v_proj).repeat_interleave(self.groups, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return apply("o", self.o_proj, y.transpose(1, 2).flatten(2))


class _FFN(nn.Module):
    def __init__(self, shape):
        super().__init__()
        w, h = shape.hidden_size, shape.intermediate_size
        self.up_proj = nn.Linear(w, h, bias=False)
        self.down_proj = nn.Linear(h, w, bias=False)

    def forward(self, x):
        return self.down_proj(F.relu(self.up_proj(x)).square())


class _Conditioning(nn.Module):
    """The checkpoint's native FiLM, low-rank branch and residual gate."""

    def __init__(self, shape):
        super().__init__()
        c = shape.loop_conditioning_hidden_size
        w, r = shape.hidden_size, shape.loop_adapter_rank
        self.gamma_head = nn.Linear(c, w)
        self.beta_head = nn.Linear(c, w)
        self.gate_head = nn.Linear(c, w)
        self.down_proj = nn.Linear(w, r, bias=False)
        self.up_proj = nn.Linear(r, w, bias=False)
        self.adapter_gate = nn.Linear(c, r)

    def forward(self, x, cond):
        x = x * (1 + self.gamma_head(cond)) + self.beta_head(cond)
        update = self.up_proj(self.down_proj(x) * self.adapter_gate(cond))
        return x + update, 1 + self.gate_head(cond)


class _Block(nn.Module):
    def __init__(self, shape, site, kind):
        super().__init__()
        self.site = site
        self.kind = kind
        self.norm = _Norm(shape.hidden_size)
        self.mixer = {"D": _GDP, "A": _Attention, "F": _FFN}[kind](shape)
        self.editable = kind == "F" and 14 <= site <= 39
        if site > 14:
            self.loop_conditioning = _Conditioning(shape)

    def forward(self, x, cond, cycle, intervention):
        z = self.norm(x)
        if cond is not None:
            z, gate = self.loop_conditioning(z, cond)
        if self.editable and intervention is not None:
            branch = intervention(
                self.site, cycle, z, self.mixer.up_proj, self.mixer.down_proj
            )
        elif cycle and self.kind == "D" and getattr(intervention, "initial_states", None):
            branch = self.mixer(z, intervention.initial_states[f"p{self.site}"])
        elif cycle and self.kind == "A" and getattr(intervention, "attention", None):
            branch = self.mixer(z, intervention.attention[f"p{self.site}_pass{cycle}"])
        else:
            branch = self.mixer(z)
        return x + (branch * gate if cond is not None else branch)


class _Conditioner(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c * 2, c), nn.SiLU(), nn.Linear(c, c))

    def forward(self, cycle, passes):
        ref = self.mlp[0].bias
        half = ref.numel() // 2
        i = torch.arange(half, dtype=torch.float32, device=ref.device)
        freq = torch.exp((-math.log(100.0) * i) / half)
        progress = (cycle / passes) * freq * 100
        budget = (passes / 4) * freq * 100
        inputs = torch.cat((progress.cos(), progress.sin(), budget.cos(), budget.sin()))
        return self.mlp(inputs.to(ref.dtype))


class _Seam(nn.Module):
    def __init__(self, c, w):
        super().__init__()
        self.entry_norm = _Norm(w)
        self.entry_gamma = nn.Linear(c, w)
        self.entry_beta = nn.Linear(c, w)
        self.input_mix = nn.Linear(c, w)
        self.exit_gate = nn.Linear(c, w)

    def forward(self, source, anchor, cond):
        x = self.entry_norm(source) * (1 + self.entry_gamma(cond))
        return x + self.entry_beta(cond) + self.input_mix(cond) * anchor


class _StateUpdate(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.proj = nn.Linear(w, w)
        self.base_alpha_raw = nn.Parameter(torch.zeros(w))

    def forward(self, state, branch, source):
        rate = self.proj(source).sigmoid() * F.softplus(self.base_alpha_raw)
        return state + rate * (branch - state)


class Dory(nn.Module):
    """Frozen Dory with an optional FFN replacement on selected visits."""

    def __init__(self, shape):
        super().__init__()
        self.shape = shape
        self.width = w = shape.hidden_size
        self.hidden = shape.intermediate_size
        c = shape.loop_conditioning_hidden_size
        self.embed_tokens = nn.Embedding(shape.vocab_size, w)
        self.layers = nn.ModuleList(
            _Block(shape, site, kind) for site, kind in enumerate(_LAYOUT, 1)
        )
        self.loop_conditioner = _Conditioner(c)
        self.loop_seam = _Seam(c, w)
        self.state_update = _StateUpdate(w)
        self.norm_f = _Norm(w)
        self.lm_head = nn.Linear(w, shape.vocab_size, bias=False)
        self.requires_grad_(False)

    @classmethod
    def tiny(cls, seed=0):
        """Deterministic untrained CPU fixture with all 52 physical sites."""
        shape = _Shape(128, 16, 64, 4, 2, 4, 2, 4, 4, 4, 8, 4)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            return cls(shape).float().eval()

    @classmethod
    def from_folder(cls, path, device="cpu"):
        """Load the pinned BF16 format without running any checkpoint code."""
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        shape = _Shape()
        expected = dict(
            asdict(shape),
            model_type="dory2",
            dtype="bfloat16",
            hidden_act="relu2",
            n_input_layers=14,
            n_recurrent_layers=24,
            n_output_layers=14,
            num_hidden_layers=52,
            loop_input_mixing=True,
            loop_conditioning_max_loops=4,
            linear_num_householder=3,
            linear_conv_kernel_dim=4,
            tie_word_embeddings=False,
            rms_norm_eps=_EPS,
            block_types=[_KINDS[k] for k in _LAYOUT],
        )
        for key, value in expected.items():
            if cfg.get(key) != value:
                raise ValueError(f"Unsupported Dory config field {key}")
        # Meta initialization + assign avoids a second full copy of the model.
        with torch.device("meta"):
            model = cls(shape)
        weights = {}
        for index in (1, 2):
            file = path / f"model-{index:05d}-of-00002.safetensors"
            with safe_open(file, framework="pt", device="cpu") as shard:
                for key in sorted(shard.keys()):
                    name = key.removeprefix("model.")
                    tensor = shard.get_tensor(key)
                    if name in weights or tensor.dtype != torch.bfloat16:
                        raise ValueError(f"Duplicate or non-BF16 parameter {key}")
                    if name.endswith("conv1d.weight"):
                        tensor = tensor.transpose(1, 2)  # MLX [C,K,1] → PyTorch [C,1,K]
                    weights[name] = tensor.to(device)
        model.load_state_dict(weights, strict=True, assign=True)
        return model.eval()

    def forward(self, ids, passes=4, intervention=None, checkpoint=False, hidden=False):
        """Run whole sequences, returning logits or normalized pre-head states.

        intervention(site, cycle, z, up, down) supplies the complete FFN
        branch before the native gate and residual. Sites are one-based.
        P14 and P39 get cycle 0. A checkpointed callable must be replayable.
        """
        if type(passes) is not int or not 1 <= passes <= 4:
            raise ValueError("passes must be an integer from 1 to 4")
        if ids.ndim != 2 or not ids.numel():
            raise ValueError("ids must be a nonempty [batch, time] tensor")

        def run(x, sites, cond=None, cycle=0):
            for site in sites:
                block = self.layers[site - 1]
                if checkpoint and torch.is_grad_enabled():
                    x = recompute(
                        block, x, cond, cycle, intervention, use_reentrant=False
                    )
                else:
                    x = block(x, cond, cycle, intervention)
            return x

        anchor = run(self.embed_tokens(ids), range(1, 15))
        state = anchor
        for cycle in range(1, passes + 1):
            cond = self.loop_conditioner(cycle, passes)
            source = state + anchor
            entry = source if cycle == 1 else self.loop_seam(source, anchor, cond)
            branch = run(entry, range(15, 39), cond, cycle)
            proposed = self.state_update(state, branch, source)
            gate = self.loop_seam.exit_gate(cond) + int(cycle == 1)
            state = state + gate * (proposed - state)
        output = self.norm_f(run(state, range(39, 53), cond))
        return output if hidden else self.lm_head(output)
