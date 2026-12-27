"""Dory 2 FFN updates for unpadded, full-sequence training.

Physical sites and visits are one-based. Visit zero denotes a flank. Call
reset() before each model forward and collect balance() after the last site.
For bias balancing call step_bias() once after the optimizer step.
All trainable parameters are FP32. Move this module by device only.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import _LAYOUT

SITES = (16, 18, 21, 23, 25, 28, 30, 32, 35, 37)
# Experts per bank, rank per expert. Top two, except for static.
PILOT = {
    "static": (1, 8),
    "separate": (16, 4),
    "more": (32, 2),
    "shared": (16, 4),
    "pass_router": (16, 4),
    "replay": (16, 4),
    "pool": (64, 4),
}
SINGLE = ("dense", "sparse", "rank", "hybrid")
MODES = (*PILOT, *SINGLE)


def _normal(seed, fan_in, *shape):
    rng = torch.Generator().manual_seed(seed)
    a = torch.randn(shape, dtype=torch.float32, generator=rng)
    return nn.Parameter(a.mul_(fan_in**-0.5))


def _zero(*shape):
    return nn.Parameter(torch.zeros(shape, dtype=torch.float32))


def _keys(mode, site, cycle):
    physical = f"p{site}"
    local = f"{physical}_pass{cycle}"
    bank = local if mode in ("static", "separate", "more") else physical
    router = local if mode in ("separate", "more", "pass_router") else physical
    return bank, router


def _counts(ids, experts):
    counts = torch.zeros(experts, dtype=torch.long, device=ids.device)
    counts.scatter_add_(0, ids.flatten(), torch.ones_like(ids.flatten()))
    return counts


def _without_bos(x, stride):
    """Remove the first row of each sequence from a flattened [B * T, D]."""
    return x.view(-1, stride, x.size(1))[:, 1:].flatten(0, 1)


def _route(x, router, *, bias=None, bos_stride=0, penalize=True):
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    logits = x @ router
    if bias is None:
        values, ids = logits.topk(2, dim=-1)
    else:
        # The bias affects selection only. Gate weights and their gradients
        # come from the original scores of the two selected experts.
        ids = (logits.detach() + bias).topk(2, dim=-1).indices
        values = logits.gather(1, ids)
    experts = router.size(1)
    counts = _counts(ids, experts)  # Dispatch the entire input, including BOS.
    weights = values.softmax(-1)
    if not penalize or bos_stride == 1:
        return ids, weights, counts, logits.new_zeros(())
    # No capacity limits. The gradient of the balance term only flows
    # through the full softmax, never the hard assignment fractions.
    if bos_stride:
        logits = _without_bos(logits, bos_stride)
        assigned = _counts(_without_bos(ids, bos_stride), experts)
    else:
        assigned = counts
    usage = assigned.float() / (2 * len(logits))
    penalty = experts * (usage * logits.softmax(-1).mean(0)).sum()
    return ids, weights, counts, penalty


def _scaled(delta, scale):
    return delta if scale == 1.0 else delta * scale


class _Bank(nn.Module):
    """One expert set. Each expert owns both halves of a ReLU² FFN."""

    def __init__(self, seed, width, hidden, rank, experts, scale=1.0):
        super().__init__()
        self.scale = scale
        self.au = _normal(seed, width, experts, width, rank)
        self.bu = _zero(experts, rank, hidden)
        self.ad = _normal(seed + 1, hidden, experts, hidden, rank)
        self.bd = _zero(experts, rank, width)

    def forward(self, z, up, down, route):
        u = up(z).flatten(0, 1)
        x = z.flatten(0, 1).float()
        if route is None:
            du = _scaled(x @ self.au[0] @ self.bu[0], self.scale)
            act = (u + du.to(u.dtype)).relu().square()
            delta = _scaled(act.float() @ self.ad[0] @ self.bd[0], self.scale)
            return down(act.view(*z.shape[:-1], -1)) + delta.view_as(z).to(z.dtype)

        ids, weights, counts = route
        # Group assignments once. Only activations are permuted. Never gather
        # a full expert matrix for each token. The portable implementation
        # synchronizes CUDA once per dispatch to obtain the split sizes.
        order = ids.flatten().argsort()
        sizes = counts.tolist()
        tokens = order // ids.shape[1]
        # Gather once so backward needs only one scatter for each input.
        inputs = x.index_select(0, tokens).split(sizes)
        base = u.index_select(0, tokens).split(sizes)
        factors = zip(
            self.au.unbind(), self.bu.unbind(), self.ad.unbind(), self.bd.unbind()
        )
        active, deltas = [], []
        for tokens_x, tokens_u, (au, bu, ad, bd) in zip(inputs, base, factors):
            if tokens_x.size(0) == 0:
                continue
            du = _scaled(tokens_x @ au @ bu, self.scale)
            act = (tokens_u + du.to(u.dtype)).relu().square()
            active.append(act)
            deltas.append(_scaled(act.float() @ ad @ bd, self.scale))

        restore = order.argsort()
        acts = torch.cat(active).index_select(0, restore).view(*ids.shape, -1)
        delta = torch.cat(deltas).index_select(0, restore).view(*ids.shape, -1)
        # Evaluate the frozen down projection just once. Center on the native
        # activation to preserve bitwise parity even when gate sums round.
        w = weights.unsqueeze(-1)
        plain = u.relu().square()
        change = ((acts.float() - plain[:, None, :]) * w).sum(1)
        avg = plain + change.to(plain.dtype)
        base = down(avg.view(*z.shape[:-1], -1))
        return base + (delta * w).sum(1).view_as(z).to(z.dtype)

    @torch.no_grad()
    def output_cosine(self, z, up, down):
        """Mean over nonzero expert pairs on the same probe token.

        Subtract the unmodified FFN from each expert's full branch. This
        captures both LoRAs and the intervening nonlinearity, independent of
        the factors' choice of basis. Compute only when stats() is requested.
        """
        u = up(z)
        du = _scaled(z.float() @ self.au @ self.bu, self.scale)
        act = (u + du.to(u.dtype)).relu().square()
        delta = _scaled(act.float() @ self.ad @ self.bd, self.scale)
        plain = u.relu().square().unsqueeze(0)
        branches = down(torch.cat((plain, act)))
        change = (branches[1:] + delta.to(z.dtype)).float() - branches[:1].float()
        vectors = change.transpose(0, 1)
        norms = vectors.norm(dim=-1)
        valid = norms > 0
        unit = vectors / norms.masked_fill(~valid, 1).unsqueeze(-1)
        cosine = unit @ unit.transpose(1, 2)
        pairs = torch.triu(valid[:, :, None] & valid[:, None, :], diagonal=1)
        values = cosine[pairs]
        return values.mean().item() if values.numel() else None


class _Projection(nn.Module):
    """Unscaled FP32 attention LoRA, independent of FFN rank scaling."""

    def __init__(self, seed, inputs, outputs, rank):
        super().__init__()
        self.a = _normal(seed, inputs, inputs, rank)
        self.b = _zero(rank, outputs)

    def forward(self, x):
        return x.float() @ self.a @ self.b


class Update(nn.Module):
    """One of seven recurrent pilot designs or four shared single-site controls.

    For sparse/rank/hybrid, rank denotes the total budget in units of
    rank-one updates to both matrices. Dory has hidden = 4 * width, so five
    paired channels cost exactly one such unit. Hybrid splits the budget.
    """

    def __init__(
        self,
        mode,
        width,
        hidden,
        seed=421,
        rank=None,
        site=37,
        *,
        balance_mode="loss",
        rslora=False,
        bias_step=0.001,
        shape=None,
        attention_rank=None,
        s0=False,
    ):
        super().__init__()
        if mode not in (*MODES, "s0") or min(width, hidden) < 1:
            raise ValueError((mode, width, hidden))
        if rank is not None and rank < 1:
            raise ValueError("rank must be positive")
        if balance_mode not in ("loss", "none", "bias"):
            raise ValueError("Unknown router balancing mode")
        if not math.isfinite(bias_step) or bias_step <= 0:
            raise ValueError("bias_step must be finite and positive")
        self.balance_mode = balance_mode
        self.bias_step = bias_step
        self.rslora = rslora
        self.scale = 1.0
        self.mode, self.site = mode, site
        self.sites = (site,) if self.mode in SINGLE else SITES
        self.matrix_size = width * hidden
        self.register_buffer(
            "_zero", torch.zeros((), dtype=torch.float32), persistent=False
        )
        self.reset()
        if mode == "s0":
            if rank is not None or rslora or balance_mode == "bias" or attention_rank:
                raise ValueError("Standalone s0 has no FFN, attention or router")
            s0 = True
        if s0 or attention_rank is not None:
            if shape is None or shape.hidden_size != width or mode in SINGLE:
                raise ValueError("Recurrent controls need a matching Dory shape and mode")
            if s0:
                self.initial_states = nn.ParameterDict({
                    f"p{p}": _zero(
                        shape.linear_num_value_heads,
                        shape.linear_value_head_dim,
                        shape.linear_key_head_dim,
                    )
                    for p in range(15, 39) if _LAYOUT[p - 1] == "D"
                })
            if attention_rank is not None:
                if attention_rank < 1:
                    raise ValueError("attention rank must be positive")
                q = shape.num_attention_heads * shape.head_dim
                kv = shape.num_key_value_heads * shape.head_dim
                dims = ((width, q), (width, kv), (width, kv), (q, width))
                self.attention = nn.ModuleDict()
                for p in range(15, 39):
                    if _LAYOUT[p - 1] != "A":
                        continue
                    for cycle in range(1, 5):
                        code = 1_000_000 + seed * 1000 + p * 20 + (cycle - 1) * 4
                        self.attention[f"p{p}_pass{cycle}"] = nn.ModuleDict({
                            name: _Projection(code + i, *dims[i], attention_rank)
                            for i, name in enumerate("qkvo")
                        })
        if mode == "s0":
            self.sites, self.rank = (), None
            return
        if mode in SINGLE:
            if site not in (*SITES, 14, 39):
                raise ValueError(f"P{site} is not an eligible Dory FFN")
            # The tiny CPU fixture has fewer than 640 hidden channels.
            self.rank = min(128, max(hidden // 5, 1)) if rank is None else rank
            self._single(seed, width, hidden)
            return

        self.experts, default = PILOT[mode]
        self.rank = default if rank is None else rank
        if rslora:
            self.scale = self.rank**-0.5
        self.banks = nn.ModuleDict()
        self.routers = nn.ParameterDict()
        for p in SITES:
            for cycle in range(1, 5):
                bank, key = _keys(mode, p, cycle)
                code = seed + p * 100 + cycle * 4
                if bank not in self.banks:
                    self.banks[bank] = _Bank(
                        code, width, hidden, self.rank, self.experts, self.scale
                    )
                if mode != "static" and key not in self.routers:
                    self.routers[key] = _normal(code + 2, width, width, self.experts)
                    if balance_mode == "bias":
                        self.register_buffer(
                            f"bias_{key}",
                            torch.zeros(self.experts, dtype=torch.float32),
                        )

    def _single(self, seed, width, hidden):
        if self.mode == "dense":
            self.du, self.dd = _zero(hidden, width), _zero(width, hidden)
            return
        if self.mode == "hybrid" and self.rank < 2:
            raise ValueError("hybrid needs a budget of at least two ranks")
        r = {"sparse": 0, "rank": self.rank, "hybrid": self.rank // 2}[self.mode]
        channels = 5 * (self.rank - r)
        if channels > hidden:
            raise ValueError(f"{channels} channels requested, only {hidden} available")
        if r:
            if self.rslora:
                self.scale = r**-0.5
            self.au, self.bu = _normal(seed + 1, width, r, width), _zero(hidden, r)
            self.ad, self.bd = _normal(seed + 2, hidden, r, hidden), _zero(width, r)
        if channels:
            rng = torch.Generator().manual_seed(seed)
            indices = torch.randperm(hidden, generator=rng)[:channels].clone()
            self.register_buffer("channels", indices)
            self.du, self.dd = _zero(channels, width), _zero(width, channels)

    def effective(self, up, down):
        """Single-site effective FP32 weights, before rounding to the base dtype."""
        if self.mode not in SINGLE:
            raise ValueError("Only single-site updates have two effective matrices")
        u, d = up.weight.float(), down.weight.float()
        if self.mode == "dense":
            return u + self.du, d + self.dd
        if self.mode in ("rank", "hybrid"):
            u = u + _scaled(self.bu @ self.au, self.scale)
            d = d + _scaled(self.bd @ self.ad, self.scale)
        if self.mode in ("sparse", "hybrid"):
            u = u.index_add(0, self.channels, self.du)
            d = d.index_add(1, self.channels, self.dd)
        return u, d

    @torch.no_grad()
    def calibrated_lr(self, eps=1e-8, target=1e-5, lora_plus_ratio=1.0):
        """Estimate AdamW LR for the requested first-step RMS across both matrices.

        Call once at zero initialization after clipping the first gradients.
        Bias correction gives g/(|g|+eps) at step one. A has zero gradient,
        and we neglect the second-order LR² decay term on the LoRA product.
        Include the overlap of rank and channel updates in hybrid's norm.
        Return the base rate before multiplying B's rate by lora_plus_ratio.
        """
        if self.mode not in SINGLE or eps <= 0 or target <= 0:
            raise ValueError(
                "Calibration requires a single-site mode and positive eps and target"
            )
        if not math.isfinite(lora_plus_ratio) or lora_plus_ratio <= 0:
            raise ValueError("lora_plus_ratio must be finite and positive")

        def direction(p):
            if p.grad is None:
                raise ValueError("Compute gradients before calibration")
            return p.grad / (p.grad.abs() + eps)

        def squared_step(dim):
            if self.mode in ("sparse", "dense"):
                # Unselected entries contribute zero to the squared norm.
                change = direction(self.du if dim == 0 else self.dd)
            else:
                a, b = (self.au, self.bu) if dim == 0 else (self.ad, self.bd)
                change = _scaled(direction(b) @ a, self.scale * lora_plus_ratio)
                if self.mode == "hybrid":
                    sparse = direction(self.du if dim == 0 else self.dd)
                    change.index_add_(dim, self.channels, sparse)
            return change.square_().sum()

        rms = (
            ((squared_step(0) + squared_step(1)) / (2 * self.matrix_size)).sqrt().item()
        )
        if not math.isfinite(rms) or rms == 0:
            raise ValueError("Cannot calibrate a zero or nonfinite step")
        return target / rms

    def reset(self, bos=False):
        """Start one forward. With bos=True every sequence has a leading BOS."""
        self._bos = bos
        self._penalties = {}
        self._replay = {}
        self._routes = {}
        self._samples = {}
        self._pending = {}

    @torch.no_grad()
    def step_bias(self):
        """Use each router's combined training loads once, after backward.

        The buffer is fixed through the forward and any recomputation. Shared
        routers pool counts before the sign step. Replay makes one decision.
        """
        if self.training:
            for key, counts in self._pending.items():
                load = torch.stack(tuple(counts.values())).sum(0).float()
                bias = getattr(self, f"bias_{key}")
                bias.add_((load.mean() - load).sign(), alpha=self.bias_step)
        self._pending.clear()

    def balance(self):
        if not self._penalties:
            return self._zero
        return torch.stack(tuple(self._penalties.values())).mean()

    def forward(self, site, cycle, z, up, down):
        if site not in self.sites:
            return down(up(z).relu().square())
        valid_cycles = range(1, 5) if site in SITES else (0,)
        if cycle not in valid_cycles:
            raise ValueError(f"Invalid visit {cycle} at P{site}")
        with torch.autocast(device_type=z.device.type, enabled=False):
            if self.mode in SINGLE:
                u, d = self.effective(up, down)
                act = F.linear(z, u.to(z.dtype)).relu().square()
                return F.linear(act, d.to(z.dtype))

            bank, key = _keys(self.mode, site, cycle)
            visit = site, cycle
            stride = z.size(1) if self._bos else 0
            route = None
            if self.mode == "replay" and cycle > 1:
                if site not in self._replay:
                    raise ValueError("Replay requires a first visit in this forward")
                route = self._replay[site]
            elif self.mode != "static":
                ids, weights, counts, penalty = _route(
                    z.flatten(0, 1),
                    self.routers[key],
                    bias=getattr(self, f"bias_{key}", None),
                    bos_stride=stride,
                    penalize=self.balance_mode == "loss",
                )
                # Non-reentrant checkpoint recomputation must not append
                # duplicate penalties or overwrite the original loss graph.
                if self.balance_mode == "loss" and stride != 1:
                    self._penalties.setdefault(visit, penalty)
                route = ids, weights, counts
                if self.mode == "replay":
                    self._replay[site] = route
            if route is not None and visit not in self._routes and stride != 1:
                ids, w, counts = (t.detach() for t in route)
                if stride:
                    ids = _without_bos(ids, stride)
                    w = _without_bos(w, stride)
                    counts = _counts(ids, self.experts)
                self._routes[visit] = ids, w, counts
                # Clone just four probes so detached views cannot pin whole
                # activation batches through backward or checkpoint replay.
                real = z.detach()[:, int(self._bos) :].flatten(0, 1)
                sample = real[:: math.ceil(len(real) / 4)].clone()
                self._samples[visit] = sample, up, down
                if (
                    self.balance_mode == "bias"
                    and self.training
                    and torch.is_grad_enabled()
                    and (self.mode != "replay" or cycle == 1)
                ):
                    self._pending.setdefault(key, {})[visit] = counts
            return self.banks[bank](z, up, down, route)

    @torch.no_grad()
    def stats(self):
        """Detached per-visit diagnostics, excluding any leading BOS.

        ESS averages the inverse squared gate mass per token. Load entropy
        uses the empirical top-two assignment frequencies in nats. For cosine
        probe every ceil(N/4)-th flattened token, starting at the first of N
        real tokens. Call before optimizer.step() to use the forward weights.
        """
        rows = []
        for (site, cycle), (ids, weights, counts) in self._routes.items():
            bank, _ = _keys(self.mode, site, cycle)
            load = counts.float() / ids.numel()
            used = counts.count_nonzero().item()
            sample = self._samples[site, cycle]
            row = {
                "site": site,
                "cycle": cycle,
                "counts": counts.tolist(),
                "largest": counts.max().item() / ids.numel(),
                "used": used,
                "gate_max": weights.max(1).values.mean().item(),
                "ess": weights.square().sum(1).reciprocal().mean().item(),
                "dead_experts": self.experts - used,
                "load_entropy": -torch.special.xlogy(load, load).sum().item(),
                "output_cosine": self.banks[bank].output_cosine(*sample),
            }
            if self.mode not in ("separate", "more") and (site, 1) in self._routes:
                first = self._routes[site, 1][0]
                common = (ids[:, :, None] == first[:, None, :]).any(-1)
                row["fraction_retained"] = common.float().mean().item()
            rows.append(row)
        return rows
