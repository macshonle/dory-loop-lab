"""Dory 2 FFN updates for unpadded, full-sequence training.

Physical sites and visits are one-based. Visit zero denotes a flank. Call
reset() before each model forward and collect balance() after the last site.
All trainable parameters are FP32. Move this module by device only.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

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


def _route(x, router):
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    logits = x @ router
    values, ids = logits.topk(2, dim=-1)
    # No capacity limits. The gradient of the balance term only flows
    # through the full softmax, never the hard assignment fractions.
    experts = router.size(1)
    counts = torch.zeros(experts, dtype=torch.long, device=x.device)
    counts.scatter_add_(0, ids.flatten(), torch.ones_like(ids.flatten()))
    usage = counts.float() / ids.numel()
    penalty = experts * (usage * logits.softmax(-1).mean(0)).sum()
    return ids, values.softmax(-1), counts, penalty


class _Bank(nn.Module):
    """One expert set. Each expert owns both halves of a ReLU² FFN."""

    def __init__(self, seed, width, hidden, rank, experts):
        super().__init__()
        self.au = _normal(seed, width, experts, width, rank)
        self.bu = _zero(experts, rank, hidden)
        self.ad = _normal(seed + 1, hidden, experts, hidden, rank)
        self.bd = _zero(experts, rank, width)

    def forward(self, z, up, down, route):
        u = up(z).flatten(0, 1)
        x = z.flatten(0, 1).float()
        if route is None:
            du = x @ self.au[0] @ self.bu[0]
            act = (u + du.to(u.dtype)).relu().square()
            delta = act.float() @ self.ad[0] @ self.bd[0]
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
            du = tokens_x @ au @ bu
            act = (tokens_u + du.to(u.dtype)).relu().square()
            active.append(act)
            deltas.append(act.float() @ ad @ bd)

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


class Update(nn.Module):
    """One of seven recurrent pilot designs or four shared single-site controls.

    For sparse/rank/hybrid, rank denotes the total budget in units of
    rank-one updates to both matrices. Dory has hidden = 4 * width, so five
    paired channels cost exactly one such unit. Hybrid splits the budget.
    """

    def __init__(self, mode, width, hidden, seed=421, rank=None, site=37):
        super().__init__()
        if mode not in MODES or min(width, hidden) < 1:
            raise ValueError((mode, width, hidden))
        if rank is not None and rank < 1:
            raise ValueError("rank must be positive")
        self.mode, self.site = mode, site
        self.sites = (site,) if self.mode in SINGLE else SITES
        self.matrix_size = width * hidden
        self.register_buffer(
            "_zero", torch.zeros((), dtype=torch.float32), persistent=False
        )
        self.reset()
        if mode in SINGLE:
            if site not in (*SITES, 14, 39):
                raise ValueError(f"P{site} is not an eligible Dory FFN")
            # The tiny CPU fixture has fewer than 640 hidden channels.
            self.rank = min(128, max(hidden // 5, 1)) if rank is None else rank
            self._single(seed, width, hidden)
            return

        self.experts, default = PILOT[mode]
        self.rank = default if rank is None else rank
        self.banks = nn.ModuleDict()
        self.routers = nn.ParameterDict()
        for p in SITES:
            for cycle in range(1, 5):
                bank, key = _keys(mode, p, cycle)
                code = seed + p * 100 + cycle * 4
                if bank not in self.banks:
                    self.banks[bank] = _Bank(
                        code, width, hidden, self.rank, self.experts
                    )
                if mode != "static" and key not in self.routers:
                    self.routers[key] = _normal(code + 2, width, width, self.experts)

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
            u = u + self.bu @ self.au
            d = d + self.bd @ self.ad
        if self.mode in ("sparse", "hybrid"):
            u = u.index_add(0, self.channels, self.du)
            d = d.index_add(1, self.channels, self.dd)
        return u, d

    @torch.no_grad()
    def calibrated_lr(self, eps=1e-8, target=1e-5):
        """Estimate AdamW LR for the requested first-step RMS across both matrices.

        Call once at zero initialization after clipping the first gradients.
        Bias correction gives g/(|g|+eps) at step one. A has zero gradient,
        and we neglect the second-order LR² decay term on the LoRA product.
        Include the overlap of rank and channel updates in hybrid's norm.
        """
        if self.mode not in SINGLE or eps <= 0 or target <= 0:
            raise ValueError(
                "Calibration requires a single-site mode and positive eps and target"
            )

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
                change = direction(b) @ a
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

    def reset(self):
        self._penalties = {}
        self._replay = {}
        self._routes = {}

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
            route = None
            if self.mode == "replay" and cycle > 1:
                if site not in self._replay:
                    raise ValueError("Replay requires a first visit in this forward")
                route = self._replay[site]
            elif self.mode != "static":
                ids, weights, counts, penalty = _route(
                    z.flatten(0, 1), self.routers[key]
                )
                # Non-reentrant checkpoint recomputation must not append
                # duplicate penalties or overwrite the original loss graph.
                self._penalties.setdefault((site, cycle), penalty)
                route = ids, weights, counts
                if self.mode == "replay":
                    self._replay[site] = route
            if route is not None:
                self._routes[site, cycle] = tuple(t.detach() for t in route)
            return self.banks[bank](z, up, down, route)

    def stats(self):
        """Detached, JSON-ready routing diagnostics, computed only on request."""
        rows = []
        for (site, cycle), (ids, weights, counts) in self._routes.items():
            row = {
                "site": site,
                "cycle": cycle,
                "counts": counts.tolist(),
                "largest": counts.max().item() / ids.numel(),
                "used": counts.count_nonzero().item(),
                "gate_max": weights.max(1).values.mean().item(),
            }
            if self.mode not in ("separate", "more") and (site, 1) in self._routes:
                first = self._routes[site, 1][0]
                common = (ids[:, :, None] == first[:, None, :]).any(-1)
                row["fraction_retained"] = common.float().mean().item()
            rows.append(row)
        return rows
