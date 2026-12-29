"""Stage A Dory gate, independent K4 and K1, real BF16 65-token inputs."""

import argparse
import json
from pathlib import Path

import torch

from . import aim_dory as d
from .ptc_parity import fingerprint


def layout(device):
    gen = torch.Generator(device=device).manual_seed(421)
    raw = torch.randn((1, 1, 8, 64), generator=gen, device=device).bfloat16()
    q = d.project_query(raw, 96)
    # Independently reproduce the RMS normalization and original BF16 rounding.
    expected = (raw.float() * (raw.float().square().mean(-1, True) + 1e-6/64).rsqrt())
    expected = expected.bfloat16().float().repeat_interleave(12, 2) / 64
    torch.testing.assert_close(q, expected, atol=0, rtol=0)
    k = q.new_zeros(1, 1, 3, 96, 64)
    v = q.new_zeros(1, 1, 3, 96, 32)
    decay, beta = q.new_ones(1, 1, 96), q.new_zeros(1, 1, 3, 96, 1)
    s = torch.randn((96, 32, 64), device=device, generator=gen)
    s0 = d.literal(q, k, v, decay, beta, s)
    if q.is_cuda:
        direct = d.gdp_cuda.recurrence(q, k, v, decay, beta, s)
        torch.testing.assert_close(direct, s0, rtol=0, atol=0)
    off = d.read_offset(q, s)
    torch.testing.assert_close(off, s0, atol=3e-7, rtol=2e-6)
    # Exact index check without any reduction-order uncertainty.
    sparse = torch.zeros_like(s)
    sparse[:, torch.arange(32), torch.arange(32)+17] = 1
    assert torch.equal(d.read_offset(q, sparse), q[..., 17:49])
    return (off-s0).abs().max().item()


def finite_difference(device):
    rng = torch.Generator(device=device).manual_seed(421)
    def rand(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.double, device=device)
    q, w = rand(1, 3, 3, 64).requires_grad_(), rand(3, 32, 64).requires_grad_()
    u, v = rand(*q.shape), rand(*w.shape)
    def loss(x, y):
        return d.read_offset(x, y).square().mean()
    dx, dy = torch.autograd.grad(loss(q, w), (q, w))
    errors = []
    for a, b in ((u, v*0), (u*0, v)):
        eps = 1e-5
        empirical = (loss(q+eps*a, w+eps*b) - loss(q-eps*a, w-eps*b)) / (2*eps)
        exact = (dx*a).sum() + (dy*b).sum()
        torch.testing.assert_close(empirical, exact, atol=1e-8, rtol=1e-7)
        errors.append((empirical-exact).detach().abs().item())
    return errors


def trial(net, arm, k, rows, fast):
    torch.cuda.empty_cache()
    edit = d.make(net, arm, 421, k)
    rates = {"offset": 1e-4, **({"s0": 3e-4} if "s0" in arm else {"d": 1e-3})}
    opt = d.optimizer(edit, rates)
    records = []
    with d.mixers(net, edit, fast):
        for i, row in enumerate(rows[:2], 1):
            point = d.step(net, edit, opt, row, "curve", k, i, 1000, True)
            if len(point["offsets"]) != 11:
                raise ValueError("Disconnected GDP offsets")
            records.append(point)
            print(k, arm, fast, i, point["nll"], point["norm"], flush=True)
        with torch.no_grad():
            records.append(fingerprint(d.paper_controls.predictors(net, edit, rows[2], passes=k)))
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    result = dict(revision=d.SPEC["revision"], source=d.source(),
                  identity=layout("cuda"), differences=finite_difference("cuda"), depths={})
    rows = [r.cuda() for r in d.dataset("curve", 16000)[0][:3]]
    d.verify(d.DEFAULT)
    net = d.Dory.from_folder(d.DEFAULT, "cuda")
    for k in (4, 1):
        status = result["depths"][str(k)] = {}
        with torch.no_grad(), d.mixers(net, None):
            frozen = fingerprint(net(d.train.inputs(rows[0], True), passes=k))
        for arm in ("s0", "offset", "s0-offset", "offset-D"):
            edit = d.make(net, arm, 421, k)
            with torch.no_grad(), d.mixers(net, edit):
                zero = fingerprint(net(d.train.inputs(rows[0], True), passes=k, intervention=edit))
            count = sum(p.numel() for p in edit.parameters())
            expected = 2162688 + (2162688 if arm == "s0-offset" else
                                  2949120 * k if arm == "offset-D" else 0)
            if zero != frozen or count != expected:
                raise ValueError((k, arm, zero, frozen, count, expected))
            status[arm] = dict(zero=zero, params=count)
            del edit
        for arm in ("s0-offset", "offset-D"):
            fast = trial(net, arm, k, rows, True)
            ref = trial(net, arm, k, rows, False)
            if fast != ref:
                raise ValueError(("Two-step parity", k, arm, fast, ref))
            status[arm]["exact"] = fast
            print("Exact", k, arm, fast[-1], flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print("Dory gate passed", result["identity"], result["differences"])


if __name__ == "__main__":
    main()
