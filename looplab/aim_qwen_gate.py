"""Real Qwen Stage A gate. No checkpoints are saved by this command."""

import argparse
import json
from pathlib import Path

import torch

from . import aim_qwen as aim, qwen_gdn, qwen_model as qm, qwen_train as qt
from .fetch import digest
from .ptc_parity import fingerprint


@torch.no_grad()
def layout(device):
    """An asymmetric state read must equal the offset on a no-write token."""
    gen = torch.Generator().manual_seed(421)
    x = torch.rand((1, 1, 16, 128), generator=gen).add_(0.25).to(device)
    q = qm._qk(x.repeat_interleave(2, 2))
    k = torch.zeros_like(q)
    one = torch.ones_like(q[..., 0])
    args = (q, k, k, one, 0 * one)
    # One nonzero per value row avoids BLAS reduction-order effects and makes
    # transposition or double scaling observable even with a single token.
    state = torch.eye(128).roll(7, dims=1).expand(32, -1, -1).contiguous().to(device)
    state *= torch.arange(1, 33, device=device)[:, None, None]
    query = q * (128**-0.5)
    expected = (state * query.unsqueeze(-2)).sum(-1)
    modes = (False, True) if x.is_cuda else (False,)
    for fast in modes:
        left = aim.readout(*args, state, torch.zeros_like(state), fast)
        right = aim.readout(*args, None, state, fast)
        if fingerprint(left) != fingerprint(expected) or fingerprint(right) != fingerprint(expected):
            raise ValueError("S0 and read offset disagree on scale or layout")
    dense = torch.randn(state.size(), generator=gen).to(device)
    literal = qwen_gdn.reference(query, k, k, one, 0 * one, dense)
    actual = aim.readout(*args, None, dense, x.is_cuda)
    torch.testing.assert_close(actual, literal, rtol=1e-5, atol=1e-6)
    return dict(exact=True, identity=fingerprint(expected),
                dense_max_abs=(actual - literal).abs().max().item())


def finite_difference(device):
    """FP64 central differences of the continuous read, before BF16 rounding."""
    gen = torch.Generator().manual_seed(421)

    def sample(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=gen).to(device)

    q = (sample(2, 5, 3, 128) / 128).requires_grad_()
    state = sample(3, 128, 128).requires_grad_()
    upstream = sample(*q.shape)

    def loss(x, s):
        return (aim.read_offset(x, s) * upstream).sum()

    gradients = torch.autograd.grad(loss(q, state), (q, state))
    errors = {}
    eps = 1e-5
    with torch.no_grad():
        for i, (name, g) in enumerate(zip(("query", "offset"), gradients, strict=True)):
            direction = sample(*g.shape)
            direction /= direction.norm()
            parts = [q, state]
            parts[i] = parts[i] + eps * direction
            high = loss(*parts)
            parts[i] = (q, state)[i] - eps * direction
            low = loss(*parts)
            numeric = (high - low) / (2 * eps)
            analytic = (g * direction).sum()
            torch.testing.assert_close(numeric, analytic, rtol=1e-7, atol=1e-8)
            errors[name] = (numeric - analytic).abs().item()
    return errors


def trial(model, arm, rows, fast):
    edit = aim.Adapter(model.c, arm, 421).to(model.device)
    rates = {"lr_offset": 1e-4}
    if edit.states:
        rates["lr_s0"] = 1e-5
    if edit.a:
        rates["lr_d"] = 3e-4
    opt = aim.optimizer(edit, **rates)
    proof = []
    for i, row in enumerate(rows[:2], 1):
        rec = qt.step(model, edit, opt, row, "curve", i, 1000, rates["lr_offset"],
                      fast=fast, audit=True, no_eot_boundary=True)
        factor = qt.train.lr_factor(i, 1000, "cosine", 0, 0)
        if any(rec[k] != rate * factor for k, rate in rates.items()):
            raise ValueError("Group learning rate changed")
        for name, sites in (("offset", edit.offsets), ("s0", edit.states), ("b", edit.b)):
            if sites:
                n = sum(p.grad.count_nonzero().item() > 0 for p in sites.values())
                if n != len(sites):
                    raise ValueError(f"Disconnected {name} site")
                rec[f"nonzero_{name}"] = n
        if rec["nonzero_offset"] != 24:
            raise ValueError("Expected 24 Qwen read offsets")
        proof.append(rec)
        print(arm, fast, i, rec["nll"], rec["norm"], flush=True)
    with torch.no_grad():
        readout = fingerprint(qt.forward(model, edit, rows[2], fast, True)[0])
        proof.append(dict(readout=readout))
    edit.zero_grad(set_to_none=True)
    return edit, proof


def gate(model, folder):
    rows, _ = qt.data("curve", 16000)
    result = dict(revision=qt.REV, source=aim.source(), gate=digest(__file__),
                  hardware=qt.hardware(), params=aim.counts(model.c), dtypes=model.dtypes,
                  text_parameters=model.parameters, manifest=qt.manifest("curve"),
                  no_eot_boundary=True, arms={}, audit={},
                  layout=layout(model.device), finite_difference=finite_difference(model.device))
    print(result, flush=True)
    with torch.no_grad():
        frozen = fingerprint(qt.forward(model, None, rows[0], False, True)[0])
        if frozen != fingerprint(qt.forward(model, None, rows[0], True, True)[0]):
            raise ValueError("Frozen CUDA/reference logits differ")
        result["frozen"] = frozen
    for arm in aim.ARMS:
        ref_edit, ref = trial(model, arm, rows, False)
        del ref_edit
        edit, fast = trial(model, arm, rows, True)
        if fast[0]["logits"] != frozen:
            raise ValueError(f"Zero change failed for {arm}")
        if fast != ref:
            for i, (a, b) in enumerate(zip(fast, ref, strict=True)):
                print(arm, i, [key for key in a if a[key] != b[key]], flush=True)
            raise ValueError("CUDA/reference optimizer traces differ")
        result["arms"][arm] = fast
        print("BITWISE", arm, flush=True)
        audit = aim.qwen_decode.Engine(folder, net=model, edit=edit).audit()
        result["audit"][arm] = audit
        print("CACHE", arm, sum(a["match"] for a in audit), "/", sum(a["n"] for a in audit),
              max(a["max_abs"] for a in audit), flush=True)
        del edit
    result["peak_bytes"] = torch.cuda.max_memory_allocated()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=qt.MODEL)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.use_deterministic_algorithms(True)
    result = gate(aim.Text(args.model), args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("VERIFIED", flush=True)


if __name__ == "__main__":
    main()
