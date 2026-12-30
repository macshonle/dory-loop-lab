"""Forward KL over the teacher's k individual tokens and one residual class."""

import torch
from torch.nn import functional as F


def masked(row, device):
    ids, labels = row
    if len(ids) != len(labels):
        raise ValueError("Unaligned teacher-forcing row")
    positions = [i for i, token in enumerate(labels) if token != -100]
    if not positions or any(labels[i] < 0 for i in positions):
        raise ValueError("Empty or invalid assistant supervision")
    return (torch.tensor(positions, device=device),
            torch.tensor([labels[i] for i in positions], device=device))


def _classes(logits, indices):
    # Compute the residual directly. Subtraction from 1 would erase small tails.
    rest = logits.scatter(1, indices, -torch.inf)
    return torch.cat((logits.gather(1, indices), rest.logsumexp(1, keepdim=True)), 1)


@torch.no_grad()
def compress(logits, k=64):
    if logits.ndim != 2 or not 1 <= k < logits.size(1):
        raise ValueError("Expected rows of logits with a nonempty tail")
    # Preserve raw BF16 values exactly as FP32, including ties.
    x = logits.double() if logits.dtype == torch.float64 else logits.float()
    indices = x.topk(k, dim=1).indices
    return indices.int(), _classes(x, indices)


def kl(logits, teacher):
    """One KL per selected position, with temperature one and natural logs."""
    indices, raw = teacher
    if (logits.ndim != 2 or indices.ndim != 2 or indices.size(0) != logits.size(0)
            or raw.shape != (indices.size(0), indices.size(1) + 1)):
        raise ValueError("Teacher cache shape disagrees with student supervision")
    student = _classes(logits.to(raw.dtype), indices.long())
    target_logp = F.log_softmax(raw, dim=1)
    return (target_logp.exp() * (target_logp - F.log_softmax(student, dim=1))).sum(1)


def synthetic(device):
    """Independent dense probability aggregation and gradient, including masked rows."""
    rng = torch.Generator().manual_seed(421)
    gold = torch.randn(7, 97, dtype=torch.double, generator=rng).to(device)
    pred = torch.randn(7, 97, dtype=torch.double, generator=rng).to(device).requires_grad_()
    idx, _ = masked(([0] * 7, [-100, -100, 5, -100, 9, 2, -100]), device)
    chosen = gold.index_select(0, idx)
    teacher = compress(chosen)
    loss = kl(pred.index_select(0, idx), teacher)
    grad, = torch.autograd.grad(loss.mean(), pred)
    checks = []
    for teacher_row, student_row in zip(chosen, pred.index_select(0, idx), strict=True):
        order = teacher_row.argsort(descending=True)
        def grouped(x):
            p = x.softmax(0)[order]
            return torch.cat((p[:64], p[64:].sum().view(1)))
        p, q = grouped(teacher_row), grouped(student_row)
        checks.append((p * (p.log() - q.log())).sum())
    reference = torch.stack(checks)
    expected, = torch.autograd.grad(reference.mean(), pred)
    torch.testing.assert_close(loss, reference, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(grad, expected, atol=1e-12, rtol=1e-12)
    zero = kl(chosen, teacher).abs().max().item()
    ignored = grad[[0, 1, 3, 6]].abs().max().item()
    if zero or ignored or not (grad.index_select(0, idx).norm(dim=1) > 0).all():
        raise ValueError("Failed masked KL identity or gradient")
    return dict(identity=zero, ignored=ignored, loss_error=(loss-reference).abs().max().item(),
                gradient_error=(grad-expected).abs().max().item())
