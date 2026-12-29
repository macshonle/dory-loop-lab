"""Paper B controls on frozen Dory. Keep the source-hashed Phase 2 model unchanged."""

from contextlib import contextmanager, ExitStack
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from . import train
from .updates import Update

BASE = ("s0", "D", "s0-D")
COMPARATORS = ("visit", "soft", "bos")
SLOTS = 704


class Visit(nn.Module):
    """An independent FP32 state for each physical GDP site and loop visit."""

    def __init__(self, model):
        super().__init__()
        s = model.shape
        shape = (s.linear_num_value_heads, s.linear_value_head_dim, s.linear_key_head_dim)
        self.states = nn.ParameterDict({
            f"p{layer.site}_v{k}": nn.Parameter(torch.zeros(shape))
            for layer in model.layers if 15 <= layer.site <= 38 and layer.kind == "D"
            for k in range(1, 5)
        })

    def bind(self, block, args):
        # Use the explicit cycle passed to the checkpointed block. During
        # backward, replay can visit blocks in a different order.
        x, cond, cycle, original = args
        if original is not None or cycle not in range(1, 5):
            raise ValueError("Expected one unmodified recurrent GDP visit")
        key = f"p{block.site}"
        states = {key: self.states[f"{key}_v{cycle}"]}
        return x, cond, cycle, SimpleNamespace(initial_states=states)


class Prompt(nn.Module):
    """FP32 deltas on only the first BOS, or on fixed virtual token embeddings."""

    def __init__(self, model, seed, slots):
        super().__init__()
        w = model.embed_tokens.weight
        if slots:
            rng = torch.Generator().manual_seed(seed)
            ids = torch.randint(min(256, w.size(0) // 2), w.size(0), (slots,), generator=rng)
            self.register_buffer("base", w.detach().index_select(0, ids.to(w.device)).float())
        self.slots = slots
        self.delta = nn.Parameter(torch.zeros((slots or 1, w.size(1))))

    def inject(self, layer, args, x):
        first, rest = x[:, :1], x[:, 1:]
        if self.slots:
            # BOS stays first. Virtual tokens receive no prediction labels.
            p = (self.base + self.delta).to(x.dtype).expand(x.size(0), -1, -1)
            return torch.cat((first, p, rest), 1)
        return torch.cat(((first.float() + self.delta).to(x.dtype), rest), 1)


def make(model, arm, seed=421):
    if arm == "visit":
        update = Visit(model)
    elif arm in ("soft", "bos"):
        update = Prompt(model, seed, SLOTS if arm == "soft" else 0)
    elif arm in BASE:
        rank = None if arm == "s0" else 8
        update = Update(
            "s0" if rank is None else "static", model.width, model.hidden,
            balance_mode="none", shape=model.shape, seed=seed,
            rank=rank, attention_rank=rank, s0=arm != "D",
        )
    else:
        raise ValueError(arm)
    return update.to(model.lm_head.weight.device)


@contextmanager
def installed(model, update):
    """Keep this context open through gradient checkpoint recomputation."""
    with ExitStack() as stack:
        if isinstance(update, Visit):
            for layer in model.layers:
                if 15 <= layer.site <= 38 and layer.kind == "D":
                    stack.callback(layer.register_forward_pre_hook(update.bind).remove)
        elif isinstance(update, Prompt):
            stack.callback(model.embed_tokens.register_forward_hook(update.inject).remove)
        yield


def predictors(model, update, data, *, checkpoint=False, passes=4):
    # All callers construct the model input here. The BOS control therefore
    # cannot perturb any other occurrence of token ID 1.
    intervention = update if isinstance(update, Update) else None
    if intervention is not None:
        intervention.reset(bos=True)
    ids = train.inputs(data, True)
    h = model(ids, passes=passes, intervention=intervention, hidden=True, checkpoint=checkpoint)
    # Match the original head GEMM shape, even with a long virtual prefix.
    # The final T-1 hidden states predict exactly data[:, 1:].
    return model.lm_head(h[:, -ids.size(1):])[:, 1:]


def nll(logits, data):
    if logits.shape[:2] != data[:, 1:].shape:
        raise ValueError("Expected one prediction per original target")
    return F.cross_entropy(
        logits.float().flatten(0, 1), data[:, 1:].reshape(-1), reduction="none",
    ).reshape(len(data), -1)


def partition(row, span):
    """Resets preserve every original adjacent pair exactly once."""
    if row.ndim != 2 or row.size(0) != 1 or span < 1 or (row.size(1)-1) % span:
        raise ValueError("Expected a single document with an integral number of spans")
    return row.unfold(1, span + 1, span).unbind(1)


def bands(loss):
    if loss.ndim != 2 or loss.size(1) not in (64, 512) or not torch.isfinite(loss).all():
        raise ValueError("Invalid curve or long-panel NLL")
    spans = {"all": (0, loss.size(1)), "first4": (0, 4), "rest": (4, 64), "last32": (32, 64)}
    if loss.size(1) == 512:
        spans.update({"65-128": (64, 128), "129-256": (128, 256), "257-512": (256, 512)})
    return {k: loss[:, i:j].mean(1).tolist() for k, (i, j) in spans.items()}


@torch.no_grad()
def validate(model, update, rows):
    # Use batch one for every comparator and project the same real targets.
    device = model.lm_head.weight.device
    losses = []
    for row in rows.split(1):
        row = row.to(device)
        losses.append(nll(predictors(model, update, row), row).cpu())
    return bands(torch.cat(losses))
