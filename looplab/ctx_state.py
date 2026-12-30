"""K4 state-only projection and continuation controls. No cache is saved to Git."""

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from . import aim_dory as dory, ctx_prompt, probe, train
from .backbone import Dory
from .fetch import DEFAULT, SPEC, digest, verify
from .ptc_decode import _Cache, _cached
from .ptc_parity import fingerprint

ROOT = Path("runs/aim2/b1")


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def setup():
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(421)
    torch.cuda.set_per_process_memory_fraction(.84, 0)
    verify(DEFAULT)
    return Dory.from_folder(DEFAULT, "cuda"), Tokenizer.from_file(str(DEFAULT / "tokenizer.json"))


def save(folder, edit, config, targets, **details):
    folder.mkdir(parents=True, exist_ok=False)
    config.update(stage="B1", passes=4, seed=421, revision=SPEC["revision"], source=dory.source())
    summary = dict(config=config, targets=targets, weights=fingerprint(list(edit.parameters())),
                   params=sum(p.numel() for p in edit.parameters()), **details)
    train.persist(folder, dict(summary=summary, update=edit.state_dict()))


def load(model, path):
    path = Path(path)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    s = read(path.with_name("summary.json"))
    c = s["config"]
    if (state["summary"] != s or c["stage"] != "B1" or c["passes"] != 4
            or c["revision"] != SPEC["revision"] or c["source"] != dory.source()
            or c["arm"] not in ("s0", "offset", "s0-offset")
            or s["targets"] != (0 if c["loss"] == "snapshot" else 64000)):
        raise ValueError("Wrong B1 checkpoint")
    edit = dory.make(model, c["arm"], c["seed"], 4)
    edit.load_state_dict(state["update"], strict=True)
    if fingerprint(list(edit.parameters())) != s["weights"]:
        raise ValueError("Checkpoint fingerprint mismatch")
    return edit.eval()


def visits(net):
    """Ordered cache slots. GDP and KV each allocate a slot on every visit."""
    order = [*range(1, 15), *list(range(15, 39)) * 4, *range(39, 53)]
    return [i for i in order if net.layers[i-1].kind in ("D", "A")]


def forward(net, cache, ids, edit=None):
    cache.begin()
    if edit is not None:
        edit.reset()
    with _cached(net, cache, getattr(edit, "offsets", None)):
        h = net(torch.tensor([ids], device="cuda"), passes=4, intervention=edit, hidden=True)
        return net.lm_head(h[:, -1])


def compare(x, y):
    gap = (x.float() - y.float()).abs()
    return dict(max_abs=gap.max().item(), mean_abs=gap.mean().item(),
                same_top1=x.argmax().item() == y.argmax().item(), exact=fingerprint(x) == fingerprint(y))


@torch.no_grad()
def gate():
    net, tok = setup()
    ids = ctx_prompt.prefix(tok)
    # Test a continuation unrelated to the held-out graph fixtures.
    more = tok.encode("<|im_start|>user\nStarting", add_special_tokens=False).ids
    order = visits(net)
    slots = {i: [j for j, site in enumerate(order) if site == i] for i in dory.SITES}
    if len(slots) != 11 or any(len(v) != 4 for v in slots.values()):
        raise ValueError("Wrong recurrence layout")
    n = len(ids)
    live = _Cache([n], n + len(more), "cuda")
    first = forward(net, live, ids)
    if len(live.slots) != len(order):
        raise ValueError("Wrong cache layout")
    edit = dory.make(net, "s0", 421, 4)
    for site, indices in slots.items():
        edit.initial_states[f"p{site}"].copy_(live.slots[indices[-1]][0][0])
    folder = ROOT / "fits/snapshot"
    save(folder, edit, dict(arm="s0", loss="snapshot", visit=4, prefix_length=n), 0)
    edit = load(net, folder / "last.pt")
    payload = sum(t.nbytes for t in edit.parameters())
    if payload != 8650752:
        raise ValueError("Wrong snapshot size")
    kv = [pair for j, pair in live.slots.items() if net.layers[order[j]-1].kind == "A"]
    result = dict(prefix_tokens=n, sites=list(slots), shape=list(next(edit.parameters()).shape),
                  bytes=payload, kv_pairs=len(kv), kv_bytes=sum((k.nbytes+v.nbytes)*n//live.capacity
                                                               for k, v in kv),
                  prefill=fingerprint(first), checkpoint=digest(folder / "last.pt"),
                  sources={x: digest(Path(__file__).with_name(x))
                           for x in ("ctx_state.py", "ctx_prompt.py", "ptc_decode.py", "ptc_decode.cu")})

    # Test 1: replace precisely the 11 visit-four matrices in an otherwise
    # intact cache. These two continuations must agree on every logit.
    restored = _Cache([n], n + len(more), "cuda")
    restored.slots = {j: tuple(t.clone() for t in pair) for j, pair in live.slots.items()}
    for site, indices in slots.items():
        restored.slots[indices[-1]][0].copy_(edit.initial_states[f"p{site}"])
    live.prefill = restored.prefill = False
    exact = []
    for token in more:
        a = forward(net, live, [token])
        b = forward(net, restored, [token])
        exact.append(compare(a, b)["exact"])
        live.cursor.add_(1)
        restored.cursor.add_(1)
    if not all(exact):
        raise ValueError("Live continuation changed after snapshot round trip")
    result["intact_exact_tokens"] = len(exact)

    # Test 2: a fresh live prefill, keeping only the last visit per S0 site.
    # Explicitly project these states into otherwise empty cache slots.
    ref = _Cache([n], n, "cuda")
    forward(net, ref, ids)
    projected = _Cache([len(more)], len(more), "cuda")
    forward(net, projected, more)  # allocate all fresh slots
    for pair in projected.slots.values():
        for tensor in pair:
            tensor.zero_()
    for indices in slots.values():
        for j in indices:
            projected.slots[j][0].copy_(ref.slots[indices[-1]][0])
    p = forward(net, projected, more)
    inj = forward(net, _Cache([len(more)], len(more), "cuda"), more, edit)
    result["projected"] = compare(p, inj)
    result["dropped_vs_intact"] = compare(inj, a)
    # Same-sequence cross-check against the training GDP path.
    with dory.mixers(net, edit):
        edit.reset()
        h = net(torch.tensor([more], device="cuda"), passes=4, intervention=edit, hidden=True)
        result["training_path"] = compare(inj, net.lm_head(h[:, -1]))
    if not all(result[k]["exact"] for k in ("projected", "training_path")):
        raise ValueError("State-only injection failed parity")

    inputs = torch.tensor([probe.IDS], device="cuda")
    with dory.mixers(net, None):
        frozen = net(inputs, passes=4)
    score = frozen[0, -1].float().cpu()
    err = max(abs(score[k].item() - v) for k, v in probe.REFERENCE[4].items())
    if err >= 1 or set(score.topk(2).indices.tolist()) != {1010, 11}:
        raise ValueError("Frozen K4 probe failed")
    result.update(probe_max_abs=err, zero={})
    for arm in ("s0", "offset", "s0-offset"):
        zero = dory.make(net, arm, 421, 4)
        with dory.mixers(net, zero):
            zero.reset()
            logits = net(inputs, passes=4, intervention=zero)
        if fingerprint(logits) != fingerprint(frozen):
            raise ValueError("Zero update changed logits")
        result["zero"][arm] = fingerprint(logits)
    write(ROOT / "gate.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    gate()
