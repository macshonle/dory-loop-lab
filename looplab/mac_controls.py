"""Short, single-seed, K4 controls on native MLX BF16 Dory. See reports/CONTROLS.md."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.utils import load_model

from . import mac_adapters as adapters
from .fetch import DEFAULT, digest, verify
from .mac_s0 import delta
from .pointers import MODEL_CODE

PIN = {
    "train": "ef0eb66d498bdc2e828e5e896d1baf4b9348d4175e76a86701f57de8d54cd8a9",
    "valid": "864a2f641c2e85d42a24077246fb2442050ddf48dabfba3653d9529a29791431",
}
REFERENCES = {
    "frozen": "c9e05acdb8c8f8b42727ccdbf593aeefcb3f827145ebd852f37c6ddedce78952",
    "C": "0056c9bc6d97c404d35fd57478496ccf2e6301d57a13b0ec975aa3048d4a0f4e",
    "D": "7086f4bfc5254808d949d96715d7d5a7662698aec8319335407150cb3d160483",
}
COUNTS = {
    "C": 82_575_360,
    "D": 11_796_480,
    "placement": 11_796_480,
    "gate": 1_579_008,
    "s0": 2_162_688,
}
STEPS = 32
BATCH = 8
REC = range(14, 38)


def data(folder, split):
    a = np.load(folder / (split + ".npy"), allow_pickle=False)
    if (
        a.dtype != np.int32
        or a.shape != (15625 if split == "train" else 128, 65)
        or hashlib.sha256(a.tobytes()).hexdigest() != PIN[split]
    ):
        raise ValueError("Wrong curve-v1 data")
    return a


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    tmp.replace(path)


def initialize(net, arm):
    if arm == "gate":
        return {
            f"p{i + 1}": {
                k: getattr(
                    net.model.layers[i].loop_conditioning.adapter_gate, k
                ).astype(mx.float32)
                for k in ("weight", "bias")
            }
            for i in REC
        }
    if arm == "s0":
        return {
            f"p{i + 1}": mx.zeros((96, 32, 64), mx.float32)
            for i in REC
            if net.model.layers[i].layer_type == "linear_attention"
        }
    return adapters.initialize(arm)


def forward(net, arm, p, ids, training=False, bos=False):
    """Keep prelude frozen. Differentiate through every downstream GDP in training."""
    m = net.model
    rec, out, seam = net._vectors(4)
    h = m.embed_tokens(ids)
    ma, ms = create_attention_mask(h), create_ssm_mask(h)
    for layer in m.layers[:14]:
        h = layer(h, None, ma, ms, None)
    anchor = state = h
    penalties = []

    def block(i, x, vec, cycle=0, code=None):
        layer, site = m.layers[i], i + 1
        initial = None
        if cycle:
            if arm == "gate":
                gate = p[f"p{site}"]
                dtype = layer.loop_conditioning.adapter_gate.weight.dtype
                value = mx.addmm(
                    gate["bias"].astype(dtype), code, gate["weight"].astype(dtype).T
                )
                vec = vec[0], vec[1], value, vec[3]
            elif arm == "s0":
                if layer.layer_type == "linear_attention":
                    initial = p[f"p{site}"]
            elif arm in ("C", "D", "placement"):
                if site in adapters.FFN_SITES:
                    y, balance = adapters.ffn(layer, x, vec, p, site, cycle, bos=bos)
                    penalties.append(balance)
                    return y
                if arm != "placement" and site in adapters.ATTN_SITES:
                    return adapters.attention(layer, x, vec, ma, p, site, cycle)
        if (training or initial is not None) and layer.layer_type == "linear_attention":
            z = layer.loop_conditioning.modulate(layer.norm(x), vec)
            return x + delta(layer.mixer, z, initial, training=training) * vec[3]
        return layer(x, vec, ma, ms, None)

    for j in range(4):
        start = state + anchor
        x = m.loop_seam.entry(start, anchor, seam[j]) if j else start
        code = m.loop_conditioner((j + 1) / 4, 1.0) if arm == "gate" else None
        for i in REC:
            x = block(i, x, rec[j][i], j + 1, code)
        state = state + seam[j][3] * (m.state_update(state, x, start) - state)
    h = state
    for i in range(38, len(m.layers)):
        h = block(i, h, out[i])
    return net.lm_head(m.norm_f(h)), (
        mx.stack(penalties).mean() if penalties else mx.array(0.0)
    )


def inputs(row, bos, evaluation=False):
    left = int(bos)
    return mx.pad(
        row[:, :-1], [(0, 0), (left, int(evaluation and not bos))], constant_values=left
    )


def losses(logits, row, bos):
    z = logits[:, int(bos) : int(bos) + 64].astype(mx.float32)
    return mx.logsumexp(z, axis=-1) - mx.take_along_axis(
        z, row[:, 1:, None], axis=2
    ).squeeze(-1)


def grad(net, arm, p, seq, bos, mask):
    ids = inputs(seq, bos)

    def objective(params):
        z, balance = forward(net, arm, params, ids, training=True, bos=bos)
        nll = losses(z, seq, bos)[:, mask:].mean()
        return (nll + 0.01 * balance, nll, balance)

    values, g = mx.value_and_grad(objective)(p)
    mx.eval(values, g)
    return values, g


def adamw(p, g, m, v, j):
    norm = mx.sqrt(mx.stack([(x * x).sum() for _, x in tree_flatten(g)]).sum())
    scale = mx.minimum(1.0, 1.0 / mx.maximum(1e-12, norm))
    if j == 1:
        m = tree_map(lambda x: 0.1 * (x * scale), g)
        v = tree_map(lambda x: 0.05 * (x * scale) ** 2, g)
    else:
        m = tree_map(lambda a, x: 0.9 * a + 0.1 * (x * scale), m, g)
        v = tree_map(lambda a, x: 0.95 * a + 0.05 * (x * scale) ** 2, v, g)
    p = tree_map(
        lambda w, a, b: (
            (1 - 1e-5) * w
            - 1e-4 * (a / (1 - 0.9**j)) / (mx.sqrt(b / (1 - 0.95**j)) + 1e-8)
        ),
        p,
        m,
        v,
    )
    mx.eval(p, m, v, norm)
    return p, m, v, norm.item()


def restore(target, sha, arm):
    if digest(target) != sha:
        raise ValueError("checkpoint hash mismatch")
    flat = mx.load(str(target))
    assert sum(x.size for x in flat.values()) == COUNTS[arm]
    assert all(x.dtype == mx.float32 for x in flat.values())
    return tree_unflatten(list(flat.items()))


def train(net, args, name, arm, rows):
    signature = {
        "arm": arm,
        "count": COUNTS[arm],
        "bos": args.bos,
        "mask": args.mask_first,
        "steps": STEPS,
        "seed": 421,
        "K": 4,
        "data": PIN["train"],
        "source": {
            f.name: digest(f)
            for f in Path(__file__).parent.glob("mac_*.py")
            if f.stem != "mac_summary"
        },
    }
    meta = args.out / (name + ".json")
    target = args.out / (name + ".safetensors")
    if meta.exists():
        info = json.loads(meta.read_text())
        if info["signature"] != signature:
            raise ValueError(
                "Changed fit config or implementation. Use a fresh directory."
            )
        return restore(target, info["sha"], arm)
    p = initialize(net, arm)
    mx.eval(p)
    assert sum(t.size for _, t in tree_flatten(p)) == COUNTS[arm]
    ids = inputs(mx.array(rows[:1]), args.bos)
    for training in (False, True):
        actual = forward(net, arm, p, ids, training, args.bos)[0]
        base = forward(net, "frozen", {}, ids, True)[0] if training else net(ids)
        if not mx.array_equal(actual, base).item():
            raise ValueError(
                (arm, training, "zero parity", mx.max(mx.abs(actual - base)).item())
            )
        del actual, base
    print(name, "zero parity passed", COUNTS[arm])
    m = v = None
    trace = []
    start = time.monotonic()
    for j, row in enumerate(rows[:STEPS], 1):
        (_, nll, bal), g = grad(
            net, arm, p, mx.array(row[None]), args.bos, args.mask_first
        )
        if j == 1:
            checks = {k: mx.max(mx.abs(t)) for k, t in tree_flatten(g)}
            mx.eval(checks)
            live = [k for k, t in checks.items() if t.item() > 0]
            expected = [
                k
                for k in checks
                if arm in ("gate", "s0") or k.endswith((".b", ".bu", ".bd"))
            ]
            assert expected and set(expected).issubset(live), set(expected) - set(live)
            print(name, "nonzero initial gradients", len(live), "of", len(checks))
        p, m, v, norm = adamw(p, g, m, v, j)
        stat = {
            "step": j,
            "nll": nll.item(),
            "balance": bal.item(),
            "norm": norm,
            "elapsed": time.monotonic() - start,
        }
        assert norm > 0 and np.isfinite(list(stat.values())).all()
        trace.append(stat)
        del g
        if j == 1 or j % 8 == 0:
            print(name, stat)
    del m, v
    tmp = target.with_suffix(".tmp.safetensors")
    mx.save_safetensors(str(tmp), dict(tree_flatten(p)))
    tmp.replace(target)
    sha = digest(target)
    saved = restore(target, sha, arm)
    assert mx.array_equal(
        forward(net, arm, p, ids)[0], forward(net, arm, saved, ids)[0]
    ).item()
    atomic(
        meta,
        {
            "signature": signature,
            "sha": sha,
            "trace": trace,
            "peak": mx.get_peak_memory(),
            "live": live,
        },
    )
    return saved


def evaluate(net, arm, p, rows, limit=None):
    results = {}
    for history in ("original", "bos"):
        bos = history == "bos"
        records = []
        for j in range(0, limit or len(rows), BATCH):
            seq = mx.array(rows[j : j + BATCH])
            x = inputs(seq, bos, evaluation=True)
            z = net(x) if arm == "frozen" else forward(net, arm, p, x, bos=bos)[0]
            nll = np.array(losses(z, seq, bos))
            assert np.isfinite(nll).all()
            records.extend(nll.tolist())
            del z
        results[history] = records
        print(arm, history, len(records), "5-64", np.mean(np.asarray(records)[:, 4:]))
    return results


def references(net, args, valid):
    """Use archived evaluations only after checking bytes, weights and fresh logits."""
    for arm, sha in REFERENCES.items():
        path = args.reference / (arm + ".eval.json")
        assert digest(path) == sha
        record = json.loads(path.read_text())
        meta = record["meta"]
        assert meta["valid"] == PIN["valid"] and meta["batch"] == BATCH
        p = (
            {}
            if arm == "frozen"
            else restore(args.reference / (arm + ".safetensors"), meta["fit_sha"], arm)
        )
        check = evaluate(net, arm, p, valid, limit=BATCH)
        for k in check:
            np.testing.assert_array_equal(check[k], record["nll"][k][:BATCH])
        print(arm, "verified both histories against archive")
        atomic(args.out / path.name, record)


def run(args):
    train_rows, valid = (data(args.data, k) for k in ("train", "valid"))
    verify(args.model)
    if digest(args.model / "dory2.py") != MODEL_CODE:
        raise ValueError("Unknown Dory implementation")
    for key in ("DORY2_LOOPS", "DORY2_KV_CACHE"):
        os.environ.pop(key, None)
    mx.set_cache_limit(200 * 1024**2)
    net, _ = load_model(args.model, trust_remote_code=True)
    net.eval()
    net.set_loops(4)
    net._vectors(4)
    if args.reference:
        references(net, args, valid)
    for arm in args.arms:
        name = arm + ("-bos" if args.bos else "-mask4" if args.mask_first else "")
        target = args.out / (name + ".eval.json")
        mx.clear_cache()
        mx.reset_peak_memory()
        p = {} if arm == "frozen" else train(net, args, name, arm, train_rows)
        fit_sha = (
            None if arm == "frozen" else digest(args.out / (name + ".safetensors"))
        )
        meta = {
            "base": "BF16",
            "arm": name,
            "valid": PIN["valid"],
            "batch": BATCH,
            "fit_sha": fit_sha,
        }
        if target.exists():
            if json.loads(target.read_text())["meta"] != meta:
                raise ValueError("Conflicting evaluation")
        else:
            start = time.monotonic()
            results = evaluate(net, arm, p, valid)
            atomic(
                target,
                {"meta": meta, "nll": results, "seconds": time.monotonic() - start},
            )
            print(name, "complete")
        del p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--data", type=Path, default=Path("data/curve-v1"))
    parser.add_argument("--out", type=Path, default=Path("runs/sprint-03"))
    parser.add_argument(
        "--reference", type=Path, help="optional archived no-marker controls"
    )
    parser.add_argument("--lock", type=Path, default=Path("runs/.metal.lock"))
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--bos", action="store_true")
    flags.add_argument("--mask-first", type=int, choices=[0, 4], default=0)
    parser.add_argument("arms", nargs="+", choices=(*COUNTS, "frozen"))
    args = parser.parse_args()
    if (args.bos or args.mask_first) and not set(args.arms) <= {"C", "D"}:
        parser.error("history changes are only defined for C and D")
    args.out.mkdir(exist_ok=True, parents=True)
    args.lock.parent.mkdir(exist_ok=True, parents=True)
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


if __name__ == "__main__":
    main()
