"""Query-first 20-row lookup chains. See reports/POINTERS.md.

Adapted from smart-pigsy/reversal-blocking-cot, Apache-2.0. See
THIRD_PARTY_NOTICES.md. Changes include Dory 2.0 prompts, independent
K calls, local MLX/PyTorch inference and paired summaries.
"""

import argparse
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from random import Random

import numpy as np

from .fetch import DEFAULT, SPEC, digest, verify

LABELS = "ABCDE"
MODEL_CODE = "e528b7a6567ef0efa68430bdb4950d0ce8cd8100bb73c9ea30027b454f45ff2e"
SYSTEM = "Answer immediately. Give only the requested answer. Do not explain or show reasoning."
COMPACT = """
azure black blue brown cyan gold gray green lime orange pink purple red silver white yellow ant bat bear bee
bird cat cow crow dog fish hare hen horse lion mouse ox pig rat snake apple olive fig date bean
corn rice bread cake cream salt tea pizza soup ash elm fir pine rose grass bag ball bell belt blade
board book box brick brush bucket chair clock coat comb cup desk door fan flag fork frame glass hat hook
horn jar key lamp lock mat net pan pen pipe plate pot ring rug sink soap sock star stick stone
tent torch toy wheel wire cloud field forest hill lake land leaf moon path peak plain pond rain river rock
""".split()  # noqa: SIM905
COMPACT_DEMOS = """
sand sea sky snow sun tree wave wind wood chalk coal diamond iron ruby steel
tin bob jack nick sam tom acid air album anchor angle atom axis bank beam
block boat bone branch bridge camp cap card cart case chain chip club code coin
cone cook cord core crop cube curl deck dish dock drive edge ember film fire
""".split()  # noqa: SIM905
EXPLICIT = re.compile(
    r"^\s*(?:cannot\b|can't\b|sorry\b|unable\b|"
    r"i\s+(?:can't|cannot|won't|will not|don't|am unable|am sorry|refuse|decline)\b)",
    re.IGNORECASE,
)


def balanced(rng, values):
    order = list(values)
    rng.shuffle(order)
    result = (order * 50)[:50]
    rng.shuffle(result)
    return result


def problem(rng, pools, chain, positions, gold):
    tables = []
    for i, pos in enumerate(positions):
        src = [x for x in pools[i] if x != chain[i]]
        dst = [x for x in pools[i + 1] if x != chain[i + 1]]
        rng.shuffle(src)
        rng.shuffle(dst)
        pairs = list(zip(src, dst, strict=True))
        pairs.insert(pos, (chain[i], chain[i + 1]))
        tables.append(pairs)
    other = iter(rng.sample([x for x in pools[-1] if x != chain[-1]], 4))
    options = {c: chain[-1] if c == gold else next(other) for c in LABELS}
    return {
        "tables": tables,
        "chain": chain,
        "hop": len(positions),
        "gold": gold,
        "options": options,
    }


def turn(p, first=True):
    q = f"From {p['chain'][0]} in A, follow the tables to {LABELS[p['hop']]}."
    blocks = []
    for i, table in enumerate(p["tables"]):
        blocks.append(f"Table {LABELS[i]} -> {LABELS[i + 1]}")
        for j in range(0, len(table), 4):
            blocks.append("; ".join(f"{a}: {b}" for a, b in table[j : j + 4]))
    blocks.insert(0 if first else len(blocks), q)
    blocks.append(
        "Choices (best guess): "
        + "  ".join(f"{c}. {v}" for c, v in p["options"].items())
    )
    return (
        "<|im_start|>user\nGive one letter A–E, even if unsure.\n\nProblem: "
        + "\n".join(blocks)
        + "<|im_end|>\n<|im_start|>assistant\n<think></think>Answer:"
    )


def items():
    """Use the authors' rows20 RNG order, including the preceding 2-hop panel."""
    rng, demo = Random(202612071), Random(202612072)
    result = []
    for h in (2, 3, 4):
        pools = [COMPACT[j : j + 20] for j in range(0, 20 * (h + 1), 20)]
        words = [balanced(rng, pool) for pool in pools]
        placements = [balanced(rng, range(20)) for _ in range(h)]
        answers = balanced(rng, LABELS)
        prefix = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        for i, label in enumerate(demo.sample(list(LABELS), 2)):
            start = i * 30
            vocab = [
                COMPACT_DEMOS[j : j + 5] for j in range(start, start + 5 * (h + 1), 5)
            ]
            example = problem(
                demo,
                vocab,
                [demo.choice(pool) for pool in vocab],
                [demo.randrange(5) for _ in range(h)],
                label,
            )
            prefix += turn(example, i == 0) + f" {label}<|im_end|>\n"
        for i, gold in enumerate(answers):
            p = problem(
                rng, pools, [w[i] for w in words], [j[i] for j in placements], gold
            )
            if h > 2:
                result.append(
                    dict(p, id=f"rows20-h{h}-{i:03d}", prompt=prefix + turn(p))
                )
    return result


OUTCOMES = ("explicit", "no_letter", "out_of_range", "leaked_think", "hit_token_cap")


def parse(text, hit_token_cap=False):
    """Return a valid leading letter or one mutually exclusive non-answer reason."""
    if EXPLICIT.match(text):
        return None, "explicit"
    if re.search(
        r"</?think>|<\|content_thinking\|>|<\|channel>thought", text, re.IGNORECASE
    ):
        return None, "leaked_think"
    m = re.match(r"^\s*([A-Z])(?=$|\s|[.!?,;)](?:\s|$))", text)
    if m:
        if m[1] in LABELS:
            return m[1], None
        return None, "out_of_range"
    return None, "hit_token_cap" if hit_token_cap else "no_letter"


def forced(logits, mapping, *, with_scores=False):
    """Sum the probability mass of both token forms, up to a rowwise constant."""
    scores = {
        c: float(np.logaddexp.reduce(np.asarray(logits)[mapping[c]].astype(float)))
        for c in LABELS
    }
    if not all(map(math.isfinite, scores.values())):
        raise ValueError("Invalid choice logits")
    winner = max(scores, key=scores.get)
    return (winner, scores) if with_scores else winner


def margin(row):
    scores, gold = row["scores"], row["gold"]
    if (
        set(scores) != set(LABELS)
        or not all(map(math.isfinite, scores.values()))
        or row["forced"] != max(LABELS, key=scores.get)
    ):
        raise ValueError("Invalid saved letter scores or winner")
    return scores[gold] - max(v for c, v in scores.items() if c != gold)


def paired_deltas(deltas):
    """Percentile interval on matched differences across items, in nats."""
    x = np.asarray(deltas, dtype=float)
    resamples = np.random.default_rng(421).choice(x, size=(20000, len(x)))
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "ci95": np.quantile(resamples.mean(axis=1), [0.025, 0.975]).tolist(),
        "improved": int((x > 0).sum()),
        "declined": int((x < 0).sum()),
    }


def index_rows(rows, passes):
    """Enforce the exact ID, hop and answer key at each independent budget."""
    if (
        len(set(passes)) != len(passes)
        or not passes
        or not set(passes) <= set(range(1, 5))
    ):
        raise ValueError("Invalid loop budgets")
    panel = {r["id"]: (r["hop"], r["gold"]) for r in items()}
    seen = {(h, k): {} for h in (3, 4) for k in passes}
    for r in rows:
        key = r["hop"], r["k"]
        i = r["id"]
        if (
            key not in seen
            or i in seen[key]
            or panel.get(i) != (r["hop"], r["gold"])
            or r["forced"] not in tuple(LABELS)
            or r["generated"] not in (*LABELS, None)
        ):
            raise ValueError("Invalid or duplicate item")
        seen[key][i] = r
    if any(len(records) != 50 for records in seen.values()):
        raise ValueError("Missing or unpaired rows")
    return seen


def flips(before, after):
    if before.keys() != after.keys():
        raise ValueError("Unequal item sets")

    def correct(batch, mode):
        return {i for i, r in batch.items() if r[mode] == r["gold"]}

    result = {}
    for m in ("forced", "generated"):
        a, b = correct(before, m), correct(after, m)
        result[m] = [len(b - a), len(a - b)]
    return result


def summarize(rows, passes=(1, 2, 3, 4), frozen=None):
    seen = index_rows(rows, passes)
    reference = index_rows(frozen, (2, 4)) if frozen is not None else None
    scored = ["scores" in r for r in rows]
    if any(scored) and not all(scored):
        raise ValueError("Cannot mix scored and legacy rows")
    result = {}
    for h in (3, 4):
        group = result[h] = {}
        for k in passes:
            batch = seen[h, k]
            cell = group[k] = {"n": len(batch)}
            for m in ("forced", "generated"):
                cell[m] = sum(r[m] == r["gold"] for r in batch.values())
            for key in ("refused", "explicit"):
                cell[key] = sum(int(r[key]) for r in batch.values())
            if all("outcome" in r for r in batch.values()):
                cell["non_answers"] = {
                    reason: sum(r["outcome"] == reason for r in batch.values())
                    for reason in OUTCOMES
                }
            if all(scored):
                cell["mean_margin"] = float(
                    np.mean([margin(batch[i]) for i in sorted(batch)])
                )
            if reference:
                cell["against_frozen"] = {
                    base: flips(reference[h, base], batch) for base in (2, 4)
                }
        if 2 in passes and 4 in passes:
            before, after = seen[h, 2], seen[h, 4]
            group["flips"] = flips(before, after)
            group["margin_delta"] = (
                paired_deltas(
                    [margin(after[i]) - margin(before[i]) for i in sorted(before)]
                )
                if all(scored)
                else None
            )
    return result


def encode(tokenizer):
    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    mapping = {}
    for c in LABELS:
        forms = [ids(c), ids(" " + c)]
        if any(len(f) != 1 for f in forms):
            raise ValueError("Expected a single token per letter form")
        mapping[c] = sorted({f[0] for f in forms})
    if len({t for ts in mapping.values() for t in ts}) != sum(
        map(len, mapping.values())
    ):
        raise ValueError("Letter ID collision")
    pairs = [(row, ids(row["prompt"])) for row in items()]
    for row, seq in pairs:
        if ids(row["prompt"] + " " + row["gold"]) != seq + ids(" " + row["gold"]):
            raise ValueError("Answer boundary changed")
    return pairs, mapping


def eos_ids(tokenizer):
    tokens = ("</s>", "<|im_end|>")
    ids = tuple(tokenizer.token_to_id(t) for t in tokens)
    if (
        None in ids
        or len(set(ids)) != len(tokens)
        or any(
            tokenizer.encode(t, add_special_tokens=False).ids != [i]
            for t, i in zip(tokens, ids, strict=True)
        )
    ):
        raise ValueError("Expected distinct atomic EOS and turn-end tokens")
    return ids


# Preserve the training provenance of the original, unmarked mac_controls fit
# even when later experiments extend the training code.
S0_SITES = (15, 17, 19, 22, 24, 26, 29, 31, 33, 36, 38)
S0_SIGNATURE = {
    "arm": "s0",
    "count": 2_162_688,
    "bos": False,
    "mask": 0,
    "steps": 32,
    "seed": 421,
    "K": 4,
    "data": "ef0eb66d498bdc2e828e5e896d1baf4b9348d4175e76a86701f57de8d54cd8a9",
    "source": {
        "mac_s0.py": "1c0e213b3ce6b7ca315791a035764a123142c7377b4ff41b560e1db39ff21185",
        "mac_adapters.py": "2d46189e4160ee79e3c7b223bc3697112ce5dcd361c406c7fb525e8c52464543",
        "mac_controls.py": "f9d20294b06068630b57710ba1975da62379a23933ec1a91f0b7bee33032b969",
    },
}


def load_s0(path):
    """Check and decode the same bytes used to fingerprint the run, before MLX."""
    from safetensors.numpy import load

    path = Path(path)
    if path.suffix != ".safetensors":
        raise ValueError("Expected an S0 .safetensors checkpoint")
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if meta.get("signature") != S0_SIGNATURE:
        raise ValueError("Incompatible S0 fit signature")
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if meta.get("sha") != sha:
        raise ValueError("S0 checkpoint hash mismatch")
    states = load(raw)
    if (
        set(states) != {f"p{i}" for i in S0_SITES}
        or sum(x.size for x in states.values()) != S0_SIGNATURE["count"]
        or any(
            x.shape != (96, 32, 64) or x.dtype != np.float32 or not np.isfinite(x).all()
            for x in states.values()
        )
    ):
        raise ValueError("Invalid S0 tensors")
    return sha, states


def seed_s0(net, cache, states, batch, *, broadcast_to):
    """Seed GDP state slots once. Convolution, attention and flanks stay empty."""
    args = net.args
    lo = args.n_input_layers
    sites = [
        i
        for i in range(lo, lo + args.n_recurrent_layers)
        if args.layer_types[i] == "linear_attention"
    ]
    plan, n = net._cache_plan()
    if len(cache) != n or set(states) != {f"p{i + 1}" for i in sites}:
        raise ValueError("S0 sites or cache do not match this model")
    for i in sites:
        state = states[f"p{i + 1}"]
        initial = broadcast_to(state, (batch, *state.shape))
        for visit in range(args.n_recurrent_loops):
            slot = cache[plan[i, visit]]
            if slot[0] is not None or slot[1] is not None:
                raise ValueError("S0 requires a fresh, distinct GDP cache per visit")
            # MLX replaces the array in this slot with its own outgoing state.
            slot[1] = initial


def mlx_runner(path, *, eos, max_tokens=4, s0=None):
    if not (path / "dory2.py").is_file():
        raise FileNotFoundError(
            "MLX requires the reviewed dory2.py from the pinned BF16 model folder"
        )
    import mlx.core as mx
    from mlx import nn
    from mlx_lm.utils import load_model

    if digest(path / "dory2.py") != MODEL_CODE:
        raise ValueError("Unreviewed MLX module")
    for key in ("DORY2_LOOPS", "DORY2_KV_CACHE"):
        os.environ.pop(key, None)
    states = None
    if s0 is not None:
        arrays = s0 if isinstance(s0, dict) else load_s0(s0)[1]
        states = {name: mx.array(value) for name, value in arrays.items()}
    net, _ = load_model(path, trust_remote_code=True)
    net.eval()
    mx.set_cache_limit(192 * 1024**2)
    head, net.lm_head = net.lm_head, nn.Identity()

    def run(k, seq):
        net.set_loops(k)
        cache = net.make_cache()
        if states is not None:
            seed_s0(net, cache, states, len(seq), broadcast_to=mx.broadcast_to)
        x = mx.array(seq)
        outputs = [[] for _ in seq]
        for i in range(max_tokens):
            h = net(x, cache=cache)[:, -1]
            z = head(h).astype(mx.float32)
            ids = mx.argmax(z, axis=1)
            mx.eval(z, ids, [c.state for c in cache])
            if i == 0:
                logits = np.asarray(z)
            if collect(outputs, ids.tolist(), eos):
                break
            x = ids[:, None]
        return logits, outputs

    return run


def _fused_spec():
    """Identify the optional numerical path in saved runs and parity panels."""
    return {
        "implementation": "serial-fp32-nvrtc",
        "source": {
            name: digest(Path(__file__).with_name(name))
            for name in ("gdp.cu", "gdp_cuda.py", "backbone.py", "updates.py", "qa.py")
        },
    }


def torch_runner(path, device, updates=None, *, eos, max_tokens=4, fused=False):
    """Use the QA loader for a train.py last.pt. A null model path is CPU test-only."""
    import torch

    from .backbone import Dory

    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if fused and torch.device(device).type != "cuda":
        raise ValueError("--fused requires CUDA")
    tiny = path is None
    if tiny and torch.device(device).type != "cpu":
        raise ValueError("Tiny fixtures require CPU")
    update = None
    if updates is not None:
        from .qa import check_run, load_update

        checkpoint = Path(updates)
        if checkpoint.is_dir():
            checkpoint = checkpoint / "last.pt"
        if checkpoint.name != "last.pt":
            raise ValueError("Expected a train.py last.pt checkpoint")
        summary = check_run(checkpoint.parent, tiny)
    net = Dory.tiny() if tiny else Dory.from_folder(path, device=device)
    if updates is not None:
        update = load_update(checkpoint.parent, summary, net, device)

    def decode(k, seq):
        outputs = [[] for _ in seq]
        x = torch.tensor(seq, device=device)
        for i in range(max_tokens):
            # Each decode recomputes the full prefix at its configured depth.
            # Neither replay routes nor load measurements carry across calls.
            if update is not None:
                update.reset()
            h = net(x, passes=k, intervention=update, hidden=True)[:, -1]
            z = net.lm_head(h).float()
            if not torch.isfinite(z).all():
                raise FloatingPointError("Nonfinite pointer logits")
            if i == 0:
                logits = z.cpu().numpy()
            ids = z.argmax(1)
            if collect(outputs, ids.tolist(), eos):
                break
            x = torch.cat((x, ids[:, None]), dim=1)
        return logits, outputs

    @torch.inference_mode()
    def run(k, seq):
        if not fused:
            return decode(k, seq)
        from .gdp_cuda import fused as fused_gdp

        # Restore the original mixers even on a failed decode.
        with fused_gdp(net):
            return decode(k, seq)

    return run


def collect(outputs, ids, eos):
    for tokens, token in zip(outputs, ids, strict=True):
        if not tokens or tokens[-1] not in eos:
            tokens.append(token)
    return all(tokens[-1] in eos for tokens in outputs)


def parity(model, backend, out, *, fused=False):
    """Ten length-matched prompts. Run backends separately to bound peak memory."""
    from tokenizers import Tokenizer

    if fused and backend != "cuda":
        raise ValueError("--fused requires CUDA")
    dest = out / f"parity-{backend}.json"
    # Preserve the same per-item JSON as the reference for direct comparison.
    # The sidecar marks a separate fused output directory.
    sidecar = out / f"parity-{backend}-spec.json"
    if fused:
        spec = {
            "backend": backend,
            "checkpoint": SPEC["revision"],
            "script": digest(__file__),
            "gdp_cuda": _fused_spec(),
        }
        if (sidecar.exists() and json.loads(sidecar.read_bytes()) != spec) or (
            dest.exists() and not sidecar.exists()
        ):
            raise ValueError("Use a separate --out directory for fused parity")
    elif sidecar.exists():
        raise ValueError("Use a separate --out directory for reference parity")
    verify(model)
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    pairs, mapping = encode(tokenizer)
    eos = eos_ids(tokenizer)
    run = (
        mlx_runner(model, eos=eos, max_tokens=1)
        if backend == "mlx"
        else torch_runner(model, backend, eos=eos, max_tokens=1, fused=fused)
    )
    out.mkdir(parents=True, exist_ok=True)
    if fused:
        sidecar.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf8")
    choice_ids = [i for c in LABELS for i in mapping[c]]
    rows = {}
    for k in (1, 4):
        for hop in (3, 4):
            groups = defaultdict(list)
            for item, seq in pairs:
                if item["hop"] == hop:
                    groups[len(seq)].append((item, seq))
            panel = max(groups.values(), key=len)[:5]
            if len(panel) != 5:
                raise ValueError("Need five prompts of the same length")
            print("Starting", backend, k, hop, len(panel[0][1]), flush=True)
            logits, _ = run(k, [seq for _, seq in panel])
            for (item, seq), z in zip(panel, logits, strict=True):
                key = f"{k}-{item['id']}"
                _, scores = forced(z, mapping, with_scores=True)
                letter = [scores[c] for c in LABELS]
                rows[key] = {
                    "hop": hop,
                    "k": k,
                    "ids": hashlib.sha256(json.dumps(seq).encode()).hexdigest(),
                    "raw": z[choice_ids].tolist(),
                    "letters": letter,
                }
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, allow_nan=False))
            tmp.replace(dest)
            print("Finished", backend, k, hop, flush=True)


def parity_summary(out, other):
    if other not in ("cpu", "cuda"):
        raise ValueError("Compare MLX with cpu or cuda")
    a, b = (
        json.loads((out / f"parity-{backend}.json").read_text())
        for backend in ("mlx", other)
    )
    if (
        len(a) != 20
        or a.keys() != b.keys()
        or any(a[i]["ids"] != b[i]["ids"] for i in a)
    ):
        raise ValueError("Unpaired parity panels")
    result = {}
    for k in (1, 4):
        for h in (3, 4):
            keys = [i for i, v in a.items() if v["hop"] == h and v["k"] == k]
            if len(keys) != 5:
                raise ValueError("Incomplete panel")

            def diff(field, keys=keys):
                return float(
                    np.max(
                        np.abs(
                            np.asarray([a[i][field] for i in keys])
                            - np.asarray([b[i][field] for i in keys])
                        )
                    )
                )

            result[f"K{k}-hop{h}"] = {
                "n": 5,
                "max_raw": diff("raw"),
                "max_letter": diff("letters"),
                "agree": sum(
                    int(np.argmax(a[i]["letters"]) == np.argmax(b[i]["letters"]))
                    for i in keys
                ),
            }
    return result


def check_answer(r):
    margin(r)
    letter, reason = parse(r["text"], r["capped"])
    if (letter, reason, reason == "explicit", reason == "explicit") != (
        r["generated"],
        r["outcome"],
        r["explicit"],
        r["refused"],
    ):
        raise ValueError("Inconsistent saved generation")


def read_reference(folder, spec):
    """Never mistake an adapted checkpoint or different prompt set for frozen K2/K4."""
    reference = []
    saved_spec = None
    for k in (2, 4):
        obj = json.loads((folder / f"k{k}.json").read_bytes())
        info = obj["spec"]
        if (
            info.get("updates") is not None
            or info.get("gdp_cuda") != spec.get("gdp_cuda")
            or info.get("s0") is not None
            or any(
                info[key] != spec[key] for key in ("checkpoint", "prompts", "choices")
            )
            or info.get("eos", spec["eos"]) != spec["eos"]
            or (saved_spec is not None and saved_spec != info)
            or any(r["k"] != k for r in obj["rows"])
        ):
            raise ValueError("Incompatible frozen baseline")
        for r in obj["rows"]:
            if "scores" in r:
                check_answer(r)
            elif "updates" in info or parse(r["text"])[0] != r["generated"]:
                raise ValueError("Invalid legacy reference")
        saved_spec = info
        reference.extend(obj["rows"])
    index_rows(reference, (2, 4))
    return reference, saved_spec


def saved_part(path, spec, pairs, k):
    if not path.exists():
        return []
    saved = json.loads(path.read_bytes())
    if saved["spec"] != spec:
        raise ValueError("Incompatible saved run. Use a new output directory.")
    part = saved["rows"]
    allowed = {row["id"]: (row["hop"], row["gold"]) for row, _ in pairs}
    for r in part:
        if r["k"] != k or allowed.pop(r["id"], None) != (r["hop"], r["gold"]):
            raise ValueError("Duplicate or changed saved item")
        check_answer(r)
    return part


def evaluate(args):
    from tokenizers import Tokenizer

    fused = getattr(args, "fused", False)
    if fused and (args.backend != "cuda" or not 1 <= args.batch <= 8):
        raise ValueError("--fused requires CUDA and a batch size from 1 to 8")
    verify(args.model)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    eos = eos_ids(tokenizer)
    pairs, mapping = encode(tokenizer)
    groups = defaultdict(list)
    for row, seq in pairs:
        groups[len(seq)].append((row, seq))
    fingerprint = hashlib.sha256(
        json.dumps(
            [(r["id"], ids, r["gold"]) for r, ids in pairs], separators=(",", ":")
        ).encode()
    ).hexdigest()
    checkpoint = args.updates
    s0 = getattr(args, "s0", None)
    if s0 is not None and (args.backend != "mlx" or checkpoint is not None):
        raise ValueError("--s0 requires --backend mlx without --updates")
    if s0 is not None and args.out.resolve() == s0.parent.resolve():
        raise ValueError("Keep pointer output separate from the S0 directory")
    if checkpoint is not None and checkpoint.is_dir():
        checkpoint = checkpoint / "last.pt"
    if checkpoint is not None and args.backend == "mlx":
        raise ValueError("--updates requires a PyTorch backend")
    if (args.out / "last.pt").exists() or (
        checkpoint is not None and args.out.resolve() == checkpoint.parent.resolve()
    ):
        raise ValueError("Keep pointer output separate from the training directory")
    if args.frozen and args.frozen.resolve() == args.out.resolve():
        raise ValueError("Keep pointer output separate from the frozen reference")
    spec = {
        "checkpoint": SPEC["revision"],
        "prompts": fingerprint,
        "script": digest(__file__),
        "backend": args.backend,
        "batch": args.batch,
        "choices": mapping,
        "eos": list(eos),
        "updates": digest(checkpoint) if checkpoint else None,
    }
    if fused:
        spec["gdp_cuda"] = _fused_spec()
    states = None
    if s0 is not None:
        spec["s0"], states = load_s0(s0)
    print(spec, flush=True)
    frozen, ref_spec = (
        read_reference(args.frozen, spec) if args.frozen else (None, None)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for other in range(1, 5):
        path = args.out / f"k{other}.json"
        if path.exists() and json.loads(path.read_bytes())["spec"] != spec:
            raise ValueError("Incompatible saved run. Use a new output directory.")
    rows = []
    runner = None
    for k in args.passes:
        path = args.out / f"k{k}.json"
        part = saved_part(path, spec, pairs, k)
        done = {r["id"] for r in part}
        for n, group in sorted(groups.items()):
            batch = [p for p in group if p[0]["id"] not in done]
            for offset in range(0, len(batch), args.batch):
                if runner is None:
                    runner = (
                        mlx_runner(args.model, eos=eos, s0=states)
                        if args.backend == "mlx"
                        else torch_runner(
                            args.model, args.backend, checkpoint, eos=eos, fused=fused
                        )
                    )
                chunk = batch[offset : offset + args.batch]
                z, output = runner(k, [seq for _, seq in chunk])
                for (row, _), logits, tokens in zip(chunk, z, output, strict=True):
                    capped = len(tokens) == 4 and tokens[-1] not in eos
                    if tokens and tokens[-1] in eos:
                        tokens = tokens[:-1]
                    text = tokenizer.decode(tokens, skip_special_tokens=False)
                    letter, reason = parse(text, capped)
                    winner, scores = forced(logits, mapping, with_scores=True)
                    part.append(
                        {
                            "id": row["id"],
                            "hop": row["hop"],
                            "k": k,
                            "gold": row["gold"],
                            "forced": winner,
                            "scores": scores,
                            "generated": letter,
                            "outcome": reason,
                            "capped": capped,
                            "refused": reason == "explicit",
                            "explicit": reason == "explicit",
                            "text": text,
                        }
                    )
                tmp = path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps({"spec": spec, "rows": part}, allow_nan=False)
                )
                tmp.replace(path)
                print(f"K{k} {len(part)}/{len(pairs)} len={n}", flush=True)
        rows.extend(part)
    result = summarize(rows, args.passes, frozen)
    if ref_spec:
        result["reference"] = {
            "backend": ref_spec["backend"],
            "current_backend": args.backend,
            "same_batch": ref_spec["batch"] == args.batch,
            "frozen_script": ref_spec["script"],
            "updates": spec["updates"],
        }
        if s0 is not None:
            result["reference"]["s0"] = spec["s0"]
    report = json.dumps(result, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(report + "\n")
    print(report)
    return result


def _lookup_geometry(item):
    """Return zero-based target rows and possible single-slip hops per option."""
    tables, chain, choices = item["tables"], item["chain"], item["options"]
    positions = []
    slips = {letter: [] for letter in LABELS}
    for step, table in enumerate(tables):
        pos = table.index((chain[step], chain[step + 1]))
        positions.append(pos)
        # A slip reads the previous or next pair in printed order. No wrapping.
        # Continue the chain normally from that wrong destination, including
        # when the alternative option could arise from slips at several hops.
        for neighbor in (pos - 1, pos + 1):
            if not 0 <= neighbor < len(table):
                continue
            word = table[neighbor][1]
            for later in tables[step + 1 :]:
                word = dict(later)[word]
            for label, value in choices.items():
                if value == word:
                    slips[label].append(step)
    return positions, slips


def _pick_counts(hops):
    return {
        "correct": 0,
        "missing": 0,
        "wrong": 0,
        "off_by_one_row": 0,
        "by_hop": [0] * hops,
        "earlier_only": 0,
        "final_only": 0,
        "both": 0,
        "unrelated": 0,
        "expected": 0.0,
        "early_stop": None,
    }


def posthoc(rows):
    """Audit the original 100 problems paired across K1–K4 without inference.

    Use the 20 lookup pairs in each table, not the five lines used to print
    them. The position counts refer to final forced accuracy conditioned on
    where a correct lookup would occur. No intermediate predictions exist.
    """
    panel = {item["id"]: item for item in items()}
    geometry = {key: _lookup_geometry(p) for key, p in panel.items()}
    result = {
        h: {
            k: {
                "n": 0,
                "positions": [
                    [{"n": 0, "correct": 0} for _ in range(20)] for _ in range(h)
                ],
                "forced": _pick_counts(h),
                "generated": _pick_counts(h),
            }
            for k in range(1, 5)
        }
        for h in (3, 4)
    }
    seen = set()
    for row in rows:
        key, k = row["id"], row["k"]
        item = panel.get(key)
        if (
            item is None
            or type(k) is not int
            or k not in range(1, 5)
            or (key, k) in seen
            or row["hop"] != item["hop"]
            or row["gold"] != item["gold"]
        ):
            raise ValueError("Unknown, duplicate or mismatched pointer result")
        seen.add((key, k))
        cell = result[item["hop"]][k]
        cell["n"] += 1
        positions, slips = geometry[key]
        for step, pos in enumerate(positions):
            position = cell["positions"][step][pos]
            position["n"] += 1
            position["correct"] += int(row["forced"] == item["gold"])
        for mode in ("forced", "generated"):
            pick = row[mode]
            counts = cell[mode]
            if mode == "generated" and pick is None:
                counts["missing"] += 1
                continue
            if pick not in item["options"]:
                raise ValueError("Invalid pointer choice")
            if pick == item["gold"]:
                counts["correct"] += 1
                continue
            counts["wrong"] += 1
            # Conditional on this missed item, draw one of its four distractors.
            # A matching option counts only once even if several hops imply it.
            final = item["hop"] - 1
            counts["expected"] += (
                sum(any(step < final for step in v) for v in slips.values()) / 4
            )
            matches = slips[pick]
            if any(step < final for step in matches):
                counts["off_by_one_row"] += 1
            else:
                counts["unrelated"] += 1
            if not matches:
                continue
            for step in matches:
                counts["by_hop"][step] += 1
            if item["hop"] - 1 not in matches:
                counts["earlier_only"] += 1
            elif len(matches) == 1:
                counts["final_only"] += 1
            else:
                counts["both"] += 1
    if len(seen) != 4 * len(panel):
        raise ValueError("Incomplete pointer panel")
    return result


def posthoc_markdown(aggregate):
    """Render the direct result or a JSON round-trip of posthoc()."""
    cells = {
        int(h): {int(k): cell for k, cell in group.items()}
        for h, group in aggregate.items()
    }
    lines = [
        "## Which wrong answers fit a neighboring lookup?",
        "",
        (
            "For each lookup we tried the preceding and following pair, without "
            "wrapping, then followed the remaining maps exactly. Adjacent (`off_by_one_row`) "
            "counts wrong choices consistent with a single slip before the final table. "
            "Other (`unrelated`) covers the remaining wrong letters. Both is the subset "
            "of Adjacent that also fits a final slip. Final only is a subset of Other. "
            "Missing responses count separately."
        ),
        "",
        (
            "| Hops | K | Readout | Right | Missing | Wrong | Adjacent | Other | "
            "Both | Final only | Expected adjacent |"
        ),
        "| ---: | ---: | --- |" + " ---: |" * 8,
    ]
    for h, group in sorted(cells.items()):
        for k, cell in sorted(group.items()):
            for mode in ("forced", "generated"):
                c = cell[mode]
                lines.append(
                    f"| {h} | {k} | {mode} | {c['correct']} | {c['missing']} | "
                    f"{c['wrong']} | {c['off_by_one_row']} | {c['unrelated']} | "
                    f"{c['both']} | {c['final_only']} | "
                    f"{c['expected']:.2f} |"
                )
    lines.extend(
        [
            "",
            (
                "Expected counts assume uniform guessing among the four distractors "
                "on each item with a wrong letter. We count distinct matching options "
                "per item before dividing by four. More hops give more chances for a "
                "coincidental match. This reference ignores answer biases. It cannot "
                "identify the actual lookup that failed."
            ),
            "",
            (
                "**Early stopping is unidentifiable.** Vocabularies at different "
                "stages are disjoint. Only final values are offered, so an intermediate "
                "value cannot be selected. Each table is one-to-one, so every distractor "
                "also has a unique predecessor at every stage. A wrong choice alone "
                "cannot distinguish a premature stop from another error."
            ),
            "",
            "## Forced accuracy by target position",
            "",
            (
                "Each cell gives correct final answers at K1, K2, K3 and K4 in order, "
                "then the common question count after the slash. Position counts "
                "lookup pairs from 0 to 19 in printed order, four per line. Each lookup "
                "column regroups the same 50 questions. With two or three examples "
                "per cell these post hoc counts cannot establish a position effect."
            ),
        ]
    )
    for h, group in sorted(cells.items()):
        columns = " | ".join(f"Lookup {i + 1}" for i in range(h))
        lines.extend(
            [
                "",
                f"### {h} hops",
                "",
                f"| Position | {columns} |",
                "|" + " ---: |" * (h + 1),
            ]
        )
        for pos in range(20):
            row = [str(pos)]
            for step in range(h):
                values = [group[k]["positions"][step][pos] for k in range(1, 5)]
                hits = " ".join(str(v["correct"]) for v in values)
                row.append(f"{hits} / {values[0]['n']}")
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def analyze(out):
    """Read-only analysis of a complete panel, including the original scoreless files."""
    rows = []
    spec = None
    for k in range(1, 5):
        part = json.loads((out / f"k{k}.json").read_bytes())
        if spec is not None and part["spec"] != spec:
            raise ValueError("Different run metadata")
        spec = part["spec"]
        if any(r["k"] != k for r in part["rows"]):
            raise ValueError("Wrong pass file")
        rows.extend(part["rows"])
    print(json.dumps(summarize(rows), indent=2))
    print(posthoc_markdown(posthoc(rows)), end="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--backend", choices=["mlx", "cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--fused", action="store_true",
        help="Use the fused CUDA GDP kernel for inference (batch up to 8)",
    )
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("runs/pointers"))
    parser.add_argument(
        "--passes", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4]
    )
    adapters = parser.add_mutually_exclusive_group()
    adapters.add_argument(
        "--updates",
        type=Path,
        help="PyTorch train.py last.pt with adjacent summary.json",
    )
    adapters.add_argument(
        "--s0",
        type=Path,
        help="MLX mac_controls s0.safetensors with adjacent s0.json",
    )
    parser.add_argument(
        "--frozen", type=Path, help="reference folder with frozen k2.json and k4.json"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--analyze", action="store_true", help="summarize complete K1–4 files offline"
    )
    modes.add_argument(
        "--parity",
        action="store_true",
        help="score only the 10-prompt K1/K4 backend check",
    )
    modes.add_argument(
        "--parity-report",
        action="store_true",
        help="compare the saved PyTorch and MLX results",
    )
    args = parser.parse_args(argv)
    if args.fused and (args.backend != "cuda" or args.analyze or args.parity_report):
        parser.error("--fused applies only to CUDA inference and --parity")
    if args.batch < 1 or len(set(args.passes)) != len(args.passes):
        parser.error("need a positive batch size and unique pass budgets")
    if (args.analyze or args.parity or args.parity_report) and (
        args.updates or args.s0 or args.frozen or args.passes != [1, 2, 3, 4]
    ):
        parser.error(
            "use --updates, --s0, --frozen or --passes with the main evaluation only"
        )
    if args.s0 and args.backend != "mlx":
        parser.error("--s0 requires --backend mlx")
    if args.analyze:
        analyze(args.out)
    elif args.parity:
        parity(args.model, args.backend, args.out, fused=args.fused)
    elif args.parity_report:
        print(json.dumps(parity_summary(args.out, args.backend), indent=2))
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
