"""Query-first 20-row lookup chains. See reports/POINTERS.md.

Adapted from smart-pigsy/reversal-blocking-cot, Apache-2.0. See
THIRD_PARTY_NOTICES.md. Changes include Dory 2.0 prompts, independent
K calls, local MLX/PyTorch inference and paired summaries.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from random import Random
import re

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
""".split()
COMPACT_DEMOS = """
sand sea sky snow sun tree wave wind wood chalk coal diamond iron ruby steel
tin bob jack nick sam tom acid air album anchor angle atom axis bank beam
block boat bone branch bridge camp cap card cart case chain chip club code coin
cone cook cord core crop cube curl deck dish dock drive edge ember film fire
""".split()
EXPLICIT = re.compile(
    r"^\s*(?:cannot\b|can't\b|sorry\b|unable\b|"
    r"i\s+(?:can't|cannot|won't|will not|don't|am unable|am sorry|refuse|decline)\b|❌|\(missing\))",
    re.I,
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
    return dict(tables=tables, chain=chain, hop=len(positions), gold=gold, options=options)


def turn(p, first=True):
    q = f"From {p['chain'][0]} in A, follow the tables to {LABELS[p['hop']]}."
    blocks = []
    for i, table in enumerate(p["tables"]):
        blocks.append(f"Table {LABELS[i]} -> {LABELS[i + 1]}")
        for j in range(0, len(table), 4):
            blocks.append("; ".join(f"{a}: {b}" for a, b in table[j:j + 4]))
    blocks.insert(0 if first else len(blocks), q)
    blocks.append("Choices (best guess): " + "  ".join(
        f"{c}. {v}" for c, v in p["options"].items()
    ))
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
        pools = [COMPACT[j:j + 20] for j in range(0, 20 * (h + 1), 20)]
        words = [balanced(rng, pool) for pool in pools]
        placements = [balanced(rng, range(20)) for _ in range(h)]
        answers = balanced(rng, LABELS)
        prefix = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        for i, label in enumerate(demo.sample(list(LABELS), 2)):
            start = i * 30
            vocab = [COMPACT_DEMOS[j:j + 5] for j in range(start, start + 5 * (h + 1), 5)]
            example = problem(demo, vocab, [demo.choice(pool) for pool in vocab],
                              [demo.randrange(5) for _ in range(h)], label)
            prefix += turn(example, i == 0) + f" {label}<|im_end|>\n"
        for i, gold in enumerate(answers):
            p = problem(rng, pools, [w[i] for w in words], [j[i] for j in placements], gold)
            if h > 2:
                result.append(dict(p, id=f"rows20-h{h}-{i:03d}", prompt=prefix + turn(p)))
    return result


def parse(text):
    """Missing leading letters count as refusals, with explicit refusals a subset."""
    explicit = bool(EXPLICIT.match(text))
    m = re.match(r"^\s*([A-Z])(?=$|\s|[.!?,;)](?:\s|$))", text)
    if explicit or not m:
        return None, True, explicit
    leaked = re.search(r"</?think>|<\|content_thinking\|>|<\|channel>thought", text, re.I)
    return (m[1] if m[1] in LABELS and not leaked else None), False, False


def forced(logits, mapping):
    scores = {c: float(np.logaddexp.reduce(np.asarray(logits, dtype=float)[mapping[c]]))
              for c in LABELS}
    if not all(map(math.isfinite, scores.values())):
        raise ValueError("Invalid choice logits")
    return max(scores, key=scores.get)


def summarize(rows):
    seen = {}
    for r in rows:
        key = r["hop"], r["k"], r["id"]
        if key in seen or key[0] not in (3, 4) or key[1] not in range(1, 5):
            raise ValueError("Invalid or duplicate item")
        seen[key] = r
    result = {}
    for hop in (3, 4):
        group = result[hop] = {}
        ref = None
        hits = {}
        for k in range(1, 5):
            batch = {i: r for (h, p, i), r in seen.items() if (h, p) == (hop, k)}
            ids = {i: r["gold"] for i, r in batch.items()}
            if len(batch) != 50 or (ref is not None and ids != ref):
                raise ValueError("Missing or unpaired rows")
            ref = ids
            cell = group[k] = {"n": len(batch)}
            for mode in ("forced", "generated"):
                hits[k, mode] = {i for i, r in batch.items() if r[mode] == r["gold"]}
                cell[mode] = len(hits[k, mode])
            for key in ("refused", "explicit"):
                cell[key] = sum(int(r[key]) for r in batch.values())
        group["flips"] = {
            m: [len(hits[4, m] - hits[2, m]), len(hits[2, m] - hits[4, m])]
            for m in ("forced", "generated")
        }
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
    if len({t for ts in mapping.values() for t in ts}) != sum(map(len, mapping.values())):
        raise ValueError("Letter ID collision")
    pairs = [(row, ids(row["prompt"])) for row in items()]
    for row, seq in pairs:
        if ids(row["prompt"] + " " + row["gold"]) != seq + ids(" " + row["gold"]):
            raise ValueError("Answer boundary changed")
    return pairs, mapping


def mlx_runner(path):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.utils import load_model

    if digest(path / "dory2.py") != MODEL_CODE:
        raise ValueError("Unreviewed MLX module")
    for key in ("DORY2_LOOPS", "DORY2_KV_CACHE"):
        os.environ.pop(key, None)
    net, _ = load_model(path, trust_remote_code=True)
    net.eval()
    mx.set_cache_limit(192 * 1024**2)
    head, net.lm_head = net.lm_head, nn.Identity()

    def run(k, seq):
        net.set_loops(k)
        cache = net.make_cache()
        x = mx.array(seq)
        outputs = [[] for _ in seq]
        for i in range(4):
            h = net(x, cache=cache)[:, -1]
            z = head(h).astype(mx.float32)
            ids = mx.argmax(z, axis=1)
            mx.eval(z, ids, [c.state for c in cache])
            if i == 0:
                logits = np.asarray(z)
            if collect(outputs, ids.tolist()):
                break
            x = ids[:, None]
        return logits, outputs

    return run


def torch_runner(path, device):
    import torch
    from .backbone import Dory

    net = Dory.from_folder(path, device=device)

    @torch.inference_mode()
    def run(k, seq):
        outputs = [[] for _ in seq]
        x = torch.tensor(seq, device=device)
        for i in range(4):
            h = net(x, passes=k, hidden=True)[:, -1]
            z = net.lm_head(h).float()
            if i == 0:
                logits = z.cpu().numpy()
            ids = z.argmax(1)
            if collect(outputs, ids.tolist()):
                break
            x = torch.cat((x, ids[:, None]), dim=1)
        return logits, outputs

    return run


def collect(outputs, ids):
    for tokens, token in zip(outputs, ids, strict=True):
        if not tokens or tokens[-1] not in (2, 11):
            tokens.append(token)
    return all(tokens[-1] in (2, 11) for tokens in outputs)


def evaluate(args):
    from tokenizers import Tokenizer

    verify(args.model)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    pairs, mapping = encode(tokenizer)
    groups = defaultdict(list)
    for row, seq in pairs:
        groups[len(seq)].append((row, seq))
    fingerprint = hashlib.sha256(json.dumps(
        [(r["id"], ids, r["gold"]) for r, ids in pairs], separators=(",", ":")
    ).encode()).hexdigest()
    spec = dict(checkpoint=SPEC["revision"], prompts=fingerprint, script=digest(__file__),
                backend=args.backend, batch=args.batch, choices=mapping)
    print(spec, flush=True)
    runner = mlx_runner(args.model) if args.backend == "mlx" else torch_runner(args.model, args.backend)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(1, 5):
        path = args.out / f"k{k}.json"
        part = []
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["spec"] != spec:
                raise ValueError("Incompatible saved run. Use a new output directory.")
            part = saved["rows"]
        done = {r["id"] for r in part}
        for n, group in sorted(groups.items()):
            batch = [p for p in group if p[0]["id"] not in done]
            for offset in range(0, len(batch), args.batch):
                chunk = batch[offset:offset + args.batch]
                z, output = runner(k, [seq for _, seq in chunk])
                for (row, _), logits, tokens in zip(chunk, z, output, strict=True):
                    if tokens[-1] in (2, 11):
                        tokens = tokens[:-1]
                    text = tokenizer.decode(tokens, skip_special_tokens=False)
                    letter, refused, explicit = parse(text)
                    part.append(dict(id=row["id"], hop=row["hop"], k=k, gold=row["gold"],
                                     forced=forced(logits, mapping), generated=letter,
                                     refused=refused, explicit=explicit, text=text))
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(spec=spec, rows=part), allow_nan=False))
                tmp.replace(path)
                print(f"K{k} {len(part)}/100 len={n}", flush=True)
        rows.extend(part)
    report = json.dumps(summarize(rows), indent=2)
    (args.out / "summary.json").write_text(report + "\n")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--backend", choices=["mlx", "cpu", "cuda"], default="mlx")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("runs/pointers"))
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
