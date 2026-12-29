"""K4 Dory and single-pass Qwen on the same 100 four-hop pointer problems."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import pointers as p, qwen_eval, qwen_fetch, qwen_ptc, review_pointers as extra
from .fetch import DEFAULT, SPEC, digest, verify

BATCH = 5
PINS = {
    "dory": ("81558edd8f04c182a6da2677f60679387cebbd2964749e1d77fb1a1ac0bee1ca", extra.EXTRA),
    "qwen": ("17636e3690926f005a57848781a8f6950d5f3d9f42e02343645a3bd531f5a384",
             "7c7012e7005a08d031cb08a3092392fe70c5a51d1897006d7d249874269a13ab"),
}
ARCHIVE = {
    "frozen": "16b6f3e77f9611751be2bd3afe2218e66afd7874a92f438e9d81168d24053927",
    extra.ARM: "718f3113edabcd39cc809718e57a7fc9684cf342e41904c2c8030782203cb972",
}


def _plan(kind):
    from tokenizers import Tokenizer

    if kind == "dory":
        if digest(DEFAULT / "tokenizer.json") != SPEC["files"]["tokenizer.json"]["sha256"]:
            raise ValueError("Dory tokenizer changed")
        tok = Tokenizer.from_file(str(DEFAULT / "tokenizer.json"))
        eos = p.eos_ids(tok)
    else:
        chat = qwen_ptc.Chat(qwen_fetch.MODEL)
        tok, eos = chat.tokenizer, qwen_ptc.EOS

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    forms = {c: [ids(c), ids(" " + c)] for c in p.LABELS}
    if any(len(x) != 1 for pair in forms.values() for x in pair):
        raise ValueError("Expected atomic answer letters")
    mapping = {c: sorted({x[0] for x in pair}) for c, pair in forms.items()}
    if len({x for pair in mapping.values() for x in pair}) != 10:
        raise ValueError("Expected distinct answer token IDs")
    pairs = []
    for r in [r for r in p.items() if r["hop"] == 4] + extra.supplement():
        prompt = r["prompt"]
        if kind == "qwen":
            # Render native chat turns before restoring the forced answer cue.
            prompt = chat.render(prompt.removesuffix("Answer:")) + "Answer:"
        seq = ids(prompt)
        # As in pointers.encode, check the canonical leading-space completion.
        # Both forms are scored as next-token continuations of the fixed prefix.
        if ids(prompt + " " + r["gold"]) != seq + forms[r["gold"]][1]:
            raise ValueError("Changed pointer answer boundary")
        pairs.append((r, seq))
    extra._pin_prompts(pairs[:50], PINS[kind][0])
    extra._pin_prompts(pairs[50:], PINS[kind][1])
    return tok, pairs, mapping, eos


def _archive(pairs, mapping, eos, adapter):
    name = extra.ARM if adapter else "frozen"
    original = (extra.ROOT if adapter else Path("runs/ptc04")) / "gate" / name / "k4.json"
    new = extra.OUT / f"{name}.json"
    if digest(new) != ARCHIVE[name]:
        raise ValueError("Changed supplemental archive")
    spec = dict(checkpoint=SPEC["revision"], prompts=extra.ORIGINAL, script=digest(p.__file__),
                backend="cuda", batch=BATCH, choices=mapping, eos=list(eos),
                updates=adapter, gdp_cuda=p._fused_spec())
    secondary = dict(spec, prompts=extra.EXTRA, seed=extra.SEED, supplement=digest(extra.__file__),
                     original_file=digest(original))
    prior = p.saved_part(original, spec, [(r, []) for r in p.items()], 4)
    old = p.index_rows(prior, [4])[4, 4]
    additional = p.saved_part(new, secondary, pairs[50:], 4)
    return [*old.values(), *additional]


def _decode(pairs, tok, mapping, eos, k, predict):
    """Unpadded full-prefix recomputation, identical to the original Dory readout."""
    import torch

    for part in (pairs[:50], pairs[50:]):
        groups = defaultdict(list)
        for r, ids in part:
            groups[len(ids)].append((r, ids))
        for _, group in sorted(groups.items()):
            for start in range(0, len(group), BATCH):
                batch = group[start:start + BATCH]
                seq = [list(ids) for _, ids in batch]
                outputs = [[] for _ in seq]
                for step in range(4):
                    z = predict(seq).float()
                    if not torch.isfinite(z).all():
                        raise ValueError("Nonfinite pointer logits")
                    if step == 0:
                        first = z.cpu().numpy()
                    next_ids = z.argmax(1).tolist()
                    if p.collect(outputs, next_ids, eos):
                        break
                    for prefix, token in zip(seq, next_ids, strict=True):
                        prefix.append(token)
                for (r, _), logits, tokens in zip(batch, first, outputs, strict=True):
                    capped = len(tokens) == 4 and tokens[-1] not in eos
                    text = tok.decode(tokens[:-1] if tokens[-1] in eos else tokens,
                                      skip_special_tokens=False)
                    letter, reason = p.parse(text, capped)
                    forced, scores = p.forced(logits, mapping, with_scores=True)
                    yield dict(id=r["id"], k=k, hop=4, gold=r["gold"], text=text,
                               forced=forced, scores=scores, generated=letter, outcome=reason,
                               capped=capped, explicit=reason == "explicit", refused=reason == "explicit")


def _run(kind, updates, pairs, tok, mapping, eos):
    import torch

    torch.cuda.set_per_process_memory_fraction(0.84)
    if kind == "dory":
        from . import aim_dory
        from .backbone import Dory

        verify(DEFAULT)
        model = Dory.from_folder(DEFAULT, "cuda")
        edit = aim_dory.load(model, updates)

        def predict(seq):
            if edit is not None:
                edit.reset()
            h = model(torch.tensor(seq, device="cuda"), passes=4, intervention=edit, hidden=True)
            return model.lm_head(h[:, -1])

        with torch.inference_mode(), aim_dory.mixers(model, edit, fast=True):
            return list(_decode(pairs, tok, mapping, eos, 4, predict))
    from . import aim_qwen

    torch.use_deterministic_algorithms(True)
    model = aim_qwen.Text(qwen_fetch.MODEL)
    edit = aim_qwen.load(model, updates)

    def predict_qwen(seq):
        h = model.hidden(torch.tensor(seq, device=model.device), edit)
        return model.logits(h[:, -1])

    with torch.inference_mode():
        return list(_decode(pairs, tok, mapping, eos, 1, predict_qwen))


def _order(rows, pairs, k):
    index = {r["id"]: r for r in rows}
    if len(index) != len(rows) or len(index) != len(pairs):
        raise ValueError("Incomplete or duplicate pointer decisions")
    ordered = []
    for item, _ in pairs:
        r = index.get(item["id"])
        if not r or (r["k"], r["hop"], r["gold"]) != (k, 4, item["gold"]):
            raise ValueError("Changed pointer identities or labels")
        p.check_answer(r)
        ordered.append(r)
    return ordered


def _counts(rows):
    return dict(n=len(rows), forced=sum(r["forced"] == r["gold"] for r in rows),
                generated=sum(r["generated"] == r["gold"] for r in rows),
                margin=mean(map(p.margin, rows)), unparsed=sum(r["generated"] is None for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=PINS)
    ap.add_argument("--updates", type=Path)
    ap.add_argument("--archive", action="store_true", help="Reuse B4 frozen or D-422 decisions")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if Path("runs/aim2").resolve() not in args.out.resolve().parents:
        ap.error("Choose a separate output below runs/aim2")
    if args.archive and args.kind != "dory":
        ap.error("Only Dory has archived decisions")
    if args.updates:
        s = qwen_eval._read(args.updates.with_name("summary.json"))
        c = s["config"]
        if (s["targets"] != 64000 or c.get("task") not in ("ptc", "ptc-train-v1")
                or (args.kind == "dory" and c["passes"] != 4)):
            ap.error("Need a matched 64k PTC checkpoint")
    tok, pairs, mapping, eos = _plan(args.kind)
    adapter = digest(args.updates) if args.updates else None
    k = 4 if args.kind == "dory" else 1
    spec = dict(
        kind=args.kind, k=k, batch=BATCH, checkpoint=adapter, archive=args.archive,
        revision=SPEC["revision"] if k == 4 else qwen_fetch.REV,
        tokens=PINS[args.kind], choices=mapping, eos=eos, script=digest(__file__),
        pointers=digest(p.__file__), supplement=digest(extra.__file__),
        adapter_code=digest(Path(__file__).with_name(f"aim_{args.kind}.py")),
    )
    qwen_eval._record(args.out / "manifest.json", spec)
    path = args.out / "trials.json"
    if path.exists():
        rows = qwen_eval._read(path)
    elif args.archive:
        rows = _archive(pairs, mapping, eos, adapter)
    else:
        rows = _run(args.kind, args.updates, pairs, tok, mapping, eos)
    ordered = _order(rows, pairs, k)
    qwen_eval._record(path, ordered)
    summary = dict(**_counts(ordered), original=_counts(ordered[:50]), extra=_counts(ordered[50:]),
                   trials=digest(path), manifest=digest(args.out / "manifest.json"))
    qwen_eval._record(args.out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
