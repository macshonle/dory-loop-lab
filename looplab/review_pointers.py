"""Supplementary K4 four-hop retention. Never write into the original panel."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean

from . import pointers as p
from .fetch import DEFAULT, SPEC, digest, verify

SEED = 202612073
ORIGINAL = "40872df7f38a53287706d63951467107b606a75ce290c941abd0b9ab8b083dae"
EXTRA = "ac6abb00ada6de347366fd4e8da926963090fddfab24a4232a7248214cfae10c"
FROZEN = "96394b4150bbda43d48f36313a3f7ad3f6f64c775ecda9914282ba18362c2e4e"
ROOT, ARM = Path("runs/b08"), "D-64000-422"
OUT = ROOT / "pointer-extra"


def _draw(seed, prefix):
    """Consume the preceding two- and three-hop draws as in pointers.items."""
    rng = Random(seed)
    for h in (2, 3, 4):
        pools = [p.COMPACT[j:j + 20] for j in range(0, 20 * (h + 1), 20)]
        words = [p.balanced(rng, pool) for pool in pools]
        positions = [p.balanced(rng, range(20)) for _ in range(h)]
        for i, gold in enumerate(p.balanced(rng, p.LABELS)):
            r = p.problem(rng, pools, [w[i] for w in words], [x[i] for x in positions], gold)
            if h == 4:
                yield dict(r, id=f"rows20-h4-s{seed}-{i:03d}", prompt=prefix + p.turn(r))


def supplement():
    prior = [r for r in p.items() if r["hop"] == 4]
    prefix = prior[0]["prompt"].removesuffix(p.turn(prior[0]))
    extra = list(_draw(SEED, prefix))
    both = prior + extra
    if (any(r["prompt"] != prefix + p.turn(r) for r in both)
            or any(len({r[k] for r in both}) != 100 for k in ("prompt", "id"))
            or len({tuple(r["chain"]) for r in both}) != 100):
        raise ValueError("Duplicate four-hop problem or changed demonstrations")
    for batch in (prior, extra):
        if Counter(r["gold"] for r in batch) != dict.fromkeys(p.LABELS, 10):
            raise ValueError("Unbalanced choices")
        for i in range(5):
            counts = Counter(r["chain"][i] for r in batch)
            if i < 4:
                slots = Counter(r["tables"][i].index(tuple(r["chain"][i:i + 2])) for r in batch)
                if sorted(slots.values()) != [2] * 10 + [3] * 10:
                    raise ValueError("Unbalanced row positions")
            if sorted(counts.values()) != [2] * 10 + [3] * 10:
                raise ValueError("Unbalanced chain words")
    return extra


def _pin_prompts(pairs, expected):
    payload = [(r["id"], ids, r["gold"]) for r, ids in pairs]
    if hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest() != expected:
        raise ValueError("Pointer tokens, order, identities or gold labels changed")


def _new(pairs, tok, spec, path):
    """Only the 50 new questions. Use the official unpadded, full-prefix runner."""
    groups = defaultdict(list)
    for r, ids in pairs:
        groups[len(ids)].append((r, ids))
    eos = tuple(spec["eos"])
    run = p.torch_runner(DEFAULT, "cuda", path, eos=eos, fused=True)
    for _, group in sorted(groups.items()):
        for start in range(0, len(group), spec["batch"]):
            batch = group[start:start + spec["batch"]]
            logits, outputs = run(4, [ids for _, ids in batch])
            for (r, _), scores, tokens in zip(batch, logits, outputs, strict=True):
                capped = len(tokens) == 4 and tokens[-1] not in eos
                if tokens and tokens[-1] in eos:
                    tokens = tokens[:-1]
                text = tok.decode(tokens, skip_special_tokens=False)
                letter, reason = p.parse(text, capped)
                forced, values = p.forced(scores, spec["choices"], with_scores=True)
                yield dict(id=r["id"], hop=4, k=4, gold=r["gold"], forced=forced,
                           scores=values, generated=letter, outcome=reason, capped=capped,
                           refused=reason == "explicit", explicit=reason == "explicit", text=text)


def _paired(frozen, fit):
    ids = sorted(frozen)
    if frozen.keys() != fit.keys() or any(frozen[i]["gold"] != fit[i]["gold"] for i in ids):
        raise ValueError("Unpaired four-hop decisions")

    def scores(rows):
        return dict(forced=sum(r["forced"] == r["gold"] for r in rows.values()),
                    generated=sum(r["generated"] == r["gold"] for r in rows.values()),
                    margin=mean(map(p.margin, rows.values())))

    return dict(n=len(ids), frozen=scores(frozen), adapted=scores(fit),
                flips=p.flips(frozen, fit),
                margin_delta=p.paired_deltas([p.margin(fit[i]) - p.margin(frozen[i]) for i in ids]))


def main():
    from tokenizers import Tokenizer
    from .paper_confirm import _pin
    from .ptc_panels import _bytes
    from .review_d422 import _fit

    verify(DEFAULT)
    tok = Tokenizer.from_file(str(DEFAULT / "tokenizer.json"))
    original, mapping = p.encode(tok)
    extra = [(r, tok.encode(r["prompt"], add_special_tokens=False).ids) for r in supplement()]
    _pin_prompts(original, ORIGINAL)
    _pin_prompts(extra, EXTRA)
    for r, ids in extra:
        text = r["prompt"] + " " + r["gold"]
        suffix = tok.encode(" " + r["gold"], add_special_tokens=False).ids
        if tok.encode(text, add_special_tokens=False).ids != ids + suffix:
            raise ValueError("Changed answer boundary")
    fit = ROOT / "fits" / ARM
    _fit(fit)
    paths = {"frozen": Path("runs/ptc04/gate/frozen/k4.json"), ARM: ROOT / "gate" / ARM / "k4.json"}
    if digest(paths["frozen"]) != FROZEN:
        raise ValueError("Changed original frozen K4 decisions")
    specs, old, new = {}, {}, {}
    for name, src in paths.items():
        spec = dict(
            checkpoint=SPEC["revision"], prompts=ORIGINAL, script=digest(p.__file__),
            backend="cuda", batch=5, choices=mapping, eos=list(p.eos_ids(tok)),
            updates=None if name == "frozen" else digest(fit / "last.pt"), gdp_cuda=p._fused_spec(),
        )
        old[name] = p.index_rows(p.saved_part(src, spec, original, 4), [4])[4, 4]
        specs[name] = dict(spec, prompts=EXTRA, seed=SEED, supplement=digest(__file__),
                           original_file=digest(src))
    _pin(OUT / "manifest.json", _bytes(specs))
    for name, spec in specs.items():
        dest = OUT / f"{name}.json"
        if not dest.exists():
            update = None if name == "frozen" else fit / "last.pt"
            _pin(dest, _bytes(dict(spec=spec, rows=list(_new(extra, tok, spec, update)))))
        rows = p.saved_part(dest, spec, extra, 4)
        if len(rows) != 50:
            raise ValueError("Incomplete supplemental panel")
        new[name] = {r["id"]: r for r in rows}
    report = dict(
        original=_paired(old["frozen"], old[ARM]),
        extra=_paired(new["frozen"], new[ARM]),
        augmented=_paired(old["frozen"] | new["frozen"], old[ARM] | new[ARM]),
        files={name: digest(OUT / f"{name}.json") for name in specs},
    )
    _pin(OUT / "summary.json", _bytes(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
