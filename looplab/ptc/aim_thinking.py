"""Aim 1 A4. One K4 sampled thinking draw, exact Sprint 07 prompt and grader."""

import argparse
import json
import time
from collections import Counter
from contextlib import closing, contextmanager
from importlib.metadata import version
from pathlib import Path

from ..fetch import SPEC, digest
from ..store import build, index, panel
from . import (
    confirm,
    decode_panel,
    decode_scores,
    decode_stats,
    external,
    external_logic,
    greedy,
    lifted,
    lifted_audit,
    lifted_grade,
)
from .sandbox import compact

ROOT = Path("runs/aim1-audit/a4")
SOURCE = Path("../dory-loop-lab")
ARCHIVE = SOURCE / "runs/lifted-caps-v1"
STORE = SOURCE / "data/store-v1"
SPRINT = "f5a8061a45e558d4918ab3261eab1cebcee7d0b811d176a39085fec05d2d850b"
TRIALS = {
    "K4": "8764b8e5f2a57031852505e6ba9b527b344fa9e809205dbda4e7f3a377293f72",
    "Qwen": "be7798673669af110a8605530fb2c1c6ddb0214c62f386adcf4ac947d792883e",
}
CAP = lifted_grade.THINK_LIMIT
TEMP, TOP_P = 1.0, 0.95
PEAK_LIMIT = 11 * 2**30
EFFORT = "{reasoning effort: efficient}"
GENERAL = "6be978d0e11a71dbe120e050962ca551372c1f8208568c6e41c577deb83c396a"


def baseline(model):
    """Read only archived dual-replay flags. Never load the external model."""
    folder = ARCHIVE / "a4" / model
    if digest(folder / "trials.jsonl") != TRIALS[model]:
        raise ValueError("Archived trials changed")
    rows = lifted_audit.read(folder)
    for r in rows:
        decode_stats._validate(r)
    return {r["id"]: r for r in rows}


@contextmanager
def fixtures():
    build.check(STORE)
    with (
        closing(index.connect(STORE / "store.sqlite")) as db,
        closing(index.connect(STORE / "edited.sqlite")) as edited,
    ):
        cases = list(panel.examples(db, edited))
        items = decode_panel.select(cases)
        yield items, {(r["qid"], r["pid"]): r for r in cases}, db, edited


def contract(items, write=False):
    """Recreate all K4 A4 batches to check the old seal before isolating thinking."""
    old = external.pinned(ARCHIVE / "freeze.json", SPRINT)
    for name, pin in old["sources"].items():
        if digest(Path(__file__).with_name(name)) != pin:
            raise ValueError(f"Sprint 07 source changed: {name}")
    plans = decode_panel.plans(items)
    plan = {
        "a4": [
            (mode, 4, decode_panel.THINK_CAP if mode == "thinking" else cap, strings)
            for mode in decode_panel.MODES
            for _, _, cap, strings in plans["greedy"]
        ]
    }
    requests = list(lifted.requests(plan, "a4", "K4"))
    prompts = [decode_panel.thinking(r["prompt"]) for r in items]
    # groups() may sort for batching, so verify message sets independently of order.
    native = [
        p
        for arm, cap, _, texts in requests
        if arm == "thinking" and cap == CAP
        for p in texts
    ]
    if (
        greedy.fingerprint(plans) != external_logic.DECODE_PLAN
        or greedy.fingerprint(requests) != old["rendered"]["a4"]["K4"]["plan"]
        or len(set(prompts)) != 40
        or sorted(native) != sorted(prompts)
        or not all(p.count(EFFORT) == 1 for p in prompts)
        or old["dory"] != SPEC["revision"]
        or old["versions"] != lifted.VERSIONS
        or old["seed"] != decode_panel.SEED
    ):
        raise ValueError("A4 plan drift")
    expected = {r["id"]: (r["family"], r["cluster"]) for r in items}
    for model in TRIALS:
        if {
            k: (r["family"], r["cluster"]) for k, r in baseline(model).items()
        } != expected:
            raise ValueError("A4 task mismatch")
    cfg = confirm.MODEL / "generation_config.json"
    conf = json.loads(cfg.read_text())
    if (
        not conf["do_sample"]
        or (conf["temperature"], conf["top_p"]) != (TEMP, TOP_P)
        or digest(cfg)
        != "a6bd505cb66d4a5a24150c04d73123c6782e2dcde32288a1f306acdab23ff196"
    ):
        raise ValueError("Unexpected Dory sampling preset")
    settings = {
        "lifted": SPRINT,
        "archive": TRIALS,
        "items": greedy.fingerprint(items),
        "plan": greedy.fingerprint(prompts),
        "driver": digest(__file__),
        "model": old["dory"],
        "versions": old["versions"],
        "seed": decode_panel.SEED,
        "temperature": TEMP,
        "top_p": TOP_P,
        "preset": digest(cfg),
        "marker": EFFORT,
        "cap": CAP,
        "passes": 4,
        "batch": 1,
        "peak_limit": PEAK_LIMIT,
        "store": digest(STORE / "manifest.json"),
    }
    file = ROOT / "freeze.json"
    if write:
        ROOT.mkdir(parents=True, exist_ok=True)
        external.write_once(file, settings)
    if file.read_text() != compact(settings) + "\n":
        raise ValueError("Sampled A4 seal mismatch")
    return digest(file)


def draw_seed(ids):
    """Same content-addressed seed scheme as Sprint 07, applied to one prompt."""
    return int(greedy.fingerprint([decode_panel.SEED, "thinking", [ids]])[:8], 16)


def guard(peak):
    if peak >= PEAK_LIMIT:
        raise MemoryError("Reached A4 MLX allocation limit")


def draw(net, prompt):
    import mlx.core as mx
    from mlx_lm.sample_utils import apply_top_p

    seq = net.encode(prompt)
    seed = draw_seed(seq)
    mx.random.seed(seed)
    mx.clear_cache()
    mx.reset_peak_memory()
    start = time.perf_counter()
    z, cache, _ = net.prefill(4, [seq])
    pref = time.perf_counter() - start
    guard(mx.get_peak_memory())
    tokens = []
    stop = "cap"
    for step in range(CAP):
        scaled = z.astype(mx.float32) / TEMP
        lp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
        ids = mx.random.categorical(apply_top_p(lp, TOP_P), axis=-1)
        token = ids.item()
        guard(mx.get_peak_memory())
        if token in net.eos:
            stop = "eos"
            break
        tokens.append(token)
        if step + 1 < CAP:
            z = net.head(net.net(ids[:, None], cache=cache)[:, -1])
    wall = time.perf_counter() - start
    # Store no private span, including on missing or ambiguous closures.
    return decode_panel.finish(
        {
            "text": net.tok.decode(tokens, skip_special_tokens=False),
            "seed": seed,
            "n_in": len(seq),
            "emitted": step + 1,
            "stop": stop,
            "prefill_s": pref,
            "wall_s": wall,
            "peak_bytes": mx.get_peak_memory(),
        }
    )


def journal(items, stamp, net=None):
    """Each row commits separately. Validate every saved row on resume or replay."""
    outputs = {}
    pins = []
    for i, item in enumerate(items, 1):
        key = item["id"]
        if key in outputs:
            raise ValueError("Duplicate item")
        prompt = decode_panel.thinking(item["prompt"])
        request = greedy.fingerprint([stamp, key, prompt])
        file = ROOT / f"item-{i:02}.json"
        if net is not None and not file.exists():
            gen = draw(net, prompt)
            raw = {"request": request, "id": key, "generation": gen}
            external.write_once(file, {**raw, "hash": greedy.fingerprint(raw)})
            print(
                f"A4 {i}/{len(items)}",
                item["family"],
                gen["emitted"],
                gen["stop"],
                round(gen["wall_s"], 2),
                "s",
                round(gen["peak_bytes"] / 2**30, 3),
                "GiB",
                flush=True,
            )
        data = json.loads(file.read_text())
        pin = data.pop("hash")
        gen = data["generation"]
        if (
            pin != greedy.fingerprint(data)
            or data["request"] != request
            or data["id"] != key
            or "tokens" in gen
            or not 0 < gen["peak_bytes"] < PEAK_LIMIT
        ):
            raise ValueError("Invalid A4 receipt")
        lifted_grade._check({("thinking", prompt): gen}, [("thinking", prompt)], 1)
        outputs[key] = gen
        pins.append(digest(file))
    done = {"manifest": stamp, "checks": pins, "n": len(outputs)}
    path = ROOT / "done.json"
    if net is not None:
        external.write_once(path, done)
    if json.loads(path.read_text()) != done:
        raise ValueError("Incomplete A4 journal")
    return outputs


def grade(items, cases, db, edited, outputs, replay):
    rows = []
    for r in items:
        score = decode_scores.evaluate(r, outputs[r["id"]], cases, db, edited)
        if score["passed"] and (not score["closed"] or score["stop"] != "eos"):
            raise ValueError("Invalid thinking pass")
        rows.append(
            {
                "id": r["id"],
                "family": r["family"],
                "cluster": r["cluster"],
                "sampled": score,
            }
        )
    if sum(len(r["sampled"]["attempts"]) for r in rows) != 60:
        raise ValueError("Expected 60 world checks")
    return lifted_audit.record(ROOT, rows, replay)


def observations():
    """Read checked greedy and sampled flags in the original input order."""
    with fixtures() as (items, *_):
        gens = journal(items, contract(items))
    k4, qwen = baseline("K4"), baseline("Qwen")
    rows = []
    for item, r in zip(items, lifted_audit.read(ROOT), strict=True):
        key = r["id"]
        if any(r[k] != item[k] for k in ("id", "family", "cluster")):
            raise ValueError("Evaluation identities changed")
        gen = gens[key]
        rows.append(
            {
                **{k: r[k] for k in ("id", "family", "cluster")},
                "template": "catalog"
                if r["family"] in ("store", "counterfactual")
                else r["cluster"],
                "sampled": r["sampled"]["passed"],
                "k4_thinking": k4[key]["thinking"]["passed"],
                "k4_pass4": any(s["passed"] for s in k4[key]["samples"]),
                "qwen_greedy_thinking": qwen[key]["thinking"]["passed"],
                **{
                    k: gen[k]
                    for k in (
                        "n_in",
                        "emitted",
                        "closed",
                        "stop",
                        "wall_s",
                        "peak_bytes",
                    )
                },
            }
        )
    return rows


def export_flags(general):
    """Read the Razer general replay pair. Transfer only the ten join flags per cap."""
    files = [general / f"replay-{i}.json" for i in (1, 2)]
    if any(digest(f) != GENERAL for f in files):
        raise ValueError("Requires 81ca968 general preset replays")
    joins = [r for r in json.loads(files[0].read_bytes()) if r["family"] == "logic"]
    return {
        str(cap): [r["virtual"][str(cap)]["passed"] for r in joins]
        for cap in (8192, 32768)
    }


def qwen_pairs(rows, limit, flags=None):
    """All feasible Dory-only / Qwen-only outcomes from 81ca968 QWEN-THINKING-A4.

    All Qwen hits are joins. Of the nine joins passed by K4 greedy thinking,
    Qwen passed four at 8k and five at 32k. It passed K4's lone miss only
    at 32k. Template signs are exact since every join shares one template.
    """
    inside, outside = {8192: (4, 0), 32768: (5, 1)}[limit]
    count = inside + outside
    joins = [r for r in rows if r["family"] == "logic"]
    if (
        Counter(r["family"] for r in rows) != dict.fromkeys(decode_panel.FAMILIES, 10)
        or len({r["id"] for r in rows}) != 40
        or sum(r["k4_thinking"] for r in joins) != 9
        or {r["template"] for r in joins} != {"logic/join"}
    ):
        raise ValueError("Wrong pairing panel")
    solved = sum(r["sampled"] for r in rows)
    k = sum(r["sampled"] for r in joins if r["k4_thinking"])
    fixed = outside * sum(r["sampled"] for r in joins if not r["k4_thinking"])
    lo, hi = max(0, k + inside - 9) + fixed, min(k, inside) + fixed
    if flags is not None:
        # Razer replay rows and observations() both use decode_panel.select order.
        if len(flags) != 10 or any(type(x) is not bool for x in flags):
            raise ValueError("Expected ten ordered Boolean join flags")
        if (
            sum(flags) != count
            or sum(x and r["k4_thinking"] for x, r in zip(flags, joins, strict=True))
            != inside
        ):
            raise ValueError("Flags disagree with Razer totals or pairing")
        lo = hi = sum(x and r["sampled"] for x, r in zip(flags, joins, strict=True))
    items = []
    for overlap in range(lo, hi + 1):
        w, l = solved - overlap, count - overlap
        items.append((w, l, confirm.exact(w, l)))
    # Only the total Qwen wins per group matter for a grouped sign test.
    delta = Counter()
    for r in rows:
        delta[r["template"]] += int(r["sampled"])
    delta["logic/join"] -= count
    w = sum(d > 0 for d in delta.values())
    l = sum(d < 0 for d in delta.values())
    return {
        "items": items,
        "grouped": (w, l, confirm.exact(w, l)),
        "n_group": len(delta),
        "count": count,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action", choices=("freeze", "run", "grade", "pairs", "export-flags")
    )
    ap.add_argument("--replay", type=int, choices=(1, 2), default=1)
    ap.add_argument("--flags", type=Path)
    ap.add_argument(
        "--general", type=Path, default=Path("runs/qwen-thinking-a4/general")
    )
    args = ap.parse_args()
    if args.action == "export-flags":
        print(compact(export_flags(args.general)))
        return
    if args.action == "pairs":
        rows = observations()
        flags = json.loads(args.flags.read_bytes()) if args.flags else {}
        if args.flags and (
            set(flags) != {"8192", "32768"}
            or any(
                a and not b for a, b in zip(flags["8192"], flags["32768"], strict=True)
            )
        ):
            raise ValueError("Expected nested 8192 and 32768 flags")
        print(
            compact(
                {str(c): qwen_pairs(rows, c, flags.get(str(c))) for c in (8192, 32768)}
            )
        )
        return
    with fixtures() as fx:
        items = fx[0]
        stamp = contract(items, args.action == "freeze")
        print("A4 seal", stamp, flush=True)
        if args.action == "run":
            if any(version(k) != v for k, v in lifted.VERSIONS.items()):
                raise ValueError("Unexpected MLX stack")
            with greedy.exclusive(confirm.LOCK):
                import mlx.core as mx

                mx.set_memory_limit(PEAK_LIMIT)
                net = greedy.Greedy(confirm.MODEL)
                if net.net.model.embed_tokens.weight.dtype != mx.bfloat16:
                    raise ValueError("Only Dory BF16 is supported")
                guard(mx.get_peak_memory())
                mx.set_cache_limit(128 * 1024**2)
                journal(items, stamp, net)
                print("A4 complete", flush=True)
        elif args.action == "grade":
            print(grade(*fx, journal(items, stamp), args.replay))


if __name__ == "__main__":
    main()
