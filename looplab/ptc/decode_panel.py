"""Frozen A4 sensitivity check. Six K4 responses per item, one program per trial."""

import argparse
import json
import time
from contextlib import closing
from pathlib import Path
from random import Random

from ..fetch import digest
from ..store import build, index, panel
from . import baseline, confirm, greedy, logic_v2, protocol
from .logic_probe import contract

ROOT = Path("runs/decode-audit-v1")
STORE = Path("data/store-v1")
SEED = 50421
THINK_CAP = 2048
BATCH = 10
MODES = ("greedy", "thinking", "sample1", "sample2", "sample3", "sample4")
FAMILIES = ("store", "counterfactual", "workflow", "logic")
END = "<|im_end|>\n<|im_start|>assistant\n<think></think>"


def thinking(text):
    """Dory tokenizer's enable_thinking=True, medium_effort=True generation tail."""
    if not text.endswith(END):
        raise ValueError("Unexpected chat prompt")
    return (
        text[: -len(END)]
        + "\n\n{reasoning effort: efficient}"
        + END.removesuffix("</think>")
        + "\n"
    )


def select(cases):
    """Deterministic matching uses only identities and public input, never prior outcomes."""
    rng = Random(SEED)
    tasks = list(baseline.tasks(cases))

    def make(task, family):
        ident, tools, question, distractors = task
        src = ident["family"]
        text = protocol.render(tools, question, protocol.EXAMPLES[src], distractors)
        return {
            "id": greedy.fingerprint(ident),
            "family": family,
            "identity": ident,
            "cluster": src
            + "/"
            + (ident["pid"] if src == "store" else ident["template"]),
            "prompt": text,
            "cap": protocol.LIMITS[src],
        }

    selected = []
    for split, n in (("popqa_tail", 5), ("post_cutoff", 5), ("counterfactual", 10)):
        pool = [
            t for t in tasks if t[0]["family"] == "store" and t[0]["split"] == split
        ]
        selected.extend(
            make(t, "store" if n == 5 else split) for t in rng.sample(pool, n)
        )

    # One timeout outcome per public workflow. Cross both schemas with both
    # templates in each split, then add one unused case per split.
    for split in ("train", "heldout"):
        rows = [
            make(t, "workflow")
            for t in tasks
            if t[0]["family"] == "workflow" and t[0]["split"] == split
        ]
        groups = {}
        for r in rows:
            groups.setdefault(r["prompt"], []).append(r)
        if len(groups) != 8 or any(len(g) != 2 for g in groups.values()):
            raise ValueError("Expected matched timeout pairs")
        chosen = []
        for template in sorted({r["identity"]["template"] for r in rows}):
            for renamed in (False, True):
                candidates = [
                    p
                    for p, g in groups.items()
                    if g[0]["identity"]["template"] == template
                    and g[0]["identity"]["renamed"] == renamed
                ]
                chosen.append(rng.choice(candidates))
        chosen.append(
            rng.choice(
                [
                    p
                    for p in groups
                    if p not in chosen
                    and groups[p][0]["identity"]["renamed"] == (split == "heldout")
                ]
            )
        )
        for i, p in enumerate(chosen):
            parity = (i + int(split == "heldout")) % 2
            selected.append(
                next(r for r in groups[p] if r["identity"]["seed"] % 2 == parity)
            )

    graphs = logic_v2.cases()
    for hop, n in [(3, 3), (4, 2), (5, 2), (6, 3)]:
        pool = [g for g in graphs if g["family"] == "join" and g["hop"] == hop]
        for g in rng.sample(pool, n):
            selected.append(
                {
                    "id": g["id"],
                    "family": "logic",
                    "cluster": "logic/join",
                    "identity": g,
                    "prompt": logic_v2.prompt(g, "logic_ptc_192"),
                    "cap": 192,
                }
            )
    if (
        len({r["prompt"] for r in selected}) != 40
        or len({r["id"] for r in selected}) != 40
    ):
        raise ValueError("Expected 40 distinct public inputs")
    return selected


def plans(items):
    result = {}
    for mode in MODES:
        plan = []
        for family in FAMILIES:
            rows = [r for r in items if r["family"] == family]
            caps = {r["cap"] for r in rows}
            if len(rows) != 10 or len(caps) != 1:
                raise ValueError("Invalid stratum")
            texts = [
                thinking(r["prompt"]) if mode == "thinking" else r["prompt"]
                for r in rows
            ]
            plan.append(
                (family, 4, THINK_CAP if mode == "thinking" else caps.pop(), texts)
            )
        result[mode] = plan
    return result


def finish(row):
    """Discard the private span. Only a unique closed boundary exposes a program."""
    text = row["text"]
    closed = text.count("</think>") == 1 and "<think>" not in text
    final = text.partition("</think>")[2] if closed else ""
    return {k: v for k, v in row.items() if k not in ("tokens", "text")} | {
        "closed": closed,
        "text": final,
    }


class Decoder(greedy.Greedy):
    mode = "greedy"

    def decode(self, k, seq, limit):
        if k != 4 or len(seq) != BATCH:
            raise ValueError("Wrong depth or batch")
        if self.mode in ("greedy", "thinking"):
            rows, timing = super().decode(k, seq, limit)
            return (
                [finish(r) for r in rows] if self.mode == "thinking" else rows
            ), timing

        import mlx.core as mx
        from mlx_lm.sample_utils import apply_top_p

        # Re-seed every batch using its content and draw. Resumes have no
        # dependency on the number of tokens in earlier batches.
        seed = int(greedy.fingerprint([SEED, self.mode, seq])[:8], 16)
        mx.random.seed(seed)
        start = time.perf_counter()
        z, cache, shared = self.prefill(k, seq)
        pref = time.perf_counter() - start
        tokens = [[] for _ in seq]
        ended = {}
        for step in range(limit):
            scaled = z.astype(mx.float32) / 0.6
            logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
            ids = mx.random.categorical(apply_top_p(logp, 0.95), axis=-1)
            for i, v in enumerate(ids.tolist()):
                if i in ended:
                    continue
                if v in self.eos:
                    ended[i] = step + 1
                else:
                    tokens[i].append(v)
            if len(ended) == len(seq) or step + 1 == limit:
                break
            z = self.head(self.net(ids[:, None], cache=cache)[:, -1])
        wall = time.perf_counter() - start
        return [
            {
                "text": self.tok.decode(ids, skip_special_tokens=False),
                "tokens": ids,
                "stop": "eos" if i in ended else "cap",
                "emitted": ended.get(i, limit),
            }
            for i, ids in enumerate(tokens)
        ], {
            "shared_prefix": shared,
            "wall_s": wall,
            "prefill_s": pref,
            "steps": step + 1,
            "seed": seed,
            "peak_bytes": mx.get_peak_memory(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "grade"))
    args = parser.parse_args()
    build.check(STORE)
    with (
        closing(index.connect(STORE / "store.sqlite")) as db,
        closing(index.connect(STORE / "edited.sqlite")) as edited,
    ):
        cases = list(panel.examples(db, edited))
        items = select(cases)
        plan = plans(items)
        settings = {
            "batch": BATCH,
            "seed": SEED,
            "temperature": 0.6,
            "top_p": 0.95,
            "items": greedy.fingerprint(items),
            "store": digest(STORE / "manifest.json"),
            "template": digest(confirm.MODEL / "chat_template.jinja"),
            "protocol": protocol.hashes(),
            "logic": contract(),
        }
        stamp = confirm.seal(
            ROOT,
            [__file__, baseline.__file__, logic_v2.__file__],
            plan,
            settings,
            freeze=args.action == "freeze",
        )
        if args.action == "freeze":
            print(stamp)
        elif args.action == "run":
            with greedy.exclusive(confirm.LOCK):
                engine = Decoder(confirm.MODEL)
                for mode in MODES:
                    engine.mode = mode
                    print(mode, flush=True)
                    greedy.generate(
                        engine,
                        ROOT / mode,
                        plan[mode],
                        {**stamp, "mode": mode},
                        batch=BATCH,
                    )
        else:
            from .decode_scores import grade

            results = {}
            for mode in MODES:
                folder = ROOT / mode
                if json.loads((folder / "manifest.json").read_text())["mode"] != mode:
                    raise ValueError("Wrong mode")
                results[mode] = confirm.dispatch(
                    "grade", folder, plan[mode], stamp, BATCH
                )
            grade(items, results, cases, db, edited)


if __name__ == "__main__":
    main()
