"""Fresh set-valued owner joins, direct reasoning and a paired order replay."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise, product
from pathlib import Path
from random import Random

from . import confirm, greedy, logic_panel, protocol, sandbox
from . import logic_probe as v1
from .grading import classify

LETTERS = logic_panel.LETTERS
OUT = Path("runs/logic-v2")
BATCH = 10
CAPS = {"direct_8": 8, "direct_cot_192": 192, "logic_ptc_192": 192}


def cases():
    old = {v for r in logic_panel.cases() for e in r["dep"] + r["owner"] for v in e}
    pool = sorted({"".join(t) for t in product(logic_panel.ALPHABET, repeat=3)} - old)
    Random("A2-v2-names").shuffle(pool)
    data = []
    for family in ("reach", "join"):
        for hop in range(3, 7):
            keys = list(LETTERS * 2)
            Random(f"A2-v2/{family}/{hop}").shuffle(keys)
            for gold in keys:
                seed = 70500 + len(data)
                rng = Random(seed)
                paths = [[pool.pop() for _ in range(hop + 1)] for _ in LETTERS]
                dep = [[x, y] for path in paths for x, y in pairwise(path)]
                rng.shuffle(dep)
                pick = rng.randrange(5)
                start = paths[pick][0]
                owner = []
                if family == "reach":
                    answers = [path[-1] for path in paths]
                else:
                    # Five equal-size sets. The first h-2 teams occur in every
                    # option. The last two form adjacent pairs on a 5-cycle.
                    common = [pool.pop() for _ in range(hop - 2)]
                    ring = [pool.pop() for _ in LETTERS]
                    answers = []
                    for i, path in enumerate(paths):
                        teams = rng.sample(common, len(common)) + rng.sample(
                            [ring[i - 1], ring[i]], 2
                        )
                        owner.extend(
                            [[x, y] for x, y in zip(path[1:], teams, strict=True)]
                        )
                        answers.append(rng.sample(teams, hop))
                    rng.shuffle(owner)
                answer = answers.pop(pick)
                rng.shuffle(answers)
                options = {k: answer if k == gold else answers.pop() for k in LETTERS}
                if owner:
                    question = "\n".join(
                        [
                            f"Starting at {start}, follow all {hop} dependency edges. Which set contains exactly the owners of ALL reached packages, including intermediate packages? Ignore order.",
                            "Dependencies (package → dependency)",
                            *logic_panel._rows(dep),
                            "Ownership (package → team)",
                            *logic_panel._rows(owner),
                            "  ".join(
                                f"{k}. {{{', '.join(v)}}}" for k, v in options.items()
                            ),
                        ]
                    )
                else:
                    question = logic_panel._question(start, hop, dep, owner, options)
                data.append(
                    {
                        "id": f"{family}-h{hop}-{seed}",
                        "seed": seed,
                        "family": family,
                        "hop": hop,
                        "dep": dep,
                        "owner": owner,
                        "options": options,
                        "gold": gold,
                        "start": start,
                        "question": question,
                    }
                )
    return data


def prompt(row, mode):
    demo = "One edge Birch→Ford. Starting at Birch, which package is reached? A. Bay  B. Ford"
    if mode == "direct_8":
        policy = (
            "Answer with only the correct letter A–E. Do not explain or show reasoning."
        )
        sample = "B"
    elif mode == "direct_cot_192":
        policy = (
            "Work through the question step by step. Keep reasoning brief. "
            "End with a separate line containing only the correct letter A–E."
        )
        sample = "Birch leads to Ford, which matches B.\nB"
    elif mode == "logic_ptc_192":
        policy = v1.INSTRUCTIONS.replace(
            "to names.",
            "to package names for package questions, or arrays of team names for owner-set questions. Results are unordered. Match sets exactly.",
        )
        sample = v1.SAMPLE.replace("Oak", "Birch")
    else:
        raise ValueError(mode)
    return (
        f"<|im_start|>system\n{policy}\nExample: {demo}\nResponse:\n{sample}<|im_end|>\n"
        f"<|im_start|>user\n{row['question']}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


class World(v1.Graph):
    """Reverse both query types. Preserve the same grounding rule as the original panel."""

    def call(self, name, args):
        result = super().call(name, args)
        if self.reverse and name == "__graph_run_rules":
            return result[::-1]
        return result


def evaluate(row, mode, generation, *, reverse=False):
    if mode == "direct_8":
        return v1.direct(row, generation)
    if generation["stop"] == "cap":
        return "runtime_or_budget", {"ok": False, "events": []}
    if mode == "direct_cot_192":
        raw = generation["text"].strip()
        line = raw.splitlines()[-1].strip() if raw else ""
        return v1.direct(row, {"text": line, "stop": "eos"})
    if mode != "logic_ptc_192":
        raise ValueError(mode)
    code = protocol.extract(generation["text"])
    if not code:
        return "extract_or_syntax", {"ok": False, "events": []}
    full = (
        v1.NAMESPACE
        + "const choices = "
        + sandbox.compact(row["options"])
        + ";\n"
        + code
    )
    world = World(row, reverse=reverse)
    trial = sandbox.trial(world, full, seed=421, split="heldout")
    bucket = (
        "runtime_or_budget"
        if world.exhausted
        else classify({**trial, "code": full}, family="logic")
    )
    return bucket, trial


def reference(row):
    if not row["owner"]:
        return v1.reference(row)
    start = sandbox.compact(row["start"])
    return (
        f'const teams = await logic.run_rules({{start:{start},relation:"owner"}});\n'
        "for (const k of Object.keys(choices)) {\n"
        "  if (choices[k].length === teams.length && choices[k].every(t => teams.includes(t))) return k;\n"
        "}\nreturn null;"
    )


def verify_world(row):
    # Walk the chain directly, independent of the fixpoint engine.
    dep = dict(row["dep"])
    path = [row["start"]]
    while path[-1] in dep:
        if len(path) > row["hop"]:
            raise ValueError("Chain too long")
        path.append(dep[path[-1]])
    if len(path) != row["hop"] + 1 or len(dep) != 5 * row["hop"]:
        raise ValueError("Malformed forest")
    if row["family"] == "reach":
        if logic_panel.oracle(row) != row["gold"]:
            raise ValueError("Wrong endpoint")
        return 0
    teams = dict(row["owner"])
    options = {k: set(v) for k, v in row["options"].items()}
    expected = {teams[x] for x in path[1:]}
    if (
        len(teams) != len(dep)
        or set(teams) != set(dep.values())
        or len({frozenset(v) for v in options.values()}) != 5
        or any(len(v) != row["hop"] for v in options.values())
        or expected != options[row["gold"]]
    ):
        raise ValueError("Malformed owner set")
    # Even an oracle choosing the most favorable off-root start loses an owner.
    engine = v1.database(row)
    for x in path[1:]:
        if not set(engine.run_rules(x, "owner")) < expected:
            raise ValueError("A suffix can answer the full join")
    return len(path) - 1


def check_case(row):
    suffixes = verify_world(row)
    for reverse in (False, True):
        for code, wanted in [(reference(row), True), ("return null;", False)]:
            bucket, trial = evaluate(
                row, "logic_ptc_192", {"text": code, "stop": "eos"}, reverse=reverse
            )
            if (bucket == "pass") != wanted or not trial["ok"]:
                raise ValueError("Broken positive or null control")
    return suffixes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "run", "grade"))
    args = ap.parse_args()
    data = cases()
    plan = [
        (mode, 4, cap, [prompt(r, mode) for r in data]) for mode, cap in CAPS.items()
    ]
    config = {
        "panel": greedy.fingerprint(data),
        "batch": BATCH,
        "protocol": v1.contract(),
    }
    freeze = args.action == "freeze"
    stamp = confirm.seal(OUT, [__file__], plan, config, freeze=freeze)
    check = OUT / "controls.json"
    if freeze:
        with ThreadPoolExecutor(max_workers=4) as workers:
            count = sum(workers.map(check_case, data))
        controls = {**stamp, "suffixes": count, "references": 2 * len(data), "null": 0}
        print(controls)
        check.write_text(sandbox.compact(controls) + "\n")
    if json.loads(check.read_text()) != {
        **stamp,
        "suffixes": 180,
        "references": 160,
        "null": 0,
    }:
        raise ValueError("Missing or mismatched controls")
    results = confirm.dispatch(args.action, OUT, plan, stamp, BATCH)
    if results is not None:
        from .logic_v2_scores import grade

        grade(data, plan, results, OUT)


if __name__ == "__main__":
    main()
