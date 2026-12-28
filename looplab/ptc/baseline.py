"""Run the fixed Sprint 03 autonomous program panel. No script execution on Metal."""

import argparse
from contextlib import closing
from pathlib import Path

from ..fetch import digest
from ..store import autonomous, build, index, panel
from . import greedy, lookups, workflows
from .protocol import EXAMPLES, LIMITS, hashes, render


def fixtures():
    for family, mod in (("knowledge", lookups), ("workflow", workflows)):
        for split, start in (("train", 420), ("heldout", 10420)):
            for renamed in (False, True):
                for template in mod.TEMPLATES[split]:
                    for seed in range(start, start + 4):
                        task = mod.generate(seed, split, template, renamed)
                        yield (
                            {
                                "family": family,
                                "split": split,
                                "template": template,
                                "seed": seed,
                                "renamed": renamed,
                            },
                            task,
                        )


def tasks(cases):
    for identity, task in fixtures():
        yield identity, task.tools, task.prompt, getattr(task, "distractors", ())
    for row in cases:
        identity = {
            "family": "store",
            "split": row["split"],
            "qid": row["qid"],
            "pid": row["pid"],
        }
        yield identity, index.TOOLS, autonomous.prompt(row["name"], row["relation"]), ()


def design(cases):
    data = list(tasks(cases))
    requests = []
    plan = []
    for shot in (0, 1):
        for k in (2, 4):
            for family in ("store", "knowledge", "workflow"):
                prompts = []
                for identity, tools, question, distractors in data:
                    if identity["family"] == family:
                        s = render(
                            tools,
                            question,
                            EXAMPLES[family] if shot else None,
                            distractors,
                        )
                        prompts.append(s)
                        requests.append((identity, k, shot, s))
                plan.append((f"{family}-{shot}", k, LIMITS[family], prompts))
    return plan, requests


def manifest(root):
    return {
        "protocol": hashes(),
        "store": digest(root / "manifest.json"),
        "baseline": digest(__file__),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("generate", "grade"))
    ap.add_argument("--model", type=Path, default=Path("../dory2/bf16"))
    ap.add_argument("--lock", type=Path, default=Path("../atlas/.metal.lock"))
    ap.add_argument("--store", type=Path, default=Path("data/store-v1"))
    ap.add_argument("--out", type=Path, default=Path("runs/ptc-baseline"))
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    build.check(a.store)
    with (
        closing(index.connect(a.store / "store.sqlite")) as db,
        closing(index.connect(a.store / "edited.sqlite")) as edited,
    ):
        cases = list(panel.examples(db, edited))
        plan, requests = design(cases)
        if a.command == "generate":
            with greedy.exclusive(a.lock):
                greedy.generate(
                    greedy.Greedy(a.model),
                    a.out,
                    plan,
                    manifest(a.store),
                    batch=a.batch,
                )
        else:
            from .baseline_scores import grade

            grade(a.out, plan, requests, cases, db, edited, manifest(a.store))


if __name__ == "__main__":
    main()
