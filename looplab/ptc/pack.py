"""CPU-only, execution-verified Dory program targets with independent train and validation worlds."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from itertools import count
from pathlib import Path

from ..fetch import SPEC, digest
from . import logic_probe as logic
from . import pack_masks, pack_pages, pack_tasks, sandbox, traces
from .pack_audit import Exclusions

STORE_MANIFEST = "8f14c85e7ad0f7e1ffb263252efac8828013d9bf31d71563309a5b2b2591f195"
TOKENIZER = SPEC["files"]["tokenizer.json"]["sha256"]
BUDGET = {"train": 64000, "valid": 7000}
LOOKUPS = ("entity", "docs", "cwe")
GRAPH = ("reach", "join")
PAGES = ("planner", "pipeline", "partial")
FAMILIES = (*LOOKUPS, "workflow", *GRAPH, *PAGES)
SCHEMA = "ptc-train-v1"
NOTICE = """
## PTC training pack

Derived lookup exercises select, shorten and group Python documentation and
CWE entries with distractors, and query selected Wikidata facts. Questions,
aliases, scripts and VM receipts are generated locally. See the source notices
above for attribution, terms and disclaimers.
"""


def fingerprint(value):
    return hashlib.sha256(sandbox.compact(value).encode()).hexdigest()


def schedule(split):
    """Each mixed round contains 11 rows. Stop after the first complete row over budget."""
    base = {"train": 200000, "valid": 500000}[split]
    counts = Counter()
    for cycle in count():
        entries = list(enumerate((*FAMILIES, *GRAPH)))
        for _, family in sorted(
            entries, key=lambda p: fingerprint([SCHEMA, split, cycle, *p])
        ):
            index = counts[family]
            seed = base + FAMILIES.index(family) * 10000 + 5 * index
            counts[family] += 1
            yield {
                "split": split,
                "family": family,
                "template": family,
                "index": index,
                "seed": seed,
            }


def graph_program(family, index, seed, split):
    row = pack_tasks.graph(family, index, seed)
    prefix = [
        (
            "prompt",
            f"<|im_start|>system\n{logic.INSTRUCTIONS}<|im_end|>\n<|im_start|>user\n",
        ),
        ("prompt", row["question"]),
        ("prompt", "<|im_end|>\n<|im_start|>assistant\n<think></think>"),
    ]
    code = logic.reference(row)
    wrapper = (
        logic.NAMESPACE + "const choices = " + sandbox.compact(row["options"]) + ";\n"
    )

    # Use this world's own VM seed. The public wrapper is injected by the host.
    def attempt(reverse):
        trial = sandbox.trial(
            logic.Graph(row, reverse=reverse), wrapper + code, seed=seed, split=split
        )
        if not trial["score"]["passed"] or (
            family == "join" and logic.owner_evidence(row, trial) != "root"
        ):
            raise ValueError("Failed graph reference")
        return trial

    trial = attempt(False)
    if family == "join" and attempt(True)["value"] != trial["value"]:
        raise ValueError("Order-dependent join")
    nodes = sorted({n for edge in row["dep"] + row["owner"] for n in edge})
    return (
        prefix,
        code,
        trial,
        {
            "subject": row["start"],
            "sources": nodes,
            "hop": row["hop"],
            "orders": 2 if family == "join" else 1,
        },
    )


def generate(spec, pool, tokenizer):
    family, index, seed, split = (spec[k] for k in ("family", "index", "seed", "split"))
    # This VM switch controls failure hints only. Both splits use training templates.
    vm_split = {"train": "train", "valid": "heldout"}[split]
    if family in PAGES:
        prefix, code, trial, meta = pack_pages.example(family, seed, vm_split)
    elif family in GRAPH:
        prefix, code, trial, meta = graph_program(family, index, seed, vm_split)
    else:
        if family == "workflow":
            task = pack_tasks.workflow(index, seed)
            meta = {
                "template": task.template,
                "subject": task.subject,
                "sources": [task.subject],
                "timeout": "post" if task.after_commit else "pre",
                "renamed": task.renamed,
            }
        else:
            renamed = bool(index % 2)
            task = pool.task(family, split, index, seed, renamed)
            if len(task.distractors) != 2:
                raise ValueError("Need two distractors")
            meta = {
                "subject": task.subject,
                "sources": list(task.sources),
                "renamed": renamed,
            }
        prefix = list(traces.prompt_parts(task))
        code = task.reference
        trial = sandbox.trial(task, code, seed=seed, split=vm_split)
        if family == "workflow" and trial["score"]["retries"] != int(
            not task.after_commit
        ):
            raise ValueError("Wrong timeout recovery")
    return pack_masks.record(prefix, code, trial, tokenizer, {**spec, **meta})


def write_split(folder, split, pool, tokenizer, exclusions):
    supervised = 0
    with (folder / f"{split}.jsonl").open("xb") as stream:
        for number, spec in enumerate(schedule(split), 1):
            row = generate(spec, pool, tokenizer)
            exclusions.check(row)
            stream.write((sandbox.compact(row) + "\n").encode())
            supervised += sum(row["loss_mask"])
            if number % 55 == 0 or supervised >= BUDGET[split]:
                print(split, number, supervised, flush=True)
            if supervised >= BUDGET[split]:
                break


def audit_split(folder, split, tokenizer, exclusions):
    path = folder / f"{split}.jsonl"
    ids = {
        "seeds": set(),
        "prompts": set(),
        "subjects": set(),
        "sources": set(),
        "targets": set(),
    }
    counts = Counter()
    groups = {f: Counter() for f in FAMILIES}
    details = Counter()
    prefixes = {}
    stream = schedule(split)
    with path.open("rb") as fp:
        for raw in fp:
            r = json.loads(raw)
            if raw != (sandbox.compact(r) + "\n").encode():
                raise ValueError("Non-canonical JSONL")
            spec = next(stream)
            family = spec["family"]
            if counts["supervised"] >= BUDGET[split] or any(
                r[k] != spec[k] for k in ("seed", "family", "index", "split")
            ):
                raise ValueError("Changed example schedule")
            exclusions.check(r)
            prompt, code = pack_masks.validate(r, tokenizer)
            if r["subject"] not in r["sources"]:
                raise ValueError("Subject missing from source inventory")
            ids["sources"].update(r["sources"])
            for k, x in (
                ("seeds", r["seed"]),
                ("subjects", r["subject"]),
                ("prompts", fingerprint(prompt)),
                ("targets", fingerprint(code)),
            ):
                if k != "targets" and x in ids[k]:
                    raise ValueError(f"Duplicate {k}")
                ids[k].add(x)
            n = sum(r["loss_mask"])
            end = len(r["loss_mask"]) - r["loss_mask"][::-1].index(1)
            stats = {
                "rows": 1,
                "tokens": len(r["input_ids"]),
                "supervised": n,
                "retrieved": sum(r["retrieved_mask"]),
                "calls": len(r["events"]),
                "vm_runs": 1 + int(family in ("join", "partial")),
            }
            counts.update(stats)
            groups[family].update(stats)
            counts["max_target_end"] = max(counts["max_target_end"], end)
            counts["max_length"] = max(counts["max_length"], stats["tokens"])
            if family in LOOKUPS or family == "workflow":
                details[
                    f"{r['template']}-{'renamed' if r['renamed'] else 'original'}"
                ] += 1
            if family == "workflow":
                details[f"{r['template']}-{r['timeout']}"] += 1
            if family in GRAPH:
                details[f"{family}-{r['hop']}"] += 1
            if family == "partial":
                details[f"partial-{r['stage']}"] += 1
            for budget in (16000, 64000):
                if counts["supervised"] - n < budget <= counts["supervised"]:
                    prefixes[str(budget)] = {
                        "row": counts["rows"],
                        "targets_in_last": n + budget - counts["supervised"],
                        "complete_rows_tokens": counts["supervised"] - n,
                    }
    if counts["supervised"] < BUDGET[split] or any(not g for g in groups.values()):
        raise ValueError("Incomplete split")
    return {
        **counts,
        "sha256": digest(path),
        "families": groups,
        "breakdown": details,
        "unique": {k: len(s) for k, s in ids.items()},
        "prefixes": prefixes,
    }, ids


def check_disjoint(left, right):
    overlap = {k: len(left[k] & right[k]) for k in left}
    if any(overlap.values()):
        raise ValueError(f"Train/validation overlap {overlap}")
    return overlap


def audit(folder, store, tokenizer, exclusions):
    splits = {}
    ids = {}
    for split in BUDGET:
        splits[split], ids[split] = audit_split(folder, split, tokenizer, exclusions)
    overlap = check_disjoint(ids["train"], ids["valid"])
    notice = folder / "LICENSES.md"
    if notice.read_bytes() != (store / "LICENSES.md").read_bytes() + NOTICE.encode():
        raise ValueError("Source notices changed")
    files = (
        list(sandbox.ROOT.glob("*.py"))
        + list(sandbox.ROOT.glob("*.mjs"))
        + [sandbox.ROOT / "package-lock.json"]
    )
    return {
        "schema": SCHEMA,
        "tokenizer_sha256": TOKENIZER,
        "tokenizers": "0.21.4",
        "psychoscript": "0.21.0",
        "store_manifest_sha256": STORE_MANIFEST,
        "source_sha256": fingerprint({f.name: digest(f) for f in files}),
        "licenses_sha256": digest(notice),
        "excluded": exclusions.summary(),
        "overlap": overlap,
        "splits": splits,
    }


def run(store, model, out, check):
    import tokenizers

    if (
        tokenizers.__version__ != "0.21.4"
        or digest(model / "tokenizer.json") != TOKENIZER
    ):
        raise ValueError("Need pinned Dory tokenizer and tokenizers 0.21.4")
    if digest(store / "manifest.json") != STORE_MANIFEST:
        raise ValueError("Need the original store-v1 manifest")
    sandbox.runtime()
    tokenizer = tokenizers.Tokenizer.from_file(str(model / "tokenizer.json"))
    exclusions = Exclusions(store)
    if check:
        expected = audit(out, store, tokenizer, exclusions)
        if (out / "manifest.json").read_bytes() != (
            sandbox.compact(expected) + "\n"
        ).encode():
            raise ValueError("Different pack manifest")
        return expected
    if out.exists():
        raise FileExistsError("Choose a fresh output folder")
    from .pack_store import StorePool

    pool = StorePool(store, exclusions=exclusions)
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "stage"
        folder.mkdir()
        (folder / "LICENSES.md").write_bytes(
            (store / "LICENSES.md").read_bytes() + NOTICE.encode()
        )
        for split in BUDGET:
            write_split(folder, split, pool, tokenizer, exclusions)
        info = audit(folder, store, tokenizer, exclusions)
        (folder / "manifest.json").write_bytes((sandbox.compact(info) + "\n").encode())
        folder.rename(out)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/dory"))
    parser.add_argument("--store", type=Path, default=Path("data/store-v1"))
    parser.add_argument("--out", type=Path, default=Path("data/ptc-train-v1"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    info = run(args.store, args.model, args.out, args.check)
    print(
        sandbox.compact(
            {
                k: {f: s[f] for f in ("rows", "tokens", "supervised", "sha256")}
                for k, s in info["splits"].items()
            }
        )
    )
    print("manifest", digest(args.out / "manifest.json"))


if __name__ == "__main__":
    main()
