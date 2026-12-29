"""Frozen Qwen A4. Seal, journal one paired draw per task and replay offline."""

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path

import tokenizers
import torch

from . import qwen_decode, qwen_fetch, qwen_ptc, qwen_sampling as sampling
from . import qwen_thinking_grade as grading
from .fetch import digest
from .ptc import decode_panel, greedy, protocol, sandbox
from .store import build, index, panel

ROOT = Path("runs/qwen-thinking-a4")
# Sprint 07 external_logic.DECODE_PLAN and ordered native rendering checks.
PLAN = "005132704e6bfc75fb452e7d7ca0d803f481e84e23d3df82b137a69604e1ddff"
NATIVE = "261392e9a688ff8661fb3fc1e8dcc16aa15f3c49814d677e40514ca905c0be2b"
BATCH = 2


def _record(path, value):
    data = (sandbox.compact(value) + "\n").encode()
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    if path.read_bytes() != data:
        raise ValueError(f"Record changed: {path.name}")


def prompts(items, chat):
    if (decode_panel.SEED != 50421
            or greedy.fingerprint(decode_panel.plans(items)) != PLAN):
        raise ValueError("Sprint 07 A4 prompt plan mismatch")
    seq = []
    for item in items:
        prompt = item["prompt"]
        messages, cue = qwen_ptc._messages(prompt)
        text = chat.template.render(messages=messages, add_generation_prompt=True,
                                    enable_thinking=True)
        if cue or text != prompt.removesuffix("<think></think>") + "<think>\n":
            raise ValueError("Native thinking template changed")
        seq.append(chat.tokenizer.encode(text, add_special_tokens=False).ids)
    if greedy.fingerprint(seq) != NATIVE:
        raise ValueError("Native token IDs changed")
    return seq


def config(items):
    return dict(
        revision=qwen_fetch.REV, files=qwen_fetch.FILES, seed=sampling.SEED,
        selection=decode_panel.SEED, panel=greedy.fingerprint(items), native=NATIVE,
        store=digest(decode_panel.STORE / "manifest.json"), plan=PLAN,
        limit=sampling.LIMIT, batch=BATCH, budgets=list(grading.BUDGETS),
        presets={k: asdict(v) for k, v in sampling.PRESETS.items()},
        torch=str(torch.__version__), cuda=torch.version.cuda, tokenizers=tokenizers.__version__,
        protocol=protocol.hashes(), source={
            **qwen_decode.qm.sources(),
            **{Path(p).name: digest(p) for p in (
                __file__, qwen_decode.__file__, qwen_ptc.__file__, sampling.__file__,
                grading.__file__, decode_panel.__file__, grading.decode_scores.__file__,
            )},
        },
    )


def journal(root, name, items, seq, seal, engine=None):
    folder = root / name
    preset = sampling.PRESETS[name]
    draws = sampling.uniforms()
    rows, checks = [], []
    for start in range(0, len(items), BATCH):
        batch = seq[start:start+BATCH]
        tasks = items[start:start+BATCH]
        request = greedy.fingerprint([seal, name, start, batch])
        path = folder / f"batch-{start // BATCH:02d}.json"
        if engine is not None and not path.exists():
            torch.cuda.empty_cache()
            print(name, tasks[0]["family"], start + 1, "of", len(items), flush=True)
            outputs, stats = sampling.sample(engine, batch, preset, draws[start:start+BATCH])
            for output, item in zip(outputs, tasks, strict=True):
                output.update(id=item["id"], family=item["family"])
            payload = dict(request=request, rows=outputs, stats=stats)
            _record(path, dict(payload=payload, sha=greedy.fingerprint(payload)))
            print([r["emitted"] for r in outputs], stats, flush=True)
        entry = json.loads(path.read_bytes())
        payload = entry["payload"]
        if entry["sha"] != greedy.fingerprint(payload) or payload["request"] != request:
            raise ValueError("Generation journal mismatch")
        checks.append(digest(path))
        stats = payload["stats"]
        for item, ids, row in zip(tasks, batch, payload["rows"], strict=True):
            if (row["input"] != len(ids) or row["id"] != item["id"]
                    or row["family"] != item["family"] or set(row["tokens"]) & set(qwen_ptc.EOS)):
                raise ValueError("Wrong prompt, item or EOS")
            # Both rows always belong to one stratum. Charge each batch once.
            rows.append(dict(row, **{
                k: v / len(tasks) if k in ("wall_s", "prefill_s") else v
                for k, v in stats.items()
            }))
    receipt = folder / "complete.json"
    if engine is None and not receipt.exists():
        raise ValueError("Incomplete inference journal")
    _record(receipt, checks)
    print(name, "journal", digest(receipt))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "grade", "report"))
    parser.add_argument("--arm", choices=tuple(sampling.PRESETS))
    parser.add_argument("--replay", type=int, choices=(1, 2))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if (args.action == "grade") != bool(args.replay) or (args.action == "run") != bool(args.arm):
        parser.error("run requires --arm and grade requires --replay")
    store = decode_panel.STORE
    build.check(store)
    chat = qwen_ptc.Chat()
    root = args.root
    with (closing(index.connect(store / "store.sqlite")) as db,
          closing(index.connect(store / "edited.sqlite")) as edited):
        cases = list(panel.examples(db, edited))
        items = decode_panel.select(cases)
        seq = prompts(items, chat)
        manifest = root / "manifest.json"
        if args.action == "freeze":
            root.mkdir(parents=True, exist_ok=False)
        elif not manifest.is_file():
            raise ValueError("Freeze a fresh plan first")
        _record(manifest, config(items))
        seal = digest(manifest)
        print("A4 seal", seal, "input", sum(map(len, seq)), flush=True)
        if args.action == "freeze":
            return
        if args.action == "run":
            engine = qwen_decode.Engine()
            _record(root / "hardware.json", dict(engine.provenance, dtypes=engine.net.dtypes))
            journal(root, args.arm, items, seq, seal, engine)
            return
        for name in sampling.PRESETS:
            folder = root / name
            rows = journal(root, name, items, seq, seal)
            if args.action == "grade":
                trials = grading.grade(items, rows, cases, db, edited, chat.tokenizer)
                _record(folder / f"replay-{args.replay}.json", trials)
            else:
                one, two = (folder / f"replay-{i}.json" for i in (1, 2))
                if one.read_bytes() != two.read_bytes():
                    raise ValueError("CPU grading replays differ")
                trials = json.loads(one.read_bytes())
                if [r["id"] for r in trials] != [i["id"] for i in items]:
                    raise ValueError("Mismatched grade order")
                totals = grading.summarize(trials)
                _record(folder / "summary.json", totals)
                print(name, "replays", digest(one), json.dumps(totals["all"]))


if __name__ == "__main__":
    main()
