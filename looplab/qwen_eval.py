"""Serial matched Qwen B5.3 inference with resumable, sealed local journals.

Run seal once before any panel inference. Run one named endpoint at a time.
Each generated batch is written atomically. Run includes two CPU executions
per receipt, with two result orders for every graph program on each replay.
"""

import argparse
import json
import math
import time
from contextlib import closing, contextmanager
from pathlib import Path

from . import pointers, ptc_data, qwen_fetch, qwen_metrics, qwen_ptc
from .fetch import digest
from .ptc import (
    baseline, baseline_scores, confirm, greedy, logic_v2, sandbox, store_control, store_scores,
)
from .store import build, index, panel, probe

CAP = 1024
ENDPOINTS = ("frozen", "s0-421", "D-421", "s0-D-421", "s0-D-422")
# Sprint 03 zero-shot inputs and Sprint 05 program and supplied evidence inputs.
# Keys are the seven groups below. Repeated hidden worlds retain repeated prompts.
SOURCE = "6690323c2bfe2438623ea3f94e4755133e8eb7fc855e6eee04deb5437060d0ff"
NATIVE = "cb13b1ed5f320e4ec00206d918c34b8dcf5648a9814aabb89dcca63ec822cd29"
STORE = "8f14c85e7ad0f7e1ffb263252efac8828013d9bf31d71563309a5b2b2591f195"
LOGIC = "logic_ptc_192"  # Published template name. B5 uses CAP for all programs.


def _record(path, value, *, read_only=False):
    raw = (sandbox.compact(value) + "\n").encode()
    if read_only or path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Journal changed: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def _read(path):
    return json.loads(path.read_bytes())


@contextmanager
def _stores(store):
    with (
        closing(index.connect(store / "store.sqlite")) as db,
        closing(index.connect(store / "edited.sqlite")) as edited,
    ):
        yield db, edited


def _disjoint(graph):
    seeds = {r["seed"] for r in graph}
    ids = {node for r in graph for edge in r["dep"] + r["owner"] for node in edge}
    if len(ids) != 2500 or len(seeds) != 80:
        raise ValueError("Changed graph vocabulary or seeds")
    folder = qwen_ptc.SOURCE
    raw = ptc_data._checked(folder / "manifest.json", ptc_data.MANIFEST)
    for split, stamp in json.loads(raw)["splits"].items():
        rows = ptc_data._checked(folder / f"{split}.jsonl", stamp["sha256"])
        for line in rows.splitlines():
            row = json.loads(line)
            if row["seed"] in seeds or (
                row["family"] in ("reach", "join") and ids.intersection(row["sources"])
            ):
                raise ValueError("Overlap with program pack")


def _letters(tokenizer, prompts):
    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    forms = [s for letter in panel.LETTERS for s in (letter, " " + letter)]
    tokens = [ids(s) for s in forms]
    if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != 10:
        raise ValueError("Need ten distinct, atomic letter tokens")
    for prompt in prompts:
        prefix = ids(prompt)
        if any(ids(prompt + s) != prefix + t for s, t in zip(forms, tokens, strict=True)):
            raise ValueError("Moved forced-choice boundary")
    return [t[0] for t in tokens]


class Plan:
    def __init__(self, model, store, batch):
        if not 1 <= batch <= 8:
            raise ValueError("Expected batch size 1–8")
        self.store, self.batch = store, batch
        if digest(store / "manifest.json") != STORE:
            raise ValueError("Wrong evidence store")
        build.check(store)
        with _stores(store) as connections:
            cases = list(panel.examples(*connections))
        self.cases = {(c["qid"], c["pid"]): c for c in cases}
        plan, requests = baseline.design(cases)
        # The K2 and K4 public prompts coincide. Retain just one zero-shot copy.
        self.requests = [(identity, prompt) for identity, k, shot, prompt in requests
                         if k == 4 and shot == 0]
        self.graph = logic_v2.cases()
        _disjoint(self.graph)
        self.pairs, supplied = store_control.design(cases)
        source = {k: p for k, depth, _, p in plan if depth == 4 and k.endswith("-0")}
        source["logic"] = [logic_v2.prompt(r, LOGIC) for r in self.graph]
        source["forced"] = [probe.prompt(c, w) for c, w in self.pairs]
        source.update({arm: rows for arm, _, _, rows in supplied})
        if greedy.fingerprint(source) != SOURCE:
            raise ValueError("Published public inputs changed")
        chat = qwen_ptc.Chat(model)
        self.tok = chat.tokenizer
        native = {k: [chat.render(s) for s in rows] for k, rows in source.items()}
        if greedy.fingerprint(native) != NATIVE:
            raise ValueError("Native prompt drift")
        self.letters = _letters(self.tok, native["forced"])
        # Use the original public strings as keys, but send only native tokens to the model.
        self.keys = source
        self.seq = {
            s: self.tok.encode(t, add_special_tokens=False).ids
            for k in source for s, t in zip(source[k], native[k], strict=True)
        }
        if len(self.seq) != 468 or max(map(len, self.seq.values())) + CAP > 4096:
            raise ValueError("Unexpected number or length of prompts")
        self.batches = []
        for group, prompts in source.items():
            unique = sorted(set(prompts), key=lambda s: (len(self.seq[s]), s))
            for i in range(0, len(unique), batch):
                self.batches.append((group, unique[i:i + batch]))

    def seal(self, out, create):
        sources = [
            Path(__file__), Path(qwen_metrics.__file__), Path(qwen_ptc.__file__),
            Path(pointers.__file__), Path(probe.__file__), Path(baseline_scores.__file__),
            Path(store_control.__file__), Path(store_scores.__file__), Path(logic_v2.__file__),
            Path(baseline.__file__), Path(confirm.__file__),
        ]
        contract = dict(
            revision=qwen_fetch.REV,
            template=qwen_ptc.TEMPLATE, tokenizer=qwen_ptc.TOKENIZER,
            eos=qwen_ptc.EOS, thinking=False, source=SOURCE, native=NATIVE,
            graph=greedy.fingerprint(self.graph), cases=greedy.fingerprint(self.pairs),
            letters=self.letters, cap=CAP, batch=self.batch, node=digest(sandbox.runtime()),
            store=STORE, pack=ptc_data.MANIFEST,
            plan=greedy.fingerprint([
                (g, [self.seq[s] for s in batch]) for g, batch in self.batches
            ]),
            code={f.name: digest(f) for f in sources},
            baseline=baseline.manifest(self.store), logic=logic_v2.v1.contract(),
        )
        seal = out / "freeze.json"
        if not seal.exists() and out.exists() and any(out.iterdir()):
            raise ValueError("Refusing an existing run without a seal")
        _record(seal, contract, read_only=not create)
        stamp = digest(seal)
        controls = out / "references.json"
        if create and not controls.exists():
            print("Checking graph references, nulls and suffixes", flush=True)
            if sum(map(logic_v2.check_case, self.graph)) != 180:
                raise ValueError("Graph suffix controls changed")
        _record(controls, dict(seal=stamp, suffixes=180, references=160, null_pass=0),
                read_only=not create)
        return stamp


def _check_generation(tok, row):
    ids = row["tokens"]
    if (
        row["stop"] not in ("eos", "cap") or not isinstance(ids, list)
        or any(type(t) is not int or not (0 <= t < 248320) or t in qwen_ptc.EOS for t in ids)
        or row["emitted"] != len(ids) + int(row["stop"] == "eos")
        or row["emitted"] > CAP or (row["stop"] == "cap" and row["emitted"] != CAP)
        or row["text"] != tok.decode(ids, skip_special_tokens=False)
    ):
        raise ValueError("Invalid stop, count or generated tokens")


def _choice(logits):
    if len(logits) != 10 or not all(map(math.isfinite, logits)):
        raise ValueError("Invalid forced logits")
    pairs = {letter: [2 * i, 2 * i + 1] for i, letter in enumerate(panel.LETTERS)}
    choice, scores = pointers.forced(logits, pairs, with_scores=True)
    return dict(choice=choice, scores=scores)


def _generate(engine, group, seq, letters):
    if group == "forced":
        start = time.perf_counter()
        rows = [list(map(float, logits)) for logits in engine.scores(seq, letters)]
        return dict(rows=rows, timing={"wall_s": time.perf_counter() - start})
    rows, timing = engine.decode(seq, CAP)
    return dict(rows=rows, timing=timing)


def _journal(plan, folder, engine=None):
    """One atomic journal per unique batch. No generation when engine is None."""
    root = folder / "batches"
    outputs, costs, files = {}, {}, {}
    identity = digest(folder / "provenance.json")
    for i, (group, prompts) in enumerate(plan.batches, 1):
        path = root / f"batch-{i:04d}.json"
        seq = [plan.seq[s] for s in prompts]
        context = dict(group=group, inputs=greedy.fingerprint(seq), identity=identity)
        if path.exists() or engine is None:
            block = _read(path)
        else:
            block = {**context, **_generate(engine, group, seq, plan.letters)}
            block["outputs"] = greedy.fingerprint(block["rows"])
            print(i, "/", len(plan.batches), group, block["timing"], flush=True)
        if (
            any(block[k] != v for k, v in context.items())
            or block["outputs"] != greedy.fingerprint(block["rows"])
        ):
            raise ValueError("Batch inputs, outputs or provenance changed")
        timing, rows = block["timing"], block["rows"]
        stats = costs.setdefault(group, dict(
            generations=0, input=0, emitted=0, caps=0, wall_s=0, prefill_s=0, peak_bytes=0,
        ))
        stats["wall_s"] += timing["wall_s"]
        if group != "forced":
            if timing["steps"] != max(row["emitted"] for row in rows):
                raise ValueError("Generation length disagrees with batch timing")
            stats["prefill_s"] += timing["prefill_s"]
            stats["peak_bytes"] = max(stats["peak_bytes"], timing["peak_bytes"])
        for s, ids, row in zip(prompts, seq, rows, strict=True):
            if s in outputs:
                raise ValueError("Duplicate scheduled prompt")
            if group == "forced":
                outputs[s] = _choice(row)
            else:
                _check_generation(plan.tok, row)
                outputs[s] = row
                stats["caps"] += row["stop"] == "cap"
                stats["emitted"] += row["emitted"]
            stats["generations"] += 1
            stats["input"] += len(ids)
        _record(path, block, read_only=engine is None)
        files[path.name] = digest(path)
    if set(files) != {p.name for p in root.glob("batch-*.json")}:
        raise ValueError("Unexpected generation batches")
    _record(folder / "generated.json", files)
    return outputs, costs


def _worker(trial):
    failure = trial.get("error", {}).get("kind")
    if failure in ("ProtocolError", "WallTimeout", "WorkerFailure"):
        raise RuntimeError(f"VM infrastructure failure: {failure}")


def _baseline(plan, results):
    with _stores(plan.store) as (db, edited):
        for identity, prompt in plan.requests:
            gen = results[prompt]
            for args in baseline_scores.instances(identity, plan.cases, db, edited):
                row = baseline_scores.score(identity, 1, 0, gen, *args)
                _worker(row["trial"])
                # Exclude only host latency from deterministic execution receipts.
                del row["latency_s"]
                yield row


def _graphs(plan, results):
    for case, prompt in zip(plan.graph, plan.keys["logic"], strict=True):
        gen = results[prompt]
        row = {k: case[k] for k in ("id", "family", "hop")}
        for order in qwen_metrics.ORDERS:
            bucket, trial = logic_v2.evaluate(case, LOGIC, gen, reverse=order == "reversed")
            _worker(trial)
            row[order] = dict(bucket=bucket, trial=trial)
        yield dict(row, stop=gen["stop"])


def _supplied(plan, results):
    for i, (case, world) in enumerate(plan.pairs):
        row = {k: case[k] for k in ("split", "qid", "pid")}
        scores = results[plan.keys["forced"][i]]
        gold = case["gold" if world == "original" else "edited"]
        row.update(world=world, forced=scores["choice"] == gold, decision=scores, stop={})
        for arm in store_control.ARMS:
            gen = results[plan.keys[arm][i]]
            passes, trial = store_scores.supplied(arm, gen, case[world + "_text"])
            _worker(trial)
            row[arm] = passes
            row[arm + "_trial"] = trial
            row["stop"][arm] = gen["stop"]
        yield row


def grade(plan, folder, *, replay=False):
    """Execute each program in fresh VMs twice, excluding host timings from equality."""
    results, costs = _journal(plan, folder)
    trials = {}
    for panel_name, run in (("ptc", _baseline), ("logic", _graphs), ("a1", _supplied)):
        print("Replaying", panel_name, flush=True)
        first = list(run(plan, results))
        second = list(run(plan, results))
        if sandbox.compact(first) != sandbox.compact(second):
            raise ValueError(f"CPU replay mismatch for {panel_name}")
        trials[panel_name] = first
    summary = dict(qwen_metrics.summarize(trials), costs=costs)
    _record(folder / "trials.json", trials, read_only=replay)
    _record(folder / "summary.json", summary, read_only=replay)
    _record(folder / "complete.json", _inventory(folder), read_only=replay)
    print(folder.name, summary["ptc"]["all"]["passed"], summary["logic"]["all"]["both"],
          [summary["a1"]["all"][k] for k in qwen_metrics.FORMATS], flush=True)


def _inventory(folder):
    return {name: digest(folder / f"{name}.json")
            for name in ("provenance", "generated", "trials", "summary")}


def _checkpoint(name, updates):
    if name == "frozen" and updates is None:
        return None
    if name == "frozen" or updates is None or updates.name != "last.pt":
        raise ValueError("Need the correct checkpoint for this endpoint")
    summary = _read(updates.with_name("summary.json"))
    cfg = summary["config"]
    if (
        cfg["task"] != "ptc" or summary["targets"] != 64000
        or name != f"{cfg['arm']}-{cfg['seed']}"
    ):
        raise ValueError("Wrong PTC checkpoint identity")
    return digest(updates)


def _bind(folder, name, seal, adapter, decoder):
    info = dict(name=name, seal=seal, adapter=adapter, decoder=decoder)
    path = folder / "provenance.json"
    if not path.exists() and folder.exists() and any(folder.iterdir()):
        raise ValueError("Orphaned generation journal")
    if not decoder or decoder.get("adapter", adapter) != adapter:
        raise ValueError("Missing decoder information or inconsistent checkpoint")
    _record(path, info)


def _verified(plan, folder, seal):
    _record(folder / "complete.json", _inventory(folder), read_only=True)
    info = _read(folder / "provenance.json")
    if (
        info["name"] != folder.name or info["seal"] != seal
        or (info["adapter"] is None) != (folder.name == "frozen")
    ):
        raise ValueError("Endpoint, adapter or panel seal mismatch")
    _, costs = _journal(plan, folder)
    trials = _read(folder / "trials.json")
    summary = dict(qwen_metrics.summarize(trials), costs=costs)
    _record(folder / "summary.json", summary, read_only=True)
    return {k: v for k, v in info["decoder"].items() if k != "adapter"}, trials


def aggregate(plan, out, seal):
    decoder, base = _verified(plan, out / "frozen", seal)
    pairs = {}
    for name in ENDPOINTS[1:]:
        actual, data = _verified(plan, out / name, seal)
        if actual != decoder:
            raise ValueError("Incompatible generation settings")
        pairs[name] = qwen_metrics.paired(base, data)
    _record(out / "paired.json", pairs)
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("seal", "run", "replay", "aggregate"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", choices=ENDPOINTS)
    p.add_argument("--model", type=Path, default=qwen_ptc.MODEL)
    p.add_argument("--store", type=Path, default=Path("data/store-v1"))
    p.add_argument("--updates", type=Path)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    if bool(args.name) != (args.action in ("run", "replay")):
        p.error("--name is required for run and replay only")
    if args.updates and args.action != "run":
        p.error("--updates applies only to run")
    plan = Plan(args.model, args.store, args.batch)
    seal = plan.seal(args.out, args.action == "seal")
    print("Verified panel seal", seal, flush=True)
    if args.action == "seal":
        return
    if args.action == "aggregate":
        aggregate(plan, args.out, seal)
        return
    folder = args.out / args.name
    if args.action == "replay":
        _verified(plan, folder, seal)
        grade(plan, folder, replay=True)
        return
    from .qwen_decode import Engine

    adapter = _checkpoint(args.name, args.updates)
    engine = Engine(args.model, args.updates)
    _bind(folder, args.name, seal, adapter, engine.provenance)
    if (folder / "complete.json").exists():
        _verified(plan, folder, seal)
        print("Verified completed", args.name)
        return
    if not (folder / "generated.json").exists():
        _journal(plan, folder, engine)
    del engine
    grade(plan, folder)


if __name__ == "__main__":
    main()
