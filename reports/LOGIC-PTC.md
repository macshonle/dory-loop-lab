# Mission 3 · Offloading graph traversal to a local fixpoint

**Frozen Dory passed 65/80 with a program and 21/80 directly.** This is a
55 percentage point difference on the same 80 questions. There were 46 gains
and two losses. Reachability improved from 13/40 to 40/40 and joins from
8/40 to 25/40. Every program made a valid query from the requested start.
All 65 correct letter returns passed the evidence requirement.

All 15 program failures were joins. Seven supplied an array where a single
start string was required. Four used only the dependency query. Four chose
the terminal package as a fresh start, from which **no positive-length path**
led to an owner. The two latter groups returned wrong values. The cost of
writing code matters. Amortized generation rose from 1.50 to 2.98 seconds
per item, even though the engine runs in microseconds.

## Accuracy by dependency depth

Direct → verified program. Each join adds one ownership edge after the specified dependency depth. W/L counts direct failures corrected by the program and the reverse.

| Hops | Reach | Join | Both tasks | W/L | Valid start evidence | Owner rule on join |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 3 → 10 / 10 | 2 → 6 / 10 | 5 → 16 / 20 | 11/0 | 20 | 3 |
| 4 | 2 → 10 / 10 | 1 → 4 / 10 | 3 → 14 / 20 | 12/1 | 20 | 2 |
| 5 | 4 → 10 / 10 | 1 → 9 / 10 | 5 → 19 / 20 | 14/0 | 20 | 4 |
| 6 | 4 → 10 / 10 | 4 → 6 / 10 | 8 → 16 / 20 | 9/1 | 20 | 3 |
| All | 13 → 40 / 40 | 8 → 25 / 40 | 21 → 65 / 80 | 46/2 | 80 | 12 |

## Primary outcomes

| Method | Hops | N | Extract / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong value | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 3 | 20 | 0 | 0 | 0 | 0 | 15 | 5 |
| direct | 4 | 20 | 0 | 0 | 0 | 0 | 17 | 3 |
| direct | 5 | 20 | 0 | 0 | 0 | 0 | 15 | 5 |
| direct | 6 | 20 | 0 | 0 | 0 | 0 | 12 | 8 |
| direct | All | 80 | 0 | 0 | 0 | 0 | 59 | 21 |
| logic | 3 | 20 | 0 | 0 | 1 | 0 | 3 | 16 |
| logic | 4 | 20 | 0 | 0 | 3 | 0 | 3 | 14 |
| logic | 5 | 20 | 0 | 0 | 0 | 0 | 1 | 19 |
| logic | 6 | 20 | 0 | 0 | 3 | 0 | 1 | 16 |
| logic | All | 80 | 0 | 0 | 7 | 0 | 8 | 65 |

## Inference cost

| Arm | Mean prompt tokens | Mean generated tokens | Caps | Prefill s | Decode s | Amortized ms/item |
|---|---:|---:|---:|---:|---:|---:|
| direct | 275.8 | 2.0 | 0 | 116.1 | 4.0 | 1502 |
| logic | 422.8 | 48.0 | 0 | 120.7 | 118.0 | 2984 |

## CPU control timings

Microseconds, 50 repeats per case in a single process. The solve column starts after facts are loaded. Total includes construction, assertion and the query. Neither includes tokenizer, model, interpreter startup, RPC or grading overhead.

| Hops | Samples | Solve median | Solve p95 | Total median | Total p95 |
|---|---:|---:|---:|---:|---:|
| 3 | 1000 | 2.19 | 2.5 | 15.0 | 16.62 |
| 4 | 1000 | 2.54 | 2.83 | 17.9 | 19.71 |
| 5 | 1000 | 2.85 | 3.25 | 21.33 | 23.46 |
| 6 | 1000 | 3.29 | 3.71 | 24.69 | 27.25 |
| All | 4000 | 2.33 | 3.54 | 18.42 | 26.25 |

## Did the programs learn the right join?

The owner-rule column above counts successful owner lookups **from the
original start**. All 12 of these programs passed. Another 17 scripts
started the owner query at the first or last element of the reached set.
These names are sorted lexically, not by path depth. Thirteen happened to
start at a nonterminal node and still received the right team. The other
four got an empty result. In all 25 successful joins the owner lookup
returned exactly one name, which matched the correct choice.

**Exploratory ordering check.** We replayed the same 40 join scripts with
only the order of the dependency query result reversed. The set, owner
facts, prompts and programs stayed fixed. The aggregate remained 25/40
but four successes became failures and four failures became successes.
All 12 original-start programs survived. Of the 17 endpoint programs,
nine passed both orderings. These flips show why aggregate success alone
overstates the reliability of the learned procedure. No extra model calls
or changes to the primary scores were made.

## How to interpret the comparison

These are paired K4 outcomes on a new problem family. The [earlier pointer
test](POINTERS.md) used different words, table widths, demonstrations, sampling
and scoring. Neither that test nor a K4-only experiment identifies a hard
architectural ceiling. This experiment measures end-to-end use of a prepared
relation store, including the cost of getting a working program.

**Matched inputs.** Eighty questions cover two task families and four depths.
Each contains five disjoint chains with the same number of edges. Dependency
rows are shuffled together. The reach task asks which package is reached.
The join task follows the dependency chain and then one ownership edge to a
team. The answer appears exactly twice at each choice position in every
ten-question cell. All 2,400 names are distinct and disjoint from the earlier
pointer vocabulary. Independent tests reconstruct the answer from rendered
rows and compare it with a reverse walk from the five choices.

**What Dory sees.** Both arms receive identical user questions, facts and
letter choices. Each has one unrelated one-edge example with the same answer,
shown in its respective output format. Direct greedy output must be one
uppercase letter after whitespace trimming, with an eight-token cap. We do
not force a choice. The program arm sees method documentation and a worked
`query_reach` example. Its cap is 192 new tokens. It receives the same public
choices as a JS object and the same edges already loaded into the local engine.
There is no parsing of the English question by the host to run the answer
query. Dory has to supply a start and a program returning the correct letter.

**Primary outcome.** A program must complete in the pinned interpreter, return
the exact letter and demonstrate a valid reach or ownership query from the
specified start. It may implement the final join itself after a reach query.
We separately count observed use of the owner rule. Evidence means a result
was returned to the program. It does not prove that the program used it.
A script that merely returns the correct letter without querying does not
pass. Extraction and cap failures use the [Mission 1](PTC-BASELINE.md)
categories. No script repair, second turn or training. Matching the same inputs
still leaves an intentionally different amount of computation and scaffolding
in the two arms.

## Engine and controls

[Logic](../looplab/ptc/logic.py) has no external dependencies. Its fixed positive
rules compute nonempty reachability with a work queue, expanding each newly
reached node only once. A cycle can return the start. A second binary predicate
projects the targets of reached nodes. A unary predicate filters the closure.
Names are data, and arbitrary rule text is never executed.

The [Psychoscript bridge](../looplab/ptc/logic_probe.py) exposes three methods.

| Operation | Result |
|---|---|
| `logic.assert_facts({relation, rows})` | Insert unary or binary facts into an auxiliary predicate and count new facts. Panel predicates are read-only. |
| `logic.query_reach({start})` | Sorted distinct packages reachable through one or more dependency edges. |
| `logic.run_rules({start, relation})` | Filter or join the closure against the named predicate, then return sorted distinct answers. |

Each script gets an independent database, 1,024 live rows, 8,192 charged
steps, 48 RPC calls, 1,000 ms VM time and 16,384 output bytes. The row limit
covers stored facts, reached nodes and joined pairs before projection.
Duplicate assertions cost steps. Rejected operations cannot partially mutate
the database. Overflow latches a budget failure even if the guest catches the
error. Exhaustive tests compared all 512 directed three-node graphs with a
separate closure algorithm.

Before scoring, 80/80 reference programs passed and zero of 80 null controls
passed. All 4,000 measured CPU solves, including fact loading, were under
1 ms on this Mac. The largest observed query was 368.17 µs and the largest
construction-plus-query time was 393.42 µs. The reference code and the CPU
rules supply no evidence about how frequently Dory writes a usable script.

## Reproduction

Implementation commit [`ad2ff2c6ebf00ee77963d5e5c6ec700a06416d67`](https://github.com/macshonle/dory-loop-lab/commit/ad2ff2c6ebf00ee77963d5e5c6ec700a06416d67).

Start from `26d0e110d4851c05ba6e586c4a1a36943a6615f2`. The [sprint ledger](MAC-SPRINT-03.md)
records the implementation commit. Use the [locked interpreter](PTC.md) and
the same greedy driver and frozen BF16 revision as [Mission 1](PTC-BASELINE.md).
The CPU controls must match the generation plan and code fingerprints.

```sh
git log -1 --diff-filter=A --format=%H -- looplab/ptc/logic_probe.py
python -B -m looplab.ptc.logic_probe controls --out runs/logic-v1
python -B -m unittest discover -s tests -v
../ouro/.venv/bin/python -B -u -m looplab.ptc.logic_probe generate --model ../dory2/bf16 --lock ../atlas/.metal.lock --out runs/logic-v1
python -B -m looplab.ptc.logic_probe replay --out runs/logic-v1
```

| Scope | SHA-256 |
|---|---|
| Panel | `67cfd594c4b520a2c4870dfdab7f229eecfc789c95a9b16e1a3b115554fb40c1` |
| Ordered prompt plan | `1cef231d492ef38cd58ade20cb9d1d848e43ce7a64965d0452fb7bbca0a54716` |
| Protocol | `ae7042ebe1dc4ad3c13a696769e6d2c911b9b0e42405fa9982ec91a20cd426f3` |
| Reference and null receipts | `8a5827befaa58932764dca8f62c60752d4f7cda31faf4956e05c15b1aef168e8` |
| Generation manifest | `9ee93aad6f60c617d68f03e201277776bd6fa0456deb644ce3de1ca9851c8b8c` |
| Scored trials | `a93600276dd56cea4029ad32b36afb55d8f0faa0f7e58ca39ebfd74faeffdc3e` |

The CPU suite passed 210 tests with six optional Metal skips. All six passed
separately on Metal. Full offline replay of both arms reproduced the trial
file byte for byte.

<details>
<summary>Reproduce the exploratory ordering check from ignored generations</summary>

```sh
python -B - <<'PY'
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json
from looplab.ptc import logic_probe as p

root = Path("runs/logic-v1")
data = p.cases()
runs = p.greedy.read(root, p.design(data))
original = {r["id"]:r["logic"] for r in map(json.loads, (root/"trials.jsonl").read_text().splitlines())}
normal = p.Graph.call

def reverse(self, name, args):
    result = normal(self, name, args)
    return result[::-1] if name == "__graph_query_reach" else result

counts = Counter()
with patch.object(p.Graph, "call", reverse):
    for row in data:
        if row["family"] != "join":
            continue
        before = original[row["id"]]
        gen = runs[4, p.CAP["logic"], p.prompt(row, "logic")]
        after, trace = p.execute(row, gen)
        assert sorted(trace["events"][0]["response"]["value"]) == before["trial"]["events"][0]["response"]["value"]
        events = before["trial"]["events"]
        kind = "no join"
        if len(events) == 2:
            s = events[1]["args"][0]["start"]
            kind = "list" if isinstance(s,list) else "root" if s == row["start"] else "endpoint"
            if kind == "endpoint":
                values = events[0]["response"]["value"]
                assert s in (values[0], values[-1])
        counts[kind, before["bucket"]=="pass", after=="pass"] += 1
print(counts)
PY
```

</details>
