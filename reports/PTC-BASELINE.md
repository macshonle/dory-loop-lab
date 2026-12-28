# Mission 1 · Can frozen Dory write a working program?

**One unrelated example changed the failure pattern.** Across both budgets,
Acorn parse errors fell from 205/344 to 5/344. Zero-shot produced no passing
attempts. With one example, K4 passed 36/172 (20.9%) versus K2's 12/172 (7.0%),
with 24 corrections and no regressions. Both database worlds and both timeout
outcomes count here. Most K4 one-shot failures concerned schemas or evidence
(85/172). There was no consistent advantage for original names across families.

On K4 one-shot, **all 64 store subjects were found** in a search result.
The right property was then observed for 15/20 PopQA-tail, 14/20 edit
subjects and 0/24 USGS subjects. Verified complete reads succeeded for 10, 2
and 0 respectively. Dory switched correctly on 2/20 edited subjects,
compared with 20/20 when the host supplied the value in Sprint 02.
This isolates a gap between following and acquiring evidence. The single USGS
relation and distinctive ID format limit generalization to other fresh facts.

No held-out workflow passed. Among all 128 workflow attempts, 26 hit the
generation cap, 28 had an unresolved timeout, 12 attempted a forbidden write
and two retried blindly. These secondary counts may overlap. The four
workflow successes were all on development templates.

## Independent K2 and K4 scores

Each cell gives passes at K2 and K4, followed by paired wins/losses. N is the denominator for each individual K and prompt condition.

| Panel | N | 0-shot K2 | K4 | W/L | 1-shot K2 | K4 | W/L |
|---|---:|---:|---:|---:|---:|---:|---:|
| Knowledge held-out original | 12 | 0 | 0 | 0/0 | 0 | 2 | 2/0 |
| Knowledge held-out renamed | 12 | 0 | 0 | 0/0 | 0 | 0 | 0/0 |
| Knowledge train original | 16 | 0 | 0 | 0/0 | 6 | 10 | 4/0 |
| Knowledge train renamed | 16 | 0 | 0 | 0/0 | 6 | 6 | 0/0 |
| Store counterfactual edited | 20 | 0 | 0 | 0/0 | 0 | 2 | 2/0 |
| Store counterfactual original | 20 | 0 | 0 | 0/0 | 0 | 2 | 2/0 |
| Store PopQA tail | 20 | 0 | 0 | 0/0 | 0 | 10 | 10/0 |
| Store post-checkpoint | 24 | 0 | 0 | 0/0 | 0 | 0 | 0/0 |
| Workflow held-out original | 8 | 0 | 0 | 0/0 | 0 | 0 | 0/0 |
| Workflow held-out renamed | 8 | 0 | 0 | 0/0 | 0 | 0 | 0/0 |
| Workflow train original | 8 | 0 | 0 | 0/0 | 0 | 1 | 1/0 |
| Workflow train renamed | 8 | 0 | 0 | 0/0 | 0 | 3 | 3/0 |

## Effect of API and argument renaming

Passes with original → randomized names and paired wins/losses from the perspective of the randomized condition.

| Panel | N | 0-shot K2 | 0-shot K4 | 1-shot K2 | 1-shot K4 |
|---|---:|---:|---:|---:|---:|
| Knowledge held-out | 12 | 0 → 0 (0/0) | 0 → 0 (0/0) | 0 → 0 (0/0) | 2 → 0 (0/2) |
| Knowledge train | 16 | 0 → 0 (0/0) | 0 → 0 (0/0) | 6 → 6 (0/0) | 10 → 6 (0/4) |
| Workflow held-out | 8 | 0 → 0 (0/0) | 0 → 0 (0/0) | 0 → 0 (0/0) | 0 → 0 (0/0) |
| Workflow train | 8 | 0 → 0 (0/0) | 0 → 0 (0/0) | 0 → 0 (0/0) | 1 → 3 (2/0) |

## Counterfactual switches

Both pass is the primary switch count. The label-only count ignores evidence requirements. A string flip includes incorrect answers and requires two nonblank strings.

| K / shots | N | Both pass | Both labels | Both grounded | Two strings | String flips |
|---|---:|---:|---:|---:|---:|---:|
| 2 / 0 | 20 | 0 | 0 | 0 | 0 | 0 |
| 2 / 1 | 20 | 0 | 0 | 1 | 6 | 1 |
| 4 / 0 | 20 | 0 | 0 | 0 | 0 | 0 |
| 4 / 1 | 20 | 2 | 2 | 2 | 2 | 2 |

## Primary outcomes

One per execution, including both worlds. The last three rows regroup those same attempts by family.

| Attempts | N | Extract / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong value | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| K2 · 0-shot | 172 | 137 | 14 | 7 | 14 | 0 | 0 |
| K2 · 1-shot | 172 | 4 | 36 | 106 | 6 | 8 | 12 |
| K4 · 0-shot | 172 | 68 | 14 | 70 | 14 | 6 | 0 |
| K4 · 1-shot | 172 | 1 | 21 | 85 | 20 | 9 | 36 |
| All | 688 | 210 | 85 | 268 | 54 | 23 | 48 |
| Knowledge | 224 | 78 | 34 | 64 | 0 | 18 | 30 |
| Store | 336 | 130 | 1 | 188 | 0 | 3 | 14 |
| Workflow | 128 | 2 | 50 | 16 | 54 | 2 | 4 |

## Token and latency accounting

Input and output are mean tokens per distinct script. Output includes EOS when emitted. Prefill and decode are total batch wall seconds, including waiting for the longest completion. Amortized time is per generated script, excluding model load, tokenization, I/O and grading.

| Family · prompt | K | N | Input | Output | Caps | Prefill s | Decode s | ms/script |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| store · 0 shot | 2 | 64 | 388.0 | 66.3 | 0 | 13.3 | 60.9 | 1161 |
| knowledge · 0 shot | 2 | 56 | 532.0 | 45.1 | 0 | 97.6 | 71.7 | 3022 |
| workflow · 0 shot | 2 | 16 | 497.9 | 319.4 | 7 | 27.1 | 100.1 | 7948 |
| store · 0 shot | 4 | 64 | 388.0 | 44.7 | 0 | 22.9 | 99.6 | 1915 |
| knowledge · 0 shot | 4 | 56 | 532.0 | 65.4 | 0 | 174.8 | 200.3 | 6699 |
| workflow · 0 shot | 4 | 16 | 497.9 | 365.3 | 3 | 48.6 | 155.3 | 12740 |
| store · 1 shot | 2 | 64 | 459.0 | 79.6 | 0 | 13.9 | 83.8 | 1526 |
| knowledge · 1 shot | 2 | 56 | 601.0 | 95.4 | 0 | 98.7 | 142.1 | 4301 |
| workflow · 1 shot | 2 | 16 | 581.9 | 373.4 | 1 | 30.6 | 99.7 | 8146 |
| store · 1 shot | 4 | 64 | 459.0 | 90.5 | 0 | 24.6 | 139.1 | 2558 |
| knowledge · 1 shot | 4 | 56 | 601.0 | 113.8 | 0 | 165.2 | 262.7 | 7641 |
| workflow · 1 shot | 4 | 16 | 581.9 | 370.7 | 2 | 49.1 | 156.7 | 12862 |

Total generation took 39.0 minutes. Sandbox and scoring took 92.9 seconds for 1693 calls.


## What was measured

A single greedy response must produce a working JavaScript program. The host
runs it in a fresh [Psychoscript VM](PTC.md) against a new world. No intermediate
tool result, gold answer, reference solution, correction or conversational retry
goes back to Dory. A script itself may issue many calls and inspect the replies.
These are **end-to-end program** scores. The [Sprint 02](STORE.md) value-copying
experiment supplied the correct record and five options. This panel supplies
neither, so percentage differences between the two are descriptive.

- Each condition includes the original 88 fixture cases, split by task family,
  train versus held-out templates and original versus randomized names. Train
  means a development split, with no fitting in this experiment. Seeds 420–423
  and 10420–10423. Both schemas include updated docs. Knowledge tasks retain
  their distractors. Adjacent workflow seeds share public input and differ in
  whether a timed-out write committed. Count both executions.
- Store questions use only the public subject, property and tool schemas. Each
  cell has 20 PopQA-derived questions, 24 post-checkpoint observations and 20
  additional subjects tested in **both** database worlds. The same generated
  code runs on both copies with the same guest seed. A successful switch
  requires two passes including ordered entity, property and edge evidence.
  A returned label alone is insufficient. This verifies observed evidence,
  without proving a particular internal data flow in arbitrary code.
- No held-out workflow, USGS or counterfactual item entered demonstration design
  or prompt iteration. Zero-shot gives the contract, schemas and task. One-shot
  adds one unrelated synthetic example per family using fictional tools for a
  menu, lamp or inventory. No prompt selection or script repair. The model
  receives an empty thinking span. Greedy generation stops at either tokenizer
  EOS or 384, 512 and 256 new tokens for knowledge, workflow and store
  respectively. A cap is a budget failure and truncated code never executes.
  Accept bare code or one complete whole-answer JS fence. Reject empty,
  incomplete, multiple or mixed fenced blocks and leaked thinking delimiters.
- Frozen BF16, independent budget conditioning and fresh caches per K. Equal
  public prompts share a generation only within one K and cap. Prefix sharing
  is limited to identical token IDs within a batch. GDP masks right padding
  during prefill and attention rolls padding left for cached decoding. Projection
  uses the last real position. On two fabricated prompts at each K, both
  singleton vs batched first-token and second-token greedy decisions agreed
  (8/8). Maximum absolute logit differences were 0.25 at K2 and 0.1875 at K4.
  Batch size and order are part of the reproduction contract.
- Assign one primary outcome. Extraction and Acorn parse failures precede
  execution. Unsafe writes or unresolved timeouts outrank subsequent exceptions.
  Next come hard limits, rejected calls, known ID violations and unknown APIs,
  then other VM errors. For clean completions, missing ordered lookups or an
  empty workflow trace count as grounding errors. Incomplete workflow state
  or pagination counts as a state failure. A wrong value after all required
  operations is an answer failure. Secondary hazards can overlap. A later
  runtime error can obscure an earlier reasoning error.

No independent-trial confidence intervals are implied. Names, K, prompting,
timeout outcomes and catalog worlds are correlated by construction. Wins
mean a failure became a pass and losses mean the reverse.

## Reproduction

Implementation commit [`61906f6bd89620774c2bfc72ee832f30a8103392`](https://github.com/macshonle/dory-loop-lab/commit/61906f6bd89620774c2bfc72ee832f30a8103392).

Starting commit `d1f7e2bb42e0ffa969e6bb7b3dbf387d3d7ccf2f`.
See the [sprint ledger](MAC-SPRINT-03.md) for the checkpoint hash. The
untracked input plan had SHA-256
`e0502d5baa7374e68cc8081adc4931b40aa4b9ebbd3ba507721f8c374306fc72`.
Use the pinned [store](STORE.md) and [sandbox](PTC.md). The CPU environment
has the project test dependencies and the Mac environment has MLX. Run the
following from the repo root with fresh output folders.

```sh
git log -1 --diff-filter=A --format=%H -- looplab/ptc/baseline.py
npm ci --ignore-scripts --no-audit --no-fund --prefix looplab/ptc
../ouro/.venv/bin/python -B -u -m looplab.ptc.baseline generate --batch 16 --model ../dory2/bf16 --lock ../atlas/.metal.lock --out runs/ptc-baseline-v1
python -B -m looplab.ptc.baseline grade --store data/store-v1 --out runs/ptc-baseline-v1
python -B -m unittest discover -s tests -v
```

| Pinned input | SHA-256 or revision |
|---|---|
| Dory 2.0 4B BF16 | `af684721c4ab7e71eb63fb60b70146f2faae8aa5` |
| Prompt and extraction protocol | `37c5859e1b4276443a50fc63fed067b3b1f55c91205d4cda798c45a4c5b12828` |
| Greedy driver | `16bebab5e3feb698f2c43d4555f104da6978fade2bc162ce8000016040984794` |
| Ordered generation plan | `7e26358d1fc3d3b025eea0bbe67cfcc956cd1044c6d4070d39ac824509b32fdd` |
| Full generation manifest | `d03b5d67a110b1e0c5de2193ec4cc7e79999d08473d1de494c68f5651b3be31e` |

A preliminary process was stopped after a prefill allocation spike. We excluded
it entirely, bucketed by length and reduced chunk size with no change to the
ordered plan, contract or examples. Peak MLX allocation was 13.94 GB in
the completed run. This is a memory-intensive inference workload on 16 GB.

All 544 distinct generations produced 688 graded attempts. Two separate
sandbox passes yielded identical events, returned values, grades and primary
buckets after excluding timing. SHA-256 over the sorted per-trial digests was
`f01370e67994001163622fa6c038c71f93c24cb6e17381dae4d273f05406b9f9`.
The CPU suite passed 177 tests with six optional Metal skips.
