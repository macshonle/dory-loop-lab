# A3 · Do pages help without producer hints?

**After two turns flat passed 15/60, pages without hints 29/60, and pages with the index 57/60.** The unhinted page gained 19 and lost five against flat (paired p = .00661). The indexed page gained 31 and lost three against the unhinted page (p = 7.66e-7). The corresponding signs by task family give p = .50 and p = 1. With just three families, the impressive seed-level counts give weak evidence for transfer to other procedures.

**No model script called `whyBlocked`.** On the 20 fresh pipelines, each flat and unhinted first attempt completed the first three calls and failed before publication with an unbound `r3`. All 20 indexed attempts published successfully on the first turn without a block. This gap arose before any dynamic producer feedback. It is consistent with prompt sensitivity, including the binding instruction, and cannot establish autonomous use of an index. On the partial tasks where initial feedback actually included a producer, unhinted pages passed 18/20 and indexed pages 17/20 (p = 1).

**The shortest first prompt and lowest total cost belong to different arms.** The unhinted page averaged 424 initial tokens versus 489.4 with the index and 516.3 for flat. Indexed tasks needed three retries versus 31 and 47, so their full input plus output cost was lowest. The 180 initial task exposures used 147 distinct programs by prompt identity. There were 81 further generations for retries. No turn hit its cap.
## K4 accuracy and truncation

By T2 includes T1 successes. Only T1 failures retry, so the recovery denominator varies. The dash means no retries. Caps count task exposures, including repeated prompts. A capped response fails before execution.

| Family | Arm | T1 pass | By T2 | Recovered / retried | T1 caps | All caps / turns |
|---|---|---:|---:|---:|---:|---:|
| Planner | `flat` | 6/20 (30.0%) | 6/20 (30.0%) | 0/14 (0.0%) | 0/20 (0.0%) | 0/34 (0.0%) |
| Planner | `page_no_hints` | 11/20 (55.0%) | 11/20 (55.0%) | 0/9 (0.0%) | 0/20 (0.0%) | 0/29 (0.0%) |
| Planner | `page_with_index` | 20/20 (100.0%) | 20/20 (100.0%) | — | 0/20 (0.0%) | 0/20 (0.0%) |
| Pipeline | `flat` | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/40 (0.0%) |
| Pipeline | `page_no_hints` | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/40 (0.0%) |
| Pipeline | `page_with_index` | 20/20 (100.0%) | 20/20 (100.0%) | — | 0/20 (0.0%) | 0/20 (0.0%) |
| Partial | `flat` | 7/20 (35.0%) | 9/20 (45.0%) | 2/13 (15.4%) | 0/20 (0.0%) | 0/33 (0.0%) |
| Partial | `page_no_hints` | 18/20 (90.0%) | 18/20 (90.0%) | 0/2 (0.0%) | 0/20 (0.0%) | 0/22 (0.0%) |
| Partial | `page_with_index` | 17/20 (85.0%) | 17/20 (85.0%) | 0/3 (0.0%) | 0/20 (0.0%) | 0/23 (0.0%) |
| All | `flat` | 13/60 (21.7%) | 15/60 (25.0%) | 2/47 (4.3%) | 0/60 (0.0%) | 0/107 (0.0%) |
| All | `page_no_hints` | 29/60 (48.3%) | 29/60 (48.3%) | 0/31 (0.0%) | 0/60 (0.0%) | 0/91 (0.0%) |
| All | `page_with_index` | 57/60 (95.0%) | 57/60 (95.0%) | 0/3 (0.0%) | 0/60 (0.0%) | 0/63 (0.0%) |

## Token and call counts

T1 measures the initial prompt alone. Full input and output totals charge all attempts, including failures, per task exposure. Output includes EOS when emitted. Tool counts span both turns and exclude the host's initial blocked request.

| Family | Arm | T1 input | T1 mean | Full input | Output | Combined | Calls | Illegal | Blocked | `whyBlocked` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Planner | `flat` | 10,433 | 521.6 | 19,966 | 3,598 | 23,564 | 204 | 0 | 14 | 0 |
| Planner | `page_no_hints` | 8,513 | 425.6 | 15,074 | 3,089 | 18,163 | 174 | 0 | 9 | 0 |
| Planner | `page_with_index` | 8,993 | 449.6 | 8,993 | 2,247 | 11,240 | 120 | 0 | 0 | 0 |
| Pipeline | `flat` | 9,152 | 457.6 | 21,357 | 2,224 | 23,581 | 120 | 0 | 0 | 0 |
| Pipeline | `page_no_hints` | 7,264 | 363.2 | 19,779 | 2,224 | 22,003 | 120 | 0 | 0 | 0 |
| Pipeline | `page_with_index` | 7,924 | 396.2 | 7,924 | 1,292 | 9,216 | 80 | 0 | 0 | 0 |
| Partial | `flat` | 11,395 | 569.8 | 20,689 | 1,963 | 22,652 | 108 | 0 | 0 | 0 |
| Partial | `page_no_hints` | 9,663 | 483.1 | 11,143 | 1,391 | 12,534 | 86 | 0 | 0 | 0 |
| Partial | `page_with_index` | 12,445 | 622.2 | 15,151 | 1,405 | 16,556 | 86 | 0 | 0 | 0 |
| All | `flat` | 30,980 | 516.3 | 62,012 | 7,785 | 69,797 | 432 | 0 | 14 | 0 |
| All | `page_no_hints` | 25,440 | 424.0 | 45,996 | 6,704 | 52,700 | 380 | 0 | 9 | 0 |
| All | `page_with_index` | 29,362 | 489.4 | 32,068 | 4,944 | 37,012 | 286 | 0 | 0 | 0 |

## Paired comparisons

W/L compares the second arm to the first. The task rows use two-sided exact McNemar tests on discordant paired seeds. The cluster rows use two-sided exact sign tests on the net score change in each group. N includes ties, which drop out of the tests. The p-values are unadjusted. Repeated goals can share a generated program, so task-level tests can overstate independent replication.

| Unit | Comparison | N | T1 W/L, p | By T2 W/L, p |
|---|---|---:|---:|---:|
| Planner | `flat` → `page_no_hints` | 20 | 9/4, 0.266846 | 9/4, 0.266846 |
| Planner | `flat` → `page_with_index` | 20 | 14/0, 0.00012207 | 14/0, 0.00012207 |
| Planner | `page_no_hints` → `page_with_index` | 20 | 9/0, 0.00390625 | 9/0, 0.00390625 |
| Pipeline | `flat` → `page_no_hints` | 20 | 0/0, 1 | 0/0, 1 |
| Pipeline | `flat` → `page_with_index` | 20 | 20/0, 1.90735e-06 | 20/0, 1.90735e-06 |
| Pipeline | `page_no_hints` → `page_with_index` | 20 | 20/0, 1.90735e-06 | 20/0, 1.90735e-06 |
| Partial | `flat` → `page_no_hints` | 20 | 12/1, 0.00341797 | 10/1, 0.0117188 |
| Partial | `flat` → `page_with_index` | 20 | 12/2, 0.0129395 | 10/2, 0.0385742 |
| Partial | `page_no_hints` → `page_with_index` | 20 | 2/3, 1 | 2/3, 1 |
| All | `flat` → `page_no_hints` | 60 | 21/5, 0.00249392 | 19/5, 0.00661075 |
| All | `flat` → `page_with_index` | 60 | 46/2, 8.36309e-12 | 44/2, 3.07523e-11 |
| All | `page_no_hints` → `page_with_index` | 60 | 31/3, 7.66013e-07 | 31/3, 7.66013e-07 |
| All by family | `flat` → `page_no_hints` | 3 | 2/0, 0.5 | 2/0, 0.5 |
| All by family | `flat` → `page_with_index` | 3 | 3/0, 0.25 | 3/0, 0.25 |
| All by family | `page_no_hints` → `page_with_index` | 3 | 2/1, 1 | 2/1, 1 |
| Planner by goal | `flat` → `page_no_hints` | 9 | 4/2, 0.6875 | 4/2, 0.6875 |
| Planner by goal | `flat` → `page_with_index` | 9 | 6/0, 0.03125 | 6/0, 0.03125 |
| Planner by goal | `page_no_hints` → `page_with_index` | 9 | 4/0, 0.125 | 4/0, 0.125 |
| Partial by stage | `flat` → `page_no_hints` | 3 | 2/0, 0.5 | 2/0, 0.5 |
| Partial by stage | `flat` → `page_with_index` | 3 | 2/1, 1 | 2/1, 1 |
| Partial by stage | `page_no_hints` → `page_with_index` | 3 | 1/2, 1 | 1/2, 1 |

## Locked design and controls

This is a confirmation on **fresh seeds**. The task families, operation names, unrelated lamp example and binding instructions come from [the earlier study](HATEOAS-V2.md). The comparison concerns new instances of these families. It does not test transfer to unknown operation vocabularies.

We recorded SHA-256 hashes of the prompt sources, ordered first-turn texts, two-turn policy, budget, pack identity and seed lists before any inference on this panel. The retry template was locked with the first-turn templates. Actual retry texts depend on observed events. They are hashed separately by the driver before the second turn. The same renderer ran throughout with no post-hoc prompt edits.

| Pre-inference artifact | SHA-256 |
|---|---|
| Page templates and sampling | `bf3eb3d8f43ac2bfc7cd0a377dd3c71f37f63ba0d4520452d9848d08d32dfd79` |
| Runner and retry scheduler | `8fb5186325cc4ed3dd16809b370afd31cc8eb3947ecdcc22117d3c70c82e7202` |
| Base prompt and observation renderer | `e32f744bf9fb0e87a1fedbde4847a74302b959550f5c87025b90e41a43c64ce6` |
| Binding and setup renderer | `215e4557737fc7a6b35896f9c66f709a175f2d1f34bd90126bf6cc33de45f247` |
| Contract and example | `37c5859e1b4276443a50fc63fed067b3b1f55c91205d4cda798c45a4c5b12828` |
| Ordered T1 plan | `c8bdcbecfdafbc2de27dd9ebe3388f10bb6315b7b0b0cc9e6d8a529cd84add56` |
| Complete seal | `a9c4f650c15e5fdb11228bb952e9d70f9a5edbac4abb04f26a856e6e167979fc` |
| CPU control receipts | `3060ff13f24b2d7b910b640ed973906ec28bfe0e821229417d1bbada42908d5b` |

The 60 seeds exclude the earlier planner search range, both prior workspace panels, baseline fixtures, and the entire reserved training and validation seed bands. We checked the [PTC pack](PTC-PACK.md) manifest and split digests, all packed seeds and 600 new slot and workspace handles against both JSONL files. Zero overlaps. Planner takes the first two seeds per room × ordinal goal starting at 81000 and then the earliest third seed for two different goals. That gives nine public questions across 20 distinct calendars. Fresh pipelines use 82000–82019. Partial workspaces use 83001–83020 with seven project, seven source and six manifest starts.

All 180 reference programs passed. All 180 two-turn null trajectories failed. The index reference on partial worlds exercises recursive producer lookup. These tasks have no multiple-choice alternatives or uniform guessing distribution. Guessing a receipt without actions has **0%** verified chance because the state and trace milestones must hold.

### Three paired interfaces

- **Flat** lists all ordinary endpoint schemas up front. A missing prerequisite raises an opaque error.
- **Page without hints** presents the current state, available actions and operation signatures. Collection operations such as filter and sort are shared with the other arms. A valid but blocked request returns only the blocked flag. No producer list, reason or `whyBlocked` endpoint appears. A model can infer dependencies from names, types and the distinction between pending and available operations.
- **Page with index** retains those signatures and exposes structured reasons and producers on blocks plus the callable `whyBlocked` index. This estimates the combined effect of access to advice and the index. Passive feedback can help without an explicit index call.

Every partial world begins with the same invalid publication attempt at the same state, observed through its arm's feedback channel. Host setup contributes one block per partial task, excluded from model counts. Scripts execute in fresh interpreters over persistent world state, with a second attempt only after failure. Each retry receives a bounded public observation and current interface. Illegal counts cover dispatched requests that violate argument or reference constraints. A missing JavaScript binding may fail before dispatch. Blocked counts cover recognized requests with unsatisfied preconditions.

### Reproduction

Use the A3 checkpoint on top of `ca5233c`, the pinned PTC pack, Psychoscript and frozen BF16 MLX model from the linked reports. Independent K4 only, greedy, empty thinking span, 320 tokens per turn, batch size ten with exact prompt reuse. The run holds `../atlas/.metal.lock`. The grade command reconstructs both turns and checks every trace byte against the run.

```sh
python -B -m looplab.ptc.page_panel freeze
../ouro/.venv/bin/python -B -u -m looplab.ptc.page_panel run
python -B -m looplab.ptc.page_panel grade
python -B -m unittest discover -s tests -v
```

| Run artifact | SHA-256 |
|---|---|
| T1 manifest | `0040b5734edc7c0dd20cd1351f80478718dead5bd5982d5f5cda6e16a7864828` |
| T2 manifest | `ba9147fc055e99fb3a5139e3b589758ee23f9d367c8da8f3dbcbbb6d10332314` |
| Traces | `3f6edcfc3e20d790bb4d6315cd741b82dbc788444dd3a86f664e28e16893840d` |

The separate CPU replay matched the traces byte for byte. Full suite passed 274 CPU tests with six optional Metal skips.
