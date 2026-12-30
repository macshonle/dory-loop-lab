# Mac Sprint 03 · Frozen Dory PTC Baseline, HATEOAS Affordance A/B, and Datalog Depth Offload

## Execution record

Completed in order on `mac/curve-v1` from `d1f7e2bb42e0ffa969e6bb7b3dbf387d3d7ccf2f`.
Each mission was independently tested, committed, pushed and checked against
the remote branch before the next mission. All Dory evaluations used frozen
BF16 revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5`, greedy MLX
decoding and the exclusive `../atlas/.metal.lock`. No training ran on this Mac.

| Mission and report | Implementation commit | CPU tests passed |
|---|---|---:|
| [1 · Autonomous program baseline](PTC-BASELINE.md) | `61906f6bd89620774c2bfc72ee832f30a8103392` | 177 |
| [2 · Flat versus contextual tools](HATEOAS-AB.md) | `26d0e110d4851c05ba6e586c4a1a36943a6615f2` | 194 |
| [3 · Fixpoint offload](LOGIC-PTC.md) | `ad2ff2c6ebf00ee77963d5e5c6ec700a06416d67` | 210 |

**The largest measured gain was on graph traversal.** With the same user
questions, Dory answered 21/80 directly and 65/80 with programs. The logic
arm had a worked one-edge example, an explicit API and a ready-to-query copy
of the facts. It cost about twice as much generation time per question.
This is evidence for offloading well-specified relations. It leaves open
how to extract the facts and whether the effect transfers to other domains.

### 1 · A single example made many more scripts parse

Each condition scores 172 executions, including both timeout worlds and both
versions of the 20 edited facts. One example reduced parse failures across
the two budgets from 205/344 to 5/344. With the example, K4 gained 24 passes
and lost none compared with K2. The remaining errors largely concerned the
schema or required evidence. No held-out workflow passed. At best Dory
switched correctly on 2/20 edited subjects, compared with 20/20 in the prior
host-supplied, multiple-choice probe. Those are different tasks.

| Budget | Shots | Extract or syntax | Runtime or budget | Schema or grounding | State or minefield | Wrong answer | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| K2 | 0 | 137 | 14 | 7 | 14 | 0 | 0 |
| K4 | 0 | 68 | 14 | 70 | 14 | 6 | 0 |
| K2 | 1 | 4 | 36 | 106 | 6 | 8 | 12 |
| K4 | 1 | 1 | 21 | 85 | 20 | 9 | 36 |

### 2 · Correct writes and usable return values diverged

Flat tools passed 6/18 after retries. The contextual page passed 0/18.
Yet the page booked 9/9 calendars correctly and returned an object where
the task required just its receipt string. Flat tools booked none. The page
pipeline failed before the first tool call. Neither arm made a blocked
request, and Dory never consulted the capability index. This leaves the
effect of prerequisite explanations unresolved.

| Interface | Prompt tokens | Illegal calls | Blocked | Final runtime | Final schema | Final pass |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 19,211 | 21 | 0 | 0 | 12 | 6 |
| Page | 15,403 | 7 | 0 | 11 | 7 | 0 |

### 3 · Offloading helped at every tested depth

| Dependency hops | Direct / 20 | Program / 20 | Paired wins / losses | Program schema errors | Program wrong values |
|---|---:|---:|---:|---:|---:|
| 3 | 5 | 16 | 11 / 0 | 1 | 3 |
| 4 | 3 | 14 | 12 / 1 | 3 | 3 |
| 5 | 5 | 19 | 14 / 0 | 0 | 1 |
| 6 | 8 | 16 | 9 / 1 | 3 | 1 |

Reachability was 40/40 with programs. Ownership joins were 25/40.
A post-hoc replay reversed the returned reach set without changing its
members. The join total stayed at 25/40, concealing four gains and four
losses. All 12 scripts that applied the ownership rule from the original
start survived this check. The median CPU solve took 2.33 µs, with 18.42 µs
for construction and solve together.

### Verification and limits

Each report gives full commands, hashes, reference controls, paired tables
and failure details. Tests ran from the repository root with the pinned
Psychoscript dependencies installed. The six optional Metal tests skipped in
CPU discovery all passed separately under the same Metal lock. Per-item
outputs, sandbox receipts and databases are local only. The new examples
were synthetic. Held-out workflows, post-checkpoint items and edited facts
were excluded from demonstrations and prompt iteration. The preliminary
high-memory Mission 1 process was discarded. All reported conditions used
the final bounded prefill driver and the original prompt plan.

```sh
python -B -m unittest discover -s tests -v
DORY_TEST_METAL=1 DORY_S0_ARCHIVE=runs/sprint-03 DORY_MLX_DIR=../dory2/bf16 ../ouro/.venv/bin/python -B - <<'PY'
import fcntl, unittest
with open("../atlas/.metal.lock", "a") as file:
    fcntl.flock(file, fcntl.LOCK_EX)
    suite=unittest.defaultTestLoader.loadTestsFromNames(["tests.test_mac_history","tests.test_mac_s0","tests.test_decay_mlx"])
    results=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(int(not results.wasSuccessful()))
PY
```

For a follow-up, hold the agent and task constant while changing only the
return convention and binding names. Then force a recoverable precondition
failure in both interfaces. For joins, vary result order and require evidence
from the intended source node. These proposed controls remain open.

## Original sprint plan

**Context.** Sprint 02 (`d1f7e2b`) established three foundations:
1. `S0` tuning retains a statistically significant advantage through 512 tokens (`+0.02203` nats at `257–512` over `D-bos`) with zero K4 pointer-depth regression and zero extra inference FLOPs ([S0-DECAY.md](S0-DECAY.md)).
2. The pinned `psychoscript 0.21.0` harness passes `88/88` reference scripts, fails `0/88` null controls, and produces byte-identical training traces with `Search-R1`-aligned retrieved-token loss masks ([PTC.md](PTC.md)).
3. The local SQLite + FTS5 datastore (`data/store-v1`, ~21 MiB, 7–176 µs warm CPU queries) lifts frozen Dory 2.0 K4 from `6/20 → 20/20` on PopQA-tail, `4/24 → 24/24` on post-checkpoint USGS events, and `11/20 → 20/20` on counterfactual edits—switching `20/20` times when the host supplies the retrieved value ([STORE.md](STORE.md)).

Meanwhile, the Razer is running the confound-free 64k screen (`RAZER-UPDATE-03.md`) where `S0` already matched static `D` at 64k (`64/128` window split) and cosine-scheduled `D64` beat `pass_router` on `curve-v1`.

**Sprint 03 goal.** Keep all long training on the Razer. Use this Mac to measure how well **frozen Dory 2.0 4B** authors Psychoscript programs itself—decomposing exact failure modes before spending GPU training hours—and run two fast, controlled architectural probes on **HATEOAS hypermedia affordances** and **Datalog fixpoint offloading**.

---

## Ordered Sprint 03 Missions (Mac)

Commit each mission as an independent checkpoint on `mac/curve-v1` with full unit tests passing. Keep raw model outputs, traces, databases, and per-item predictions in gitignored `runs/` directories.

### Mission 1 · Frozen Dory 2.0 Psychoscript-Generation Baseline (`reports/PTC-BASELINE.md`)
Measure autonomous script authoring by frozen BF16 Dory 2.0 4B (MLX, greedy decoding, `../atlas/.metal.lock`) without touching any weights:

- **Evaluation panels (strictly no leakage):**
  1. `looplab/ptc` knowledge and workflow suites across **original** and **`--renamed`** schemas (train and held-out splits reported separately).
  2. `data/store-v1` autonomous lookup panel (PopQA-tail, post-checkpoint USGS, and paired original vs. edited counterfactual snapshots)—where Dory must write the Psychoscript lookup program itself rather than receiving host-injected values.
- **Conditions:**
  - Compare independent **`K=2` vs. `K=4`** passes under two prompting regimes:
    - **0-shot:** Tool schemas and strict Psychoscript output contract only.
    - **1-shot:** One small, synthetic, non-overlapping example per family (never reusing any held-out template, seed, entity, USGS event, or counterfactual item).
  - Keep prompt formatting and stop/extraction rules fixed and version-hashed; do not tune prompts on held-out, USGS, or counterfactual items.
- **Mandatory failure taxonomy (count every attempt into one primary bucket):**
  1. `extract_or_syntax`: Missing/malformed script block or Acorn parse error.
  2. `runtime_or_budget`: Sandbox exception, timeout, output-byte limit, or call-budget exhaustion.
  3. `schema_or_grounding`: Wrong tool/argument name (especially under `--renamed`), skipped entity/property lookup, or hallucinated ID.
  4. `state_or_minefield`: Blind retry after injected timeout, forbidden write, or missed pagination.
  5. `wrong_answer`: Clean execution and valid calls, but incorrect final value or join.
  6. `pass`: All milestones satisfied, zero minefields tripped.
- **Deliverable:** `reports/PTC-BASELINE.md` with paired `K=2` vs. `K=4` tables, original vs. `--renamed` degradation, autonomous store counterfactual switch rate, and token/latency breakdown.

### Mission 2 · HATEOAS Affordances & Capability-Index A/B Probe (`reports/HATEOAS-AB.md`)
Test whether replacing a flat MCP tool list with a **hypermedia-driven "page" + server-derived precondition rules** lifts frozen Dory 2.0's reliability *before* any training:

- **Generic, public-safe fixture (`looplab/ptc/hateoas.py`):**
  1. **Daily planner / calendar browser:** Uniform collection operations (`filter`, `sort`, `slice`, `open`) over typed resource refs, plus conflict-checked scheduling.
  2. **Multi-stage workspace pipeline (`source → manifest → check → publish`):** Backed by a small declarative precondition–effect rule table on the host. Requesting a blocked downstream operation does not return an opaque error; it explains the unsatisfied prerequisite artifact and lists the producer affordances that create it.
- **Verification before model eval:** 100% reference pass rate, 0% null-control pass rate, deterministic seed replay, and unit tests.
- **Controlled A/B on frozen Dory 2.0 (`K=4`, greedy):**
  - **Arm A (Flat tool schemas):** All endpoints listed up front; standard opaque errors on unmet preconditions.
  - **Arm B (HATEOAS + Capability Index):** Compact rendered current "page" showing summary items, valid contextual Psychoscript affordances, and a `whyBlocked(action)` / capability-index query for missing prerequisites.
- **Deliverable:** `reports/HATEOAS-AB.md` comparing pass rate, illegal/blocked calls, turns/tool calls per solved task, and prompt tokens consumed.

### Mission 3 · Minimal Declarative Logic (`logic`) Depth-Offload Probe (`reports/LOGIC-PTC.md`)
Test whether exposing a tiny CPU **Datalog-like fixpoint engine** breaks Dory 2.0's 4-pass sequential depth ceiling (`48/50` at 3-hop → `18/50` at 4-hop in [POINTERS.md](POINTERS.md)):

- **Zero-dependency engine (`looplab/ptc/logic.py`):**
  - Implement a small, deterministic, bounded CPU fixpoint evaluator (pure Python stratified Datalog or SQLite recursive-CTE backend, stdlib-only, strict step/row cap) exposed as a `logic` Psychoscript namespace (`assert_facts`, `query_reach`, `run_rules`).
- **Benchmark panel (disjoint from `looplab/pointers.py`):**
  - Synthetic 3-hop, 4-hop, 5-hop, and 6-hop directed dependency/reachability and two-relation join tasks (e.g., transitive package/task dependency + blocked-node filtering).
  - Verify reference Psychoscript scripts pass `100%` with sub-millisecond CPU solve times and `0%` null-control pass rate.
- **Frozen Dory 2.0 (`K=4`, greedy) comparison:**
  - Direct in-context answer vs. Psychoscript program using the `logic` namespace on identical 3-to-6-hop instances.
- **Deliverable:** `reports/LOGIC-PTC.md` with hop-by-hop accuracy (`3..6` hops), failure buckets, and CPU fixpoint latency.

---

## Guardrails & Repo Hygiene

- **No long training on the Mac.** Keep all 64k / 1M fits and SFT/RL training on the Razer.
- **No raw artifacts in Git.** Keep generated scripts, model outputs, SQLite files, and per-item JSONLs in gitignored `runs/` or `data/` paths.
- **No leakage.** Keep held-out workflow templates, USGS post-checkpoint items, and counterfactual edits strictly out of 1-shot examples and prompt iteration.
- **Verification:** Run `python -B -m unittest discover -s tests -v` before every commit and record exact SHAs, commands, and limitations in each report.
