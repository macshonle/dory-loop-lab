# Mac Sprint 03 · Frozen Dory PTC Baseline, HATEOAS Affordance A/B, and Datalog Depth Offload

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
