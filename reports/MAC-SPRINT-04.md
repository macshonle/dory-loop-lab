# Mac Sprint 04 · HATEOAS Binding Control, Order-Invariant Logic Joins, and Verifiable PTC Training Pack

**Context.** Sprint 03 (`e2522a8`) and the Razer's live 64k screen (`RAZER-UPDATE-03` in progress) converged on two clear findings:
1. **On the Razer (`curve-v1`, 64k, seeds 421 & 422):** `S0 + D` (`2.16M + 11.80M` params) beat *every* standalone arm—beating `D` alone by `0.00837` nats, `S0` alone by `0.00903` nats, `D64` by `0.00853` nats, and `S0 + pass_router` by `0.00239` nats—confirming that initial-state steering (`S0`) and per-token adaptation (`D`) stack additively.
2. **On the Mac (frozen Dory 2.0 K4, Sprint 03):**
   - Offloading graph traversal to the 2.33 µs CPU `logic` engine jumped accuracy from **`21/80` → `65/80`** (`40/40` on 3–6 hop reachability; `25/40` on two-relation joins, where reversing result order revealed 4/25 order-dependent shortcuts) ([LOGIC-PTC.md](LOGIC-PTC.md)).
   - Autonomous Psychoscript generation (`PTC-BASELINE.md`) isolated the exact training target: 1-shot fixed syntax (`205/344 → 5/344`), leaving **schema/grounding (`85/172`)** and **state/retry discipline (`20/172`)** as the dominant bottlenecks.
   - HATEOAS (`HATEOAS-AB.md`) booked **`9/9` calendar slots on Turn 1** (vs. `0/9` flat) with 3× fewer illegal calls and 19.8% fewer prompt tokens, but lost strict grading to a return-object unwrap mismatch (`{receipt, actions}` vs. `receipt`), while `pipeline` hit a JS variable-initialization collision on `source` and never exercised `whyBlocked`.

**Sprint 04 goal.** Keep all long training on the Razer. While `RAZER-UPDATE-03.md` finishes, use this Mac to run two fast, surgical controls on the Sprint 03 findings and build the **scaled, leak-free, `Search-R1`-masked verifiable PTC training pack (`ptc-train-v1`)** so the Razer can immediately test `S0`, `D`, and `S0 + D` on PTC once its current queue completes.

---

## Ordered Sprint 04 Missions (Mac)

Commit each mission as an independent checkpoint on `mac/curve-v1` with full unit tests passing. Keep all generated traces, datasets, and per-item predictions in gitignored `runs/` or `data/` paths.

### Mission 1 · HATEOAS Binding Control & Blocked-Precondition Probe (`reports/HATEOAS-V2.md`)
Isolate the exact interface confounds identified in [HATEOAS-AB.md](HATEOAS-AB.md) without changing underlying tool semantics:

- **Control 1 (binding & return ergonomics only):**
  - Keep the exact same `planner` and `pipeline` task semantics, seeds (`900..933`), and frozen K4 greedy setup, but fix the two surfaced interface confounds:
    1. Clear variable naming / non-shadowing prompt bindings so neither arm trips on `source` temporal dead-zone initialization.
    2. Explicit, uniform return-value contract (either consistent receipt-string return or a clean typed receipt unwrap documented identically in both arms).
  - Re-run the matched **Flat vs. Page** A/B on frozen Dory 2.0 K4 and compare directly against `HATEOAS-AB.md`.
- **Control 2 (forced blocked-precondition / `whyBlocked` exercise):**
  - Add a compact **partial-state / missing-prerequisite** pipeline panel (e.g., 9–12 deterministic cases where the workspace starts mid-pipeline with a missing or stale prerequisite artifact, and the prompt asks for the downstream goal without pre-listing the intermediate dependency chain).
  - Compare **Flat (opaque precondition error)** vs. **Page (structured missing-prerequisite + producer affordance + `whyBlocked`)** on frozen Dory 2.0 K4 (2-turn recovery budget).
- **Deliverable:** `reports/HATEOAS-V2.md` with paired Flat vs. Page tables, Turn-1 vs. Turn-2 recovery rates, blocked-call & `whyBlocked` usage counts, and token efficiency.

### Mission 2 · Order-Invariant Relational Join Grader (`looplab/ptc/logic_probe.py`)
Harden the Mission 3 Datalog/fixpoint benchmark so no trained adapter can game incidental lexical ordering:

- Add an **order-invariance check** to `looplab/ptc/logic_probe.py` (replaying each candidate join program under both original and reversed—or seed-permuted—`query_reach` return orderings; a join only counts as `pass_invariant` if it passes **both** orderings and queries from a valid root/rule).
- Add unit tests verifying that endpoint-indexing shortcuts fail the order-invariant grader while proper `logic.run_rules({start, relation})` programs pass 100%.
- Keep the existing `LOGIC-PTC.md` baseline numbers intact and record the hardened invariant baseline (no new model inference required if replayed deterministically from existing `runs/logic-v1`, or document clearly if rerun).

### Mission 3 · Scaled Verifiable PTC Training Pack (`data/ptc-train-v1`, `reports/PTC-PACK.md`)
Build a deterministic, byte-reproducible, CPU-generated training corpus (`data/ptc-train-v1`, gitignored, with manifest + SHA-256 hashes committed in `reports/PTC-PACK.md`) sized for the Razer's first 16k–64k supervised-token PTC adaptation screen (`S0`, `D`, and `S0 + D`):

- **Mix of verifiable Psychoscript families (all 100% execution-verified by the pinned `psychoscript 0.21.0` grader before export):**
  1. **Knowledge & docs lookups (`looplab/ptc` + `data/store-v1` training slice):** Multi-step `search_entity → list_properties → query_sparql`, `search_docs`, and `lookup_cwe` scripts, including **both original and `--renamed` schemas** and RAFT-style distractors.
  2. **Stateful workflows:** Pagination, account checks, pre-commit vs. post-commit timeouts, and safe status-check-before-retry recovery (train templates only).
  3. **Declarative logic (`logic`):** 2-to-6 hop reachability and order-invariant two-relation joins using root-anchored `logic.run_rules`.
  4. **HATEOAS hypermedia & recovery:** Page-based planner bookings and multi-stage pipeline scripts, including clean Turn-2 recovery from a blocked prerequisite via `whyBlocked` / producer affordances.
- **Strict zero-leakage guarantees (verified by automated overlap tests):**
  - Strictly exclude **all** `PTC-BASELINE.md` held-out workflow templates (`escalate`, `dispatch`) and held-out seeds, **all** `STORE.md` PopQA-tail / post-checkpoint USGS / counterfactual evaluation subjects, **all** `HATEOAS-AB.md` / `HATEOAS-V2.md` eval seeds, and **all** `LOGIC-PTC.md` eval vocabulary/seeds.
  - Export token-aligned `Search-R1` **`retrieved_mask`** and **`loss_mask`** (supervising only model-authored Psychoscript code + stop markers, zero loss on prompts, distractors, and host observations) using the pinned Dory 2.0 tokenizer.
  - Target **~32k–64k supervised tokens** across train (plus a small disjoint validation split of ~4k–8k supervised tokens) so the Razer can run clean 16k/64k `S0` vs. `D` vs. `S0 + D` comparisons with cosine LR and `--bos`.
  - Verify **two independent builds are byte-identical** and record all counts, token statistics, leakage-test results, and SHA-256 digests in `reports/PTC-PACK.md`.

---

## Guardrails & Repo Hygiene

- **No long training on the Mac.** Keep all 16k / 64k / 1M fits on the Razer.
- **Public-repo clean.** Keep all examples and fixtures strictly generic (planner, workspace pipeline, Wikidata/Python/CWE, package dependency graphs).
- **No raw artifacts in Git.** Keep generated traces, JSONLs, and predictions under gitignored `runs/` or `data/`.
- **Verification:** Run `python -B -m unittest discover -s tests -v` before each commit and update `reports/MAC-SPRINT-04.md` with an execution record at the top once all three missions are pushed.
