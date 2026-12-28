# Mac Sprint 04 · HATEOAS Binding Control, Order-Invariant Logic Joins, and Verifiable PTC Training Pack

## Execution record

Completed in order on `mac/curve-v1` from `e2522a8f91098f8fecf35f444893deee1015cb49`.
Each mission was tested, committed, pushed and verified against the remote
branch before the next one started. Only Mission 1 generated model answers.
Frozen Dory 2.0 4B BF16 revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5`
ran K4 greedy in MLX under the exclusive `../atlas/.metal.lock`. Missions 2
and 3 used CPU replay and local generation of reference demonstrations.
No model training ran on this Mac.

| Checkpoint | Implementation commit | CPU tests passed |
|---|---|---:|
| [1 · Bindings and blocked workspaces](HATEOAS-V2.md) | `b337534b1375b104bfdaac7f695e060f2538cfbf` | 223 |
| [2 · Order-invariant joins](LOGIC-INVARIANT.md) | `df8f4208196fa0476e70ad933e97d15ae987379a` | 234 |
| [3 · Verified training pack](PTC-PACK.md) | `2ddd0902e0ac204e73e0c414737f642f89a81a49` | 253 |

Each checkpoint used `python -B -m unittest discover -s tests -v` in the CPU
environment with one BLAS thread. Six optional Metal tests skipped each time.
At final verification all six passed separately under the same Metal lock,
including the archived S0 prefill parity check. That covers all 259 tests.
The linked reports contain the commands, control results and digests.

The final Metal checks used the existing archive and MLX environment.

```sh
DORY_TEST_METAL=1 DORY_S0_ARCHIVE=runs/sprint-03 DORY_MLX_DIR=../dory2/bf16 ../ouro/.venv/bin/python -B - <<'PY'
import fcntl, unittest
with open("../atlas/.metal.lock", "a") as file:
    fcntl.flock(file, fcntl.LOCK_EX)
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ["tests.test_mac_history", "tests.test_mac_s0", "tests.test_decay_mlx"]
    )
    results = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(int(not results.wasSuccessful()))
PY
```

### Frozen interface results

| Panel | Flat first → final | Page first → final | Page only / Flat only | Final state Flat / Page |
|---|---:|---:|---:|---:|
| Planner, 9 | 3 → 3 | 9 → 9 | 6 / 0 | 9 / 9 |
| Fresh pipeline, 9 | 0 → 0 | 0 → 2 | 2 / 0 | 0 / 2 |
| Original panel, 18 | 3 → 3 | 9 → 11 | 8 / 0 | 9 / 11 |
| Blocked workspace, 9 | 3 → 4 | 9 → 9 | 5 / 0 | 4 / 9 |

Page used 26.5% fewer prompt tokens across the original panel. Both arms
booked correctly on every planner first turn. Six Flat responses returned
objects and then retried the booking. In fresh pipelines the `source`
collision disappeared, but 33/36 attempts used an undefined `r3` after the
prompt gave that variable as an example. On blocked workspaces the host
forced nine initial blocks per arm. Dory made zero `whyBlocked` calls.
Treat the result as a comparison of the entire interfaces. Replay matched
all 84 generated turns byte for byte.

### Invariant score on the original programs

| Join criterion | Passes out of 40 |
|---|---:|
| Original order | 25 |
| Reversed order | 25 |
| Both orders | 21 |
| Both orders and verified root owner query | 12 |

Four original passes failed under reversal and four failures became passes.
Nine other shortcuts survived reversal but lacked root evidence. The
unchanged 40/40 reach score brings the new total to **52/80**. The
[original 65/80](LOGIC-PTC.md) remains available for historical comparisons.

### Razer handoff

| Local file | Programs | Supervised tokens | SHA-256 |
|---|---:|---:|---|
| `train.jsonl` | 703 | 64,059 | `7c0c2cf8f93e29df98d55d3eb9bcc9cf637d1582aaec028f8c43187544707445` |
| `valid.jsonl` | 78 | 7,068 | `fe610ebc8403615b0c11202c4204286413d37c5e9346d5d61324617515b6c6f4` |
| `manifest.json` | — | — | `c13ecded56c6843e314a9f8c06bceac88e1463611d692c96d21acf26384b649d` |

Both independent builds matched on all four files including notices.
All 781 target programs passed. There were zero registered evaluation
matches, zero shared seeds, subjects, source IDs, full prompts or targets
between splits and zero retrieved tokens with loss. These are exact
identity and normalized text checks. They do not cover unknown aliases.
The builder, tests and aggregate manifest are public. The generated pack,
databases and traces stay local under ignored `data/` and `runs/` paths.

Rebuild with the [pack instructions](PTC-PACK.md#reproduction) on the
Razer. Use a mask-aware reader and reset the recurrent state per program.
With one BOS, the longest prompt plus target fits in 934 tokens. The
[exact 16k and 64k boundaries](PTC-PACK.md#exact-token-budgets) let all
three adapter arms use the same supervised positions. Adapter outcomes
remain unmeasured on this pack.

---

## Original brief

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
