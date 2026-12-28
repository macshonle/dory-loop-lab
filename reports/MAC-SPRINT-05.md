# Mac Sprint 05 · Paper A Confirmatory Controls (`A1–A4`)

## Execution record · completed 2026-12-28 UTC

All four checkpoints were tested, committed and pushed in order on `mac/curve-v1`, starting at [`76ba3b3`](https://github.com/macshonle/dory-loop-lab/commit/76ba3b33043dde9bbd3f99bcd695c85fdff530a0). The remote branch tip matched each local commit after its push. All new inference used frozen Dory 2.0 4B BF16 revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5` in MLX under `../atlas/.metal.lock`. No training or new weight downloads. The depth comparison replayed independent K2 and K4 generations. All other new comparisons used K4.

| Mission and report | Checkpoint | CPU tests passed | Main result |
|---|---|---:|---|
| [A1 · Evidence formats](STORE-CONTROL.md) | [`3fdc904`](https://github.com/macshonle/dory-loop-lab/commit/3fdc9045b24c141af8478093647825fd4ed650ef) | 258 | All three supplied formats passed 84/84. Supplied programs switched on 20/20 edits and autonomous programs on 2/20 (p = 7.63e-6). |
| [A2 · Graph answers](LOGIC-V2.md) | [`ca5233c`](https://github.com/macshonle/dory-loop-lab/commit/ca5233cd2332aac07ac1726c45ea445057ec0dde) | 266 | Programs passed 49/80 in both orders, above direct 8 at 16/80 (p = 1.96e-6) and below direct reasoning at 62/80 (p = .00720). |
| [A3 · Page interfaces](HATEOAS-CONFIRMATORY.md) | [`6e43147`](https://github.com/macshonle/dory-loop-lab/commit/6e43147c54941f7414f4cd36b1bc1acc9ad1f3ef) | 274 | Flat, page without hints and indexed page passed 15, 29 and 57 of 60 by turn two (adjacent p = .00661 and 7.66e-7). Zero model calls to `whyBlocked`. |
| [A4 · Depth and decoding](DEPTH-PTC-AUDIT.md) | [`036decd`](https://github.com/macshonle/dory-loop-lab/commit/036decd65da086e50722a1bec0212c999fba3901) | 286 | All 24 one-shot gains survived the paired syntax and cap check (p = 1.19e-7). Among 22 pairs completing both executions, four gains remained (p = .125). |

On A4's separate 40-item sensitivity subset, greedy passed 4, thinking 9, the first sample 11 and an oracle with four samples 18. The comparisons against greedy gave p = .125, .0923 and .000122, respectively. All ten thinking-enabled workflows hit the cap. Oracle success requires an external verifier.

The table gives unadjusted two-sided paired tests. The reports distinguish item-level comparisons from clustered sign tests and give the chance models, cap rates, exact commands and SHA-256 records. A2 and A3 have only two and three families respectively. In A4, the one-shot depth contrast has six positive and zero negative template groups among twelve (p = .03125). The new decoding panel has six template groups, only two of which favor oracle pass@4 over greedy (p = .5). These results describe the tested procedures and panels.

All new prompt plans were sealed before inference. A3's pre-inference SHA-256 was `a9c4f650c15e5fdb11228bb952e9d70f9a5edbac4abb04f26a856e6e167979fc`, including the fixed retry renderer. The 60 fresh seeds passed exclusions and no post-hoc prompt changes were made. The two-turn CPU replay matched exactly. A4 reproduced all 688 original execution receipts and both decoding replays matched.

We ran `python -B -m unittest discover -s tests -v` before each checkpoint, with CPU math libraries limited to one thread. Each CPU invocation skipped the same six optional Metal tests. All six passed separately under the lock on the final code. Local generations, trials, traces, hashes of per-item outcomes, model files and databases stayed in ignored directories. A5 remains deferred to Sprint 06.

---

## Original brief

**Context.** Two independent peer reviews of the first-draft preprint (`paper/main.tex`) converged on splitting the work into **Paper A** (*Auditing Programmatic Tool Calls and Looped Depth in Small Language Models*) and **Paper B** (*Complementary State-and-Weight Adaptation (`S0 + D`) in Looped Hybrid Models*), documented in the local design note `TWO-PAPER-ROADMAP.md`.

While the Razer executes Phase 2 PTC training (`razer/ptc-01`, `RAZER-UPDATE-04.md`), this Mac sprint runs the **four fast frozen-inference controls (`A1–A4`)** required to close every methodological gap raised by both reviewers on Paper A.

**Strict scientific rules for Sprint 05:**
- **Frozen BF16 Dory 2.0 4B only** (MLX with `../atlas/.metal.lock`; no training runs on the Mac).
- **Zero post-hoc prompt tuning on confirmatory panels:** Freeze every prompt template and hash it *before* running model inference on any new panel.
- **Statistical reporting:** Report exact chance rates for all multiple-choice panels, absolute counts, truncation rates by `K`, and paired exact sign / McNemar tests (clustered by template where applicable).
- **Repo hygiene:** Commit each mission independently on `mac/curve-v1` with full CPU tests passing; keep raw generations, traces, databases, and per-item predictions in gitignored `runs/` or `data/`.

---

## Ordered Sprint 05 Missions (Mac)

### Mission 1 (`A1`) · Matched-Format Evidence-Following Control (`reports/STORE-CONTROL.md`)
Resolve the format confound between [STORE.md](STORE.md) (5-choice forced first-token scoring: `20/20` edited switches) and [PTC-BASELINE.md](PTC-BASELINE.md) (free-form autonomous program: `2/20` edited switches):

- On the exact same 64 original `data/store-v1` items (20 PopQA-tail, 24 post-checkpoint USGS, 20 counterfactual base) plus the 20 edited counterfactual snapshots (84 evaluations total), add two **intermediate conditions** on frozen Dory 2.0 K4 (greedy):
  1. **`supplied_freeform`:** Host supplies the retrieved record; model outputs the exact answer label string directly (no 5-choice options), scored with the same exact/normalized string grader as `PTC-BASELINE.md`.
  2. **`supplied_program`:** Host supplies the retrieved record in the prompt; model writes a Psychoscript program returning that label (isolating Psychoscript formatting from retrieval).
- Document explicitly in `reports/STORE-CONTROL.md`:
  - The full 4-step ladder (`5-choice supplied` → `free-form supplied` → `program supplied` → `autonomous program`) with paired exact sign / McNemar tests.
  - Explicit chance rate (`20%` for 5-choice), exact definition of the closed-book / missing-record column, and the full `64 + 20 + 88 = 172` panel composition table from `PTC-BASELINE.md`.

### Mission 2 (`A2`) · Semantic-Shortcut Join Worlds & Matched-Budget Direct CoT (`reports/LOGIC-V2.md`)
Resolve the two graph-benchmark critiques from [LOGIC-PTC.md](LOGIC-PTC.md) and [LOGIC-INVARIANT.md](LOGIC-INVARIANT.md):

1. **Redesign the join world so shortcuts fail *semantically*:** Add decoy ownership edges on **intermediate** nodes (not just terminal nodes) and ask either for the **terminal package's owner** or the **full set of owners along reachable nodes**, so querying an arbitrary reachable node returns the wrong answer without relying on post-hoc replay rejection. Verify 100% reference pass rate, 0% null-control pass rate, and unit tests confirming endpoint-indexing shortcuts fail.
2. **Add a matched-budget reasoning direct baseline:** Evaluate frozen Dory 2.0 K4 (greedy) across **three arms** on the 80-item 3–6 hop panel (disjoint vocabulary/seeds):
   - **`direct_8`:** 8-token cap, no reasoning (state `20%` chance rate).
   - **`direct_cot_192`:** 192-token cap (matching the program arm's generation budget) allowing chain-of-thought reasoning before emitting the final answer letter.
   - **`logic_ptc_192`:** 192-token cap with the CPU fixpoint `logic` engine, graded under both normal and reversed result ordering.
- Report hop-by-hop (`3..6`) accuracy, paired exact sign / McNemar tests (`logic_ptc_192` vs. `direct_cot_192` and `direct_8`), truncation rates, and generation latency in `reports/LOGIC-V2.md`.

### Mission 3 (`A3`) · Fresh Confirmatory HATEOAS Panel & 3-Arm Producer Ablation (`reports/HATEOAS-CONFIRMATORY.md`)
Resolve the sample-size (`n=9`), prompt-refinement-on-test, retry-token, and bundled-producer-hint confounds in [HATEOAS-V2.md](HATEOAS-V2.md):

- **Frozen prompt, fresh untouched panel:** Lock the prompt templates (recording their SHA-256 *before* inference) and generate a brand-new, strictly disjoint held-out panel with **`n = 20` tasks per family** (20 planner + 20 fresh pipeline + 20 partial/blocked workspace = **60 tasks per arm**; seeds strictly disjoint from Sprint 03/04 and `data/ptc-train-v1`).
- **Three-arm ablation on frozen Dory 2.0 K4 (greedy, 2-turn budget):**
  1. **`flat`:** All endpoints listed up front; opaque precondition errors.
  2. **`page_no_hints`:** Contextual rendered page + uniform collection ops, *without* producer hints or `whyBlocked` (isolating page presentation from "shown the fix").
  3. **`page_with_index`:** Contextual rendered page + structured missing-prerequisite producer hints + `whyBlocked`.
- Report Turn-1 pass rate, Turn-2 pass rate, **Turn-1 prompt tokens separately from total multi-turn tokens** (separating prompt compactness from retry counts), illegal calls, blocked calls, `whyBlocked` calls, and paired McNemar / sign tests in `reports/HATEOAS-CONFIRMATORY.md`.

### Mission 4 (`A4`) · `K2 → K4` Depth Mechanism & Decoding Sensitivity Audit (`reports/DEPTH-PTC-AUDIT.md`)
Deepen the strongest finding highlighted by Reviewer #0 (`K2 → K4` one-shot PTC: `12/172 → 36/172`, `24 wins / 0 losses`):

1. **Mechanism decomposition (offline replay of `runs/ptc-baseline-v1` + exact statistics):**
   - Report truncation rates by `K`, parse/syntax rates by `K`, and pass rates **conditioned on tasks where both `K=2` and `K=4` produced syntactically valid, non-truncated executable scripts**—testing whether depth improves grounded composition beyond mere format/truncation fixes.
   - Report paired exact sign / McNemar $p$-values overall and by family.
2. **Decoding sensitivity check (stratified 40-item subset: 10 store + 10 counterfactual + 10 workflow + 10 hardened logic):**
   - Compare **greedy K4 (thinking off)** vs. **thinking-enabled K4** (with an appropriate token cap) and **sampled `pass@4` (temperature `0.6`, top-p `0.95`)** so Paper A quantifies greedy-decoding and thinking-mode sensitivity honestly.
- Summarize in `reports/DEPTH-PTC-AUDIT.md`.

---

## Verification & Execution Record

- Run `python -B -m unittest discover -s tests -v` before every commit.
- Update the top of `reports/MAC-SPRINT-05.md` with an execution record linking all four reports and commits once pushed to `mac/curve-v1`.
- Note: External non-looped baseline **`A5` (`Qwen3.5-4B`)** is intentionally deferred to Sprint 06 so Sprint 05 stays fast, self-contained, and requires no new model weight downloads.
