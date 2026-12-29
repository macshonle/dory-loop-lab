# Mac Sprint 07 · Generous-Budget Re-Run & Within-Dory Looping Controls

## Execution record · 2026-12-28–29 UTC

**Complete on `mac/curve-v1`.** The [report and reproduction commands](LIFTED-CAPS-V1.md) accompany [`691bddef91191e2e61bb647afda30d021e7da9ab`](https://github.com/macshonle/dory-loop-lab/commit/691bddef91191e2e61bb647afda30d021e7da9ab). We ran A2, A1 and A4 in order with frozen BF16 MLX under `../atlas/.metal.lock`. No training, A3 inference or cap rescue. SHA-256 of the pre-inference seal was `f5a8061a45e558d4918ab3261eab1cebcee7d0b811d176a39085fec05d2d850b`. The protocol and model pins came from `ecf47a5`. A concurrent documentation commit did not change the sealed code.

| Passes | K1 | K2 | K3 | K4 | K4@2 | K2-as-K4-tail | Qwen |
|---|---:|---:|---:|---:|---:|---:|---:|
| A2 written /80 | 38 | 74 | 74 | 75 | — | — | 77 |
| A2 program, both orders /80 | 40 | 40 | 44 | 51 | 0 | 40 | 65 |
| A1 one-shot /172 | 1 | 12 | 28 | 36 | 0 | 9 | 9 |
| A4 greedy /40 | — | 0 | — | 6 | — | — | 9 |
| A4 thinking /40 | — | 4 | — | 13 | — | — | 0 |
| A4 oracle pass@4 /40 | — | 4 | — | 18 | — | — | 10 |

The terminal-conditioned shortcut recovered none of K4’s additional 24 one-shot or 11 graph program wins over K2. K4@2 degenerated into repetitive tails on all 216 distinct prompts. K4’s advantage over the terminal control on one-shot tools had item p = 1.49 × 10⁻⁸ and template p = .015625. The 11 graph gains were confined to joins. Qwen’s written score rose from 40 to 77 at the higher cap. Its thinking-mode workflow time includes a severe paging episode, documented in the report.

All 4,292 scheduled decisions across 361 batches and 17 jobs passed two independent CPU grading replays. The shorter virtual limits reproduced all 600 archived pass and cap decisions and 120 closure flags. All 48 sampling seeds matched. The full suite discovered 337 tests, with 330 passing on CPU and the seven optional Metal checks passing separately. The synthetic CPU/MLX maximum absolute difference was below 7.16 × 10⁻⁷. Ruff and aggregate re-render checks passed. Only code, tests and aggregate reports are committed. The local journals remain in ignored `runs/lifted-caps-v1/`.

## Original brief

## Goal

Produce a frank, reviewer-proof empirical basis for **Paper A** by resolving two remaining confounds in Sprints 05–06:

1. **Truncation confound:** Lift generation caps to **`1,024` tokens** for all standard non-choice panels (`A1` + one-shot PTC, `A2` graph CoT & Logic PTC, `A4` greedy & `pass@4`) and **`8,192` tokens** for `A4` thinking mode across `Dory K2`, `Dory K4`, and `Qwen3.5-4B`, so verbose reasoning (especially Qwen's 40/40 capped written joins and both models' capped thinking spans) has room to finish.
2. **Within-Dory looping vs. conditioning confound:** Complete the full **`K = 1, 2, 3, 4`** depth curve inside frozen Dory (`K1` is Dory's own single-pass, non-looped control with identical weights and tokenizer), add two **conditioning-vs-computation ablations** (`K4@2` early-exit and `K2-as-K4-tail`), and report **compute-matched test-time scaling** (`K2` `pass@2` vs. `K4` greedy; `K4` thinking vs. `K4` `pass@4`).

**Scope note on `A3` (HATEOAS / page interfaces):** Do **not** re-run `A3`. In Sprint 06, `A3` had **0/939 truncated turns** across `K2`, `K4`, and `Qwen` at `320` tokens under greedy decoding, so lifting the cap changes zero outputs, and HATEOAS is now reserved for Paper C.

---

## 1. Lifted Token Budgets (Strict Parity Across Models)

Keep all prompts, chat templates, seeds, stop tokens, extractors, and graders **100% identical** to Sprints 03–06 (`3e90ed9` / `ecf47a5`). Change **only** the `max_tokens` caps:

| Panel / Condition | Prior Cap | New Cap | Models / Configs |
|---|---:|---:|---|
| `A1` supplied 5-choice (`84`) | 1 logit | **1 logit** | `K1`, `K2`, `K3`, `K4`, `Qwen` |
| `A1` supplied free-form & supplied program (`84` each) | 256 | **1,024** | `K1`, `K2`, `K3`, `K4`, `Qwen` |
| `A1` autonomous store (`84`) + one-shot knowledge (`56`) + workflow (`32`) = `172` | 256 / 384 / 512 | **1,024** | `K1`, `K2`, `K3`, `K4`, `K4@2`, `K2-as-K4-tail`, `Qwen` |
| `A2` `direct_8` (`80`) | 8 | **8** | `K1`, `K2`, `K3`, `K4`, `Qwen` |
| `A2` `direct_cot` (`80`) | 192 | **1,024** | `K1`, `K2`, `K3`, `K4`, `Qwen` |
| `A2` `logic_ptc` (`80`) | 192 | **1,024** | `K1`, `K2`, `K3`, `K4`, `K4@2`, `K2-as-K4-tail`, `Qwen` |
| `A4` decoding subset (`40`): greedy & `pass@4` (4 draws, temp `0.6`, top-p `0.95`) | 192 / 256 / 512 | **1,024** | `K2`, `K4`, `Qwen` |
| `A4` decoding subset (`40`): thinking (`enable_thinking=True`, greedy) | 2,048 | **8,192** | `K2`, `K4`, `Qwen` |

- **No truncation rescue / no post-hoc repairs:** Any generation that still hits `1,024` (or `8,192` in thinking mode) without EOS still scores `0`.
- **Exact model pins:** Reuse the exact BF16 checkpoints, tokenizers, and `mlx-lm` environment from Sprint 06 (`Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, Dory 2.0 4B at `af684721c4ab7e71eb63fb60b70146f2faae8aa5`).
- **Execution hygiene:** Acquire `../atlas/.metal.lock` before loading any model. Write all raw journals, traces, and per-item records to a fresh gitignored directory `runs/lifted-caps-v1/` (do **not** overwrite `runs/qwen35-4b-v1/` or Sprint 05 archives). Make every panel batch-resumable so long thinking runs recover cleanly if interrupted.

---

## 2. Within-Dory Looping vs. Conditioning Controls

In Dory's forward pass (`looplab/backbone.py`), changing `passes` from `2` to `4` changes both the number of recurrent passes through `P15–38` and the conditioning vector `cond = loop_conditioner(cycle, passes)` (which encodes both `progress = cycle / passes` and `budget = passes / 4`). To separate **iterative computation** from **budget-conditioned adapter selection**, implement two minimal, zero-training MLX forward-pass hooks (verified with a PyTorch/MLX unit test on a tiny/synthetic forward pass):

1. **`K4@2` (Early-Exit):** Run `2` passes through `P15–38` using `cond(1, 4)` and `cond(2, 4)`, then exit to `P39–52` with `cond(2, 4)`. Tests whether `budget=4/4` conditioning during the first two passes already produces `K4`'s behavior.
2. **`K2-as-K4-tail` (Terminal-Conditioned 2-Pass):** Run `2` passes through `P15–38` using `cond(1, 4)` on pass 1 and `cond(4, 4)` on pass 2, exiting to `P39–52` with `cond(4, 4)`. Fixes the out-of-distribution exit-conditioning objection against `K4@2` by giving the output layers their exact trained terminal `progress=1.0, budget=4/4` vector after only **2** recurrent passes.

Run both ablations alongside the full **`K = 1, 2, 3, 4`** curve on `A1` one-shot PTC (`/172`) and `A2` `logic_ptc_1024` (`/80`).
- **Interpretation rule (state frankly in the report):**
  - If `K4` substantially beats both `K4@2` and `K2-as-K4-tail`, cycles 3–4 perform genuine iterative computation.
  - If `K2-as-K4-tail` captures most of the `K2 → K4` gain, the lift is largely `K=4` adapter/exit conditioning rather than extra recurrent passes.

---

## 3. Ordered Execution Plan

1. **Freeze, Seal & Unit-Test Ablation Hooks:** Verify all archived prompt plans match Sprint 05/06 hashes, add CPU/MLX parity tests for `K4@2` and `K2-as-K4-tail`, render native prompts with the `1,024` / `8,192` caps, and record the pre-inference SHA-256 seal in `runs/lifted-caps-v1/`.
2. **Panel `A2` (`80` worlds, `direct_8` + `direct_cot_1024` + `logic_ptc_1024`):** Run `K1`, `K2`, `K3`, `K4`, `Qwen` (plus `K4@2` and `K2-as-K4-tail` on `logic_ptc_1024`). Highest priority—resolves the 40/40 Qwen written-join truncation and gives the 4-point depth curve.
3. **Panel `A1` + One-Shot PTC (`84` supplied + `172` one-shot at `1,024` cap):** Run `K1`, `K2`, `K3`, `K4`, `Qwen` (plus `K4@2` and `K2-as-K4-tail` on the `172` one-shot prompts).
4. **Panel `A4` Decoding Subset (`40` prompts: greedy `1,024`, `pass@4` `1,024`, thinking `8,192`):** Run `K2`, `K4`, and `Qwen`. Log emitted tokens, `</think>` closure, cap rate, and wall-clock seconds per stratum.
5. **Dual CPU Grading Replay & Post-Hoc Diagnostics (Zero Extra Inference):**
   - Grade every panel twice on CPU to verify byte-for-byte determinism.
   - **Virtual budget curves:** From the single lifted runs, compute pass rate and cap rate at `<= 192`, `<= 512`, `<= 1,024` for `A2`, and pass rate, `</think>` closure, and cap rate at `<= 2,048`, `<= 4,096`, `<= 8,192` for `A4` thinking. Verify how closely `<= 192` and `<= 2,048` reproduce Sprint 05/06.
   - **Tail-repetition diagnostic:** For any generation that still hits `1,024` or `8,192`, classify whether the last 128 tokens are a degenerate repetition loop (e.g., repeated n-gram ratio) vs. non-repetitive unfinished reasoning.
   - **Compute-matched test-time scaling (`A4`):** Report `oracle pass@k` for `k = 1, 2, 4` (using exact unbiased/ordered draw counts) alongside wall-clock seconds and total tokens—specifically comparing **recurrent-FLOP-matched `K2 pass@2` vs. `K4 greedy`** and **`K4 thinking (8,192)` vs. `K4 pass@4 (1,024)`**.

---

## 4. Deliverable (`reports/LIFTED-CAPS-V1.md`)

- **Headline table** across `K1`, `K2`, `K3`, `K4`, `K4@2`, `K2-as-K4-tail`, and `Qwen3.5-4B` under the lifted caps (`1,024` / `8,192`), with exact paired McNemar and template-clustered sign-test $p$-values.
- **Within-Dory depth & ablation tables:** `K1 → K2 → K3 → K4` dose-response curve plus `K2` vs. `K4@2` vs. `K2-as-K4-tail` vs. `K4` on `A1` (`/172`) and `A2` (`logic_ptc_1024`, `/80`).
- **Virtual budget curves** (`192 → 512 → 1,024` for `A2`; `2,048 → 4,096 → 8,192` for `A4` thinking) + tail-repetition diagnostics on remaining caps.
- **Test-time compute trade-off table (`A4`):** `K2 pass@2` vs. `K4 greedy`, and `K4 thinking` vs. `K4 pass@4` (accuracy, tokens, wall seconds).
- **Frank synthesis for Paper A** stating clearly what survived, what reversed, and what remains unproven.
- Run full unit tests (`python -B -m unittest discover -s tests -v`), update the top of `reports/MAC-SPRINT-07.md` with an execution record, commit clean code/tests/reports (no weights or `runs/`), and push to `mac/curve-v1`.
