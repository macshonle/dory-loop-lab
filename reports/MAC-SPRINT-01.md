# Mac Sprint 01 · Pre-1M Diagnostics, Recipe Fixes, and Depth Baseline

**Context.** On `razer/progress-01` ([RAZER-UPDATE-01.md](https://github.com/macshonle/dory-loop-lab/blob/razer/progress-01/reports/RAZER-UPDATE-01.md)), the 6.41× bitwise-exact CUDA GDP kernel cuts a 3-seed 1M static-vs-separate pair to ~23 hours on the RTX 4090 laptop. However, the 64k results expose three confounders that must be fixed **before** committing 23 hours to 1M:

1. **Constant-LR overfitting illusion:** In `looplab/train.py`, `AdamW` runs at flat `lr=1e-4` with no schedule. `Static` hit `2.96169` at 48k—still better than every routed arm at 64k (`Separate 2.96547`, `Shared 2.96380`, `Pool 2.97101`)—and then regressed `+0.00453` from 48k → 64k on all three seeds.
2. **Sample-efficiency ordering & `Shared` / `pass_router` / `replay`:** At 64k, routed NLL on positions `5–64` is monotonic in tokens per expert (`Shared` 32k/expert `2.96380` > `Separate` 8k/expert `2.96547` > `Pool` 8k/expert `2.97101`). `looplab/updates.py` already implements `pass_router` (shared 16 experts, 4 per-pass routers) and `replay` (shared 16 experts, pass-1 route reuse); those should be evaluated before scaling `Separate` (80.61M).
3. **Persistent boundary bias:** Even at 64k targets, 77% of `Separate`'s all-position gain over `Static` came from predictions `1–4` (`0.03838` vs. `0.00076` nats on `5–64`) because training still runs without BOS or early-target masking.

## Division of Labor

Let the Razer finish its existing 64k queue and run all long multi-seed training curves. Use this Mac for **pure-inference baselines, clean code/recipe upgrades with unit tests, short 32-step BF16 diagnostic controls, and CPU dataset construction**.

## Ordered Sprint Tasks (Mac)

### 1. Frozen Dory 2.0 4B Pointer-Chain Depth Baseline ($K = 1, 2, 3, 4$)
- Implement a self-contained evaluation script (e.g., `looplab/pointers.py`) reproducing the query-first 1D multi-hop pointer-chain protocol from *Reversal Blocking* (Appendix F, Table 18, `arXiv:2612.38583`): query first, two demonstrations, 20 rows per table, 5 choices, 3-hop and 4-hop splits (50+ items each, deterministic seed).
- Evaluate frozen **Dory 2.0 4B** independently at `passes ∈ {1, 2, 3, 4}` (never reading intermediate passes inside $K=4$).
- Report forced-choice accuracy, generated-answer accuracy, and refusal rates separately for each $K$, plus K2→K4 wins/losses.

### 2. Clean Recipe Toggles & Diagnostics in `looplab/train.py` and `looplab/updates.py`
Keep all existing default behaviors intact so current tests pass; add opt-in CLI flags (recorded in `config`) and unit tests on `Dory.tiny()`:
- **LR schedule:** `--schedule {constant,cosine}` (with optional `--warmup-steps` and `--min-lr-ratio`, default `constant`).
- **Training boundary controls:** `--bos` (prepend Dory BOS ID `1` to each window during training/eval while preserving exact 64 scored targets and excluding BOS from router load stats) and `--mask-first N` (mask loss on the first `N` predictions during training while keeping full input context).
- **Router balancing:** `--balance-mode {loss,none,bias}` where `bias` implements aux-loss-free online selection bias (`arXiv:2408.15664`) added only to top-2 selection scores (not mixture weights), updated after each step, and frozen at eval.
- **LoRA scaling & asymmetric LR:** `--rslora` ($1/\sqrt{r}$ scaling) and `--lora-plus-ratio` ($\eta_B = \lambda \eta_A$).
- **Basis-invariant routing diagnostics (`updates.py:stats()`):** Add top-2 Effective Sample Size (`ESS`), dead-expert count, per-expert load entropy, and mean pairwise cosine similarity of **expert outputs on shared inputs** (not raw `B` matrices).

### 3. Fast 32-Step Mac BF16 Diagnostic Controls
Once Task 2 passes all unit tests and bitwise zero-update parity:
- **Training-history control:** Run 32-step `C` vs. `D` with `--bos` and separately with `--mask-first 4`, reporting positions `1`, `2–4`, `5–64`, and `33–64`.
- **Placement control (Razer's rank-9/10 check):** Run FFN-only static with rank 10 at 6 sites and rank 9 at 4 sites (`11,796,480` params, matching `D`) to isolate attention placement vs. raw parameter count.
- **Ultra-cheap architectural controls:** Run (a) native `adapter_gate` weight+bias only across the 24 recurrent sites (`1,579,008` params, zero added storage), and (b) `S0 Tuning` initial GDP state across the 11 recurrent GDP sites (`2,162,688` shared / `8,650,752` pass-specific).

### 4. Build & Checksum-Pin `mix-v1` (Heterogeneous Stream, CPU Only)
- Mirror `looplab/curve.py` in an isolated CPU `uv` environment to build `data/mix-v1` (64k prefix of 1M targets, 128 held-out validation windows per domain slice) combining pinned, licensed **prose, math, code, and tool-use** sources with the same 8-token train/valid and 13-token benchmark overlap exclusions and SHA-256 manifest.

## Gate Before Launching the 23-Hour Razer 1M Run
Do **not** launch 1M on `curve-v1` under the old constant-LR / no-BOS recipe. First merge Tasks 1–4 to the Razer and run one clean 64k re-screen with:
1. Cosine LR schedule + tuned LR per arm (`D8`, storage-matched `D64 rsLoRA`, `shared`, `pass_router`, `replay`, `separate`).
2. `--bos` (or `--mask-first 4`) in training + `--balance-mode bias`.
3. Both `curve-v1` and `mix-v1`, scored on positions `5–64`, `ESS` + output-similarity, and the new Dory 2.0 pointer-chain baseline at $K=2$ and $K=4$.
