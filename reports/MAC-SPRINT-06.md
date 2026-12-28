# Mac Sprint 06 · External Non-Looped 4B Baseline (`A5`: `Qwen3.5-4B`)

## Execution record · 2026-12-28

**A5 complete on `mac/curve-v1`.** [Full results, paired tests, timings and reproduction commands](EXTERNAL-QWEN35-4B.md) and the evaluation code are in [`42f3201f4276f1d8ed6104dc30f793043d66e385`](https://github.com/macshonle/dory-loop-lab/commit/42f3201f4276f1d8ed6104dc30f793043d66e385). We evaluated the official BF16 `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` with MLX-LM 0.32.2. We reused the archived Dory scores and ran the missing K2 conditions independently. The K4 timing replay reproduced 84/84 choices.

| Matched passes | Dory K2 | Dory K4 | Qwen |
|---|---:|---:|---:|
| A1 supplied choices / free-form / program / autonomous, each of 84 | 84 / 84 / 84 / 0 | 84 / 84 / 84 / 14 | 80 / 84 / 84 / 0 |
| One-shot programs, including autonomous store, of 172 | 12 | 36 | 9 |
| A2 direct / reasoning / program in both orders, each of 80 | 17 / 64 / 40 | 16 / 62 / 49 | 16 / 40 / 65 |
| A3 flat / page / indexed by turn two, each of 60 | 26 / 12 / 24 | 15 / 29 / 57 | 29 / 0 / 8 |
| A4 greedy / thinking / oracle pass@4, each of 40 | 0 / 0 / 3 | 4 / 9 / 18 | 9 / 0 / 10 |

The supplied-to-autonomous gap carried over. The interface ranking and the relative performance of graph programs and written reasoning changed across models. Qwen reached the cap on all 40 written join answers. Its four draws added just one success over greedy. K4 led on one-shot programs by 27 wins to zero losses (two-sided exact p = 1.49 × 10⁻⁸ by item and .00781 by template). These comparisons cannot isolate an architectural effect.

We verified archived prompt plans before generation and froze the native renderings under SHA-256 `b794e53ee500357075e0b1a7b3442e028722b9b89e6aa024bbffe97d91dfb6db`. No tuning or training. All inference used `../atlas/.metal.lock`. Weights remain outside the repository. Local journals and grades remain in ignored `runs/qwen35-4b-v1/`. Each panel passed two CPU scoring replays. The aggregate appendix reproduced byte-for-byte. Full discovery ran 316 tests, with 310 passing on CPU and the six optional Metal cases passing separately under the lock. Ruff checks passed.

## Original brief

**Context.** Sprint 05 (`3e90ed9`) completed Paper A's four frozen-inference controls (`A1–A4`) on Dory 2.0 4B:
- `A1` ([STORE-CONTROL.md](STORE-CONTROL.md)): `84/84` (`20/20` switches) across supplied 5-choice, supplied free-form, and supplied program vs. `14/84` (`2/20` switches) autonomous ($p = 7.63 \times 10^{-6}$).
- `A2` ([LOGIC-V2.md](LOGIC-V2.md)): `77.5%` matched-budget 192-token CoT (`38/40` reach, `24/40` join) vs. `61.3%` Logic PTC (`40/40` reach, `9/40` join) and `20.0%` 8-token direct.
- `A3` ([HATEOAS-CONFIRMATORY.md](HATEOAS-CONFIRMATORY.md)): Pre-hashed confirmatory `n = 20`/family panel: `Flat` `15/60` (`69,797` tokens) → `Page without hints` `29/60` (`52,700` tokens) → `Page with index` **`57/60`** (`37,012` tokens, $p = 3.08 \times 10^{-11}$ vs. Flat).
- `A4` ([DEPTH-PTC-AUDIT.md](DEPTH-PTC-AUDIT.md)): `K2 → K4` one-shot PTC (`12/163 → 36/163`, `24/0`, $p = 1.19 \times 10^{-7}$; template-clustered $p = 0.03125$) and oracle `pass@4` `18/40` vs. `4/40` greedy ($p = 0.000122$).

**Sprint 06 goal (`A5`).** Add the external **non-looped 4B baseline** requested by both reviewers so Paper A separates **looped-depth effects** from **general 4B hybrid behavior**. Use **Qwen3.5-4B** (Apache 2.0, 4B single-pass GatedDeltaNet + attention hybrid, 256K context)—the closest apples-to-apples non-looped peer to Dory 2.0 4B in weight class and hybrid architecture.

---

## Model & Protocol Parity

- **Model:** Official BF16 `Qwen/Qwen3.5-4B` (or BF16 MLX conversion of the exact official weights, matching Dory 2.0's BF16 precision and ~8 GiB footprint). Keep weights outside the repo (e.g., Hugging Face cache or sibling `../qwen35-4b/`) and record the exact repo ID, commit SHA, tokenizer SHA-256, and `mlx-lm` version in `reports/EXTERNAL-QWEN35-4B.md`.
- **Execution:** Run on Apple Silicon via MLX with `../atlas/.metal.lock`. Keep all raw generations, traces, and per-item predictions in gitignored `runs/qwen35-4b-v1/`.
- **Decoding parity:** Match Dory 2.0's exact greedy decoding (temperature 0, `enable_thinking=False`), token caps, stop/extraction rules, and pre-hashed prompts from Sprints 03 and 05. Do **not** tune prompts for Qwen3.5-4B (keep prompts strictly identical, adapting only the model's native chat template / BOS handling and documenting that cleanly).

---

## Ordered Evaluation Panels (Exact Matches to Dory 2.0 K4)

### Panel 1 · Evidence Following & Autonomous PTC (`A1` + `PTC-BASELINE.md`)
- Run `supplied_5choice`, `supplied_freeform`, `supplied_program`, and `autonomous_program` on the exact 84 `data/store-v1` + counterfactual evaluations (`STORE-CONTROL.md`).
- Run the full **172-item one-shot** `PTC-BASELINE.md` panel (knowledge + workflow, original + `--renamed`) with the identical 6-bucket failure taxonomy (`extract_or_syntax`, `runtime_or_budget`, `schema_or_grounding`, `state_or_minefield`, `wrong_answer`, `pass`).

### Panel 2 · Hardened Symbolic Offloading vs. Matched-Budget CoT (`A2` / `LOGIC-V2.md`)
- Run `direct_8`, `direct_cot_192`, and `logic_ptc_192` on the exact 80-item 3–6 hop intermediate-owner panel (`LOGIC-V2.md`), including the order-reversal invariance check and truncation rates.

### Panel 3 · Confirmatory 3-Arm HATEOAS Panel (`A3` / `HATEOAS-CONFIRMATORY.md`)
- Run `flat`, `page_no_hints`, and `page_with_index` on the exact 60-task pre-hashed confirmatory panel (`n = 20`/family, 2-turn budget), logging Turn-1 pass rate, Turn-2 pass rate, Turn-1 vs. total tokens, illegal/blocked calls, and `whyBlocked` calls.

### Panel 4 · Decoding Sensitivity (`A4` / `DEPTH-PTC-AUDIT.md`)
- Run greedy (thinking off), thinking-enabled (`enable_thinking=True`, 2,048-token cap), and `pass@4` (temp `0.6`, top-p `0.95`) on the exact 40-item stratified subset from `DEPTH-PTC-AUDIT.md`.

---

## Deliverable & Statistical Comparisons (`reports/EXTERNAL-QWEN35-4B.md`)

- Present clean side-by-side tables comparing **Frozen Dory 2.0 4B (K2 and K4)** against **Frozen Qwen3.5-4B (single-pass)** across all four panels.
- Report **paired exact sign / McNemar tests** on matched items (Dory K4 vs. Qwen3.5-4B, and within Qwen3.5-4B for `supplied → autonomous`, `CoT vs. Logic`, and `Flat → Page → Indexed Page`), plus truncation rates and latency.
- Explicitly synthesize:
  1. **Which findings generalize across 4B hybrids** (evidence-obedience vs. autonomous grounding cliff, CoT vs. solver join formulation gap, HATEOAS interface lift, `pass@4` headroom).
  2. **Where Dory 2.0's 4-pass looping separates from (or trails) single-pass Qwen3.5-4B.**
- Run `python -B -m unittest discover -s tests -v`, update the top of `reports/MAC-SPRINT-06.md` with an execution record, commit clean code/tests/reports, and push to `mac/curve-v1`.
