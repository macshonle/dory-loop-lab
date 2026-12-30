# Razer Sprint B5.4 · Decoupled-LR & No-EOT Follow-Up on `Qwen3.5-4B`

## Goal

Close the two confounds surfaced in `RAZER-UPDATE-06.md` (`razer/paper-b-qwen`, `79421be`) before locking Paper B's cross-architecture claims:
1. **Per-surface LR mismatch:** In `B5.1`, Qwen's `S0` (`12.58M`) hit the **lower edge** of the LR grid (`3e-5`), while `D` (`9.04M`) peaked `10×` higher at `3e-4`. Forcing a single shared LR throttled `D` in `B5.1` (`Joint` pulled to `3e-5`), while running `B5.3` PTC SFT at a common `1e-4` overheated `S0` (`+1.61` nats text drift, `A1` collapse `84 → 2`)—even though `Joint 422` (lower drift, `+0.47`) still reached **`75/80` on `LOGIC-V2`** (vs. Frozen `63/80`, `D` `50/80`).
2. **EOT boundary confound:** Because `Qwen3.5-4B` has no native BOS token, prepending `<|endoftext|>` at text-window starts gave `S0` an artificial anchor token.

This surgical follow-up tests **decoupled per-surface learning rates (`lr_s0`, `lr_d`)** and **clean no-EOT text evaluation** in ~10–14 serial fits (~4–5 hours on the RTX 4090).

**Explicit scope guardrails:**
- **Zero HATEOAS / `A3`**, **no 1M runs**, **no changes to `razer/paper-b-controls` (`c29c463`)**.
- Continue directly on `razer/paper-b-qwen` (off `79421be`). Reuse existing pinned weights, tokenizer, and `B5.3` `Frozen` / `D (1e-4)` baseline numbers.

---

## Minimal Code Changes & Parity Gate

1. Add `--lr-s0` and `--lr-d` optimizer parameter-group overrides (defaulting to `--lr` when omitted so all existing `B5` configs stay bitwise-identical).
2. Add an explicit `--no-eot-boundary` option for `curve-v1` text tokenization/evaluation (starting windows directly on content tokens with no prepended `<|endoftext|>`).
3. **Mandatory gate:** Add a unit test verifying bitwise-exact two-step deterministic CUDA parity for decoupled `Joint` (`lr_s0 = 1e-5`, `lr_d = 3e-4`) against the clean reference implementation before launching any 64k fit.

---

## Ordered Experiments (Serial GPU Queue, Deterministic CUDA)

### B5.4a · No-EOT Lower-LR `S0` Sweep & Decoupled-LR Text Adaptation (`curve-v1`)
- **No-EOT 16k LR sweep for `S0`:** `{1e-6, 3e-6, 1e-5, 3e-5}` (4 fits, ~84s each; rank by validation NLL on positions `5–64`). Select `lr_s0*`.
- **No-EOT 64k main fits (3 seeds: `421, 422, 423`):**
  - `S0` at `lr_s0*`
  - `D` at `3e-4`
  - **Decoupled `S0 + D`** at `(lr_s0 = lr_s0*, lr_d = 3e-4)`
- Report 3-seed means for `5–64` and `33–64` NLLs and paired 95% window bootstrap CIs for `Decoupled Joint − D` and `Decoupled Joint − S0` alongside `Frozen` (no-EOT).

### B5.4b · Retention-Safe Lower-LR `S0` & Decoupled-LR `Joint` on PTC SFT (`B5.3` Follow-Up)
Use the exact same `data/ptc-train-v1` (native chat template, `enable_thinking=False`, `Search-R1` masking, `1,024`-token caps, dual CPU grading):
1. **Fit 1 (`S0` low-LR probe):** `S0` at `lr_s0 = 1e-5` (seed `421`, 64k supervised tokens).
2. **Fit 2 (conditional `S0` ultra-low probe):** Run `S0` at `lr_s0 = 3e-6` (seed `421`) **only if** Fit 1 exhibits text NLL drift `> +0.05` nats or `A1 < 75/84`. Set `lr_s0_ptc` to the higher rate that passes retention (or `3e-6` if neither passes, documenting the drift).
3. **Fits 3 & 4 (Decoupled `S0 + D`):** Train `S0 + D` at `(lr_s0 = lr_s0_ptc, lr_d = 1e-4)` for seeds **`421` and `422`** (64k supervised tokens each).

Evaluate all new `B5.4b` checkpoints alongside `B5.3`'s `Frozen` and `D (1e-4)` on:
- Zero-shot PTC (`/172`)
- Untouched `LOGIC-V2` (`/80`, paired McNemar $p$-values vs. Frozen and vs. `D`)
- `A1` supplied controls (`/84`)
- Text validation NLL drift vs. Frozen (report **both** no-EOT and EOT 512-token drift for direct comparability with `RAZER-UPDATE-06.md`).

---

## Pre-Registered Interpretation for Paper B

- **Outcome 1 (Decoupled-LR Rescue):** If decoupled `S0 + D` restores retention (`A1 >= 75/84`, text drift `<= +0.05` nats) and lifts `LOGIC-V2` consistently across both seeds (`>= 70/80`, beating `D` `50/80` and Frozen `63/80`) and/or matches/beats `D` on no-EOT text, Paper B reports **per-surface LR decoupling** as a key cross-architecture requirement for `S0 + D`.
- **Outcome 2 (Confirmed Architectural Dependence):** If `D` still matches or beats decoupled `S0 + D` on no-EOT text and PTC, or if `S0` cannot lift `LOGIC-V2` reliably without retention loss even at `1e-5` / `3e-6`, Paper B locks the **architecture-dependence conclusion** (looped GDP + native BOS vs. single-pass GDN without BOS) with the LR-mismatch objection fully closed.

---

## Deliverable (`reports/RAZER-UPDATE-07.md`)

- Record the decoupled-LR parity check, exact `lr_s0*` and `lr_s0_ptc` selections, `B5.4a` no-EOT text table with paired 95% CIs, and `B5.4b` PTC / `LOGIC-V2` / `A1` / text-drift table alongside `B5.3` baselines.
- State clearly whether the result lands in **Outcome 1** or **Outcome 2** and update the Dory 2.0 vs. Qwen3.5-4B synthesis table accordingly.
- Run the full test suite (`python -B -m unittest discover -s tests -v`), verify clean working tree, and push `razer/paper-b-qwen`.
