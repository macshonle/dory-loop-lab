# Razer Sprint B5 · Cross-Architecture `S0 + D` Replication on `Qwen3.5-4B`

## Goal

Test whether Paper B's core findings from looped **Dory 2.0 4B** (`RAZER-UPDATE-03`, `04`, `05`) replicate on a **single-pass 4B hybrid** (**`Qwen/Qwen3.5-4B`**, 24 GatedDeltaNet + 8 full-attention layers, no looping):
1. Does **`S0 + D`** beat both standalone `S0` and standalone FFN LoRA `D` after per-arm LR tuning (`B5.1`)?
2. Does **`S0 + D`** lead every position band out to `257–512` under uninterrupted 512-token training (`B5.2`)?
3. Under `Search-R1`-masked PTC SFT, does **`S0 + D`** outperform standalone `S0` and `D` on zero-shot PTC (`/172`) and untouched hardened `LOGIC-V2` (`/80`) while preserving base-model retention (`B5.3`)?

**Explicit scope guardrails:**
- **Zero HATEOAS / `A3`:** Paper B excludes all HATEOAS/page-interface experiments (reserved for Paper C). Do not evaluate `A3`.
- **No 1M runs:** Keep all training at `16k` (LR sweep) and `64k` (main fits).
- **Direct link to Young (2026, `arXiv:2604.01168`):** Young evaluated standalone `S0` vs. attention-LoRA on `Qwen3.5-4B` HumanEval; `B5` specifically tests **joint `S0 + D` stacking**, **512-token long-band persistence**, and **masked PTC + untouched `LOGIC-V2` transfer**.

---

## Model Pin, Branch & Adapter Geometry

- **Branch:** Create `razer/paper-b-qwen` off `razer/paper-b-controls` (`c29c463`). Leave `razer/paper-b-controls` untouched.
- **Checkpoint pin:** Official `Qwen/Qwen3.5-4B` at exact Sprint 06 revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (BF16 text weights, preserving FP32 state-decay/norm weights; omit vision tower and MTP head; keep weights outside Git).
- **Exact `S0` geometry (verify from `config.json`):** `24` GatedDeltaNet layers × `(32 value heads, 128 value dim, 128 key dim)` = **`12,582,912` (`12.58M`, ~0.3% of 4B)** trainable initial-state parameters (initialized to zero, stored in FP32 during training, zero inference FLOPs).
- **Exact `D` geometry (verify from `config.json`):** Rank-8 LoRA on all `32` MLP layers (`gate_proj`, `up_proj`, `down_proj`, scaling $\alpha/r = 1$ or matching Dory's exact LoRA scaling convention—document explicitly). This mirrors Dory's FFN-only `D` (`11.80M`) and lands close to Qwen's `12.58M` `S0` parameter count.
- **Joint `S0 + D`:** Optimizes both simultaneously (`~24–25M`, ~0.6% of 4B).

---

## Mandatory Parity Gate (Before Any 64k Runs)

1. Verify **bitwise-exact two-step deterministic CUDA parity** for `S0`, `D`, and `S0 + D` against a clean reference forward/backward implementation (matching `RAZER-UPDATE-04`/`05` standards).
2. Verify **cached greedy generation parity** against full-prefix greedy decoding on a short numerical audit (e.g., 360 steps, matching `RAZER-UPDATE-04`).
3. Verify `S0 = 0` reproduces frozen `Qwen3.5-4B` logits exactly.

---

## Ordered Experiments (Serial GPU Queue, Deterministic CUDA)

### B5.1 · Per-Arm LR Sweep & 64k Adaptation (`curve-v1` Text Stream)
- Tokenize the exact `curve-v1` training and 128-window validation text streams with Qwen's pinned tokenizer (verify tokenizer SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`).
- **16k LR sweep** (each fit gets its own cosine schedule; rank by validation NLL on positions `5–64`): `{3e-5, 1e-4, 3e-4, 1e-3}` separately for `S0`, `D`, and `S0 + D`. (If any arm selects `1e-3` at the top of the grid, note it explicitly—do not expand the grid silently.)
- **64k main fits:** Run 3 seeds (`421, 422, 423`) for each arm at its winning LR, plus a single-seed `1e-4` common-rate control for any arm that did not select `1e-4`. Report `5–64` and `33–64` NLLs and paired 95% window bootstrap CIs (flagging dev-panel LR selection honestly, as in `B1`).

### B5.2 · Matched 512-Token Long-Band Persistence (`B3` Analog)
- Build the exact matched 512-token contiguous training stream (`64,000` labels, `125` optimizer steps) and the 64-token-reset control (accumulating 8 short windows per optimizer step, same `64,000` labels in order) using Qwen's tokenizer.
- Train `S0`, `D`, and `S0 + D` (seed `421`, using each arm's `B5.1` winning LR—or `1e-4` if `1e-3` shows retention collapse, documented cleanly) under both contiguous-512 and 64-reset conditions.
- Report **absolute NLLs** across `5–64`, `65–128`, `129–256`, and `257–512` alongside `Frozen`, plus median prefill latency for `Frozen`, `S0`, `D` (merged vs. unmerged), and `S0 + D`.

### B5.3 · Masked PTC SFT & Untouched Confirmatory `LOGIC-V2` (`B4` Analog)
- Re-render the exact 703 train / 78 val items of `data/ptc-train-v1` (verifying source item hashes match `PTC-PACK.md`) with Qwen's native chat template (`enable_thinking=False`) and `Search-R1` retrieved-token loss masking.
- Train 64k supervised-token checkpoints for `S0`, `D`, and `S0 + D` (seed `421`, plus seed `422` for `S0 + D`) at `1e-4` (or the retention-safe LR from `B5.1`).
- Evaluate `Frozen`, `S0`, `D`, and both `S0 + D` seeds (with **dual CPU grading replay** and `1,024`-token caps matching Sprint 07) on:
  1. **Zero-shot PTC (`/172`)** across Store, Knowledge, and Workflow (original + renamed),
  2. **Untouched confirmatory `LOGIC-V2` (`/80`: `40` reach + `40` hardened joins, both result orders)** with exact paired McNemar $p$-values vs. Frozen,
  3. **Retention check:** `A1` supplied controls (`/84`) + `512`-token validation panel NLL drift vs. Frozen (detecting catastrophic forgetting across LRs/arms).

---

## Deliverable (`reports/RAZER-UPDATE-06.md`)

- Record exact parameter counts, model/tokenizer SHA-256s, parity audit results, and wall-clock timings.
- Present side-by-side summary tables for `B5.1`, `B5.2`, and `B5.3`, plus a **Dory 2.0 vs. Qwen3.5-4B synthesis table** showing which Paper B findings generalize to a single-pass GatedDeltaNet hybrid and where the two architectures diverge.
- Run the full test suite (`python -B -m unittest discover -s tests -v`), keep weights/datasets/traces/predictions gitignored, verify clean working tree, and push `razer/paper-b-qwen`.
