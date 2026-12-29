# Aim 2 Pilot 1 Spec · State-Offset Tuning (`S_offset`) vs. `S0` vs. `D` and Raw-Logit Distillation

> **Status:** Experimental design spec (ready to run after `razer/paper-b-review` and `mac/s0-evo` finish). Public-repo safe.

---

## 1. Motivation & Exact Mechanism

In `reports/S0-DECAY.md`, Dory's initial recurrent state `S0` lost ~two-thirds of its advantage over `D` in the first 128 tokens (`-0.06703 -> -0.02269` nats) before plateauing through token 512. On Qwen3.5-4B (`B5.3`/`B5.4`), `S0` required a ~30× lower learning rate (`1e-5` vs `3e-4`) and blew up text by `+1.61` nats at `1e-4`.

**State-offset Tuning** (Kang et al., 2025, `arXiv:2503.03499`) tests whether removing exponential decay from the state surface fixes both bottlenecks while preserving `S0`'s ~4 MB footprint and per-batch hot-swappability. Because GDP/GDN readout is linear in the recurrent state $S_t$, adding a learned read-only matrix offset $S_{\text{offset}}$ requires **zero changes to the fused Metal or CUDA recurrence kernel**:

$$\hat{y}_t = (S_t + S_{\text{offset}}) \, q_t = \underbrace{S_t \, q_t}_{\text{unmodified kernel output}} + \underbrace{S_{\text{offset}} \, q_t}_{\text{one matmul outside kernel}}$$

- **Parameter parity with `S0`:**
  - **Dory 2.0 4B:** `11` GDP sites × `(H, d_k, d_v)` = **2,162,688 params (~4.1 MB BF16)**, shared across visits (identical shape and count to `S0`).
  - **Qwen3.5-4B:** `24` GDN layers × `(H, d_k, d_v)` = **12,582,912 params (~24.0 MB BF16)** (identical shape and count to `S0`).
- **Differentiation:** Standard autograd through `einsum("...hd,hdv->...hv", q, s_offset)`; no custom backward kernel needed.

---

## 2. Stage A — Three-Surface Head-to-Head (`S0` vs. `S_offset` vs. `D`)

### Arms (all on bare/no-EOT text for Qwen; matched BOS for Dory)
1. **`Frozen`** (baseline)
2. **`S0`** (initial state at $t = 0$, existing protocol)
3. **`S_offset`** (readout offset at every $t$, zero `S0`, zero `D`)
4. **`S0 + S_offset`** (combined state surfaces, ~8.2 MB on Dory, zero weight changes)
5. **`D`** (rank-8 LoRA weight adapter)
6. **`S_offset + D`** (persistent state offset + weights, comparing directly against `Joint = S0 + D`)

### Benchmarks & Controls
- **A1 — LR sweep & stability (`5–64` text, 3 seeds):** Sweep `S_offset` across `{1e-5, 3e-5, 1e-4, 3e-4, 1e-3}` on both Dory (`K4` and **`K1` single-pass**) and Qwen3.5-4B to bracket the interior optimum and test whether `S_offset` avoids Qwen's `1e-4` drift cliff.
- **A2 — Extended horizon decay (`5–64`, `65–128`, `129–256`, `257–512`, plus `513–1,024` and `1,025–2,048` if memory permits):** Measure paired NLL differences and 95% document-bootstrap CIs across bands.
  - *Falsification check:* If `S_offset` shows the same `1–128` drop as `S0`, then the drop is driven by context predictability rather than recurrent decay; if `S_offset` stays flat or widens at `257–2,048` while `S0` fades, decay is confirmed as the mechanism.
- **A3 — Programmatic execution & retention (`PTC /172`, `LOGIC-V2 /80`, `A1 /84`, 4-hop pointers `/100`, bare text drift):** Run 2 seeds (`421`, `422`) per adapted arm at each surface's own bracketed optimum. Explicitly log `.equals()` counts, spacing errors, and masked validation NLL.
- **A4 — Dory `K1` single-pass isolation:** Run `Frozen`, `S0`, `S_offset`, `D`, and `S_offset + D` on Dory at `K1` (single pass on the exact same backbone/tokenizer/GDP recurrence) to isolate loop depth from cross-model architecture confounds.

---

## 3. Stage B — Raw-Logit Cross-Surface Distillation (Direct Follow-On)

Use **top-$k$ raw-logit distillation** ($k = 128$ teacher logits + 1 residual tail bucket) with forward KL (off-policy) and optional on-policy GKD (reverse KL / JSD on student rollouts) to keep VRAM flat.

### B1 — Context Distillation (Long Prompt Prefix $\to$ `S0` and `S_offset`)
- **Teacher:** Frozen Dory `K4` with a 1,000–2,000-token structured prefix (Psychoscript PTC grammar + tool schemas + worked examples).
- **Student arms (all evaluated with an *empty/stub* prefix):**
  1. `Base (No Prefix)` — lower bound.
  2. `S0_snapshot` — **0 gradient steps**: run the long prefix once, snapshot final per-visit GDP states into `S0`, drop the prefix and attention KV caches.
  3. `S0_sft` / `S_offset_sft` — hard-target cross-entropy on teacher completions.
  4. `S0_kd` / `S_offset_kd` — top-$k$ raw-logit KL/JSD against prefixed teacher logits.
- **Primary metrics:** Token-level KL/JSD to teacher by position band (`1–64` vs `257–512`), `PTC` & `LOGIC-V2` accuracy vs. prefixed teacher, bare text drift, and prefill latency/KV saved.

### B2 — State-to-Weight Consolidation (`S0` / `S_offset` $\to$ `D`)
- **Teacher:** Best standalone `S0` (e.g., Dory `B4` `S0` at `71/80` `LOGIC-V2`) or Stage A `S_offset`.
- **Student:** Rank-8 `D` (at zero `S0` / zero `S_offset`) trained via top-$k$ raw-logit KL/JSD on a mix of task prompts + general text, compared directly against direct hard-target `D_sft`.
- **Primary tests:**
  1. Does `D_from_state` match teacher `LOGIC-V2` accuracy *without* `.equals()` and with higher 4-hop pointer & text retention than `D_sft`?
  2. Does `D_from_S0` outlast `S0` on late bands (`257–2,048`)?
  3. **Sequential composition:** Can a second independent `S0_B` or `S_offset_B` be loaded cleanly on top of `D_from_state_A` without retraining?

---

## 4. Implementation Guardrails
- **Zero-change parity gate:** Verify that `S_offset = 0` reproduces frozen logits bitwise/within machine tolerance on both MLX and CUDA, and verify `S_offset` gradient parity against finite differences before launching sweeps.
- **Fixed seeds & paired resampling:** Reuse the locked document panels and seed pairs (`421`, `422`; 3 seeds on text curves) so every new arm pairs directly against archived `Frozen`, `S0`, `D`, and `Joint` logs.
- **Compute discipline:** Run Stage A on RTX 4090 serially (estimated ~4–5 hrs total for both backbones' LR sweeps + `B3` + `B4` + Dory `K1`), inspect results, and gate Stage B on Stage A's findings.
