# Research Agenda: Composable Inference, Adaptation Surfaces, and Declarative Control for Local Hybrid Language Models

> **Status:** Working research agenda & grant-proposal concept note (public-repo safe). Synthesizes completed preliminary findings from `dory-loop-lab` into three linked aims without forcing premature minimal-delta splits.

---

## 1. Executive Summary & Unifying Thesis

Small hybrid recurrent-attention language models (4B-class backbones combining linear recurrent state transitions with sparse full-attention layers, such as looped **Nemotron-Labs Dory 2.0 4B** and single-pass **Qwen3.5-4B**) promise local, privacy-preserving agentic execution on consumer hardware. Yet standard Transformer practices—append-only prompts, long serial chains of thought, static mega-schemas, and undifferentiated LoRA fine-tuning—fail systematically on these architectures.

**Central Thesis:** Local hybrid models become reliable agentic executors when **inference compute**, **adaptation surfaces**, and **tool/executive interfaces** are co-designed around the architecture's actual mechanics:
1. **Inference (Aim 1):** Exploiting looped recurrence ($K$) and verifier-gated parallel sampling (`pass@k`) rather than long serial thinking, while auditing tool-specification and grader confounds.
2. **Adaptation Surfaces (Aim 2):** Separating *decaying episodic state* (`S0`), *persistent read-only state offsets* (`S_offset`), and *stationary weight updates* (`D`), and transferring skills cleanly across surfaces via raw-logit self- and context-distillation.
3. **System Control (Aim 3):** Offloading state, capability scoping, and multi-agent coordination to abductive Datalog-backed hypermedia servers (`Headscale` + `tsnet` + resumable Programmatic Tool Calling), enforcing scope and verifier soundness mechanically rather than via prose prompts.

---

## 2. Preliminary Evidence & Methodological Lessons (Completed Work)

Our preliminary experiments across Dory 2.0 4B (Apple Silicon MLX + RTX 4090 CUDA) and Qwen3.5-4B (RTX 4090 CUDA) established both strong positive signals and critical methodological hazards that directly motivate Aims 1–3:

- **Depth–modality dissociation & interface sensitivity (Aim 1 complete — Paper A `d0c0b27` / `main` `46ffed1`):**
  - On dependency graphs (`A2`), increasing Dory's loop depth from `K1 -> K2` lifted written joins from `6 -> 36/40` while program joins remained `0/40`; increasing `K2 -> K4` left writing flat (`36 -> 37`) while lifting program joins from `0 -> 11/40`. Auditing confirmed `10/11` `K4` gains were already right in `K2` writing, and adding a single owner-join worked example lifted **both `K2` and `K4` to `40/40`** (confirming the narrowed claim: *depth-dependent executable tool use under incomplete demonstrations*). Budget intervention `B2` (4 visits at `1/2` budget) collapsed `320/320` to token `38061`.
  - On `A3` flat tools, `K2` outperformed `K4` after one retry (`26` vs `15/60`, $p = 0.0433$) whereas `K4` dominated indexed hypermedia pages (`57` vs `24/60`).
  - On `A4` (audited, exact Qwen overlap resolved), Dory `K4` scored `13/40` greedy, `14/40` sampled thinking (`T=1.0, top_p=0.95`, 8,192 cap, `79,423` tokens, `9,648.89 s`), and `18/40` `pass@4` (`1,529.11 s`), beating Qwen3.5-4B thinking at both matched `8,192` (`4/40`; K4/Qwen `11/1`, item $p = 0.00635$, cluster `6/0` $p = 0.03125$, template `2/0` $p = 0.5$) and `32,768` (`6/40`; `9/1`, item $p = 0.02148$).
- **Adaptation-surface asymmetry, decay, and Context $\to$ State KL (Aim 2 Stage A `00d1455` & Stage B1 `07256c1`):**
  - *Decay horizon (`S0-DECAY.md`):* On Dory's 512-token panel, `S0` lost ~two-thirds of its advantage over `D` in the first 128 tokens (`-0.06703 -> -0.02269` nats) and plateaued through 512 (`-0.02203` nats).
  - *Stage A hard-label CE (`00d1455`, 114 fits):* Standalone `S_offset` (`O`) trailed `S0` on Dory K4 joins (`21/13/24` vs `31/40`), showed no clear win at 1,024 tokens, collapsed to **`0/40` joins** when paired with `D` (`OD421`/`OD422`, all 40 calling `.equals()`), and on Qwen3.5-4B degraded Logic (`63 -> 48`, $p = 0.01353$) and pointer margin (`-5.34`) at `3e-6`. Meanwhile **`S0 + D` (`J421`)** led (`85` PTC, `79` Logic, `39` Join), and **Dory `K1` scored `0/40` joins across every arm**, proving looped depth ($K > 1$) is load-bearing for adaptation as well as frozen inference.
  - *Stage B1 Context $\to$ State KL (`07256c1`):* Zero-training **`S0_snapshot`** (`8.25 MiB`, 327-tok prefix, 0 steps) recovered `27/40` joins (`+21/-2` vs Frozen `8/40`, `+0.02564` BOS). Under top-64 raw-logit KL, **`O KL 3e-6`** jumped to **`37/40` joins** (`92.5%` of teacher, `+29/-0` vs Frozen, item $p = 3.73 \times 10^{-9}$; `+19/-0` vs `S0 KL`, $p = 3.81 \times 10^{-6}$), **`54/172` PTC** (`4/40` Held), and **strictly negative drift (`-0.00426` bare / `-0.00458` BOS)**—passing the `+0.05` retention gate that every Stage A CE arm failed. `S0 KL 1e-4` reached `68/172` PTC (`+0.00818` BOS, 42× lower than `S0 CE`) with `18/40` joins; `SO KL` dropped to `9/40`.
  - *Hidden failure modes & representation boundaries:* Aggregate loss concealed single-mode bugs (`D-421` failed `35/40` on `.equals()`; low-rate Qwen `Joint 421` missed one space before `?value` on `54/84` store trials). Evolutionary and policy-gradient `S0` search (`s0-evo`) showed `S0` cannot enforce hard lexical constraints alone, motivating continuous behavioral priors instead.

---

## 3. Research Aims & Falsifiable Hypotheses

### Aim 1: Causal Decomposition of Looped Depth, Tool Specification, and Verifier-Gated Decoding
**Objective:** Separate genuine looped-depth computation from tool-documentation ambiguity, budget conditioning, and decoding-policy asymmetries.

- **Key Experiments:**
  1. **Documentation × Retry × Example factorial on `A2` joins:** Cross a one-line `run_rules` spec clarification with an owner-query example and a 1-retry arm, plus strict owner-call / counterfactual-fact grading (eliminating literal-answer shortcuts).
  2. **Budget-signal isolation:** Test Dory with 4 recurrent visits under `K2`'s budget conditioning (and native `K1` single-pass on the same backbone) to isolate loop count from conditioning tokens.
  3. **Matched thinking vs. parallel sampling (`A4`):** Evaluate Dory under its model-card sampling preset (`T = 1.0, top_p = 0.95`) with disclosed effort markers and matched oracle/pass@$k$ budgets, plus empirical wall-latency measurements of batched `pass@4` with shared prefix prefill and first-valid-lane-wins early exit.
  4. **Harder-graph / lifted-cap `K1` dissociation test:** Verify whether the `K1 -> K2` (written) vs `K2 -> K4` (program) dissociation persists once `K1`'s 28 capped answers are unclipped and harder graphs take written reasoning off the ceiling.
- **Primary Hypothesis (H1):** Tool specification and single-retry feedback account for a large share of `K2` program failures, while genuine looped-depth gains persist on multi-step compositional tasks and indexed hypermedia navigation; batched verifier-gated `pass@k` dominates serial thinking on accuracy per wall-second.

### Aim 2: Three-Surface Adaptation (`S0`, `S_offset`, `D`) and Raw-Logit Cross-Surface Distillation
**Objective:** Establish a principled theory and empirical map of hybrid-model adaptation surfaces—comparing decaying initial states, persistent readout offsets, and weight adapters—and test whether raw-logit distillation consolidates context and state cleanly across surfaces.

- **The Three Surfaces (matched ~4 MB state footprint on Dory):**
  - **`S0` (Initial Recurrent State):** Dynamic, erasable episodic prior at $t = 0$; zero kernel changes; decays sharply over tokens `1–128`.
  - **`S_offset` (State-Offset Readout, Kang et al. 2025):** Permanent, read-only associative memory added linearly outside the recurrence kernel ($\hat{y}_t = S_t q_t + S_{\text{offset}} q_t$); zero distance decay; never perturbs recurrent transition dynamics; hot-swappable per batch lane.
  - **`D` (LoRA Weight Adapter):** Stationary per-token weight update; expressive for syntax/procedures; vulnerable to forgetting, over-sharpening, and (on looped Dory) non-foldable across visits.
- **Key Experiments:**
  1. **Pilot 1 — `S0` vs. `S_offset` vs. `D` (and `S0 + S_offset`):** Head-to-head on Dory 2.0 4B (`K4` and `K1`) and Qwen3.5-4B across short (`5–64`) and extended (`257–2,048`) horizons, `LOGIC-V2`, `PTC`, and pointer retention (see `reports/PILOT-STATE-OFFSET.md`).
  2. **Context Distillation (Long Prefix $\to$ `S0` / `S_offset`):** Compress 1,000–2,000-token tool/rule prefixes into `S0` and `S_offset` via top-$k$ raw-logit KL/JSD, benchmarked against the zero-training `S0_snapshot` analytical baseline (isolating how much missing attention KV optimization can recover).
  3. **State-to-Weight Consolidation (`S0` / `S_offset` $\to$ `D`):** Drain a strong state adapter into `D` (with `S0 = 0`) via raw-logit self-distillation (off-policy KL and on-policy GKD), testing whether consolidation preserves `S0`'s low-forgetting / `.equals()`-free behavior, outlasts `S0` at long horizons, and permits sequential skill stacking (`D_A + S0_B`).
- **Primary Hypotheses (H2a–H2c, updated 2026-12-30):**
  - *(H2a — partially refuted under CE, reframed by KL)* Under hard-label CE, `S_offset` did **not** widen Qwen3.5-4B's safe LR basin or beat `S0` on joins (`24` vs `31`, and `0/40` with `D`). Under soft-logit KL (Stage B1), however, `S_offset` (`O KL 3e-6`) avoided `S0`'s decay-induced array-arg errors (`2/40` vs `21/40`) and eliminated drift (`-0.00458` BOS).
  - *(H2b — confirmed in Stage B1 `07256c1`)* Raw-logit top-64 KL context distillation into `S_offset` (`O KL 3e-6`) retained **92.5%** of prefixed teacher joins (`37/40`) and **98.2%** of teacher PTC (`54/172`) at zero prefix-token cost and `-0.00458` BOS drift, beating both `S0_snapshot` (`27/40`) and hard-target `S0 CE` (`31/40`, `+0.34388` BOS).
  - *(H2c — active in Stage B2)* Raw-logit state-to-weight consolidation (`O KL 3e-6 -> D`) reduces pointer/text forgetting and `.equals()` syntax collapse relative to direct SFT on `D` (`5/40` joins, `35/40` `.equals()`).

### Aim 3: Abductive Hypermedia Mesh & Declarative Executive Control
**Objective:** Integrate Aims 1 and 2 into a cross-platform, privacy-preserving agentic runtime where servers—not prompts—own state, security boundaries, and multi-agent invariants.

- **Core Architecture (detailed in `reports/ABDUCTIVE-HYPERMEDIA-MESH.md`; v0.1 live in `abductive-mesh` `42dcb63` + `looplab/serve_dory.py` `4c93218`):**
  - **Transport & Auth:** Pure-Go `tsnet` capability servers (`meshd`, `srv-wikidata`) over Headscale `Grants` + host-only `psychoscript@0.21.0` `RefTable` IFC and bitemporal `/docs/` + `/board/whatStale` provenance (verified non-interference). *Note: HTTP HATEOAS + 4-tool PTC is the active boundary; an optional thin MCP facade remains an open scope decision.*
  - **Live Local Dory Baseline (`AIM3-DORY-K4-BENCH.md`, `4c93218`):** Frozen BF16 Dory **K4 and K2 both reached 23/28 (82.1%)** (`8.803` / `8.526 GiB` peak MLX), with K2 40.3% faster (`450.0 s` vs `753.5 s`) and batched $B=4$ K4 hitting **8/8** on `cross-service`. Lockstep $B=4$ batching exposed a length-bias hazard under `counts[sig] >= 2` early collapse (short failing lanes canceling longer winning repairs), and `serve_dory.py` now supports both `--s0-path` and `--s-offset-path` with named per-request adapter selection.
  - **Next Aim 3 Gaps:** Harder unhinted / multi-turn `keep_refs` compaction suite (`C1`, moving frozen K4 off the 82% ceiling) and cross-model `Qwen3.5-4B` verification on `abductive-mesh`.
- **Primary Hypothesis (H3):** Combining indexed abductive hypermedia, mechanical Datalog gates, and verifier-gated batched sampling with a single calibrated `D` + hot-swappable `S0`/`S_offset` portfolio achieves higher multi-step reliability and lower latency/cost than flat-schema cloud-prompted baselines while guaranteeing non-interference across clearance boundaries.

---

## 4. Phased Execution & Resource Plan

| Phase | Focus | Hardware | Status / Milestone |
|---|---|---|---|
| **Phase 0** | `RAZER-UPDATE-08` (Paper B review runs) & `s0-evo` PG vs. Evo JSD arms | RTX 4090 + 16 GiB Mac | **Complete** (archived in `runs/s0-evo`) |
| **Phase 1** | Aim 1 causal audit (`run_rules` doc×retry×example, Qwen owner-call & A4 overlap, Dory `B2` & card-sampling controls) | Mac MLX + RTX 4090 | **Complete** — Paper A (`d0c0b27` / `main` `46ffed1`, 16p, 949 literals, 63 exact tests) |
| **Phase 2** | Aim 2 Pilot 1 Stage A (`00d1455`), Stage B1 Context $\to$ State (`07256c1`), Stage B2 State $\to$ Weight (`O KL 3e-6 -> D`) | RTX 4090 (primary) + Mac MLX | **Stage A & B1 Complete; Stage B2 In Flight** |
| **Phase 3** | Aim 3 Go/`tsnet` + Mangle `abductive-mesh` (`42dcb63`), batched/offset `serve_dory.py` (`4c93218`), harder `keep_refs` suite (`C1`) & Qwen3.5-4B check | Local mesh (Mac + Razer + Headscale) | **v0.1 Live (`23/28` Frozen K4/K2); `C1` Hard Suite & Qwen Check Next** |

---

## 5. Future Efficiency & Mobile Deployment Route

For memory- and bandwidth-constrained **mobile and edge devices**, two follow-on compression routes build directly on Dory's `14-24-14` architecture and Aim 2's raw-logit distillation pipeline:

- **ReLU² FFN-Splitting MoE + Mixed-Precision QAT (Zero RAM Growth, Faster `K4` Decode):**
  - Because Dory's 10 looped ReLU² FFNs are streamed **4× per token** at `K4` and are naturally sparse, partitioning existing FFN neurons into fine-grained routed experts (16–32 experts, top-4–6 active) keeps total parameters at **1.0× dense** while cutting active FFN weight reads by ~2.5×–3×.
  - Pairing **4-bit QAT** on the routed FFN experts with **8-bit / BF16** on the 11 GDP recurrent projections, decay gates, and 3 attention layers (preventing recurrent error accumulation) targets a **~2.5–3.2 GB** footprint suitable for modern mobile RAM budgets, recovered in a single multi-day top-$k$ raw-logit self-distillation pass against frozen BF16 Dory `K4`.
  - **10-minute zero-training gate (run first):** Profile frozen Dory `K4` to measure per-layer ReLU² zero rates, neuron co-activation clustering, and per-visit specialization ($k \in \{1..4\}$) before committing multi-day distillation compute.
- **LoRA-MoE (`D_1..D_E` + lightweight router):** Keep in reserve strictly for regimes where 5–15 conflicting syntaxes/procedures must co-exist in a single generation stream and a single calibrated `D` + hot-swappable `S0`/`S_offset` portfolio hits destructive interference.
