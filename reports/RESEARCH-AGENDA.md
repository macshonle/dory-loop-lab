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

- **Depth–modality dissociation & interface sensitivity (Aim 1 preliminary):**
  - On dependency graphs (`A2`), increasing Dory's loop depth from `K1 -> K2` lifted written joins from `6 -> 36/40` while program joins remained `0/40`; increasing `K2 -> K4` left writing flat (`36 -> 37`) while lifting program joins from `0 -> 11/40`.
  - Auditing traces revealed that `10/11` `K2` misses stemmed from passing an array into `run_rules` under an underspecified tool description, while on `A3` flat tools `K2` outperformed `K4` after one retry (`26` vs `15/60`, $p = 0.0433$) whereas `K4` dominated indexed hypermedia pages (`57` vs `24/60`).
  - On `A4`, direct/sampled execution (`K4 pass@4`: `18/40`; `Qwen pass@4`: `10/40`, `Qwen greedy`: `9/40`) outperformed serial thinking (`K4`: `13/40`; `Qwen` official general preset up to `32,768` tokens: `6/40`), though asymmetric decoding/effort settings and oracle access require matched follow-up controls.
- **Adaptation-surface asymmetry, decay, and rate sensitivity (Aim 2 preliminary):**
  - *Decay horizon (`S0-DECAY.md`):* On Dory's 512-token panel, `S0` lost ~two-thirds of its advantage over `D` in the first 128 tokens (`-0.06703 -> -0.02269` nats) and plateaued through 512 (`-0.02203` nats).
  - *Boundary & rate sensitivity (`B5` / `B5.4` / `RAZER-UPDATE-08`):* On Qwen3.5-4B, removing an artificial EOT boundary dropped frozen NLL by `0.73` nats; `S0`'s interior text optimum (`1e-5`) sat `30×` below `D`'s (`3e-4`). At `1e-4`, `S0` caused `+1.61`-nat text drift; at `3e-6`, `S0` was starved (`18/172` PTC, `54/31` `LOGIC-V2`); at `1e-5`, Qwen `Joint` replicated Dory's `LOGIC-V2` complementarity (`74/80` and `78/80` vs `S0 65`, `D 50`, `Frozen 63`), whereas late-band text complementarity (`257–512`) still did **not** replicate on bare Qwen (`Joint - D = -0.00052` nats, CI spanning zero, vs Dory `-0.01090`).
  - *Hidden failure modes & representation boundaries:* Aggregate loss concealed single-mode bugs (`D-421` retrieved all 40 joins correctly but failed `35/40` on `.equals()`; low-rate Qwen `Joint 421` missed one space before `?value` on `54/84` store trials). Evolutionary and policy-gradient `S0` search (`s0-evo`) showed `S0` cannot enforce hard lexical constraints alone (triggering specification-gaming loopholes such as language-switching to Chinese on lipograms), motivating continuous behavioral priors instead.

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
- **Primary Hypotheses (H2a–H2c):**
  - *(H2a)* `S_offset` eliminates `S0`'s `1–128` decay drop and widens Qwen3.5-4B's safe LR basin relative to `S0`.
  - *(H2b)* Raw-logit context distillation into `S_offset` retains >90% of prefixed teacher execution accuracy at zero prefix-token cost, outperforming both `S0_snapshot` and hard-target SFT.
  - *(H2c)* Raw-logit state-to-weight consolidation (`S0 -> D`) reduces pointer/text forgetting and single-mode syntax collapse relative to direct SFT on `D`.

### Aim 3: Abductive Hypermedia Mesh & Declarative Executive Control
**Objective:** Integrate Aims 1 and 2 into a cross-platform, privacy-preserving agentic runtime where servers—not prompts—own state, security boundaries, and multi-agent invariants.

- **Core Architecture (detailed in `reports/ABDUCTIVE-HYPERMEDIA-MESH.md`):**
  - **Transport & Auth:** Go `tsnet` capability servers over Headscale `Grants` + Information Flow Control (IFC) taint labels and bitemporal provenance.
  - **Abductive Execution & Resumable PTC:** HATEOAS Pages + `/whyBlocked` Datalog explanations + resumable Psychoscript bytecode (`suspend`/`resume`) with At-Most-One Pivot bounded sagas and root-set compaction (`keep_refs`).
  - **Declarative Executive Blackboard:** Six narrow executive capability servers (`artifacts`, `leases`, `telemetry`, `gates`, `witness`, `lineage-dag`) enforcing scope fences, hardware locks, and verifier soundness mechanically via Datalog rules.
  - **Verifier-Gated Escalation & Self-Improvement:** Four-tier local-first ladder (Tier 0 greedy $\to$ Tier 1 batched `pass@4` with early exit $\to$ Tier 2 `S0`/`S_offset` portfolio + `PRUNETIR` transcript pruning $\to$ Tier 3 frontier decision escalation when online), harvesting `(winning_roll, losing_roll)` sibling pairs for offline distillation/PG updates.
- **Primary Hypothesis (H3):** Combining indexed abductive hypermedia, mechanical Datalog gates, and verifier-gated batched sampling with a single calibrated `D` + hot-swappable `S0`/`S_offset` portfolio achieves higher multi-step reliability and lower latency/cost than flat-schema cloud-prompted baselines while guaranteeing non-interference across clearance boundaries.

---

## 4. Phased Execution & Resource Plan

| Phase | Focus | Hardware | Concrete Milestone |
|---|---|---|---|
| **Phase 0 (In flight)** | Complete `RAZER-UPDATE-08` (Paper B review runs) & `s0-evo` PG vs. Evo JSD arms | RTX 4090 + 16 GiB Mac | Lock clean preliminary dataset |
| **Phase 1 (Weeks 1–2)** | Aim 1 causal audit (`run_rules` doc×retry×example, Qwen owner-call audit, Dory budget-signal & card-sampling controls) | Mac MLX + RTX 4090 | Definitive Aim 1 report / paper |
| **Phase 2 (Weeks 3–6)** | Aim 2 Pilot 1 (`S_offset` vs `S0` vs `D` + Dory `K1`) & raw-logit Context/State Distillation | RTX 4090 (primary) + Mac MLX | Definitive Aim 2 three-surface & consolidation study |
| **Phase 3 (Weeks 7–12)** | Aim 3 Go/`tsnet` + Datalog blackboard prototype, 4-tier batched escalation harness, and end-to-end `A3+` multi-server benchmark | Local mesh (Mac + Linux + mobile approver) | Open-source prototype + Aim 3 systems paper |

---

## 5. Future Efficiency & Mobile Deployment Route

For memory- and bandwidth-constrained **mobile and edge devices**, two follow-on compression routes build directly on Dory's `14-24-14` architecture and Aim 2's raw-logit distillation pipeline:

- **ReLU² FFN-Splitting MoE + Mixed-Precision QAT (Zero RAM Growth, Faster `K4` Decode):**
  - Because Dory's 10 looped ReLU² FFNs are streamed **4× per token** at `K4` and are naturally sparse, partitioning existing FFN neurons into fine-grained routed experts (16–32 experts, top-4–6 active) keeps total parameters at **1.0× dense** while cutting active FFN weight reads by ~2.5×–3×.
  - Pairing **4-bit QAT** on the routed FFN experts with **8-bit / BF16** on the 11 GDP recurrent projections, decay gates, and 3 attention layers (preventing recurrent error accumulation) targets a **~2.5–3.2 GB** footprint suitable for modern mobile RAM budgets, recovered in a single multi-day top-$k$ raw-logit self-distillation pass against frozen BF16 Dory `K4`.
  - **10-minute zero-training gate (run first):** Profile frozen Dory `K4` to measure per-layer ReLU² zero rates, neuron co-activation clustering, and per-visit specialization ($k \in \{1..4\}$) before committing multi-day distillation compute.
- **LoRA-MoE (`D_1..D_E` + lightweight router):** Keep in reserve strictly for regimes where 5–15 conflicting syntaxes/procedures must co-exist in a single generation stream and a single calibrated `D` + hot-swappable `S0`/`S_offset` portfolio hits destructive interference.
