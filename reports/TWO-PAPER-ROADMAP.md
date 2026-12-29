# Two-Paper Experimental Roadmap & Related-Work Design Plan

> **Superseded:** See [THREE-PAPER-ROADMAP.md](THREE-PAPER-ROADMAP.md) for the active three-paper split (pulling all HATEOAS and server-managed state work into Paper C).

Following two independent peer reviews of the first-draft preprint (`paper/main.tex`), this roadmap splits `dory-loop-lab` into **two focused, self-contained papers** and specifies the exact missing controls, baselines, and related-work grounding needed to make both submission-ready.

---

## Paper A · Auditing Programmatic Tool Calls and Looped Depth in Small Language Models

**Core thesis.** Looped recurrence (`K=2 → K=4`) in a 4B hybrid model yields a strong, zero-regression gain on grounded Programmatic Tool Calling (`12/172 → 36/172`, 24 wins / 0 losses, exact sign test $p < 10^{-6}$), while standard execution-graded benchmarks systematically overcount incidental shortcuts—exposing a wide gap between apparent answer accuracy and valid relational/stateful execution.

### Related Work Directly Informing Experimental Design
- **Code as Action & Programmatic Tool Use:** PAL (Gao et al., 2023), Program-of-Thoughts (Chen et al., 2023), ReAct (Yao et al., 2023), Toolformer (Schick et al., 2023), and **CodeAct** (Wang et al., 2024)—establishes executable code as the action space and motivates comparing direct CoT vs. code actions at matched token budgets.
- **Stateful Policy & Hazard Evaluation:** **ToolSandbox** (Lu et al., 2024, `arXiv:2408.04682`), **$\tau$-bench** (Yao et al., 2024) / **$\tau^2$-bench** (Barres et al., 2025), and **ST-WebAgentBench** (Levy et al., 2024, *Completion-under-Policy*)—motivates separating milestone completion from policy/hazard violations (blind retries, forbidden writes) and reporting paired McNemar / exact sign tests.
- **Knowledge Conflict & Symbolic Offloading:** **Longpre et al. (2021)** (entity-based knowledge conflicts—requires separating evidence-obedience from answer format), **Logic-LM** (Pan et al., 2023, `arXiv:2305.12295`), **LINC** (Olausson et al., 2023), and **NeuroLog** (Rawat, 2026, `arXiv:2606.00669`).

### Required Experiments (Mac-Led, Frozen Inference Only)

| Exp | Reviewer Gap Addressed | Concrete Design |
|---|---|---|
| **A1. Matched-Format Evidence Control** | `STORE.md` (5-choice forced) vs. `PTC-BASELINE.md` (free-form program) confounded retrieval with answer format. | Add a middle condition on the 64 store + 20 counterfactual items: host supplies the retrieved record, model generates a **free-form exact label** (no 5-choice options) and/or a program given the record. Report chance (`20%`) and exact panel breakdown (`64 + 20 + 88 = 172`). |
| **A2. Semantic-Shortcut Join Worlds + Matched-Budget Direct CoT** | Endpoint shortcuts technically satisfied the stated join rule; direct arm got 8 tokens vs. 192 tokens + solver. | Put ownership edges on **intermediate** nodes as well and ask for the **terminal** node's owner (or owner set), so order-dependent shortcuts fail semantically. Add a **192-token thinking/CoT direct baseline** alongside the 8-token direct arm. |
| **A3. Fresh Confirmatory HATEOAS Panel + Producer Ablation** | `n=9`/cell was prompt-tuned on itself; Page bundled formatting with exposing producer hints (`whyBlocked` unused). | Freeze the prompt and evaluate a brand-new held-out panel (`n ≥ 20`/cell) across **3 arms**: (1) Flat, (2) Page without producer hints, (3) Page + Capability Index (`whyBlocked` + producer hints). Separate Turn-1 token savings from retry-count savings. |
| **A4. `K2 → K4` Depth Mechanism & Decoding Audit** | Clarify whether `K2 → K4` gain is fewer truncations/parse errors or better grounded composition; check greedy-only limit. | Report truncation rates by `K`, accuracy conditioned on executable programs at both `K2` and `K4`, paired exact sign tests, plus a small `pass@k` (`k=4`) and thinking-enabled sensitivity check. |
| **A5. External Non-Looped 4B Baseline (`Qwen3.5-4B`)** | Separate looped-depth effects from generic 4B model behavior. | Run frozen `Qwen3.5-4B` (Apache 2.0, 4B GatedDeltaNet hybrid without looping) on the exact same hardened A1–A3 panels. |

---

## Paper B · Complementary State-and-Weight Adaptation (`S0 + D`) in Looped Hybrid Models

**Core thesis.** In a looped hybrid recurrent-attention model (Dory 2.0 4B), optimizing initial recurrent states (`S0`, 2.16M params, zero extra inference FLOPs) and per-token rank-8 LoRA (`D`, 11.80M params) acts on **complementary** surfaces: `S0` excels on math/code trajectory steering while `D` excels on prose/tool-use and later positions, and their joint combination (`S0 + D`, 0.35% extra params) beats every standalone and MoE-routed baseline across 3/3 seeds in half the wall time.

### Related Work Directly Informing Experimental Design
- **State-Based PEFT on SSMs & Hybrids:** **Galim et al. (2024 / ICML 2025, `arXiv:2410.09016`)** (proved Prefix-Tuning on pure SSMs is upper-bounded by Initial State Tuning; combined Sparse Dimension Tuning with LoRA), **State-offset Tuning** (`arXiv:2503.03499`, comparing Initial State, Prefix-Tuning, Prompt Tuning, and per-step State-offset), **S0 Tuning** (Young, 2026, `arXiv:2604.01168`, comparing `S0` vs. LoRA on Qwen3.5-4B and Falcon-H1-7B), **PrefixMemory-Tuning** (`arXiv:2506.13674`), and **Where Should LoRA Go?** (`arXiv:2604.22127`, component-type LoRA placement in hybrids).
- **Prompt / Prefix Baselines on Attention Layers:** **Prefix-Tuning** (Li & Liang, 2021) and **Prompt Tuning** (Lester et al., 2021)—crucial in a *hybrid* model because prefix tokens touch the 3 NoPE full-attention KV caches as well as the 11 GDP recurrent states, whereas `S0` touches only the recurrent states at zero inference overhead.

### Required Experiments (Razer-Led, Building on `RAZER-UPDATE-03.md` + `RAZER-UPDATE-04.md`)

| Exp | Reviewer Gap Addressed | Concrete Design |
|---|---|---|
| **B1. Per-Arm LR Sweep (3 Seeds)** | Shared `1e-4` constant LR could reflect step-size sensitivity rather than capacity/expressivity. | Run a compact log-grid LR sweep (`3e-5, 1e-4, 3e-4, 1e-3`) separately for `S0`, `D`, and `S0 + D` at 16k/64k (cosine LR, `--bos`), reporting 3-seed means + paired intervals at each arm's best LR. |
| **B2. Natural Starting-State Baselines** | Missing prefix/soft-prompt control, BOS-embedding control, and per-visit `S0` ablation. | Compare shared `S0` (`2.16M`) against: (1) **per-visit `S0`** (4× states, matching per-visit `D`), (2) **parameter-matched Prefix-Tuning / Soft-Prompt**, and (3) **BOS-embedding-only tuning** on identical 64k cosine-LR runs. |
| **B3. Absolute Long-Band NLLs & Elastic-Depth Check (`K=1..4`)** | Only relative deltas shown in Figure 1; unclear if K4 training breaks `K=1..3` elastic depth; training at 64 vs. eval at 512 is length extrapolation. | Report **absolute NLLs** for `frozen-bos`, `D-bos`, `S0`, `S0-bos`, and `S0 + D` across `5–64`, `65–128`, `129–256`, `257–512` (and train one 512-token control). Evaluate K4-adapted `S0 + D` at **`K=1, 2, 3, 4`** to verify elastic depth retention. |
| **B4. Confirmatory Phase 2 PTC Transfer (`RAZER-UPDATE-04.md` + Untouched Panel)** | Sprint 03/04 panels were inspected during prompt design; need pre-registered go/no-go gate. | Train `S0`, `D`, and `S0 + D` on `data/ptc-train-v1` (with `Search-R1` loss masking) and evaluate on a **fresh, untouched confirmatory held-out panel** built before scoring. Pre-registered gate: `S0 + D` beats best single adapter on held-out `--renamed` workflows with zero increase in forbidden writes and preserved K4 pointer depth/margins. |
| **B5. Cross-Architecture `S0 + D` Check (`Qwen3.5-4B`)** | Isolate what comes from hybrid recurrence generally vs. Dory 2.0's 4-pass loop. | Run the matched `S0`, `D`, and `S0 + D` 64k screen on single-pass `Qwen3.5-4B` to test whether additive stacking and 512-token persistence replicate without looping. |

---

## Presentation & Reporting Checklist (Both Papers)

- Remove all internal lab-notebook jargon (`RAZER-UPDATE-*`, `MAC-SPRINT-*`, `Sprint 04`, `curve-v1`, `mix-v1`, `minefield`, arms `C`/`D` without `A`/`B`).
- Replace *"orthogonal"* with *"complementary"* or *"disjoint."*
- State chance rates, absolute baselines, truncation rates by `K`, and paired exact tests (McNemar / sign test) for every main table; trim false precision to 3–4 significant digits consistent with CIs.
- Include self-contained descriptions of Dory 2.0's loop conditioning (`K/4` budget code, visit-progress conditioning, `96 × 32 × 64` GDP state shape) and distinguish merged-`D` vs. unmerged inference cost.
