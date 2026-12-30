# Three-Paper Experimental Roadmap & Related-Work Design Plan

Supersedes `TWO-PAPER-ROADMAP.md`. Following two external peer reviews of the first-draft preprint (`paper/main.tex`) and Sprint 05–06 findings, `dory-loop-lab` is split into **three focused, self-contained papers**, cleanly separating:
- **Paper A:** Frozen PTC auditing, Datalog symbolic offloading, and looped depth (`K=1..4` + `Qwen3.5-4B`). *Zero HATEOAS, zero `S0`/PEFT.*
- **Paper B:** Complementary state-and-weight adaptation (`S0 + D`) in looped hybrid models. *Zero HATEOAS.*
- **Paper C:** Abductive hypermedia interfaces, server-managed state, and root-set context compaction for long-duration tasks.

---

## Paper A · Auditing Programmatic Tool Calls and Looped Depth in Small Language Models

**Status:** **Complete & verified** (`d0c0b27`, consolidated into `main` at `46ffed1` and `mac/papers` at `00feb5b`: 16 pages, 4 vector figures, zero warnings, 949 numerical literals, 63 exact paired tests). Central claim narrowed to **depth-dependent executable tool use under incomplete demonstrations** (worked owner example lifts both K2 & K4 to `40/40`; `B2` collapses `320/320`; `A4` K4 greedy `13/40`, sampled thinking `14/40`, `pass@4` `18/40` vs. resolved Qwen `4/40` at 8,192, $p = 0.00635$, and `6/40` at 32,768, $p = 0.02148$).

**Core thesis.** Standard execution-graded tool benchmarks conflate evidence obedience, syntax, truncation, and shortcut-prone answers with grounded programmatic tool use. Across frozen 4B hybrid models (`Dory 2.0 4B` and single-pass `Qwen3.5-4B`), both follow supplied evidence near-perfectly (`84/84`) yet suffer a severe autonomous-retrieval cliff; symbolic offloading to an embedded Datalog engine is strongly task- and model-dependent once matched against extended reasoning; and within Dory, deeper looping (`K=1..4`) and verifier-guided `pass@4` expose substantial latent headroom—while mechanistic ablations test how much of the depth lift comes from iterative computation versus budget-conditioned adapters.

### Related Work Directly Informing Experimental Design
- **Code as Action & Programmatic Tool Use:** PAL (Gao et al., 2023), Program-of-Thoughts (Chen et al., 2023), ReAct (Yao et al., 2023), Toolformer (Schick et al., 2023), and **CodeAct** (Wang et al., 2024).
- **Stateful Policy & Hazard Evaluation:** **ToolSandbox** (Lu et al., 2024, `arXiv:2408.04682`), **$\tau$-bench** (Yao et al., 2024) / **$\tau^2$-bench** (Barres et al., 2025), and **ST-WebAgentBench** (Levy et al., 2024, *Completion-under-Policy*).
- **Knowledge Conflict & Symbolic Offloading:** **Longpre et al. (2021)**, **Logic-LM** (Pan et al., 2023, `arXiv:2305.12295`), **LINC** (Olausson et al., 2023), and **NeuroLog** (Rawat, 2026, `arXiv:2606.00669`).

### Experimental Matrix (Mac-Led, Frozen Inference Only)

| Exp | Status | Summary & Key Controls |
|---|---|---|
| **A1. Matched-Format Evidence Control** | Done (`3fdc904`), lifted to `1,024` in Sprint 07 | Supplied 5-choice, supplied free-form, and supplied program (`84/84`, `20/20` switches) vs. autonomous program (`14/84` Dory K4, `0/84` K2 & Qwen; $p = 7.63 \times 10^{-6}$). Proves the cliff is autonomous acquisition/grounding, not copying or syntax. |
| **A2. Hardened Symbolic Offloading vs. Matched-Budget CoT** | Done (`ca5233c`), lifted to `1,024` in Sprint 07 | Intermediate-node decoy owners + order-reversal invariance (`80` worlds, 3–6 hops). Reversed original ranking at `192` tokens (`CoT 77.5%` > `Logic 61.3%` on K4; Qwen `Logic 81.2%` vs. `40/40` capped CoT joins). Sprint 07 lifts both arms to `1,024` tokens with `192 → 512 → 1,024` virtual budget curves. |
| **A4. Depth Mechanism & Decoding Audit** | Done (`036decd`), lifted to `1,024` / `8,192` in Sprint 07 | `K2 → K4` one-shot PTC (`12/163 → 36/163`, `24/0`, $p = 1.19 \times 10^{-7}$; template-clustered $p = 0.03125$); `oracle pass@4` (`18/40` K4 vs. `4/40` greedy, $p = 0.000122$). Sprint 07 lifts thinking to `8,192` tokens and reports compute-matched `K2 pass@2` vs. `K4 greedy`. |
| **A5. External Non-Looped 4B Peer (`Qwen3.5-4B`)** | Done (`ecf47a5`), lifted in Sprint 07 | Frozen BF16 `Qwen/Qwen3.5-4B` under identical prompts and graders. Generalizes the autonomous-retrieval cliff; exposes model-dependent trade-offs (K4 leads one-shot PTC `36` vs. `9`; Qwen leads programmatic joins `34/40` vs. `9/40`). |
| **A6. Full `K=1..4` Depth Curve & Conditioning Ablations** | Running (Sprint 07) | Adds `K1` (single-pass Dory) and `K3` on `A1` + `A2`, plus zero-training `K4@2` (early-exit) and `K2-as-K4-tail` (terminal-conditioned 2-pass) to separate iterative computation from `budget=4/4` adapter conditioning. |

---

## Paper B · Complementary State-and-Weight Adaptation (`S0 + D`) in Looped Hybrid Models

**Status:** Base manuscript compiled (`papers/paper-b`, 18 pages sharing `papers/refs.bib`). Follow-on **Pilot 1 Stage A (`00d1455`, 114 fits)** and **Stage B1 Context $\to$ State KL (`07256c1`)** are complete: Stage A showed `O` (`S_offset`) underperforms under hard CE (`0/40` joins with `D`) and Dory `K1` gets `0/40` joins across all arms; Stage B1 showed **`O KL 3e-6`** reaches **`37/40` joins (`+29/-0` vs. Frozen)**, **`54/172` PTC**, and **`-0.00458` BOS drift** (vs. `S0_snapshot` `27/40`, `S0 KL` `18/40` / `68` PTC, `S0 CE` `31/40` / `+0.34388` BOS). **Stage B2 (`O KL 3e-6 -> D` consolidation)** is active on the Razer.

**Core thesis.** In a looped hybrid recurrent-attention model (Dory 2.0 4B), optimizing initial recurrent states (`S0`, `2.16M` params, zero extra inference FLOPs) and per-token rank-8 LoRA (`D`, `11.80M` params) acts on **complementary** surfaces: `S0` excels on math/code trajectory steering and preserves pointer retention, while `D` excels on prose/tool-use and later positions. Their joint combination (`S0 + D`, `13.96M` = `0.35%` extra params) outperforms every standalone, MoE-routed, and starting-state baseline—including after per-arm LR tuning—while `Search-R1`-masked PTC SFT exposes a sharp boundary between near-zero validation loss / `80/80` logic mastery and held-out workflow generalization.

### Related Work Directly Informing Experimental Design
- **State-Based PEFT on SSMs & Hybrids:** **Galim et al. (2024 / ICML 2025, `arXiv:2410.09016`)** (proved Prefix-Tuning on pure SSMs is upper-bounded by Initial State Tuning), **State-offset Tuning** (`arXiv:2503.03499`), **S0 Tuning** (Young, 2026, `arXiv:2604.01168`), **PrefixMemory-Tuning** (`arXiv:2506.13674`), and **Where Should LoRA Go?** (`arXiv:2604.22127`).
- **Prompt / Prefix Baselines on Attention Layers:** **Prefix-Tuning** (Li & Liang, 2021) and **Prompt Tuning** (Lester et al., 2021).

### Experimental Matrix (Razer-Led)

| Exp | Status | Concrete Design & Findings |
|---|---|---|
| **B1. Per-Arm LR Sweep (3 Seeds)** | **Complete** (`razer/paper-b-controls`) | Tuned `S0` (`3e-4`: `2.95636`) beats tuned `D` (`1e-3`, top of grid: `2.95874`); **`S0 + D`** (`3e-4`) leads at **`2.95249`** (paired 95% CI excludes zero vs. `S0`, straddles zero vs. `D`). |
| **B2. Starting-State Baselines** | **Running** (`razer/paper-b-controls`) | Deterministic matched-recipe comparison at `1e-4`: shared `S0` (`2.96356`, `~0.5 s/step`) vs. per-visit `S0` (`2.96230`, 4× params) vs. BOS-only (`3.12003`) vs. 704-token parameter-matched soft prompt (`~3.0 s/step`, 6× slower). |
| **B3. 512-Token Control & Elastic Depth (`K=1..4`)** | **Queued** (`razer/paper-b-controls`) | Matched 125-step 512-token vs. 64-token-reset control, absolute NLLs across `5–64`, `65–128`, `129–256`, `257–512`, and `K=1..4` elastic-depth retention of K4-adapted `S0 + D`. |
| **B4. Phase 2 PTC SFT (`Search-R1` Masking)** | Done (`ec5136b`) + confirmatory evals queued | Zero-shot K4 `/172`: Frozen `2` → `S0 48` (pointer **`76/76`**) → `D 82` → **`S0 + D 85`** (seed 422: `83`); all 8 adapted checkpoints pass **`80/80` strict logic**; `19/20` PopQA-tail; weak held-out workflow transfer motivates future execution-graded RL (`Search-R1`/GRPO). |
| **B5. Cross-Architecture `S0 + D` (`Qwen3.5-4B`)** | Optional follow-up | Replicate `S0`, `D`, `S0 + D` 64k screen on single-pass `Qwen3.5-4B` to test whether additive stacking replicates without looping. |

---

## Paper C · Abductive Hypermedia Interfaces, Server-Managed State, and Root-Set Context Compaction

**Status:** Opening interface results (`A3`) and **v0.1 Go/`tsnet` + Mangle + Psychoscript mesh (`abductive-mesh` `42dcb63` + `serve_dory.py` `4c93218`)** are live; harder unhinted / multi-turn `keep_refs` compaction (`C1`) and Qwen3.5-4B cross-model verification are next.

**Core thesis.** For long-duration agentic tasks in small local models, how external **state servers** (project, file, task-list, and calendar servers) structure tool affordances, explain blocked preconditions via **logic-programmed abduction**, and compact conversation history via **root-set reference preservation** (`exec.compact_view({ keep_refs })`) matters as much as raw model scale—yet interface design interacts sharply with model priors.

### Opening Results Already in Hand
- **Dory K4 (`HATEOAS-CONFIRMATORY.md`, pre-hashed `n=60`/arm):** `Flat 15/60` (`69,797` tokens) → `Page without hints 29/60` (`52,700` tokens, $p = 0.00661$) → **`Page with index 57/60`** (`37,012` tokens, $p = 3.08 \times 10^{-11}$ vs. Flat, $p = 7.66 \times 10^{-7}$ vs. unhinted).
- **Model × Interface Interaction (`EXTERNAL-QWEN35-4B.md`):** On `Qwen3.5-4B`, the ranking **reversed** (`Flat 29/60` > `Indexed Page 8/60` > `Unhinted Page 0/60`, $p = 0.000753$), and **neither model ever called `whyBlocked` autonomously** (`0` calls across all frozen and adapted runs).
- **Live `abductive-mesh` v0.1 (`AIM3-DORY-K4-BENCH.md`, `4c93218`):** Frozen BF16 Dory **K4 and K2 both scored 23/28 (82.1%)** (`8.803` / `8.526 GiB` peak MLX, 8 `/whyBlocked` recoveries, 2 idempotent replays, IFC blocks verified; K2 ran 40.3% faster at `450.0 s` vs `753.5 s`), and batched $B=4$ K4 reached **8/8** on `cross-service`. Lockstep $B=4$ exposed a length-bias cancellation hazard under `counts[sig] >= 2` (canceling longer valid repairs), motivating both a higher collapse threshold and a harder unhinted `keep_refs` benchmark off the 82% ceiling.

### Planned Core Experiments (C1–C3)

| Exp | Core Question | Concrete Design |
|---|---|---|
| **C1. Root-Set Context Compaction (`keep_refs`)** | Does explicit reference-pinned compaction beat prose summarization on long-duration multi-turn tasks? | Build a multi-turn long-horizon benchmark (inspired by `CompAct-Bench` `arXiv:2611.25673` and `COMPINT`, where prose summarization drops constraints ~6× more often) comparing sliding-window truncation, LLM prose summarization, and `exec.compact_view({ keep_refs })` backed by server-side state handles. |
| **C2. Server-Side Logic Programming & Abductive Interfaces (`whyBlocked`)** | What unlocks autonomous precondition discovery and recovery across models? | Use Datalog-backed state servers to synthesize minimal **abductive** precondition plans on blocked calls; compare passive `whyBlocked` endpoints vs. proactive structured block feedback vs. lightweight SFT/RL for abductive recovery across Dory and Qwen. |
| **C3. State-Server Taxonomy & Offline Consolidation** | Which server abstractions (project, file, task list, calendar) work best for which workflows—and does episodic-to-semantic consolidation help? | Evaluate matched multi-step tasks across distinct stateful server designs and test whether offline consolidation of verified execution traces improves subsequent session reliability. |

---

## Presentation & Reporting Checklist (All Three Papers)

- Remove all internal lab-notebook jargon (`RAZER-UPDATE-*`, `MAC-SPRINT-*`, `Sprint 04`, `curve-v1`, `mix-v1`, `minefield`, arms `C`/`D` without `A`/`B`).
- Keep **zero** HATEOAS / page-interface discussion in Papers A and B; keep **zero** `S0`/PEFT discussion in Paper A.
- Replace *"orthogonal"* with *"complementary"* or *"disjoint."*
- State chance rates, absolute baselines, truncation rates by `K`, and paired exact tests (McNemar / clustered sign test) for every main table; trim false precision to 3–4 significant digits consistent with CIs.
- Keep all work-specific examples strictly out of the public repository and all three papers.
