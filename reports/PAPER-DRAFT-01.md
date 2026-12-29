# Paper Draft 01 Specification · arXiv Preprint (`paper/`)

**Goal.** Write a clean, publication-style first draft of an arXiv preprint in `paper/` (`paper/main.tex`, `paper/refs.bib`, and clean vector figures) synthesizing the verified empirical findings of `dory-loop-lab` through Sprint 04 (`e7f4f57`), with clearly marked placeholder slots for `RAZER-UPDATE-03.md` (currently running on the Razer) and Phase 2 PTC adaptation.

---

## Working Title

**Orthogonal State-and-Weight Adaptation and Symbolic Offloading for Looped Hybrid Language Models**

*(Focus: `S0 + D` PEFT, Local Non-Parametric Datastores, Hypermedia Affordances, and Datalog Fixpoint Offloading on Dory 2.0 4B)*

---

## Format & Style (Modern arXiv ML Preprint)

- **Layout:** Clean single-column `article` (10pt or 11pt, 1-inch margins, modern preprint header with title rule, author placeholder, abstract box or centered abstract, `microtype`, `booktabs`, `amsmath`, `amssymb`, `hyperref`, `xcolor`, `natbib` with `abbrvnat` or `plainnat`).
- **Length target:** ~8–10 main pages + references + concise appendix (reproducibility hashes, failure taxonomy definitions, prompt/contract overview).
- **Figures (2–3 clean, publication-grade vector figures generated from committed report numbers):**
  1. **`S0` Long-Context Persistence:** `S0` and `S0-bos` NLL gain over `D-bos` across positions `5–64`, `65–128`, `129–256`, `257–512` (showing the plateau at `~0.022` nats from `S0-DECAY.md`).
  2. **Autonomous PTC Failure Decomposition:** Stacked bar comparing `K=2` vs. `K=4` (0-shot and 1-shot) across the 6 failure buckets from `PTC-BASELINE.md`.
  3. **Datalog Depth Offloading & Order-Invariance Audit:** Hop-by-hop (`3..6` hops) accuracy comparing Direct K4 vs. Logic K4 vs. Order-Invariant Hardened Logic (`LOGIC-PTC.md` and `LOGIC-INVARIANT.md`).
- **Build & Hygiene:** Compile with `latexmk -pdf` or `pdflatex` + `bibtex` if TeX is installed on the Mac; if TeX is unavailable, run a Python verification check confirming balanced environments, zero undefined `\ref`/`\cite` keys, and clean BibTeX entries. Add TeX build artifacts (`*.aux`, `*.log`, `*.out`, `*.bbl`, `*.blg`, `*.fls`, `*.fdb_latexmk`, `*.synctex.gz`) to `.gitignore` so only clean sources (and vector figures if small) are committed.

---

## Core Contribution Narrative

1. **Information-Theoretic Division of Labor for 4B Looped Models:** Rather than packing encyclopedic facts into 4B weights (~2 bits/param capacity limit), separate **non-parametric factual storage** (a 21 MiB local CPU SQLite+FTS5 datastore serving 72,370 Wikidata entities, 115,512 triples, 9,158 Python docs, and 984 CWEs in 7–176 µs) and **deductive fixpoint reasoning** (a 2.33 µs CPU Datalog evaluator) from **parametric procedural orchestration** via strict Programmatic Tool Calling (PTC) in confined Psychoscript.
2. **Orthogonal State-and-Weight PEFT (`S0`, `D`, and `S0 + D` vs. MoE-LoRA):** On NVIDIA Nemotron-Labs Dory 2.0 4B (`14-24-14` looped hybrid with 11 Gated DeltaProduct layers):
   - Optimizing only the 11 initial GDP states (`S0`, `2.16M` params, **zero extra inference FLOPs**) beats `11.80M` static LoRA `D` in 32-step diagnostics (`CONTROLS.md`), retains ~1/3 of its advantage through **512 tokens** (`+0.02203` nats at `257–512`, flattening rather than decaying to zero), and preserves every frozen K4 pointer-chain answer (`S0-DECAY.md`).
   - Reserve a clearly marked `\todo{...}` table/subsection for the full 64k multi-seed Razer results (`RAZER-UPDATE-03.md`: `S0 + D` stacking vs. `D`, `D64`, `shared`, `pass_router`, and `S0 + pass_router` on `curve-v1` and `mix-v1`, plus K2/K4 continuous pointer margins).
3. **Diagnostic Dissection of Autonomous PTC, Hypermedia Affordances (HATEOAS), and Datalog Offloading:**
   - **Evidence obedience vs. autonomous retrieval:** Frozen Dory 2.0 K4 follows host-supplied datastore evidence `64/64` and switches `20/20` on counterfactual edits (`STORE.md`), yet drops to `20.9%` (`36/172`) when authoring Psychoscript autonomously (`PTC-BASELINE.md`). Looped depth (`K=2 → K=4`) triples 1-shot accuracy (`12/172 → 36/172`, 24 gains / 0 regressions), while 1-shot eliminates syntax errors (`205/344 → 5/344`), isolating **schema/grounding (`85/172`)** and **state/retry discipline (`20/172`)** as the true training targets.
   - **Hypermedia-driven affordances (HATEOAS):** After isolating binding and return-contract sensitivity (`HATEOAS-AB.md`), replacing flat tool schemas with contextual rendered pages and uniform collection operations raises frozen K4 accuracy from **`3/18 → 11/18`** on the original panel and **`4/9 → 9/9`** on partial/blocked workspaces while cutting prompt tokens by **26.5%** (`HATEOAS-V2.md`).
   - **Datalog fixpoint offloading & order-invariance auditing:** Offloading 3–6 hop graph traversal to a 2.33 µs CPU fixpoint engine lifts frozen K4 from **`21/80` (26.25%) → `65/80` (81.25%)** (`40/40` reachability, `25/40` joins). An order-reversal audit exposes hidden order-dependent shortcuts, tightening joins to `12/40` (`52/80` hardened) and establishing a non-gameable evaluation gate (`LOGIC-PTC.md`, `LOGIC-INVARIANT.md`).
4. **Reproducible, Leak-Free, `Search-R1`-Masked PTC Corpus (`data/ptc-train-v1`):** Byte-identical, 100% execution-verified training corpus (`703` train / `78` val programs, `64,059` supervised tokens, zero loss on retrieved tokens, zero registered evaluation leakage, max 934 tokens with BOS) ready for Phase 2 `S0 + D` adaptation (`PTC-PACK.md`).

---

## Required Paper Structure

1. **Abstract** (concise, quantitative, honest about what is measured vs. pending Phase 2).
2. **Introduction** (the 4B storage-vs.-depth tension, semi-parametric PTC thesis, and summary of contributions).
3. **Architecture & Experimental Setup** (Dory 2.0 4B `14-24-14` hybrid backbone, GDP recurrent state dimensions, K1–K4 pointer instrument, strict Psychoscript 0.21.0 sandbox, and local SQLite+FTS5 datastore).
4. **State-vs.-Weight Adaptation (`S0`, `D`, and Routing Controls)** (`CONTROLS.md`, `S0-DECAY.md`, `RAZER-UPDATE-02.md` cosine/schedule finding, and clearly marked `\todo{RAZER-UPDATE-03.md}` table slot for 64k `S0 + D` + `mix-v1` + K2/K4 pointer margins).
5. **Local Datastore & Autonomous PTC Diagnostics** (`STORE.md` evidence-following/counterfactuals vs. `PTC-BASELINE.md` autonomous authoring + 6-bucket failure taxonomy).
6. **Hypermedia Affordances (HATEOAS) & Datalog Fixpoint Offloading** (`HATEOAS-AB.md` → `HATEOAS-V2.md` binding control and reversal; `LOGIC-PTC.md` → `LOGIC-INVARIANT.md` depth offloading and order-invariance audit).
7. **Verifiable Training Pack & Phase 2 Protocol** (`PTC-PACK.md`, `Search-R1` loss masking, zero-leakage protocol, and planned Phase 2 `S0 + D` evaluation + 4B–9B external baselines).
8. **Related Work** (cover all five threads below with accurate BibTeX citations verified against repo reports and established arXiv IDs):
   - *Looped & hybrid recurrent-attention models:* Dory 2.0 / Elastic Latent Recurrence, GatedDeltaNet / GDP, Mamba-2 / Falcon-H1, Qwen3.5, Reversal Blocking (`arXiv:2612.38583`, noting Dory 1.0 vs. 2.0).
   - *State-based & hybrid PEFT:* `S0 Tuning` (Young, `arXiv:2604.01168`), PrefixMemory-Tuning (`arXiv:2506.13674`), component-aware hybrid LoRA placement (`arXiv:2604.22127`), LoRA / rsLoRA.
   - *Semi-parametric & tool-augmented LMs:* Knowledge capacity scaling (Allen-Zhu & Li, *Physics of Language Models 3.3*), RETRO (Borgeaud et al., 2022), Atlas (Izacard et al., 2022), PopQA (Mallen et al., 2023), RAFT (`arXiv:2403.10131`), Search-R1 (`arXiv:2503.09516`), ToolSandbox (`arXiv:2408.04682`).
   - *Neuro-symbolic & Datalog offloading:* Logic-LM (Pan et al., `arXiv:2305.12295`), NeuroLog (Rawat, `arXiv:2606.00669`).
   - *Context engineering & future extensions:* Briefly cite `ARCHITECTURE-IDEAS.md` concepts (root-set compaction `keep_refs`, episodic-to-semantic consolidation, `PromptEOL` self-embedding, executive delegation) as future work.
9. **Limitations & Future Work** (small diagnostic panels, single-seed Mac diagnostics, synthetic world scale vs. real multi-million-triple disambiguation, autonomous `whyBlocked` discovery still unproven, Phase 2 `S0 + D` PTC training pending).
10. **Appendix** (reproducibility SHA-256 summary table and failure taxonomy definitions).

---

## Strict Grounding & Integrity Rules

- **Ground every number in committed `reports/*.md` files.** Do not invent or extrapolate any metric, p-value, or confidence interval.
- **Mark pending Razer results explicitly** with a visible `\todo{...}` macro (e.g., `RAZER-UPDATE-03.md` 64k `S0 + D` + `mix-v1` + pointer-margin tables and Phase 2 PTC training results) rather than hardcoding unverified chat snippets.
- **Keep the paper strictly public-repo clean:** zero proprietary or work-specific examples.
- **Verify all BibTeX entries:** Use only verified titles, authors, years, and arXiv IDs (check `reports/*.md` first; do not fabricate BibTeX metadata).
