# Architecture & Research Ideas · Semi-Parametric PTC Ecosystem for Dory 2.0

This note records the durable architectural concepts and standard terminology explored alongside `dory-loop-lab`'s empirical sprints (`MAC-SPRINT-01` through `MAC-SPRINT-04` and `RAZER-UPDATE-01` through `RAZER-UPDATE-03`). Items marked **Tested** have empirical baselines in `reports/`; items marked **Planned** or **Exploratory** are candidates for future phases.

---

## 1. Semi-Parametric Programmatic Tool Calling (PTC) *(Tested)*
- **Core split:** Separate **parametric memory** (4B model weights, dedicated to procedure, syntax, and orchestration) from **non-parametric memory** (a live-updatable CPU + disk **datastore** for encyclopedic facts, API manuals, and advisories, updated without retraining).
- **Strict PTC:** Confine the model to a small, typed Psychoscript host API instead of raw shell/`grep`/line-offset editing.
- **Training hygiene:** Apply **retrieved-token loss masking** (`Search-R1`, `arXiv:2503.09516`) so gradients update only on model-authored scripts and stop markers, paired with **distractor-robust retrieval** (`RAFT`, `arXiv:2403.10131`).
- **Evidence so far:** `STORE.md` (7–176 µs SQLite+FTS5 lookups; `64/64` evidence-following and `20/20` counterfactual switches on frozen Dory 2.0 K4); `PTC-BASELINE.md` & `PTC-PACK.md`.

## 2. Orthogonal Hybrid Adaptation (`S0 Tuning` + `D` LoRA) *(Tested)*
- **`S0 Tuning` (`arXiv:2604.01168`):** Optimize only the initial recurrent states $S_0^{(\ell)}$ across Dory 2.0's 11 Gated DeltaProduct (GDP) layers (`2.16M` params, **zero extra inference FLOPs**, instant task/role switching via small state tensors).
- **Additive stacking (`S0 + D`):** `S0` steers global initial-state trajectories while static LoRA `D` (`11.80M` params) adapts per-token projections. Across 3/3 Razer `curve-v1` seeds (64k, cosine LR), `S0 + D` beat every standalone and routed arm (`-0.00823` nats vs. `D64`, `-0.00217` vs. `S0 + pass_router`) in half the wall time.
- **Escalation path:** Keep base weights frozen for Phase 2 PTC adaptation; reserve selective layer unfreezing (with KL retention) or sparse 4-bit quantization-residual experts only if `S0 + D` plateaus on held-out renamed workflows.

## 3. Hypermedia-Driven Affordances (HATEOAS) & Rule-Derived Capability Index *(Tested)*
- **Progressive disclosure via hypermedia:** Instead of dumping dozens of flat tool schemas into the prompt, the host renders a compact current **"page"** showing key takeaways, typed Psychoscript resource references, and only the contextual **affordances** valid in the current state.
- **Uniform collection protocol:** Expose heterogeneous backends (filesystems, calendars, wikis, documents, query results) through one consistent navigation grammar (`filter`, `sort`, `slice`, `open`).
- **Server-side precondition–effect rules & backward chaining:** Derive both currently callable actions and structured **missing-precondition explanations** (`whyBlocked(action)`) from a single declarative rule table, pointing the agent directly to the producer affordances that satisfy a blocked prerequisite.
- **Evidence so far:** `HATEOAS-V2.md` (Page beat Flat `11/18` vs. `3/18` on original tasks and `9/9` vs. `4/9` on partial/blocked workspaces while using 26.5% fewer prompt tokens).

## 4. Neuro-Symbolic Deductive Offloading (Datalog / Fixpoint Engine) *(Tested)*
- **Two senses of "inference":** Neural forward passes perform *statistical next-token prediction*; a Datalog engine performs **deductive (fixpoint) logical inference**—exact transitive closure, reachability, and multi-way relational joins with zero hallucination.
- **Breaking the 4-pass depth wall:** Offloading unbounded-depth graph traversal and relational joins to a sub-millisecond CPU fixpoint engine (`2.33 µs` median solve) lifted frozen Dory 2.0 K4 from `21/80` (26.25%) to `65/80` (`52/80` under the hardened order-invariant root-verified join grader in `LOGIC-INVARIANT.md`).
- **Unified relational view:** Knowledge-graph triples `(s, p, o)` and program-analysis facts (`Call`, `Def`, `Use`, `Guard`, `Taint`) share the same relational abstraction.

## 5. Executive Function, Context-Isolated Sub-Agents, and Policy Gates *(Planned)*
- **Role separation (same 4B backbone, swappable `S0` priors):**
  - **Coordinator:** Holds the user goal, capability index, compact step summaries, and current top-level page; never ingests raw multi-page logs or bulky artifacts.
  - **Context-isolated workers (`exec.delegate`):** Spawned into clean contexts with explicit `refs` and coordinator-selected `"good_to_know"` hints; return typed summaries + produced refs rather than raw transcripts.
  - **Runtime policy / compliance gate (`exec.check_policy`):** Enforces constraints on mutating calls and returns structured `{ allowed: false, reason, remediation }` feedback instead of stuffing long `"DO NOT ..."` rule lists into every prompt.
  - **Distilled `S0` guardrails *(Exploratory)*:** Periodically distill recurring policy-gate refusals into a worker's `S0` state vector so it acquires the behavioral prior at zero token/FLOP cost while keeping the runtime gate as the hard check.

## 6. Root-Set Context Compaction (`exec.compact_view({ keep_refs })`) *(Planned)*
- **Why free-form compaction fails:** Summarization-based compaction suffers from **constraint erasure** (dropping negative/behavioral rules far faster than task specs) and **identifier drift** (corrupting exact paths, IDs, and failed-attempt records across repeated summaries).
- **Tracing-GC / Working-Set Pattern:** Treat `keep_refs` as an explicit **garbage-collection root set** over typed HATEOAS handles (**restorable pointer-based compression** + **anchored structured state block**). The model declares which handles remain live; the host deterministically re-renders their canonical refs and pinned constraints while sweeping stale payloads out of the viewport.

## 7. Episodic-to-Semantic Memory Consolidation ("Offline Dreaming") *(Planned)*
- **Online breadcrumbing:** At subtask boundaries, escalations, and compactions, emit compact structured **provenance breadcrumbs** (`episode_id`, `topic_refs`, `outcome`, `settled_decision`, `dead_ends`, `raw_ref`).
- **Offline consolidation ("sleep-time compute"):** Periodically distill raw **episodic** chat transcripts into clean **semantic** records in SQLite/Datalog with explicit **`supersedes(new_id, old_id)`** edges and 1-line dead-end warnings, pushing raw transcripts behind a cold pointer.
- **Anti-rumination retrieval:** Default `history.search(...)` queries only consolidated breadcrumbs and non-superseded decisions; verbatim transcripts require an explicit second-hop `open_raw(hist_ref)` drill-down.

## 8. Prompt-Based Self-Embedding (`PromptEOL` / Recycled Backbone Encoder) *(Exploratory)*
- **Concept:** Repurpose the already-resident instruct model as a multi-granularity semantic encoder via **PromptEOL / MetaEOL** prompting (e.g., sinking a term, sentence, text block, or full document into the final hidden state of a prompt such as `"This [unit] described in one word:"`), optionally running at `K=1` or `K=2` loops for speed.
- **Role in the ecosystem:** Primarily a **host-side / ecosystem indexing primitive** rather than raw vectors exposed to Psychoscript:
  - Adds semantic vector search alongside BM25/FTS5 in `data/store-v1` with **zero extra model VRAM**.
  - Powers offline "dreaming" consolidation (clustering, deduplicating, and linking breadcrumbs/episodes).
  - Can be exposed cleanly to HATEOAS+PTC as high-level operations (`store.semantic_search(query, granularity)` or `embed.similarity(ref_a, ref_b)`) while keeping float vectors opaque to the model.
- **Open question to test:** Compare final-token hidden state vs. pooled GDP recurrent state at `K=1..4` on term, block, and document retrieval quality.

## 9. Dynamic Soft-Token Entity Projection ("Open Tokenizer") *(Exploratory)*
- **Mechanism:** Dory 2.0 has a fixed `131,072`-token subword vocabulary with **untied** `embed_tokens` (`131072 × 3072`) and `lm_head` (`3072 × 131072`). An NER pre-pass can splice projected entity-gist vectors directly into `inputs_embeds` (analogous to **xRAG** or VLM multimodal projectors) using a small learned projector aligned to Dory's `3072`-dim input manifold, while host-side handle expansion or ICL handles decoding on the untied output side.
- **Practical priority:** Lower priority than HATEOAS + PTC. When symbolic handles (`proj("helios")`) + 1-line page gists + 10 µs SQLite drill-downs already provide lossless exact details with zero retraining, soft-token projection is only needed if dense recurring background dossiers outgrow text handles.

## 10. Tiered Verification & System One Curation *(Planned)*
- **Tier 1 (Deterministic sandbox):** Execution grading, minefield/policy checks, and order-invariance assertions eliminate broken traces at zero API cost.
- **Tier 2 (System One models — `Jev`, open-weight `Clef`, `Clairic`):** Fast, calibrated non-generative models (`Noul`/`Choice`/`Score` decisions and typed field extraction) screen soft trajectory properties (context isolation, delegation granularity, non-ruminative recovery) and parse messy documents into typed facts at runtime.
- **Tier 3 (Full LLM-as-a-judge):** Reserved for the uncertain middle-confidence band and calibration audits where written diagnostic rationales add value.

## 11. Expanded Strict-PTC Resource Surfaces *(Planned)*
- **Code & analysis:** SCIP symbol navigation + Tree-sitter AST node refs + enhanced SARIF diagnostics + Datalog interprocedural queries.
- **Documents & structured data:** Navigable Word/PDF document trees (`outline`, `get_section`, `get_table`), typed spreadsheet grids (`list_sheets`, `range_view`, `filter_rows`, `recalc`), and a deterministic calculator/expression evaluator.

---

## Open Research Questions

Living list of concrete hypotheses and open questions surfaced so far (to be updated as new sprints run):

1. **Mechanism & horizon of `S0`'s plateau:** Why did `S0`'s advantage over `D-bos` flatten at `+0.022` nats (`129–256` → `257–512`) instead of decaying exponentially—near-1 GDP forget-gate heads, early-token KV caching in the 3 NoPE full-attention layers, or both? Does that plateau survive realistic **2K–8K+ multi-turn PTC horizons**?
2. **Cross-architecture transfer of `S0 + D`:** Does additive `S0 + D` stacking transfer with similar margins to single-pass hybrid recurrent-attention models (`Qwen3.5-4B/9B`, `MiMo-V2.6 9B`, `Falcon-H1-7B`), or does Dory 2.0's 4-pass recurrence specifically amplify `S0`?
3. **Transferable PTC skill vs. template memorization:** After training `S0`, `D`, and `S0 + D` on `data/ptc-train-v1`, how much of the gain transfers to **held-out `--renamed` workflows**, **autonomous USGS/counterfactual lookups**, **order-invariant Datalog joins**, and **autonomous `whyBlocked` discovery**—and how does adapted Dory 2.0 4B stack up against off-the-shelf `Qwen3.5-4B` and `MiMo-V2.6 9B` in the same 8–12 GiB memory envelope?
4. **Multi-granularity self-embedding (`PromptEOL` vs. GDP state):** When repurposing resident Dory 2.0 as a zero-extra-VRAM encoder for terms, sentences, text blocks, and whole documents, does the **PromptEOL final-token hidden state** or a **pooled GDP recurrent state** yield better retrieval—and how does loop count (`K=1..4`) trade speed for embedding quality?
5. **Swappable `S0` role priors & distilled guardrails:** Can separate ~4–8 MB `S0` state vectors serve as instant, zero-FLOP role switches (`coordinator` vs. `worker` vs. `strict-PTC`), and can recurring runtime policy-gate refusals be distilled offline into an `S0` vector to give workers the behavioral "gist" without `"DO NOT ..."` prompt bloat?
6. **Root-set compaction (`keep_refs`) vs. auto-summarization:** On long multi-turn HATEOAS trajectories, how much does explicit `exec.compact_view({ keep_refs })` cut **constraint erasure** and **identifier drift** compared to threshold-triggered prose summarization?
7. **Offline memory consolidation ("dreaming") & anti-rumination:** Does searching consolidated provenance breadcrumbs + `supersedes`-filtered decisions beat raw episodic transcript search on both accuracy and token budget while preventing rumination loops?
8. **Escalation beyond frozen-backbone `S0 + D`:** If `S0 + D` hits a ceiling on held-out PTC generalization—or when compressing the backbone to 4-bit (~2.5 GiB)—does selective layer unfreezing (with BF16 KL retention) or sparse quantization-residual experts recover more headroom per GiB?
9. **Multimodal / VLM bridge:** Once the text + PTC + datastore core is proven, how much value comes from switching to a multimodal hybrid base (e.g., `Qwen3.5-4B/9B` vision) versus keeping a text-only looped core backed by a typed extraction bridge (like `Clairic`) for screenshots, diagrams, and scanned PDFs?

