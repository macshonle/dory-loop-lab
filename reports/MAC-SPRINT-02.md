# Mac Sprint 02 · S0 Decay Check, Psychoscript PTC Harness, and Local Datastore

## Execution record

The starting plan was `a396e0e1a9dad7a23a2c0ac6ea3754e45d3e2895`. The three implementation commits are independent checkpoints in the following order. Each report contains commands, controls and limitations.

| Mission | Commit | Measured result |
|---|---|---|
| [S0 on longer windows and depth](S0-DECAY.md) | `cfdf70584caafda1d3d2863a32714c4f8c56b7b3` | S0 saved 0.06703 nats at positions 5–64 and 0.02203 at 257–512 relative to D-bos. No previously correct K4 pointer response was lost. |
| [Psychoscript harness](PTC.md) | `56446dea5bc8c0faed7bb96c24a28da1a025686c` | 88/88 reference programs passed, 0/88 null controls passed. Two identical training-trace builds. |
| [Local datastore and evidence probe](STORE.md) | `65f3ed03db2a581d71a798bc9f104d7e3415a200` | 115,512 triples, 10,142 reference chunks and records. Two byte-identical builds. Frozen Dory followed 20/20 edits when the host supplied the current value. |

The only new fit on the Mac was 32 steps of S0-bos. All long training stays on the Razer. The program grader and read-only store are ready for a model-authored script baseline. For that baseline, separate retrieval misses, script failures, unnecessary writes and wrong final answers. Keep the USGS and counterfactual panels out of training and prompt selection.

### Verification

From the repository root, install the [pinned PTC runtime](PTC.md) first. The CPU suite passed 154 tests and skipped six optional Metal tests. All six passed in a separate MLX environment with the retained checkpoints and the GPU free.

```sh
python -B -m unittest discover -s tests -v
DORY_TEST_METAL=1 DORY_S0_ARCHIVE=runs/sprint-03 DORY_MLX_DIR=../dory2/bf16 ../ouro/.venv/bin/python -B -m unittest tests.test_mac_history tests.test_mac_s0 tests.test_decay_mlx -v
```

## Original proposal

**Strategic pivot.** Information-theoretic scaling laws (~2 bits/param for factual storage) and our Sprint 01 diagnostics point to a sharper, higher-upside thesis for Dory 2.0 4B on an **8–12 GiB** inference budget:

- **Move facts to CPU + disk:** Keep encyclopedic knowledge, API manuals, and security advisories in a live-updatable local datastore rather than trying to pack trivia into 4B weights.
- **Spend Dory's 4-pass looped depth + lightweight adapters on procedure:** Use Dory 2.0's 256K context, multi-hop depth (`22 → 48` on 3-hop pointer chains), and compact adapters (`S0`, `static D`, `shared`/`pass_router`, and later 4-bit quantization-residual experts or PrefixMemory-Tuning) to write **Programmatic Tool Calling (PTC)** scripts in Psychoscript that query, filter, paginate, and compose results from local MCP tools.

## Sprint 01 Takeaway: Why S0 Tuning Needs One Fast Check First

In [CONTROLS.md](CONTROLS.md), 32-step `S0 Tuning` (`2.16M` params, zero extra inference FLOPs) beat `Static D` (`11.80M`) by **0.07198 nats** on unmarked `5–64` (`3.05051` vs. `3.12249`) and **0.07580 nats** under BOS evaluation (`3.06159` vs. `3.13739`), retaining **0.05987 nats** through `33–64` while training 2.3× faster.

Before over-interpreting `S0`, we need to test whether GDP's exponential decay washes `S0` out at realistic PTC/RAG context lengths (256–512+ tokens), and whether `S0` preserves or improves Dory's pointer-chain depth.

## Ordered Sprint 02 Missions (Mac)

Keep long multi-seed 64k and 1M training on the Razer. Use this Mac for one fast `S0` diagnostic check, the Psychoscript PTC harness, and the CPU+disk datastore.

### Mission 1 · `S0` Long-Context Decay & Depth Sanity Check (Fast MLX Check)
- Evaluate the saved 32-step `s0`, `D-bos`, and `frozen` checkpoints on **256-token and 512-token** held-out FineWeb-Edu windows (BOS-prepended), reporting paired NLL across bands: `5–64`, `65–128`, `129–256`, and `257–512`.
- Train one 32-step **`s0-bos`** fit (and optionally `s0 + D-bos` if trivial) to verify whether `S0` still dominates when trained with BOS.
- Score `s0` on the upgraded `looplab/pointers.py` panel at independent `K=2` and `K=4` (preserving all 5 letter scores and continuous paired margins) to check for any depth regression.
- Summarize in `reports/S0-DECAY.md`.

### Mission 2 · Psychoscript PTC Harness & Verifiable Workflows (`looplab/ptc/`)
- Pin `anomalyco/psychoscript` (MIT) in a clean, deterministic wrapper that shadows `Math.random`, `Date.now`, `new Date`, and `crypto.randomUUID` in `globals`, enforces `timeoutMs` / `maxOutputBytes`, and strips `Host.fail` `suggestions[]` on held-out evaluation splits.
- Expose small, composable MCP-style lookup primitives designed for multi-step scripts (rather than monolithic raw queries):
  - Knowledge graph: `search_entity(name)`, `list_properties(qid)`, `query_sparql(query)`
  - Programming & security: `search_docs(query, source)`, `lookup_cwe(id_or_keyword)`
  - Stateful workflow fixtures: at least one idempotent read + one non-idempotent write per workflow, scored with **milestone + minefield** state/trace assertions (penalizing blind retries and forbidden writes, per ToolSandbox `arXiv:2408.04682`).
- Build deterministic verifiable task generators supporting:
  1. **Held-out workflow templates + randomly renamed APIs/arguments** (with updated docs).
  2. **Trace export with explicit retrieved-token loss masks** (Search-R1 style, `arXiv:2503.09516`) and RAFT-style distractor chunks (`arXiv:2505.01307`) so future SFT/RL trains *querying and synthesis* rather than memorizing disk text.

### Mission 3 · Local CPU + Disk Datastore (`data/store-v1`, Permissive Licenses Only)
- Build a reproducible, checksum-pinned CPU+disk datastore builder (same isolated `uv` discipline as `curve-v1` and `mix-v1`; keep raw data and indexes out of git):
  1. **General knowledge slice (Wikidata CC0):** Entity/label/property search index (SQLite FTS5 / Tantivy) + structured triple store (SQLite/DuckDB or QLever-ready export) supporting fast CPU queries.
  2. **Programming & security slice:** Pinned Python 3.13.5 stdlib docs (PSF-2.0) + structured **MITRE CWE** catalog indexed for exact ID/symbol lookup and BM25 lexical search, with an incremental update path that requires zero model retraining.
- Build **two mandatory anti-memorization evaluation splits** directly into the datastore:
  1. **PopQA long-tail + post-cutoff time-split:** Verifies answers come from disk rather than parametric weights.
  2. **Counterfactual datastore edits:** Modifies specific facts, API signatures, or CWE entries on disk and verifies that Dory follows the updated store rather than stale weights.

## Parallel Razer Track (After `RAZER-UPDATE-02.md`)
Once the Razer finishes its current queue (`RAZER-UPDATE-02.md`), pull `mac/curve-v1` (`10a00ce`+) and run the clean 64k re-screen before any 1M commitment:
1. Verify the fused CUDA GDP kernel with 65-token BOS inputs and nonzero `S0` initial states.
2. Run a confound-free 64k screen on both `curve-v1` and `mix-v1` with **cosine LR + `--bos` + `--balance-mode bias`** comparing `S0`, `D8`, `D64 rsLoRA`, `shared`, `pass_router`, `replay`, and `separate`, gated by `looplab/pointers.py` at independent `K=2` and `K=4`.
3. Only after that screen—and once Mission 2 & 3 ship—evaluate **4-bit quantization-residual routed experts + BF16-Dory KL retention** and **PrefixMemory-Tuning (PMT)** on the Psychoscript + datastore benchmark.
