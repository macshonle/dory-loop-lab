# Abductive Hypermedia Capability Mesh · Early Planning & Design

> **Status:** Early planning and design note (exploratory, separate from Papers A and B; informs Paper C and future prototype work). Public-repo safe; uses generic example services only.

## 1. Vision

A group running a private **Headscale** (or Tailscale) mesh should be able to stand up modular, self-hosted capability servers—document stores, search indexes, calendars, issue trackers, home/lab sensors—on **macOS, Windows, Linux, mobile, and embedded devices**, and let both **local** and **API-hosted** agents discover and use them safely as the ecosystem grows.

Four design pillars hold the system together:
1. **Hypermedia affordances (HATEOAS):** Servers advertise only the actions valid *right now* for *this caller*, eliminating static mega-schemas and letting agents pick up new servers dynamically.
2. **Abductive feedback (`whyBlocked`):** When an action or sub-agent dispatch is unavailable or blocked by a precondition, resource lease, or security boundary, the server's Datalog engine explains the minimal missing steps, rationale, or compliant alternatives without leaking secret state.
3. **End-to-end provenance & Information Flow Control (IFC):** Every artifact returned by a server carries a cryptographic bitemporal provenance and taint label through the agent's Programmatic Tool Calling (PTC) runtime, preventing confused-deputy leaks while allowing bounded, valid conclusions across clearance tiers.
4. **Declarative executive control & abductive blackboard coordination:** Multi-agent orchestration uses the *same* Datalog-backed artifact board, capability leases, contract gates, and typed witness channels—enforcing scope and resource invariants mechanically rather than relying on prose `DO NOT` prompts.

---

## 2. Classic Ideas Whose Time Has Come (Reading & Conceptual Primer)

Many of the hardest "new" LLM agent problems are really classic distributed-systems, security, and programming-languages problems rediscovered with a stochastic principal in the loop.

### 2.1 Hypermedia & Capabilities
- **REST / HATEOAS (Fielding, 2000):** *Hypermedia as the Engine of Application State.* In human web apps, HATEOAS was often skipped in favor of static OpenAPI specs. For small-context LLM agents, it solves a much sharper problem: instead of stuffing 200 endpoints into a system prompt, the server hands the agent a compact **Page** of currently legal transitions and typed handles.
- **Confused Deputy & Object-Capability Security (Hardy, 1988; Dennis & Van Horn, 1966; Miller, 2006):** Ambient authority (an agent holding both `SECRET` read credentials and `PUBLIC` write credentials) inevitably leads to confused-deputy attacks—especially when untrusted text can steer an LLM. Object capabilities (*ocaps*) unify **designation and authority**: you can only act on a resource if you hold an unforgeable reference (`Ref`) to it.
- **Attenuated Capabilities & Datalog Tokens — Macaroons (Birgisson et al., 2014) & Biscuit (Couprie, 2020):** Classic bearer tokens are all-or-nothing. Macaroons and **Biscuit** tokens allow offline **attenuation** (narrowing a token before delegating it to a sub-agent, e.g., *"read-only on folder X for 10 minutes"*). Notably, **Biscuit embeds a Datalog engine directly in the token**, letting servers and agents evaluate authorization rules declaratively—a natural fit alongside Datalog-backed abductive servers.

### 2.2 Information Flow Control, Provenance & Declassification
- **Lattice Model & Classic Mandatory Access Control (Bell & LaPadula, 1973; Biba, 1977; Denning, 1976):** Confidentiality (*no read up, no write down*) and integrity (*no read down, no write up*) form dual **security lattices**. Combining inputs takes their least upper bound (join): `SECRET ⊔ PUBLIC = SECRET`.
- **Decentralized Information Flow Control — DIFC (Myers & Liskov, 1997/2000 *Jif*; Zeldovich et al., 2006 *HiStar*; Krohn et al., 2007 *Flume*):** Extends fixed military clearances to decentralized owners/readers (e.g., *Alice* and *Team-Eng* each attach their own reader policies to data, and only an owner—or a principal acting for that owner—can relax their own policy).
- **Declassification Taxonomy (Sabelfeld & Sands, 2009):** Frames safe release along four explicit dimensions:
  - **What** is released (e.g., a 1-bit boolean or coarse aggregate vs. raw text),
  - **Who** authorizes release (an owner, a trusted server-side endorser, or a human approver),
  - **Where** in the program/mesh release occurs (only at audited declassifier endpoints, never arbitrary LLM text),
  - **When** release is allowed (e.g., after an embargo timestamp or after all sign-offs complete).
- **Quantitative Information Flow — QIF (Smith, 2009; Alvim et al., 2020):** Formalizes *how many bits* a narrow deterministic function leaks (e.g., `is_free(alice, tue_2pm) -> bool` leaks at most 1 bit, whereas free-form LLM summarization has unbounded bandwidth).
- **Algebraic Provenance (Green, Karvounarakis & Tannen, 2007 *Provenance Semirings*; W3C PROV-DM):** Tracks *which* base facts derived *which* conclusions through Datalog/relational queries—allowing a server to attach exact lineage (`derived_from: [doc:42, cal:9]`) to any computed result and to explain why a query succeeded or failed.
- **Abductive Logic Programming (Kakas, Kowalski & Toni, 1992):** Deduction asks *"what follows from current facts?"*; **abduction** asks *"what minimal missing facts/actions would make goal $G$ derivable?"* That is the exact engine behind `whyBlocked`.

### 2.3 Modern LLM Agent IFC (2023–2026)
- **Dual LLM Pattern (Willison, 2023):** Separates a Privileged LLM (plans/calls tools, never sees untrusted text) from a Quarantined LLM (parses untrusted text, has no tools).
- **CaMeL (Debenedetti et al., 2025):** Implements Dual LLM inside a restricted Python interpreter with per-variable capability/provenance tracking, policy checks at every tool sink, and `NORMAL` vs. `STRICT` (implicit-flow) taint modes.
- **FIDES (Costa et al., 2025):** Introduces selective hiding (`HIDE`, storing sensitive tool results in opaque handles so they don't taint the planner's prompt) and constrained typed inspection (`bool`/enum queries).
- **CaMeLoT (2026) & NeuroTaint (2026):** Extend runtime IFC with static temporal-logic plan checking (CEGAR-style repair before execution) and cross-session provenance rehydration so tainted data stored in long-term memory cannot launder its label asynchronously.

### 2.4 Executive Function, Blackboards & Multi-Agent Supervision (1980–2026)
- **Cognitive executive function — Miyake et al. (2000) & Supervisory Attentional System (Norman & Shallice, 1986):** Breaks executive control into *inhibition* (suppressing out-of-scope or prepotent actions), *updating/monitoring* (maintaining compact current state), and *shifting* (switching task sets), separating fast routine contention scheduling from a slow deliberative supervisor that intervenes on novelty, conflict, or resource contention.
- **Classical distributed coordination — Blackboard Systems (Hearsay-II, 1980), Tuple Spaces (Linda), Contract Net (Smith, 1980) & Erlang/OTP Supervision Trees:** Decouple workers via a typed shared artifact board rather than brittle point-to-point chat, isolate worker failures with bounded restart/escalation policies, and scope delegation via explicit capability contracts.
- **Explicit separation of control from object-level work — *Scaling Agentic Inference Through Meta-Reasoning* (`arXiv:2609.38147`, 2026):** Formalizes an executive controller over compact self-authored state $s_t$ and an artifact store $M_t$, dispatching workers as $y = W(x, g, C)$ with only a scoped instruction $g$ and curated artifact subset $C \subseteq M_t$—never the controller's full history or private deliberation.
- **Empirical multi-agent failure taxonomy — MAST (Cemri et al., `arXiv:2503.13657`, 2025):** Maps 14 failure modes across *System Design*, *Inter-Agent Misalignment* (withheld info, ignored peer input, task derailment), and *Verification* (premature termination, incomplete checks), demonstrating that failures stem primarily from coordination and missing multi-level verification rather than base-LLM limits alone.
- **LLM Blackboard Systems (`arXiv:2510.01285`, 2025/2026; `arXiv:2507.01701`, 2025):** Show that posting typed problems and intermediate artifacts to a shared board—allowing workers to read and contribute asynchronously—outperforms rigid master-slave text forwarding on heterogeneous discovery tasks.
- **Normative governance & runtime invariants — *Neurocognitive Governance* (`arXiv:2604.25684`, 2026) & *Safe Runtime Restructuring* (ATM, `arXiv:2607.20488`, 2026):** Establish two practical executive rules—*(1) Reason, not just restrict* (constraints with rationale outperform bare prohibitions) and *(2) Positive framing* (pair prohibitions with the compliant alternative)—alongside two-timescale supervision (fast telemetry loop + slow strategic control) enforcing hard capability/state/shadow invariants on runtime hooks with cooldowns.

---

## 3. Primer: Building on Headscale Grants & Go (`tsnet`)

Headscale supports Tailscale's modern **Grants** policy format (`policy.hujson`), which replaces legacy `acls` by unifying **network reachability (`ip`)** and **application-layer capabilities (`app`)** in a single declarative, deny-by-default file.

### Key Semantics of Grants
1. **Deny-by-default, additive allow-only:** An empty `"grants": []` blocks all traffic. Multiple matching grants **union** their permissions; rule order does not matter, and there are no deny overrides (use policy tests to assert forbidden flows stay blocked).
2. **Network vs. App capabilities are separate:**
   - `ip` controls which ports/protocols `src` can open to `dst` (enforced by WireGuard on the receiving node).
   - `app` attaches arbitrary **opaque JSON objects** keyed by a domain-style capability name (e.g., `"example.org/cap/hypermedia"`). Headscale/Tailscale delivers the combined list of matching capability objects **to the destination server**—the server interprets them.
3. **Zero-config Go identity via `tsnet`:** A Go server embedding `tailscale.com/tsnet` joins the Headscale mesh directly as its own virtual node (single static binary, no root privileges required). On every incoming HTTP request, the server calls `lc.WhoIs(r.Context(), r.RemoteAddr)` to obtain:
   - The caller's verified WireGuard node/user identity and tags, and
   - The exact `CapMap` of `app` grants authorized for that caller by Headscale.

### Example `policy.hujson` (3-Server Prototype: Docs, Calendar, Issues)

```jsonc
{
  "tagOwners": {
    "tag:srv-docs":       ["autogroup:admin"],
    "tag:srv-cal":        ["autogroup:admin"],
    "tag:srv-issues":     ["autogroup:admin"],
    "tag:agent-local":    ["autogroup:admin"],
    "tag:agent-cloud":    ["autogroup:admin"]
  },
  "grants": [
    // Local on-mesh agent (no external LLM API egress): allowed to read CONFIDENTIAL docs
    // and query full calendar details, plus read/write public issues (IFC enforced in VM + servers).
    {
      "src": ["tag:agent-local"],
      "dst": ["tag:srv-docs"],
      "ip":  ["tcp:443"],
      "app": {
        "mesh.local/cap/hypermedia": [
          { "clearance": ["public", "confidential"], "roles": ["reader", "draft-writer"] }
        ]
      }
    },
    // Cloud-backed planner proxy: strictly PUBLIC clearance only; cannot even reach CONFIDENTIAL endpoints.
    {
      "src": ["tag:agent-cloud"],
      "dst": ["tag:srv-docs", "tag:srv-issues"],
      "ip":  ["tcp:443"],
      "app": {
        "mesh.local/cap/hypermedia": [
          { "clearance": ["public"], "roles": ["reader", "issue-commenter"] }
        ]
      }
    },
    // Calendar server: cloud planner may only invoke narrow free/busy declassifier.
    {
      "src": ["tag:agent-cloud"],
      "dst": ["tag:srv-cal"],
      "ip":  ["tcp:443"],
      "app": {
        "mesh.local/cap/hypermedia": [
          { "clearance": ["public"], "allowed_declassifiers": ["free_busy_bool"] }
        ]
      }
    }
  ]
}
```

---

## 4. Draft Go Architecture (Cross-Platform)

### 4.1 Core Components

| Component | Language / Runtime | Role |
|---|---|---|
| **Capability Servers** (`docs`, `search`, `cal`, `issues`, `registry`) | **Go** (`tsnet` + `net/http` + SQLite + embedded Datalog) | Single static binaries for macOS, Windows, Linux, and Raspberry Pi / embedded Linux. Verify caller via `WhoIs`, serve clearance-filtered HATEOAS Pages, execute actions, sign provenance/taint receipts, and answer `/whyBlocked` abductively. |
| **PTC Taint-Tracking VM** | Psychoscript host runtime (Go/Rust/JS) | Holds server responses as **labeled handles** `Ref<T, Conf, Integ, Provenance>`, propagates taint through expressions and control flow, preserves labels across **root-set compaction (`keep_refs`)**, and emits abductive IFC errors before blocked egress. |
| **Dual-LLM Router** | Agent harness | Treats external cloud LLM APIs as `PUBLIC`-clearance sinks (P-LLM sees schemas, opaque handle IDs, and `PUBLIC` data only); routes any `CONFIDENTIAL`/`SECRET` handle inspection automatically to a **local on-mesh Q-LLM** (e.g., Dory 2.0 on Mac/RTX 4090) with zero internet egress. |
| **Declassification Gate & Mobile Approver** | Go service + Tailscale mobile client (iOS/Android) | Handles rare free-form downward crossings: runs automated canary/secret scanners, pushes a concise **taint provenance diff** to an authorized human's phone/desktop, and issues a signed one-time declassification receipt on approval. |

### 4.2 Wire Envelope (Sketch)
Every capability server speaks a uniform JSON hypermedia contract over HTTPS/WireGuard:
- `GET /` → `{ server_id, clearance_view, page_state, links: [...], capability_index: [...] }` (unauthorized affordances are omitted entirely).
- `POST /act` → accepts `{ action, args, input_receipts[] }` and returns `{ ref_id, value_or_opaque, taint: { conf[], integ }, provenance: [...], receipt_sig, next_page }`.
- `POST /whyBlocked` → accepts `{ goal_action, current_refs[] }` and returns `{ missing_preconditions[], allowed_declassifiers[], requires_human_gate? }` computed by the server's Datalog engine under the caller's clearance view (never revealing hidden facts above the caller's clearance).

### 4.3 Platform Targets
- **macOS / Windows / Linux:** Native Go `tsnet` binaries (or local Tailscale daemon socket for lightweight Python/Rust bridges).
- **Mobile (iOS / Android):** Connects to Headscale via the standard Tailscale mobile app; serves as the human HITL declassification approver UI and optional personal-context bridge.
- **Embedded (ARM/Linux, microcontrollers):** Full Go `tsnet` binary on Linux SBCs (Pi, Jetson, NAS); on MCU-class devices, speak lightweight HTTP/CoAP over WireGuard to an on-mesh gateway proxy.

---

## 5. Bounded Transactionality, Multi-Server Sagas & Resumable Execution

A single Psychoscript program may legitimately talk to **multiple servers at once**—for example, two local HATEOAS capability servers (SQLite tasks + local files) plus one remote server (an external issue tracker or calendar). Attempting full distributed 2-Phase Commit (2PC) across heterogeneous and remote servers is brittle and unnecessary; instead, the mesh enforces **bounded transactionality** using three classic primitives:

### 5.1 Single-Server Staging (SQL vs. Filesystem)
- **SQL-backed servers (tasks, calendars, Datalog state):** Preflight runs inside a `SAVEPOINT` / `ROLLBACK` or a short-lived `staged_plans` table, checking preconditions, IFC taint, and optimistic concurrency (`If-Match` / `ETag`) and returning a `plan_token` + structured diff without mutating live state.
- **Filesystem servers:** Avoid kernel-level transactional filesystems. Stage edits in an ephemeral staging directory (using APFS/Btrfs/ZFS copy-on-write reflinks where available) or a Git worktree, compute a real diff on preflight, and atomically swap via `rename(2)` on commit after verifying base file hashes.

### 5.2 Multi-Server Coordination: Bounded Sagas + Four Hard Limits
Rather than holding distributed locks, multi-server PTC scripts split into **Phase 1 (Read & Stage everywhere, zero irreversible effects)** and **Phase 2 (Ordered Commit with Idempotency Keys & Compensation — Garcia-Molina & Salem, 1987; Helland's *pivot transaction*)**. Four explicit architectural bounds keep the system tractable:
1. **Effect classes on every HATEOAS link:** Every advertised action declares `read` (pure, freely retryable), `staged` (supports `/stage`, `/commit`, `/cancel`), or `irreversible` (external side effect).
2. **The "At-Most-One Pivot" rule:** A single script can read from $N$ servers and stage across $M$ local servers, but can trigger **at most one `irreversible` remote commit** (the *pivot*) without explicit human sign-off. Once the pivot succeeds, local staged plans commit; if a local commit fails, its declared compensating action rolls back.
3. **Mandatory `idempotency_key` + `If-Match` ETag on every write:** Every server maintains a compact SQLite receipt table (e.g., 24h TTL) keyed by `(run_id, step_id, plan_hash)` so retrying after a network timeout replays the original receipt rather than duplicating writes.
4. **Short TTLs on staged plans:** Uncommitted staged plans expire automatically (e.g., 5–15 minutes) so crashed agents never leak locks or disk space.

### 5.3 Why Resumable PTC (`suspend` / `resume`) Matters Here
Psychoscript's native ability to compile to bytecode, **suspend** mid-execution into a serialized snapshot, and **resume** later turns multi-server preflight and asynchronous approvals from awkward glue code into a first-class runtime primitive:
- **Zero-reprompt Plan-then-Commit:** One script executes all `read` and `/stage` calls across local and remote servers, then suspends right before the first `commit` or `irreversible` / HITL-declassification boundary. The host inspects the combined multi-server diff and taint provenance (or routes it to a mobile approver) and—once cleared—resumes the **exact suspended bytecode** without re-calling the LLM, eliminating prompt drift and preserving every taint label on the VM stack.
- **Long-running async workflows:** If a workflow pauses for hours waiting on a human approval, a CI build, or an embargo timestamp, the suspended snapshot sits cheaply on disk rather than holding an open LLM session or server transaction.
- **Natural root-set compaction (`keep_refs`):** A suspended VM stack explicitly defines the live **root set** of handles still reachable by the continuation, cleanly separating durable references from ephemeral intermediate clutter.

---

## 6. Temporal Provenance & Self-Auditing Memory Systems

Most current agent memory systems are flat stores of untyped text chunks: they silently serve stale facts, launder confidentiality labels across sessions (`NeuroTaint`), and cannot tell *which* tool version justified a stored conclusion. Pairing **HATEOAS capability servers**, **resumable PTC**, and **bitemporal provenance** (Snodgrass, 1995; Datomic; W3C PROV-DM `generatedAtTime` / `invalidatedAtTime`) turns a private mesh into a grounded, self-auditing memory fabric:

- **Bitemporal provenance records:** Every signed `Ref` and derived memory entry carries two orthogonal time dimensions alongside its lineage (`derived_from[]`) and taint lattice:
  - **Valid time (`valid_from`, `valid_to`):** When the underlying fact holds in the world (e.g., a calendar window, a release schedule, or an embargo expiration—connecting directly to Sabelfeld & Sands's **When** dimension of declassification).
  - **Transaction / observation time (`observed_at`, `source_etag`):** When the authoritative server recorded that version of the fact.
- **Stale-derivation detection & retroactive reclassification:** If a long-term memory summary was derived from `[doc:42@v3, cal:9@v1]` and `doc:42` later advances to `v4`—or is **retroactively reclassified** from `PUBLIC` to `CONFIDENTIAL`—the memory layer can deterministically flag the derived entry as stale or elevate its taint label without guessing from raw prose.
- **Incremental, clearance-filtered intelligence:** Because every server manages its own authoritative state and exposes only live, clearance-filtered Pages, agents don't need to hoard copies of the entire organization's data in a fragile vector DB. They store compact, bitemporally-labeled conclusions and handles, re-querying authoritative servers only when an upstream `ETag` or `valid_to` window expires.

---

## 7. Semi-Parametric Stores, Procedural RAG & Role-Level PEFT Library

A small local model (4B–9B) cannot—and should not—memorize every server's endpoints, schemas, or volatile domain facts inside its weights or recurrent state. Instead, the mesh separates **parametric cognitive skills** from **semi-parametric external memory**:

### 7.1 Semi-Parametric Stores & Procedural RAG/ICL
- **Keep facts and schemas in servers, not in weights:** Domain catalogs, API affordances, issue trackers, calendars, and code/security corpora live in queryable SQLite/FTS5, embedded Datalog, or hybrid-index servers exposed via HATEOAS Pages and PTC.
- **Two complementary retrieval channels:**
  1. **Factual retrieval (server-side):** Typed queries over offline/local stores (e.g., language/framework docs, `OSV.dev` vulnerability records, local repo/AST indexes, or structured personal/org tables) returning provenance-labeled `Ref` handles.
  2. **Procedural retrieval (RAG + ICL for tool use):** A compact store of verified PTC scripts, multi-server saga patterns, and error-recovery trajectories—bootstrapped from interactive/programmatic benchmarks (such as `AppWorld` and `BigCodeBench`) plus ~500–2,000 synthetically verified local trajectories—retrieved by task structure rather than surface topic so the model sees working compositional idioms in-context.

### 7.2 Server-Agnostic Role & Cognitive-Skill PEFTs (Beyond Coding)
Training one adapter per MCP/HATEOAS server does not scale and breaks whenever a server's schema evolves. Because HATEOAS Pages advertise live affordances at runtime, adapters should be factored by **cognitive role** rather than by server—covering general MCP automation well beyond coding:

| Role / Cognitive-Skill Profile | Primary Capability | Typical Non-Coding & Coding Uses |
|---|---|---|
| **Abductive Explorer** | Navigating unfamiliar HATEOAS Pages, reading `/whyBlocked`, probing preconditions | First-contact discovery across new calendar, CRM, IoT, or ticketing servers |
| **Transactional Planner** | Multi-server staging, At-Most-One Pivot discipline, `suspend`/`resume` boundaries | Scheduling + email + issue updates; order/booking workflows with human approval gates |
| **Code & Data Synthesizer** | Compositional Psychoscript, multi-source joins, static/runtime verification | Repo edits, structured ETL, cross-server analytics, test generation |
| **Operations & Triage Automator** | High-throughput filtering, idempotent batch writes, routing & escalation | Inbox/notification triage, calendar conflict resolution, support-queue automation |
| **Audit & Provenance Reviewer** | Checking taint lattices, stale `ETag`/bitemporal derivations, policy compliance | Pre-commit diff inspection, declassification review, memory hygiene audits |
| **Root-Set Curator** | Selecting `keep_refs`, compacting long tool outputs into typed summaries | Long-horizon multi-hour sessions, cross-session memory distillation |

### 7.3 Composition, Orchestration & Training Discipline
- **Shared base `D` + hot-swappable role `S0` states:** Rather than merging conflicting per-server LoRAs at runtime, keep a single merged base weight adapter `D` for core PTC/Psychoscript fluency and **hot-swap lightweight per-role `S0` initial states** across subagents or turn phases (near-zero swap overhead, zero weight interference, clean isolation).
- **Per-surface LRs and retention gating:** Whenever `S0` and `D` are trained jointly, tune **separate learning rates (`lr_s0`, `lr_d`)** per adaptation surface—in Paper B's `Qwen3.5-4B` `B5.4` study, `S0`'s interior no-EOT text optimum (`1e-5`) sat `30×` below `D`'s (`3e-4`), and decoupling `(lr_s0 = 3e-6, lr_d = 1e-4)` eliminated catastrophic text drift (`+1.61 → +0.01` nats)—and gate every candidate checkpoint on both execution accuracy and general-capability retention.

---

## 8. Transcript Revision Playbook & Error-Recovery Priming

In cloud KV-cache architectures, agent transcripts are usually treated as immutable append-only logs to avoid cache invalidation. On local recurrent/hybrid models (e.g., Dory 2.0 4B and Qwen3.5-4B, where uncached 512-token prefill takes ~120–131 ms and recurrent state is fixed-size), **revising the transcript mid-run is cheap**. The harness should treat the conversation as a **branchable, editable tree** rather than an append-only log:

### 8.1 Branch-and-Prune Execution (`PRUNETIR` STP / STPR)
- **Success-Triggered Pruning (STP):** When a generated Psychoscript block or tool call hits a deterministic local failure (syntax error, type/argument mismatch, missing variable), branch at that turn, feed the exact error back to the model, and retry until it compiles/executes. Once it succeeds, **prune the failed branch from the prime transcript** so downstream turns see a clean, first-try-looking trajectory without wasted context or error-copying drift.
- **Stuck-Triggered Pruning & Resampling (STPR):** When the model enters a repetition loop or fails the same step repeatedly, roll the branch back to the last healthy checkpoint and resample (optionally switching temperature, role `S0`, or escalating to a larger/cloud planner within clearance rules).

### 8.2 What to Prune vs. What to Retain
- **Prune (local noise):** Resolved syntax errors, malformed JSON/tool syntax, dead-end retries, and transient formatting mistakes that teach nothing about the external environment.
- **Retain (environmental constraints):** Server-discovered facts and hard boundaries—such as `/whyBlocked` missing preconditions, clearance denials, rate limits, schema invariants, or `If-Match` `ETag` conflicts. Either keep the minimal constraint turn or fold it into a compact state annotation so the agent does not repeatedly walk into the same wall.

### 8.3 Canned Openings & Error-Recovery Priming
- **Canned role openings:** Prime tool use with short, deterministic few-shot openings matched to the active role—including an intentional **error → `/whyBlocked` → clean recovery** micro-episode when recovery behavior is needed—demonstrating how to read abductive feedback rather than blindly retrying.
- **Mandatory loss-masking for SFT:** When harvesting revised or primed trajectories for `S0`/`D` fine-tuning, **mask out the loss on all erroneous assistant turns** (computing loss only on diagnostic reasoning and corrected recovery turns). This teaches the model how to recover from errors without increasing the likelihood of generating the errors themselves.

---

## 9. Executive Function, Abductive Blackboard & Mechanical Invariant Enforcement

Coordinating multiple concurrent agents across heterogeneous machines (e.g., local Apple Silicon + remote GPU + CPU build/review workers) exposes a recurring failure mode: when scope fences (`"DO NOT touch GPU lock"`, `"DO NOT edit archived drafts"`), artifact handoffs, and cross-worker discoveries live only in natural-language prompts, the orchestrator becomes a fragile human-relayed message bus and every constraint is advisory rather than mechanical.

The key architectural unification is that **the shared multi-agent blackboard and the abductive Datalog solver are the same substrate**:

### 9.1 Separating Executive Control from Object-Level Work
Following *Meta-Reasoning* (`arXiv:2609.38147`) and the *Supervisory Attentional System* (Norman & Shallice, 1986), the orchestrator does not dump its full meta-deliberation into workers. It maintains a compact executive state $s_t$ over a typed artifact store $M_t$, dispatching each worker with a minimal, capability-scoped brief $y = W(x, g, C)$ where $C \subseteq M_t$ contains only the content-addressed `Ref` handles needed for that sub-task. Workers run in isolated workspaces (e.g., dedicated `git worktree` + branch + attenuated capability token) and publish immutable artifacts back to the board.

### 9.2 The Abductive Blackboard (Unifying Shared State, Witnesses & `/whyBlocked`)
Instead of forwarding raw chat logs between agents, every worker interacts with a **Datalog-backed Blackboard Server** that holds four typed fact tables:
- **Problems & Goals:** `goal(GoalId, Owner, Status, RequiredArtifacts)`
- **Artifacts (Bitemporal, Content-Addressed):** `artifact(Id, Kind, Sha256, Producer, ValidFrom, SupersededBy, Taint)`
- **Capability & Resource Leases:** `lease(Worker, Host, Resource, Mode, ExpiresAt)`
- **Witnesses (`"good to know"` heads-ups):** `witness(Wid, Entity, Severity, Summary, ArtifactRef, ObservedAt)`

Because these facts live inside the same embedded Datalog engine that powers single-server `/whyBlocked`, the abductive solver now answers executive coordination queries directly:
- **`/whyBlocked(dispatch)`:** Explains why a proposed worker launch, write, or merge cannot proceed—citing the exact conflicting lease, missing prerequisite artifact, or violated scope invariant—and returns the minimal compliant path.
- **`/whatReady()`:** Derives which queued tasks have all prerequisite artifacts present and zero conflicting resource leases.
- **`/whatStale()`:** Propagates bitemporal supersession through `derived_from(Deliverable, ArtifactId)` so any claim, table, or draft built on a superseded artifact is deterministically flagged.

### 9.3 Mechanical Enforcement via Datalog Rules (Replacing Prose `DO NOT` Prompts)
Prose prohibitions (`"DO NOT touch Metal"`, `"DO NOT include out-of-scope evaluations"`) are easy for stochastic agents to violate under long contexts. Expressing them as **Datalog policy rules** checked at dispatch, tool-call, and commit hooks (mirroring `Headscale grants`, Biscuit Datalog tokens, and `ATM` runtime rails) turns them into hard mechanical invariants—while automatically attaching the **rationale** and **compliant alternative** recommended by `arXiv:2604.25684`:

```prolog
% 1. Mechanical hardware/path lease exclusion (inhibition)
blocked_dispatch(W, "resource_conflict",
    "Exclusive GPU lease is currently held by another worker",
    "Queue behind active lease or dispatch to an idle host") :-
    requests_lease(W, Host, Res, "exclusive"),
    active_lease(Other, Host, Res, _),
    Other != W.

% 2. Mechanical write-scope fence (e.g., paper isolation / immutable branch)
blocked_write(W, Path, "scope_violation",
    "Worker token is scoped to its assigned worktree and output directory",
    "Write inside granted_prefix(W) or request an explicit handoff") :-
    attempts_write(W, Path),
    not path_under_granted_prefix(W, Path).

% 3. Non-blocking witness routing ("good to know" heads-ups)
notify_worker(W, Wid, Summary, ArtifactRef) :-
    worker_scope(W, Entity),
    witness(Wid, Entity, _, Summary, ArtifactRef, _),
    not acked(W, Wid).

% 4. Bitemporal staleness propagation (Experiment -> Claim -> Deliverable DAG)
stale_deliverable(Doc, OldArt, NewArt) :-
    depends_on(Doc, OldArt),
    supersedes(NewArt, OldArt).
```

Notice how the *negative* check (`blocked_dispatch` / `blocked_write`), the *rationale*, and the *positive compliant alternative* live in one declarative rule—so the agent receives structured abductive feedback when blocked, and cannot bypass the gate even if its prompt drifts.

### 9.4 First-Class Executive Capability Servers (The Orchestrator Toolkit)
Exposing executive control itself as six narrow HATEOAS/PTC capability servers makes orchestration composable across both local and cloud planners:

| Executive Server | Core Role | Mechanical Enforcement / Feedback |
|---|---|---|
| **`artifacts`** | Content-addressed blackboard (`report`, `metric_table`, `per_item_flags`, `commit`) | Immutable `Ref@SHA` handles; eliminates manual cross-machine copy-paste |
| **`leases`** | TTL-bounded locks over `(host, gpu/lock, worktree, path_glob)` | Enforced at sandbox/tool hooks; expired leases auto-reap on crash |
| **`telemetry`** | Push stream `{worker, host, state, wall_s, peak_mem, swap_gb, milestone}` | Hardware anomaly watchdogs (e.g., auto-suspend & escalate if `swap_gb > threshold`) |
| **`gates`** | Pre-flight & post-flight Datalog + command predicates per dispatch | Mechanical negative/positive invariants (`no_forbidden_scope`, `tests_pass`, `clean_branch`) |
| **`witness`** | Low-noise typed `"good to know"` broadcast bus | Datalog-routed by affected entity/model; surfaced on next control tick without interrupting running jobs |
| **`lineage-dag`** | Bitemporal `Goal → Experiment → Artifact → Claim` graph | Deterministically flags stale downstream claims/figures whenever a new artifact supersedes an old one |

### 9.5 Verifier-Gated Decoding, Batched Sampling & `S0` Portfolios

Because abductive hypermedia servers provide cheap, deterministic verification (idempotent `/stage` dry-runs, `/whyBlocked`, PTC sandboxes, and Datalog `gates`), the orchestrator treats decoding parameters as a **dynamic per-step control policy** rather than a static global config. Paper A's audited `A4` results (`d0c0b27`) motivate this directly: `K4 pass@4` (`18/40` in `1,529.11 s`) beat both `K4 greedy` (`13/40`) and `K4 sampled thinking` (`14/40` in `9,648.89 s`, `79,423` tokens), showing that parallel sampling escapes local syntax/schema attractors far more cheaply than serial chains of thought.

- **v0.1 empirical note (`abductive-mesh` `42dcb63` + `serve_dory.py` `4c93218`):** Frozen BF16 Dory K4 and K2 both reached **23/28 (82.1%)** locally at `8.803` / `8.526 GiB` peak MLX (K2 40.3% faster; batched $B=4$ K4 reached **8/8** on `cross-service`). True lockstep $B=4$ decoding revealed an important systems caveat: when `counts[sig] >= 2` triggers early collapse, shorter failing completions reach EOS first and cancel longer valid repairs (e.g., `block-frontier`), eliminating the naive batching speedup (`1.015×` K4, `0.884×` K2). Furthermore, Stage B1 (`07256c1`) showed that raw-logit KL into `S_offset` (`O KL 3e-6`) achieves `37/40` joins with `-0.00458` BOS drift, so `serve_dory.py` now supports both `--s0-path` and `--s-offset-path` via named per-request adapters.

- **Verifier-soundness gate (avoiding Best-of-$N$ Goodharting):** High-$T$ / multi-sample rollouts (`T = 0.6–0.8`, `n = 2–4`) are permitted **only** when a step has a machine-checkable oracle (parser, typechecker, PTC sandbox, `/whyBlocked`, Datalog gate). Subjective or unverifiable steps stay conservative (`T = 0.2–0.5` or majority vote / disagreement escalation) so sampling does not amplify plausible hallucinations; irreversible commits drop to `T = 0.0, n = 1`.
- **Budgeted 4-tier escalation ladder (local Dory + frontier escalation):** A decoding preset is a compact tuple `(s0_id, K, T, top_p, presence_penalty)` rather than a separate fine-tune:
  - **Tier 0 (Fast path):** Local Dory, `S0_default`, `K2`/`K4`, `T = 0.0`, `n = 1`. Commit immediately if the oracle passes.
  - **Tier 1 (Batched `pass@k` attractor escape):** On first failure, rewind to the clean prefix (never leave failed generations in the live transcript), inject only the compact `/whyBlocked` witness, and run $B = 2\text{--}4$ parallel rolls at `T = 0.6–0.8` off the shared prefix KV. Use a **first-valid-lane-wins** early exit—canceling remaining lanes as soon as one lane emits `EOS` and passes the oracle.
  - **Tier 2 (Basin-collapse breaker):** If the `witness` server detects $\ge 2$ rolls hitting the same normalized error signature, switch diversity axes orthogonally rather than cranking `T` past `1.0`: run parallel rolls across distinct **role `S0` states** (e.g., `S0_default`, `S0_explore`, `S0_skeptic`) with a pruned dead-end transcript.
  - **Tier 3 (Frontier decision escalation):** When local tiers remain blocked and an online frontier LLM is available (within clearance rules), escalate the compact blackboard state and `/whyBlocked` witnesses for structural plan repair, then hand the revised subplan back to local Dory for execution.
- **`S0 + D` training factorization (one `D` per domain, not one fine-tune per preset):** Standard teacher-forced SFT does not decode during training, so a single well-calibrated `D` adapter per domain serves all decoding presets—provided `D` is kept from extreme over-sharpening (via early stopping, mild label smoothing, or KL anchoring) so `T = 0.6–0.8` retains real sample diversity. Where on-policy RL/PG *does* depend on rollout temperature, keep `D` fixed and train a small library of hot-swappable `S0` initial states (~4 MB each in BF16 on Dory) to encode distinct exploration/precision stances.
- **Local Dory batching economics & telemetry:**
  - *Time:* Decode at $B = 1$ is memory-bandwidth-bound (streaming ~4B weights $K$ times per token). Batching $B = 4$ reads weights once per step, giving ~3×–3.5× throughput at ~1.1×–1.4× wall latency. Shared-`S0` Tier 1 runs prefill **once at $B = 1$** and broadcasts state to $B$ lanes; distinct-`S0` Tier 2 requires $B$-way prefill (use chunked prefill to keep peak activation RAM flat on 16 GiB hosts).
  - *Space:* Weights are $O(1)$ in $B$; Dory's 11 GDP recurrent layers add only fixed $O(B)$ state (independent of context length $L$), and only 3 loop attention layers carry $O(B \cdot L_{\text{gen}})$ KV beyond the shared prompt prefix.
  - *Reproducibility & free training pairs:* Because BF16 `GEMM` tiling can shift greedy outputs across batch sizes (observed in `s0-evo`), log `(model_id, s0_id, K, T, top_p, presence_penalty, batch_size, seed, witness_hash, verifier_pass, tokens)` to `telemetry` / `lineage-dag`. Every Tier 1/2 recovery where one lane passes and a sibling lane fails on the same prefix yields a verified `(chosen, rejected)` pair for offline `S0`/`D` preference or PG updates.

---

## 10. Open Design Questions for Next Iteration

1. **Clearance-safe abduction (`/whyBlocked`):** How do we guarantee mathematically that an abductive explanation never leaks the *existence* of a `SECRET` precondition to a `PUBLIC` caller (non-interference of error messages)?
2. **Signed provenance receipts vs. VM-only tainting:** If Server A signs `{ ref_hash, taint_label, provenance }` with its Ed25519 key (or issues a Biscuit token), Server B can independently verify that a `CONFIDENTIAL` artifact wasn't laundered by a buggy or compromised agent VM—at what latency and ergonomics cost?
3. **Implicit-flow usability:** Pure `STRICT` taint mode (tainting all writes inside a secret `if` branch) stops covert bit-leaks but can over-taint benign workflows. Where is the right practical boundary between `NORMAL` mode, `STRICT` mode, and explicit typed declassifiers?
4. **Root-set compaction (`keep_refs`) + Provenance:** How should compacted handles retain compressed provenance graphs across multi-hour/multi-day agent runs without unbounded metadata growth?
5. **Discovery & schema evolution:** Should the Registry Server be a passive directory of live `tsnet` servers, or should servers gossip/register signed capability manifests with versioned Datalog precondition schemas?
6. **Retroactive reclassification & invalidation fan-out:** When a source document's clearance is elevated or its `ETag` changes, should derived memory entries be invalidated eagerly via server push/webhooks or lazily on read via lightweight `ETag`/label checks?
7. **Role `S0` routing granularity:** Should the orchestrator switch role `S0` states only at subagent boundaries, or also mid-run between phases (e.g., *Abductive Explorer* → *Transactional Planner* → *Audit Reviewer*) while preserving the revised transcript?
8. **Automated prune-vs-retain boundary:** What deterministic signal best separates a prunable local syntax/formatting failure from an environmental constraint that must stay visible in the prime transcript?
9. **Witness signal-to-noise ratio:** How should Datalog witness routing rank or decay `"good to know"` observations so sibling workers receive high-leverage hazards without suffering alert fatigue?
10. **Federated vs. single-authority blackboards:** In a multi-host Headscale mesh where machines may temporarily disconnect, should each host run a local CRDT/SQLite replica of the blackboard that syncs on reconnect, or route all lease acquisitions through a single lightweight Raft/Headscale-pinned coordinator?
11. **Adapter calibration vs. `pass@k` diversity:** How much KL anchoring or label smoothing during single-`D` SFT preserves high Tier 1 `pass@4` diversity without sacrificing Tier 0 greedy syntax accuracy?
