# Abductive Hypermedia Capability Mesh · Early Planning & Design

> **Status:** Early planning and design note (exploratory, separate from Papers A and B; informs Paper C and future prototype work). Public-repo safe; uses generic example services only.

## 1. Vision

A group running a private **Headscale** (or Tailscale) mesh should be able to stand up modular, self-hosted capability servers—document stores, search indexes, calendars, issue trackers, home/lab sensors—on **macOS, Windows, Linux, mobile, and embedded devices**, and let both **local** and **API-hosted** agents discover and use them safely as the ecosystem grows.

Three design pillars hold the system together:
1. **Hypermedia affordances (HATEOAS):** Servers advertise only the actions valid *right now* for *this caller*, eliminating static mega-schemas and letting agents pick up new servers dynamically.
2. **Abductive feedback (`whyBlocked`):** When an action is unavailable or blocked by a precondition or security boundary, the server's logic engine explains the minimal missing steps or declassification paths without leaking secret state.
3. **End-to-end provenance & Information Flow Control (IFC):** Every artifact returned by a server carries a cryptographic provenance and taint label through the agent's Programmatic Tool Calling (PTC) runtime, preventing confused-deputy leaks while allowing bounded, valid conclusions across clearance tiers.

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

## 5. Open Design Questions for Next Iteration

1. **Clearance-safe abduction (`/whyBlocked`):** How do we guarantee mathematically that an abductive explanation never leaks the *existence* of a `SECRET` precondition to a `PUBLIC` caller (non-interference of error messages)?
2. **Signed provenance receipts vs. VM-only tainting:** If Server A signs `{ ref_hash, taint_label, provenance }` with its Ed25519 key (or issues a Biscuit token), Server B can independently verify that a `CONFIDENTIAL` artifact wasn't laundered by a buggy or compromised agent VM—at what latency and ergonomics cost?
3. **Implicit-flow usability:** Pure `STRICT` taint mode (tainting all writes inside a secret `if` branch) stops covert bit-leaks but can over-taint benign workflows. Where is the right practical boundary between `NORMAL` mode, `STRICT` mode, and explicit typed declassifiers?
4. **Root-set compaction (`keep_refs`) + Provenance:** How should compacted handles retain compressed provenance graphs across multi-hour/multi-day agent runs without unbounded metadata growth?
5. **Discovery & schema evolution:** Should the Registry Server be a passive directory of live `tsnet` servers, or should servers gossip/register signed capability manifests with versioned Datalog precondition schemas?
