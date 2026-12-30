# Side Quest · Evolutionary `S0` State-Space Lab (Exploratory)

> **Scope:** Purely exploratory side experiment to build intuition about how Dory 2.0's 11 recurrent GDP initial states (`S0`) encode style, constraints, and latent behavioral modes. **Not part of Papers A, B, or C.** Run on a separate branch (`mac/s0-evo` off `mac/curve-v1`) after Sprint 07 finishes, under `../atlas/.metal.lock`, with all raw states and logs in gitignored `runs/s0-evo-v1/`.

---

## Core Design: Low-Rank On-Manifold `S0` Evolution

Dory 2.0's shared `S0` spans the 11 GDP layers `S0_SITES = (15, 17, 19, 22, 24, 26, 29, 31, 33, 36, 38)`, each with shape `(96, 32, 64)` (`2,162,688` floats total). Mutating 2.16M scalars directly is too high-dimensional for a fast GA, so we evolve in a compact, on-manifold parameterization:

1. **Seed Basis (`B = 16` real-prompt snapshots):** Prefill 16 contrasting short snippets (~60–120 tokens each: Shakespeare, Unix manpage, 1950s noir, legal contract, math proof, recipe, 5-7-5 haikus, rhyming couplets, an `e`-free lipogram, telegraphic news, pirate speech, nature essay, JSON schema, nursery rhyme, dry encyclopedia, surrealist prose) through frozen BF16 Dory (`K=4`, `enable_thinking=False`) and snapshot the final visit's 11 GDP states. Record the median per-layer RMS norm $\sigma_{\text{nat}}$.
2. **Compact Genome:**
   - **Per-layer basis mixing weights** $W \in \mathbb{R}^{11 \times B}$ (`176` floats), forming $S_0^{(\ell)} = \sum_{b=1}^{B} W_{\ell,b} \, B^{(\ell)}_b$, plus
   - **Low-rank per-layer outer-product mutations** (`rank = 2` per layer: $U_\ell V_\ell^\top$ broadcast or grouped across heads, scaled to $\le 0.25 \, \sigma_{\text{nat}}$) so evolution can move outside the span of the 16 basis prompts while matching the exact outer-product geometry of GDP delta updates.
   - **Norm safety clamp:** Clamp every layer of any candidate `S0` to RMS norm $\le 1.5 \, \sigma_{\text{nat}}$ to prevent logit blow-ups.
3. **Train / Held-Out Neutral Prompt Split (`6` train + `4` held-out, max `64` tokens, greedy, `enable_thinking=False`):**
   - Everyday questions with **zero** style or constraint instructions:
     - *Evolution set (6):* *"Explain how rain forms."*, *"Describe a bicycle."*, *"What makes a bridge strong?"*, *"Write a short paragraph about a fox."*, *"How do magnets work?"*, *"Describe a harbor at sunrise."*
     - *Held-out set (4, evaluated only on winners to catch prompt-memorization):* *"Why do leaves change color?"*, *"Explain how a compass works."*, *"Describe how bread rises."*, *"What causes ocean tides?"*
4. **Anti-Gaming Guards (Shared Across Experiments 2–4):**
   - **Zero-state fluency guard:** Penalize completion NLL scored under frozen zero-state Dory above a ceiling $\tau$ (`max(0, nll_0 - tau)`). Note that low `nll_0` measures local fluency, not global semantic coherence.
   - **Within-completion repetition penalty:** Penalize repeated 3-grams and low `distinct-2` ratio (closes the "repetitive text gets low NLL" loophole).
   - **Cross-prompt collapse guard:** Penalize high 3-gram overlap *across* the 6 different prompts' completions for the same candidate `S0` (closes the "ignore the prompt and recite one canned `e`-free/haiku sentence every time" exploit).
5. **Universal X-Ray Readout (run on every winning `S0`):**
   - **`Δ log-probs` fingerprint:** Top-15 boosted and top-15 suppressed next tokens vs. zero-state on 3 neutral stems (`"The"`, `"First,"`, `"In a"`).
   - **Promptless free-association:** 48 tokens generated from a minimal stem (`"Hello."`) with `S0` loaded.

---

## Four Experiments

### 1. Layer-Wise "Persona Chimeras" (Crossover Without Evolution)
Take 4 contrasting parent pairs from the 16 snapshots (e.g., *Legal Contract × Haiku*, *Unix Manpage × 1950s Noir*, *Math Proof × Pirate*, *Encyclopedia × Surrealist Prose*). For each pair, evaluate on the held-out prompts:
- Pure Parent A, pure Parent B, 50/50 linear blend,
- **Early-A / Late-B** (`P15–P24` from A, `P26–P38` from B), and
- **Early-B / Late-A** (`P15–P24` from B, `P26–P38` from A).

Goal: See directly whether early vs. late GDP layers separate **topic/content** from **syntax/cadence**.

### 2. Promptless Lipogram ("Ban the Letter `e`")
- **Evolution:** Elitist $(\mu=4, \lambda=16)$ GA/ES for `30` generations (layer-wise crossover + Gaussian mutation on $W$ and rank-2 perturbations) on the 6 evolution prompts.
- **Fitness (deterministic, no LLM judge):**
  - Reward fraction of alphabetic characters that are not `e`/`E` (requiring $\ge 20$ alphabetic chars per completion), minus the shared fluency, repetition, and cross-prompt collapse penalties.
- **Ablation:** Run twice—(a) **without** the lipogram snippet in the basis pool (pure discovery) and (b) **with** it included (amplification/refinement)—and report both evolution and 4-prompt held-out scores.

### 3. Unprompted Haiku & Rhyming Mode
Same 6 evolution prompts + 4 held-out check and elitist $(\mu=4, \lambda=16)$ loop for `30` generations, with two deterministic poetic fitnesses (+ shared fluency, repetition, and cross-prompt collapse guards):
- **3a · 5-7-5 Haiku:** Deterministic English syllable-count heuristic rewarding 3-line outputs whose line syllable counts approach `(5, 7, 5)`.
- **3b · Rhyming Couplets:** Deterministic line-ending rhyme heuristic rewarding matching trailing vowel-nucleus + coda endings across adjacent lines while strictly penalizing identical-word rhymes and trivial `-s`/`-ed`/`-ing`-only suffix matches.

### 4. Fluent Divergent Modes ("Weirdest Fluent `S0`")
- **Objective (avoiding the forward-KL entropy-collapse trap):** Instead of maximizing $D_{\mathrm{KL}}(p_s \| p_0) = \text{NLL}_0 - H(p_s)$ (which is trivially gamed by crushing $H(p_s) \to 0$), maximize mean **symmetric Jensen–Shannon divergence** $\mathrm{JSD}(p_s \| p_0)$ over the next-token distributions on the 6 evolution prompts, subject to:
  1. An **explicit entropy floor** (penalize mean token entropy $H(p_s) < 0.7$ nats so evolution cannot collapse onto hyper-peaked deterministic strings),
  2. The shared zero-state NLL fluency cap, repetition penalty, and cross-prompt collapse guard.
- **Behavioral diversity gallery:** Run `4` sequential seeds (`25` generations each). Repel seed $k$ from previously discovered modes $1 \dots k-1$ using **pairwise behavioral JSD** between their next-token output distributions on the neutral prompts (not weight-space cosine distance, since orthogonal `S0` vectors can still produce identical text).
- **Basin-stability check:** On each of the 4 winning modes, add $\pm 10\%$ RMS isotropic perturbation to `S0` (3 draws) and report whether the perturbed output distribution stays closer (in JSD) to the winning mode than to zero-state—testing whether each divergent seed actually sits in a local basin.

---

## Deliverable (`reports/S0-EVO-LAB.md`)

Write a fun, readable lab notebook report containing:
- Exact basis norms, wall-clock time per generation, and generation-by-generation fitness trajectories for Experiments 2–4 (including **held-out 4-prompt** generalization scores).
- **Actual text samples** (side-by-side: zero-state baseline vs. Generation 0 vs. mid vs. final, on both evolution and held-out prompts) for all four experiments—especially the early/late layer chimeras and the 4 fluent divergent modes (with their $\pm 10\%$ perturbation stability scores).
- The **`Δ log-probs` token-boost fingerprints** and promptless free-association readouts for each winning `S0`.
- Brief unit tests covering state snapshotting, norm clamping, crossover, JSD/entropy scoring, and deterministic fitness/anti-gaming guards; commit clean code/tests/report to `mac/s0-evo` (never commit `runs/s0-evo-v1/` or weights).
