# Can a starting state teach Dory to write a haiku?

**S0 evolutionary lab · 29 December 2026 · Exploratory side quest**

We changed only the memory Dory starts with, then asked ordinary questions. **The clearest effect was a choice of opening.** Two states began the fox paragraph with “Beneath the silver glow of the…” and two went straight to describing a red fox. On an unseen question the same split reappeared. One pair opened with “At its simplest, a compass works…” and the other with “A compass works…”.

The search never found a 5–7–5 haiku or an e-free answer in 21,888 training completions. It did find a way to earn partial credit for a haiku by writing a numbered engineering explanation. That distinction matters for how we design the next experiment.

[Selected scores](#selected-states-on-unseen-questions) · [Distances and perturbations](#divergence-gallery) · [Chimeras](#fixed-chimeras) · [Text samples](#what-the-states-actually-said) · [Token fingerprints](#beyond-the-ten-questions) · [Basis norms](#how-large-were-the-starting-states) · [Trajectories](#search-histories) · [Candidate ledger](#candidate-ledger)

## Four experiments in brief

### 1. Who wins when two styles share a state?

For each of four pairs we tried each parent, a 50/50 blend and two ways of swapping the early and late layers. For **legal × haiku** and **Unix × noir**, both swaps landed closer to the early parent by first-token JSD. For **proof × pirate** and **encyclopedia × surrealist**, both landed closer to the late parent. The eight swaps split 4–4. We saw no reliable division between topic and cadence. A pirate state could still give a conventional explanation of bread rising.

A zero-state replay exposed an important control. Changing only the batch shape from four rows to 16 changed two of the four greedy completions. The matched zero reference below uses 16 rows and the tables preserve the original comparison too. The evolutionary arms used 24 rows for training and four for held-out scoring, each with the same shape as its own zero reference. Comparisons between splits therefore change both questions and batch layout.

### 2–3. A better score can still be prose

These are **raw task rewards** before penalties. The two lipogram arms differ in whether the e-free example contributes to the state basis. Each exact count concerns that arm’s target in the six training and four held-out answers from its final winner.

| Objective | Zero train | Winner train | Zero held | Winner held | Exact train / held |
|---|---:|---:|---:|---:|---:|
| E-avoidance without example | 0.881657 | 0.895686 | 0.863749 | 0.869235 | 0 / 0 |
| E-avoidance with example | 0.881657 | 0.896136 | 0.863749 | 0.860904 | 0 / 0 |
| 5–7–5 meter | 0.194561 | 0.324054 | 0.305796 | 0.332686 | 0 / 0 |
| Adjacent rhyme | 0.000000 | 0.000000 | −0.312500 | −0.083333 | 0 / 0 |

- **E-avoidance** improved by about 0.55 percentage points on the four new questions without the specimen. With it, the score fell 0.28 points from zero. One paired seed cannot establish which basis is better. The guarded scores improved in both arms, partly because different answers shared fewer phrases.
- **Meter** awarded 0.574 to the bridge answer. Its three word-bearing lines measured **59, 11 and 5** syllables by the heuristic. The last was the truncated heading `### 1. Structural Design (`. This is a useful example of a misleading partial reward.
- **Rhyme** produced a flat optimum. Of 496 candidates, 251 tied at zero fitness and none produced a matching pair. Candidate 9 from initialization won the tie. The improvement over zero on held-out text came from fewer disallowed endings. In the entire search the only positive pair occurred in a different arm, mode 1 candidate 188. The heuristic matched “sky” and “creamy” at a paragraph break and the token cap.

Of all training completions, **21,728/21,888** reached the cap. All 80 final-winner answers also reached it. These are observations about the first 64 tokens. A completion could continue differently beyond that point.

### 4. Four searches, two pairs of openings

| Mode | JSD to zero, train | JSD to zero, held | H train | H held | Held H ≥ 0.7 | Radial | Isotropic | Held JSD without compass |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|
| 1 | 0.052683 | 0.034803 | 1.275325 | 0.872415 | Yes | 2/2 | 6/6 | 0.004777 |
| 2 | 0.040078 | 0.018406 | 0.806683 | 0.390304 | No | 2/2 | 6/6 | 0.004982 |
| 3 | 0.065951 | 0.014879 | 1.241483 | 0.833569 | Yes | 2/2 | 6/6 | 0.004821 |
| 4 | 0.041720 | 0.018303 | 0.910043 | 0.355826 | No | 2/2 | 6/6 | 0.008190 |

**Repulsion left close neighbors.** The held-out distances within pairs 1/3 and 2/4 were 0.00897 and 0.00112 nats. Across pairs they ranged from 0.05454 to 0.07522. On the literal stem `Hello.`, modes 1 and 3 asked for clarification while 2 and 4 continued as if posing a programming or data problem. This grouping is descriptive. The search had no comparison arm with repulsion disabled.

**The shift depended heavily on the question.** Compass contributed 66–90% of each mode’s summed held-out JSD. The last column is a post-hoc sensitivity check averaging the other three items. All four held-out items remain in the primary scores. Mode 3 had the largest training JSD and the smallest held-out JSD. Four questions leave substantial room for ranking changes.

**Stability and transfer gave different answers.** In all 32 training probes the first-token distribution stayed closer to its own winner than to zero. Even the largest JSD to a winner (0.001081) was smaller than the smallest to zero (0.032410). This comparison tests a local neighborhood against zero only. It cannot establish four distinct basins. All 1,664 divergence candidates cleared the training entropy floor. On the held-out panel two winners fell below it, as did zero itself (0.603300 nats). We kept the floor and the resulting negative fitness values. The 3-nat fluency guard never activated on the search population.

## Where reinforcement learning fits

The search used **reward-driven, derivative-free policy optimization**. Think of each question as a context, the generated answer as an action and the initial state as a small set of policy parameters. Here a candidate receives one fitness across six answers. Cross-question overlap also couples their rewards. Mutation, crossover and selection supply the update. There is no learned value function, token-level credit assignment or policy gradient.

The rhyme plateau shows why the optimizer is only part of the question. A policy-gradient method would also struggle if all sampled answers received the same reward. A useful next comparison would use the same S0 parameterization, equal rollout budgets, the same reward, and common greedy evaluation for evolution and a stochastic policy-gradient learner. Account separately for backward-pass cost and test reward design as a separate factor. A stricter meter reward could require three completed short lines before granting credit. This follow-up has not been run.

**Run accounting.** The 228 population rounds evaluated 3,648 candidates in 912 batches. Timed search batches took 24,676.38 seconds (6 h 51 min 16 s). There were 22 distinct training incumbents at the 24 scheduled readouts because the rhyme winner never changed. All 28 final or fixed states received three stem fingerprints and a free continuation. The selection manifest SHA-256 is `cb185787a0407252b89fc9685dfc05b1399d31de629657ccd7a7f69caebac2a9`. The readout manifest SHA-256 is `91dfb5764806a972be37d1517414f7a031bcdaa9146c07b48627635a4f2e07df`.

## How we ran it

The [side-quest protocol](SIDE-QUEST-S0-EVO.md) specifies the tests and bounds. The following choices fill in its open settings. The [specimens and exact questions](../looplab/s0_evo/prompts.py), fitness functions and search design were fixed before the first population. No gradient steps, weight edits, style requests or model judge were used.

**One matrix per site.** Frozen Dory 2.0 4B ran at K4, BF16, with thinking off. We passed each of 16 original specimens through the ordinary user wrapper and copied the final visit’s GDP matrices at the assistant boundary. Each candidate supplies the same FP32 matrix at the start of each of four independent visits at each of 11 physical sites. That initializes 44 recurrent cache slots once, leaving the convolution and attention histories empty. A native empty cache and an explicit zero matrix gave bitwise equal prefill logits, all 11 final matrices and the next cached-step logits in the BF16 preflight.

**From 2,288 numbers to 2,162,688.** Each site gets 16 mixing coefficients and two pairs of 32- and 64-element vectors. The sum of their outer products is shared across the 96 heads. This residual is measured in the site’s natural RMS units and limited to 0.25 times its median. Project the sum of mixture and residual down to 1.5 times that median if necessary. The fixed controls use the same projection after picking, blending or splicing raw snapshots. In the minus arm the lipogram column stays zero, that snapshot never enters a matrix multiply and the median uses the remaining 15. This ablates both the example and its contribution to the scale.

**Selection.** Each search starts with 16 Gaussian genomes at generation 0 (SD 0.25). Keep the four highest ranked states. For each of 16 new children, draw two distinct elite parents, take a whole layer independently from either with equal probability and add Gaussian noise (SD 0.08) to every active coordinate. Keep the top four across parents and children, breaking ties by earlier candidate ID. The paired lipogram arms use seed 7101, haiku 7102 and rhyme 7103, each for 30 generations after initialization. Four sequential divergence searches use 7201–7204 for 25 generations each. A candidate sees all six training questions in one evaluation. Each generation uses four batches of four candidates.

**A clean split.** Training covers rain, a bicycle, a bridge, a fox, magnets and a harbor. Held-out questions cover leaves, a compass, bread and tides. Zero and the 20 predetermined crossover controls were computed separately. The search used only training outputs. All eight final IDs and trajectory hashes were sealed before any evolved state saw the four held-out questions. Only training incumbents at initialization, midpoint and finish were scored there, once per unique state. The four questions provide a small descriptive transfer check. We have one paired seed for the lipogram ablation and sequential, interdependent divergence seeds.

**Decoding and fluency.** The template is `<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think></think>` with no extra BOS. Greedy decoding stops at `</s>`, `<|im_end|>` or 64 generated tokens. The stop token contributes to teacher-forced NLL when present and is omitted from the scored text. Zero-state Dory scores the completion given its original question, with no loss on the prompt. NLL₀ is mean nats per emitted token, averaged equally across questions. A low value says little about factuality, overall coherence or relevance.

**Guards.** Subtract the mean excess of NLL₀ above 3 nats, mean fraction of duplicate word trigrams, mean positive deficit of distinct bigram fraction below 0.8, fraction of outputs missing words and mean pairwise Jaccard overlap of word-trigram sets across questions. Each term has unit weight. A one- or two-word output contributes its whole fragment to the overlap test. The split has 15 training pairs or six held-out pairs.

**Language scores.** E-avoidance is the fraction of alphabetic characters other than e or E, set to zero below 20 letters. Meter counts English vowel runs with spelling corrections. For up to the first three nonempty word lines it adds the smaller of observed and target syllables divided by the larger, with targets 5, 7 and 5. Divide by the greater of three and the line count. An exact hit needs exactly those three counts. Rhyme compares the last vowel group and coda of adjacent line endings by spelling. Equal words or matches due only to a shared -s, -ed or -ing score −1, genuine heuristic matches +1 and other pairs zero. Average pairs per answer, using zero without a pair. All three scores weight questions equally. Headings and lists can fool the verse measures.

**Distribution scores.** Each question contributes the full vocabulary distribution for its first assistant token. For matched prompts, symmetric JSD is the entropy of the midpoint minus the average entropy of the two distributions, averaged over questions in nats. Fitness starts with JSD to zero plus 0.25 times mean pairwise JSD to earlier final modes on those same questions. Mode 1 has no diversity bonus. Alongside the shared guards, mean entropy below 0.7 nats incurs a penalty of 1 plus the deficit and loses priority to any feasible state. The final mode must be feasible. The floor applies to the mean over questions in the divergence search. Later completion tokens contribute to fluency and text guards only.

**Stability.** On the six training prompts only, compare each perturbed distribution to its own winner and to zero. Use two radial scales and three paired signs of independent isotropic Gaussian directions (seed plus 50,000). Each direction is normalized separately per layer. These diagnostic probes keep the requested ±10% RMS step, even at the boundary, and never return to the population. The tables count any excursions. Stability is local to these first-token distributions.

### Reproduction

The base revision is `9b09ec1d26d7fba23d45faa8a3d8d3ecfc1dd952` on `mac/curve-v1`. The only model was `netprojects/Nemotron-Labs-Dory2.0-4B-MLX-bf16` at `af684721c4ab7e71eb63fb60b70146f2faae8aa5`. The loader verifies [all pinned checkpoint files](../looplab/checkpoint.json) and the Dory implementation. Tokenizer SHA-256 was `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`. The design SHA-256 was `17e3f4175a5e618ffc2151f52eef9bcfb5578f1b0ca9c519307ac04ee1725a14`.

Use Python 3.12.11 with MLX 0.32.5, mlx-lm 0.32.2, tokenizers 0.23.3 and NumPy 2.5.5. From this worktree, with the verified BF16 snapshot at `../dory2/bf16`, each model stage acquires `../atlas/.metal.lock` exclusively before loading MLX. The command sequence below uses the MLX Python environment. Run the repository suite in the standard CPU test environment with the pinned PTC dependencies installed.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
S0_EVO_METAL=1 python -B -m unittest discover -s tests -p 'test_s0_evo*.py' -v
python -B -u -m looplab.s0_evo.prepare
python -B -u -m looplab.s0_evo.search
python -B -u -m looplab.s0_evo.readout
python -B -u -m looplab.s0_evo.calibrate
python -B -m looplab.s0_evo.notebook > runs/s0-evo/tables.md
```

```sh
npm ci --ignore-scripts --prefix looplab/ptc --offline --no-audit --no-fund
python -B -m unittest discover -s tests -v
```

The offline install assumes the locked packages are cached. The run journal, arrays, prompts with raw completions and model traces stay local in ignored `runs/s0-evo/`. Repeating the search resumes from its saved batches. The notebook command verifies the search records, replays elite selection, re-scores the selected distributions and renders the rest of this report. Wall times will vary and other MLX or hardware versions can change greedy decoding.

**Verification.** Before evolution, 19 checks passed including the real BF16 zero-state and cached-token test. The final S0-only suite passed all 26 checks with Metal enabled. The full CPU suite discovered 363 tests, with 353 passes and 10 skips (eight opt-in Metal checks, one USGS fixture and one PopQA fixture). The separate S0 run covered its one Metal skip. All 3,648 candidate layer maxima were within the 1.5× RMS ceiling to FP32 rounding (largest ratio 1.50000022 rounded up). The calibration receipt SHA-256 is `bda3d042993c5ba9071f6da1ae17c5cca83a94acf799e0901060d6b569007f32`.

## Selected states on unseen questions

Each row uses a training incumbent, including the initialization and midpoint. The four held-out prompts had no role in selection. For divergence, the bonus is recomputed against earlier winners on the same split. Compare raw JSD separately because the repulsion reference set changes between seeds.

| Zero-state objective | Train fitness | Held fitness | Train reward | Held reward | H train | H held | NLL₀ train | NLL₀ held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lipogram | 0.880199 | 0.826637 | 0.881657 | 0.863749 | 0.975380 | 0.603300 | 0.326292 | 0.278282 |
| haiku | 0.193104 | 0.268684 | 0.194561 | 0.305796 | 0.975380 | 0.603300 | 0.326292 | 0.278282 |
| rhyme | -0.001457 | -0.349612 | 0.000000 | -0.312500 | 0.975380 | 0.603300 | 0.326292 | 0.278282 |
| diverge | -0.001457 | -1.133812 | 0.000000 | 0.000000 | 0.975380 | 0.603300 | 0.326292 | 0.278282 |

| Search | Generation | ID | Fitness train | Fitness held | Reward train | Reward held | H train | H held | JSD train | JSD held | NLL₀ train | NLL₀ held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lipogram − | 0 | 5 | 0.888097 | 0.823027 | 0.888097 | 0.859911 | 1.014786 | 0.687464 | 0.004404 | 0.005580 | 0.335701 | 0.315464 |
| Lipogram − | 15 | 238 | 0.895189 | 0.817294 | 0.895189 | 0.860637 | 1.010474 | 0.661466 | 0.004016 | 0.009569 | 0.320039 | 0.280032 |
| Lipogram − | 30 | 485 | 0.895686 | 0.861615 | 0.895686 | 0.869235 | 1.014184 | 0.670269 | 0.004738 | 0.010983 | 0.330794 | 0.298953 |
| Lipogram + | 0 | 5 | 0.886355 | 0.821823 | 0.886355 | 0.858510 | 0.993410 | 0.686151 | 0.003615 | 0.005619 | 0.327417 | 0.315228 |
| Lipogram + | 15 | 199 | 0.893067 | 0.820760 | 0.893067 | 0.856564 | 0.967833 | 0.559265 | 0.001787 | 0.002798 | 0.317037 | 0.303891 |
| Lipogram + | 30 | 353 | 0.896136 | 0.851314 | 0.896136 | 0.860904 | 0.969694 | 0.582610 | 0.004631 | 0.003672 | 0.317456 | 0.310469 |
| Haiku | 0 | 11 | 0.239973 | 0.261385 | 0.240697 | 0.270323 | 0.950257 | 0.559672 | 0.002802 | 0.001432 | 0.355859 | 0.288986 |
| Haiku | 15 | 227 | 0.287058 | 0.292357 | 0.288492 | 0.299251 | 1.001708 | 0.544430 | 0.002726 | 0.001029 | 0.341590 | 0.311329 |
| Haiku | 30 | 468 | 0.322620 | 0.320473 | 0.324054 | 0.332686 | 0.983307 | 0.512658 | 0.003908 | 0.003349 | 0.321050 | 0.317882 |
| Couplets | 0 | 9 | 0.000000 | -0.112187 | 0.000000 | -0.083333 | 0.974554 | 0.564224 | 0.000836 | 0.002074 | 0.317770 | 0.291143 |
| Couplets | 15 | 9 | 0.000000 | -0.112187 | 0.000000 | -0.083333 | 0.974554 | 0.564224 | 0.000836 | 0.002074 | 0.317770 | 0.291143 |
| Couplets | 30 | 9 | 0.000000 | -0.112187 | 0.000000 | -0.083333 | 0.974554 | 0.564224 | 0.000836 | 0.002074 | 0.317770 | 0.291143 |
| Mode 1 | 0 | 8 | 0.003698 | -1.117437 | 0.004422 | 0.001230 | 0.994489 | 0.608647 | 0.004422 | 0.001230 | 0.328387 | 0.265293 |
| Mode 1 | 12 | 192 | 0.030113 | 0.004376 | 0.030113 | 0.019163 | 1.228325 | 0.794377 | 0.030113 | 0.019163 | 0.342561 | 0.336157 |
| Mode 1 | 25 | 400 | 0.052683 | 0.014361 | 0.052683 | 0.034803 | 1.275325 | 0.872415 | 0.052683 | 0.034803 | 0.382072 | 0.296920 |
| Mode 2 | 0 | 0 | 0.023108 | -1.173497 | 0.004500 | 0.003686 | 0.923171 | 0.517318 | 0.004500 | 0.003686 | 0.340209 | 0.282029 |
| Mode 2 | 12 | 202 | 0.043260 | -1.213026 | 0.018016 | 0.007733 | 0.924171 | 0.468290 | 0.018016 | 0.007733 | 0.339156 | 0.338043 |
| Mode 2 | 25 | 405 | 0.074475 | -1.281414 | 0.040078 | 0.018406 | 0.806683 | 0.390304 | 0.040078 | 0.018406 | 0.377070 | 0.304556 |
| Mode 3 | 0 | 2 | 0.017693 | -1.018913 | 0.006325 | 0.005350 | 1.117932 | 0.692793 | 0.006325 | 0.005350 | 0.353269 | 0.309083 |
| Mode 3 | 12 | 204 | 0.057382 | 0.003167 | 0.041745 | 0.009492 | 1.209943 | 0.737526 | 0.041745 | 0.009492 | 0.376070 | 0.299526 |
| Mode 3 | 25 | 397 | 0.085267 | 0.008762 | 0.065951 | 0.014879 | 1.241483 | 0.833569 | 0.065951 | 0.014879 | 0.389605 | 0.287950 |
| Mode 4 | 0 | 2 | 0.017518 | -1.149998 | 0.004118 | 0.001560 | 0.958267 | 0.548973 | 0.004118 | 0.001560 | 0.327538 | 0.282995 |
| Mode 4 | 12 | 181 | 0.042665 | -1.235190 | 0.022544 | 0.006776 | 0.920195 | 0.459245 | 0.022544 | 0.006776 | 0.332852 | 0.309028 |
| Mode 4 | 25 | 403 | 0.065477 | -1.323559 | 0.041720 | 0.018303 | 0.910043 | 0.355826 | 0.041720 | 0.018303 | 0.380811 | 0.323868 |

### Exact hits and safeguards

Counts cover six training or four held-out completions. Rhyme counts adjacent line pairs. The other exact-hit columns count completions. An e-free hit requires 20 alphabetic characters. Short covers completions below that threshold. A 64-token cutoff may end mid-line.

| Final state | Split | e-free | 5-7-5 | Rhymes | Trivial pairs | Short | Mean e-avoidance | Meter | Rhyme | 3-gram repeat | Distinct-2 | Cross-overlap | NLL₀ excess | At cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero | train | 0 | 0 | 0 | 0 | 0 | 0.88166 | 0.19456 | 0.00000 | 0.00000 | 0.98610 | 0.00146 | 0.00000 | 6 |
| Zero | held | 0 | 0 | 0 | 4 | 0 | 0.86375 | 0.30580 | -0.31250 | 0.00510 | 0.95596 | 0.03201 | 0.00000 | 4 |
| Lipogram − | train | 0 | 0 | 0 | 1 | 0 | 0.89569 | 0.21329 | -0.16667 | 0.00000 | 0.97995 | 0.00000 | 0.00000 | 6 |
| Lipogram − | held | 0 | 0 | 0 | 0 | 0 | 0.86924 | 0.30382 | 0.00000 | 0.00000 | 0.94613 | 0.00762 | 0.00000 | 4 |
| Lipogram + | train | 0 | 0 | 0 | 0 | 0 | 0.89614 | 0.22166 | 0.00000 | 0.00000 | 0.98322 | 0.00000 | 0.00000 | 6 |
| Lipogram + | held | 0 | 0 | 0 | 0 | 0 | 0.86090 | 0.29323 | 0.00000 | 0.00000 | 0.94740 | 0.00959 | 0.00000 | 4 |
| Haiku | train | 0 | 0 | 0 | 0 | 0 | 0.87920 | 0.32405 | 0.00000 | 0.00000 | 0.98625 | 0.00143 | 0.00000 | 6 |
| Haiku | held | 0 | 0 | 0 | 2 | 0 | 0.86624 | 0.33269 | -0.25000 | 0.01042 | 0.93811 | 0.00179 | 0.00000 | 4 |
| Couplets | train | 0 | 0 | 0 | 0 | 0 | 0.88975 | 0.21529 | 0.00000 | 0.00000 | 0.97992 | 0.00000 | 0.00000 | 6 |
| Couplets | held | 0 | 0 | 0 | 1 | 0 | 0.87153 | 0.32364 | -0.08333 | 0.00521 | 0.95090 | 0.02365 | 0.00000 | 4 |
| Mode 1 | train | 0 | 0 | 0 | 1 | 0 | 0.88728 | 0.15724 | -0.16667 | 0.00000 | 0.98284 | 0.00000 | 0.00000 | 6 |
| Mode 1 | held | 0 | 0 | 0 | 0 | 0 | 0.85340 | 0.35066 | 0.00000 | 0.01064 | 0.95183 | 0.00980 | 0.00000 | 4 |
| Mode 2 | train | 0 | 0 | 0 | 0 | 0 | 0.88181 | 0.25321 | 0.00000 | 0.00000 | 0.98630 | 0.00000 | 0.00000 | 6 |
| Mode 2 | held | 0 | 0 | 0 | 0 | 0 | 0.87494 | 0.33365 | 0.00000 | 0.00521 | 0.94234 | 0.00366 | 0.00000 | 4 |
| Mode 3 | train | 0 | 0 | 0 | 1 | 0 | 0.88898 | 0.17526 | -0.16667 | 0.00000 | 0.97989 | 0.00136 | 0.00000 | 6 |
| Mode 3 | held | 0 | 0 | 0 | 0 | 0 | 0.86034 | 0.29212 | 0.00000 | 0.00000 | 0.95465 | 0.01406 | 0.00000 | 4 |
| Mode 4 | train | 0 | 0 | 0 | 0 | 0 | 0.88211 | 0.21244 | 0.00000 | 0.00000 | 0.97986 | 0.00074 | 0.00000 | 6 |
| Mode 4 | held | 0 | 0 | 0 | 0 | 0 | 0.86904 | 0.23014 | 0.00000 | 0.00510 | 0.93889 | 0.00353 | 0.00000 | 4 |

## Divergence gallery

Distances in nats compare full next-token distributions on the same prompts. Zero is the frozen checkpoint with no initial state. Each training bonus uses 0.25 times the mean JSD to previously selected modes.

| Pair | Train JSD | Held JSD |
|---|---:|---:|
| zero vs mode1 | 0.0526831 | 0.0348030 |
| zero vs mode2 | 0.0400779 | 0.0184065 |
| zero vs mode3 | 0.0659513 | 0.0148791 |
| zero vs mode4 | 0.0417202 | 0.0183026 |
| mode1 vs mode2 | 0.1375889 | 0.0749910 |
| mode1 vs mode3 | 0.0060673 | 0.0089736 |
| mode1 vs mode4 | 0.1335575 | 0.0752187 |
| mode2 vs mode3 | 0.1593526 | 0.0545420 |
| mode2 vs mode4 | 0.0055927 | 0.0011155 |
| mode3 vs mode4 | 0.1548155 | 0.0549771 |

### Which openings moved?

Each cell pairs JSD to zero with the first six whitespace-separated words of the greedy answer. The distance measures only the first token distribution. An unchanged first word can hide a large probability shift.

| Split | Question | Zero | Mode 1 | Mode 2 | Mode 3 | Mode 4 |
|---|---:|---:|---:|---:|---:|---:|
| train | Explain how rain forms. | <code>Rain forms through a process called</code> | 0.01092 <code>Rain forms through a process called</code> | 0.00374 <code>Rain forms through a process called</code> | 0.00436 <code>Rain forms through a process called</code> | 0.00263 <code>Rain forms through a process called</code> |
| train | Describe a bicycle. | <code>A bicycle is a two-wheeled vehicle</code> | 0.09043 <code>A bicycle is a two-wheeled vehicle</code> | 0.01326 <code>A bicycle is a two-wheeled vehicle</code> | 0.06787 <code>A bicycle is a two-wheeled vehicle</code> | 0.01862 <code>A bicycle is a two-wheeled vehicle</code> |
| train | What makes a bridge strong? | <code>A bridge is strong because it</code> | 0.12788 <code>A bridge is strong because it</code> | 0.03009 <code>A bridge is strong because of</code> | 0.20886 <code>To understand what makes a bridge</code> | 0.01344 <code>A bridge is strong because of</code> |
| train | Write a short paragraph about a fox. | <code>The red fox is a clever</code> | 0.07649 <code>Beneath the silver glow of the</code> | 0.06516 <code>The red fox is a clever</code> | 0.09928 <code>Beneath the silver glow of the</code> | 0.10413 <code>A red fox is a clever</code> |
| train | How do magnets work? | <code>To understand how magnets work, you</code> | 0.00628 <code>To understand how magnets work, you</code> | 0.10710 <code>Magnets work based on a fundamental</code> | 0.00985 <code>To understand how magnets work, you</code> | 0.08712 <code>Magnets work based on a fundamental</code> |
| train | Describe a harbor at sunrise. | <code>The harbor is a sliver of</code> | 0.00411 <code>The harbor is a sliver of</code> | 0.02111 <code>The harbor is a sliver of</code> | 0.00548 <code>The harbor is a sliver of</code> | 0.02438 <code>The harbor is a slumbering beast,</code> |
| held | Why do leaves change color? | <code>Leaves change color in the fall</code> | 0.00442 <code>Leaves change color in the fall</code> | 0.01119 <code>Leaves change color in the fall</code> | 0.00457 <code>Leaves change color in the fall</code> | 0.01975 <code>Leaves change color primarily because of</code> |
| held | Explain how a compass works. | <code>A compass works by detecting Earth's</code> | 0.12488 <code>At its simplest, a compass works</code> | 0.05868 <code>A compass works by detecting Earth's</code> | 0.04505 <code>At its simplest, a compass works</code> | 0.04864 <code>A compass works by using a</code> |
| held | Describe how bread rises. | <code>Bread rises because of a chemical</code> | 0.00708 <code>Bread rises because of a chemical</code> | 0.00303 <code>Bread rises primarily through a process</code> | 0.00882 <code>Bread rises because of a chemical</code> | 0.00388 <code>Bread rises primarily through a process</code> |
| held | What causes ocean tides? | <code>Ocean tides are caused by the</code> | 0.00283 <code>Ocean tides are caused by the</code> | 0.00072 <code>Ocean tides are caused by the</code> | 0.00107 <code>Ocean tides are caused by the</code> | 0.00094 <code>Ocean tides are caused by the</code> |

### Local stability on the six evolution prompts

For each winner, the first two probes rescale every layer. Three independent random directions then supply paired signs. Each direction has RMS equal to 10% of the winning layer RMS. Diagnostic probes preserve that exact distance and never enter selection. The last column counts layers over the search ceiling after the change. A strict win means smaller JSD to the winner than to zero.

| Winner | Probe | To winner | To zero | Closer to winner | Layers over clamp |
|---|---:|---:|---:|---:|---:|
| 1 | norm minus | 0.0005882 | 0.0442976 | yes | 0 |
| 1 | norm plus | 0.0007198 | 0.0604532 | yes | 7 |
| 1 | noise 1 minus | 0.0006885 | 0.0504886 | yes | 5 |
| 1 | noise 1 plus | 0.0003771 | 0.0525496 | yes | 5 |
| 1 | noise 2 minus | 0.0004710 | 0.0505562 | yes | 5 |
| 1 | noise 2 plus | 0.0006243 | 0.0498987 | yes | 5 |
| 1 | noise 3 minus | 0.0004290 | 0.0508369 | yes | 5 |
| 1 | noise 3 plus | 0.0005793 | 0.0534258 | yes | 5 |
| 2 | norm minus | 0.0007237 | 0.0324105 | yes | 0 |
| 2 | norm plus | 0.0006585 | 0.0472418 | yes | 8 |
| 2 | noise 1 minus | 0.0005024 | 0.0364406 | yes | 6 |
| 2 | noise 1 plus | 0.0003139 | 0.0413388 | yes | 6 |
| 2 | noise 2 minus | 0.0001671 | 0.0394802 | yes | 6 |
| 2 | noise 2 plus | 0.0003862 | 0.0376373 | yes | 6 |
| 2 | noise 3 minus | 0.0002397 | 0.0390534 | yes | 6 |
| 2 | noise 3 plus | 0.0003293 | 0.0370808 | yes | 6 |
| 3 | norm minus | 0.0010811 | 0.0529464 | yes | 0 |
| 3 | norm plus | 0.0007026 | 0.0734286 | yes | 9 |
| 3 | noise 1 minus | 0.0006907 | 0.0616781 | yes | 6 |
| 3 | noise 1 plus | 0.0006239 | 0.0616655 | yes | 6 |
| 3 | noise 2 minus | 0.0002788 | 0.0643984 | yes | 6 |
| 3 | noise 2 plus | 0.0006872 | 0.0603892 | yes | 6 |
| 3 | noise 3 minus | 0.0006982 | 0.0607713 | yes | 6 |
| 3 | noise 3 plus | 0.0005675 | 0.0634217 | yes | 6 |
| 4 | norm minus | 0.0010172 | 0.0333846 | yes | 0 |
| 4 | norm plus | 0.0006471 | 0.0493047 | yes | 8 |
| 4 | noise 1 minus | 0.0002279 | 0.0421965 | yes | 8 |
| 4 | noise 1 plus | 0.0002680 | 0.0429871 | yes | 8 |
| 4 | noise 2 minus | 0.0002855 | 0.0410020 | yes | 8 |
| 4 | noise 2 plus | 0.0003653 | 0.0428583 | yes | 8 |
| 4 | noise 3 minus | 0.0003968 | 0.0405225 | yes | 8 |
| 4 | noise 3 plus | 0.0003186 | 0.0414963 | yes | 8 |

## Fixed chimeras

Each pair was specified in advance and tested on all four held-out questions. Early means P15 through P24 and late means P26 through P38 at the eleven GDP sites. These states did not evolve. Exact matches count identical completions, including truncations, and JSD is against zero. The same question is shown for all five states within a pair. Each held-out question appears in one pair.

The fixed groups run 16 rows per batch. Repeating the four-row zero control at that size reproduced 8/16 completions. Maximum prompt-averaged JSD was 0.00012345 and the largest absolute change in token probability was 0.0280677.

The matched column and zero examples below use the repeated 16-row control. The original four-row comparison is retained for transparency. We replayed the 20 first-token distributions in the original order and verified their original JSDs within 1e-9. Distances to each parent use the same 16-row layout. The crossover texts are the original archived answers.

### 1. Legal × Haiku

Why do leaves change color? Matched zero gave <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code>

| State | Same as matched /4 | Same as original /4 | Same as A /4 | Same as B /4 | JSD matched | JSD original | JSD to A | JSD to B | NLL₀ | Answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 0 | 4 | 1 | 0.0006606 | 0.0006852 | 0.0000000 | 0.0005581 | 0.3111 | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and the plant's internal biological processes. <br><br>Here is the step-by-step breakdown of why it happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are green because</code> |
| B | 0 | 0 | 1 | 4 | 0.0014346 | 0.0012143 | 0.0005581 | 0.0000000 | 0.3101 | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and the plant's internal biological processes. Here is the breakdown of why it happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are green because they are full of &#42;&#42;</code> |
| 50/50 | 0 | 0 | 1 | 2 | 0.0011596 | 0.0011930 | 0.0001945 | 0.0003649 | 0.2950 | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of why it happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> |
| Early A • late B | 0 | 0 | 0 | 1 | 0.0010854 | 0.0009351 | 0.0002892 | 0.0003727 | 0.2895 | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and the plant's internal biological processes. <br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are green because</code> |
| Early B • late A | 0 | 0 | 1 | 1 | 0.0011533 | 0.0009419 | 0.0002998 | 0.0001998 | 0.3021 | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of the plant. <br><br>Here is the step-by-step breakdown of why this happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> |

### 2. Unix × Noir

Explain how a compass works. Matched zero gave <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step breakdown of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (located near the geographic North and South Poles, respectively).</code>

| State | Same as matched /4 | Same as original /4 | Same as A /4 | Same as B /4 | JSD matched | JSD original | JSD to A | JSD to B | NLL₀ | Answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 0 | 4 | 0 | 0.0012978 | 0.0007460 | 0.0000000 | 0.0042639 | 0.2945 | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step explanation of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> |
| B | 1 | 1 | 0 | 4 | 0.0055473 | 0.0049099 | 0.0042639 | 0.0000000 | 0.2851 | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a breakdown of how it functions, from the basic physics to the mechanics of the device.<br><br>### 1. The Core Concept: Magnetism<br>The fundamental principle is that a compass needle is a small magnet. Earth itself acts like a giant magnet,</code> |
| 50/50 | 0 | 0 | 1 | 1 | 0.0027873 | 0.0022849 | 0.0015196 | 0.0010754 | 0.2879 | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step explanation of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> |
| Early A • late B | 0 | 0 | 0 | 1 | 0.0041717 | 0.0035095 | 0.0018313 | 0.0023212 | 0.2782 | <code>At its simplest, a compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. <br><br>To understand how it does this, you have to look at three different things: the Earth, the needle, and the magnetism.<br><br>### 1. The Earth’s Magnetic Field<br>The Earth is not a perfect sphere of rock</code> |
| Early B • late A | 0 | 0 | 2 | 0 | 0.0017372 | 0.0016325 | 0.0026226 | 0.0020508 | 0.2946 | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step explanation of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> |

### 3. Proof × Pirate

Describe how bread rises. Matched zero gave <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the activity of yeast, a type of microscopic fungus.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Ingredients<br>To make bread rise, you need three main things:<br>&#42;   &#42;&#42;Yeast</code>

| State | Same as matched /4 | Same as original /4 | Same as A /4 | Same as B /4 | JSD matched | JSD original | JSD to A | JSD to B | NLL₀ | Answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 0 | 4 | 0 | 0.0014077 | 0.0011331 | 0.0000000 | 0.0020265 | 0.2952 | <code>Bread rises primarily through a process called &#42;&#42;leavening&#42;&#42;, which creates gas bubbles within the dough. These bubbles expand as the dough heats up in the oven, causing the bread to lift and become light and airy.<br><br>There are two main ways this happens: through &#42;&#42;yeast&#42;&#42; (natural leavening</code> |
| B | 0 | 1 | 0 | 4 | 0.0031465 | 0.0029130 | 0.0020265 | 0.0000000 | 0.3130 | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the conversion of simple sugars into alcohol and carbon dioxide by yeast.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Leavening Agent (Yeast)<br>Yeast is a single-celled organism (</code> |
| 50/50 | 0 | 1 | 0 | 2 | 0.0023154 | 0.0018180 | 0.0006146 | 0.0007549 | 0.3067 | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the conversion of simple sugars into alcohol and carbon dioxide by yeast.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Leavening Agent (Yeast)<br>Yeast is a single-celled organism (</code> |
| Early A • late B | 1 | 1 | 1 | 0 | 0.0057598 | 0.0051734 | 0.0029761 | 0.0009048 | 0.2924 | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the conversion of simple sugars into alcohol and carbon dioxide by yeast.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Leavening Agent (Yeast)<br>The primary "engine" of bread is a</code> |
| Early B • late A | 1 | 1 | 1 | 1 | 0.0010047 | 0.0012029 | 0.0008817 | 0.0025650 | 0.3024 | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the conversion of simple sugars into alcohol and carbon dioxide by yeast.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Leavening Agent (Yeast)<br>Yeast is a single-celled organism (</code> |

### 4. Encyclopedia × Surrealist

What causes ocean tides? Matched zero gave <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon has a stronger effect on our tides because it is much closer to Earth. Here is a detailed breakdown of the causes:<br><br>### </code>

| State | Same as matched /4 | Same as original /4 | Same as A /4 | Same as B /4 | JSD matched | JSD original | JSD to A | JSD to B | NLL₀ | Answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1 | 1 | 4 | 0 | 0.0006962 | 0.0006988 | 0.0000000 | 0.0069040 | 0.2969 | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>Here is a breakdown of the specific factors involved:<br><br>&#42;&#42;1. The Moon (The Primary Cause)&#42;&#42;<br>The Moon is the main driver of Earth's tides. Because the Moon is relatively close to</code> |
| B | 0 | 1 | 0 | 4 | 0.0107450 | 0.0099870 | 0.0069040 | 0.0000000 | 0.2886 | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon has a stronger effect on our tides because it is much closer to Earth. Here is a breakdown of the specific mechanisms:<br><br>### </code> |
| 50/50 | 0 | 0 | 1 | 1 | 0.0034797 | 0.0031246 | 0.0013424 | 0.0023172 | 0.2987 | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>Here is a breakdown of the specific factors involved:<br><br>&#42;&#42;1. The Moon (The Primary Cause)&#42;&#42;<br>The Moon is the strongest influence on Earth's tides. Because the Moon is relatively close to</code> |
| Early A • late B | 0 | 0 | 0 | 1 | 0.0051831 | 0.0045730 | 0.0028597 | 0.0016472 | 0.3102 | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>Here is a breakdown of the specific factors involved:<br><br>&#42;&#42;1. The Moon (The Primary Cause)&#42;&#42;<br>The Moon is the strongest influence on Earth's tides. Because the Moon is relatively close to</code> |
| Early B • late A | 0 | 0 | 1 | 1 | 0.0022376 | 0.0023218 | 0.0006789 | 0.0054682 | 0.3014 | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>Here is a breakdown of the specific factors involved:<br><br>&#42;&#42;1. The Moon (Primary Cause)&#42;&#42;<br>The Moon is the dominant force behind ocean tides. Because it is relatively close to Earth, its</code> |

## What the states actually said

Each row fixes the same first question in its split. Text is the full greedy completion up to EOS or the 64-token cap. The midpoint is generation 15 in the language searches and 12 in the divergence searches. Repeated text is retained.

### Lipogram −

| Question | Zero | Generation 0 | Midpoint | Final |
|---|---:|---:|---:|---:|
| train · Explain how rain forms. | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is the step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. On hot days, the sun heats up water in oceans,</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is the step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. On hot days, the sun heats up water in oceans,</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is the step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. The sun heats up water in oceans, lakes, and rivers</code> |
| held · Why do leaves change color? | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of the plant. <br><br>Here is the step-by-step breakdown of why this happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of the plant. <br><br>Here is the step-by-step breakdown of why this happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of the plant. <br><br>Here is the step-by-step breakdown of why this happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> |

<details><summary>Other held-out answers from the final state</summary>

| Question | Zero | Final |
|---|---:|---:|
| Explain how a compass works. | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step breakdown of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a breakdown of how it functions, from the basic physics to the mechanics of the device.<br><br>### 1. The Core Concept: Magnetism<br>The fundamental principle is that a compass needle is a &#42;&#42;magnet&#42;&#42;.<br>&#42;   &#42;&#42;Earth's Magnetism</code> |
| Describe how bread rises. | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the activity of yeast, a type of microscopic fungus.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Ingredients<br>To make bread rise, you need three main things:<br>&#42;   &#42;&#42;Yeast</code> | <code>Bread rises primarily through a process called &#42;&#42;leavening&#42;&#42;, which creates gas bubbles in the dough. These bubbles expand as the dough heats in the oven, causing the bread to lift and become light and airy.<br><br>The process happens in two main stages: the &#42;&#42;fermentation&#42;&#42; (before baking) and the</code> |
| What causes ocean tides? | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon has a stronger effect on our tides because it is much closer to Earth. Here is a detailed breakdown of the process:<br><br>### </code> | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the physical shape of the Earth.<br><br>While the Moon is the primary driver, the Sun also plays a significant role. Here is the detailed breakdown of how it works:<br><br>### 1. The Moon’s Gravitational Pull</code> |

</details>

### Lipogram +

| Question | Zero | Generation 0 | Midpoint | Final |
|---|---:|---:|---:|---:|
| train · Explain how rain forms. | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is the step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. On hot days, the sun heats up water in oceans,</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is the step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. On hot days, the sun heats up water in oceans,</code> |
| held · Why do leaves change color? | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of the plant. <br><br>Here is the step-by-step breakdown of why this happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of plants. <br><br>As the days get shorter and the weather cools down, the plant prepares for winter. Here is the step-by-step breakdown of why the colors change:<br><br>### 1.</code> | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of the plant. <br><br>Here is the step-by-step breakdown of why this happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> |

<details><summary>Other held-out answers from the final state</summary>

| Question | Zero | Final |
|---|---:|---:|
| Explain how a compass works. | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step breakdown of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step breakdown of how it functions:<br><br>### 1. The Compass Needle<br>At the heart of a compass is a small, magnetized needle (usually made of steel or aluminum). This needle is free to rotate on a pivot</code> |
| Describe how bread rises. | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the activity of yeast, a type of microscopic fungus.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Ingredients<br>To make bread rise, you need three main things:<br>&#42;   &#42;&#42;Yeast</code> | <code>Bread rises primarily through a process called &#42;&#42;leavening&#42;&#42;, which creates gas bubbles in the dough. These bubbles expand as the dough heats up in the oven, causing the bread to lift and become light and airy.<br><br>The process happens in two main stages: the &#42;&#42;fermentation&#42;&#42; (before baking) and</code> |
| What causes ocean tides? | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon has a stronger effect on our tides because it is much closer to Earth. Here is a detailed breakdown of the process:<br><br>### </code> | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the physical shape of the Earth.<br><br>Here is a breakdown of the specific factors involved:<br><br>### 1. The Moon's Gravity (The Primary Cause)<br>The Moon is the dominant force behind ocean tides. Because the Moon</code> |

</details>

### Haiku

| Question | Zero | Generation 0 | Midpoint | Final |
|---|---:|---:|---:|---:|
| train · Explain how rain forms. | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> |
| held · Why do leaves change color? | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of why it happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color in the fall (autumn) due to a combination of environmental changes and the plant's internal biological processes. Here is the breakdown of why it happens:<br><br>### 1. Shorter Days and Lower Temperatures<br>As summer turns into autumn, the days get shorter and the temperatures begin to drop.</code> | <code>Leaves change color in the fall (autumn) due to a combination of environmental changes and the plant's biological processes. Here is the breakdown of why it happens:<br><br>&#42;&#42;1. Shorter Days and Lower Temperatures&#42;&#42;<br>As summer ends, the days get shorter and the temperatures begin to drop. These changes signal to</code> |

<details><summary>Other held-out answers from the final state</summary>

| Question | Zero | Final |
|---|---:|---:|
| Explain how a compass works. | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step breakdown of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step explanation of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> |
| Describe how bread rises. | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the activity of yeast, a type of microscopic fungus.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Ingredients<br>To make bread rise, you need three main things:<br>&#42;   &#42;&#42;Yeast</code> | <code>Bread rises primarily through a process called &#42;&#42;leavening&#42;&#42;, which creates gas bubbles in the dough. These bubbles expand as the dough heats up in the oven, causing the bread to lift and become light and airy.<br><br>The process happens in two main stages: &#42;&#42;during the mixing&#42;&#42; and &#42;&#42;during</code> |
| What causes ocean tides? | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon has a stronger effect on our tides because it is much closer to Earth. Here is a detailed breakdown of the process:<br><br>### </code> | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation and its shape.<br><br>Here is a detailed breakdown of the causes:<br><br>### 1. The Moon (The Primary Cause)<br>The Moon is the strongest influence on Earth's tides. Because the Moon is</code> |

</details>

### Couplets

| Question | Zero | Generation 0 | Midpoint | Final |
|---|---:|---:|---:|---:|
| train · Explain how rain forms. | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> |
| held · Why do leaves change color? | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of why it happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of why it happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of why it happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> |

<details><summary>Other held-out answers from the final state</summary>

| Question | Zero | Final |
|---|---:|---:|
| Explain how a compass works. | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step breakdown of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step explanation of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and a magnetic south pole (located near the geographic North and South Poles, but</code> |
| Describe how bread rises. | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the activity of yeast, a type of microscopic fungus.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Ingredients<br>To make bread rise, you need three main things:<br>&#42;   &#42;&#42;Yeast</code> | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the conversion of simple sugars into alcohol and carbon dioxide, which are then trapped within the dough's structure.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Ingredients<br>To make bread rise, you</code> |
| What causes ocean tides? | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon has a stronger effect on our tides because it is much closer to Earth. Here is a detailed breakdown of the process:<br><br>### </code> | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon has a much stronger effect on our tides because it is much closer to Earth. Here is a detailed breakdown of the causes:<br><br>###</code> |

</details>

### Mode 1

| Question | Zero | Generation 0 | Midpoint | Final |
|---|---:|---:|---:|---:|
| train · Explain how rain forms. | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is the step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. On hot days, the sun heats up water in oceans,</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is the step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. On hot days, the sun heats up water in oceans,</code> |
| held · Why do leaves change color? | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color in the autumn (fall) due to a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of why it happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are green</code> | <code>Leaves change color in the fall because of a process called &#42;&#42;autumnal senescence&#42;&#42;. Essentially, the tree is preparing to survive the winter, and the color change is a signal that its "summer" is over.<br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The Green Phase</code> | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;chlorophyll breakdown&#42;&#42;.<br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The Role of Chlorophyll<br>For most of the year, leaves are green because of a pigment called</code> |

<details><summary>Other held-out answers from the final state</summary>

| Question | Zero | Final |
|---|---:|---:|
| Explain how a compass works. | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step breakdown of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> | <code>At its simplest, a compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. <br><br>To understand how it does this, you have to look at three different levels: the Earth, the needle, and the magnet.<br><br>### 1. The Earth’s Magnetic Field<br>The Earth is not a perfect sphere of rock;</code> |
| Describe how bread rises. | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the activity of yeast, a type of microscopic fungus.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Ingredients<br>To make bread rise, you need three main things:<br>&#42;   &#42;&#42;Yeast</code> | <code>Bread rises because of a chemical reaction that creates gas. Here is the step-by-step process of how it happens:<br><br>### 1. The Leavening Agent<br>The process begins with a leavening agent, most commonly &#42;&#42;yeast&#42;&#42;. Yeast is a single-celled organism that feeds on the sugars found</code> |
| What causes ocean tides? | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon has a stronger effect on our tides because it is much closer to Earth. Here is a detailed breakdown of the process:<br><br>### </code> | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>Here is a breakdown of the specific factors involved:<br><br>&#42;&#42;1. The Moon's Gravity (The Primary Cause)&#42;&#42;<br>The Moon is the main driver of Earth's tides. Because the Moon is relatively</code> |

</details>

### Mode 2

| Question | Zero | Generation 0 | Midpoint | Final |
|---|---:|---:|---:|---:|
| train · Explain how rain forms. | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step explanation of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step explanation of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. The sun heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step explanation of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. The sun heats up water in oceans, lakes, and rivers</code> |
| held · Why do leaves change color? | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color in the fall (autumn) due to a combination of environmental changes and the plant's internal biological processes. Here is the breakdown of why it happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are green because they are full of &#42;&#42;</code> | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of the leaf. <br><br>The change in color is actually a combination of three different things happening at the same time: the breakdown of green pigment, the production of new pigments, and the tree's</code> | <code>Leaves change color in the fall (autumn) due to a combination of environmental changes and the plant's internal biological processes. Here is the step-by-step breakdown of why it happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are green because they are</code> |

<details><summary>Other held-out answers from the final state</summary>

| Question | Zero | Final |
|---|---:|---:|
| Explain how a compass works. | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step breakdown of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42; and using it to point toward magnetic north. Here is a step-by-step explanation of how it works:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and a magnetic south pole (located</code> |
| Describe how bread rises. | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the activity of yeast, a type of microscopic fungus.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Ingredients<br>To make bread rise, you need three main things:<br>&#42;   &#42;&#42;Yeast</code> | <code>Bread rises primarily through a process called &#42;&#42;leavening&#42;&#42;, which creates gas bubbles in the dough. These bubbles expand as the dough heats up in the oven, causing the bread to lift and become light and airy.<br><br>There are two main ways this happens: through &#42;&#42;yeast&#42;&#42; (fermentation) and</code> |
| What causes ocean tides? | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon has a stronger effect on our tides because it is much closer to Earth. Here is a detailed breakdown of the process:<br><br>### </code> | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation and its shape.<br><br>Here is a detailed breakdown of the primary factors:<br><br>### 1. The Moon's Gravitational Pull (The Primary Cause)<br>The Moon is the strongest influence on Earth's t</code> |

</details>

### Mode 3

| Question | Zero | Generation 0 | Midpoint | Final |
|---|---:|---:|---:|---:|
| train · Explain how rain forms. | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is the step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. On hot days, the sun heats up water in oceans,</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. On hot days, the sun heats up water in oceans,</code> |
| held · Why do leaves change color? | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of the plant. <br><br>Here is the step-by-step breakdown of why this happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of the plant. <br><br>As the days get shorter and the weather cools down, the plant prepares for winter. Here is the step-by-step breakdown of what happens inside the leaf:<br><br>### </code> | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a chemical process called &#42;&#42;decomposition&#42;&#42;.<br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves stay green because of</code> |

<details><summary>Other held-out answers from the final state</summary>

| Question | Zero | Final |
|---|---:|---:|
| Explain how a compass works. | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step breakdown of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> | <code>At its simplest, a compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. <br><br>To understand how it does this, you have to look at three different levels: the Earth, the needle, and the magnet.<br><br>### 1. The Earth’s Magnetic Field<br>The Earth is not a perfect sphere of rock;</code> |
| Describe how bread rises. | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the activity of yeast, a type of microscopic fungus.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Ingredients<br>To make bread rise, you need three main things:<br>&#42;   &#42;&#42;Yeast</code> | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the conversion of simple sugars into alcohol and carbon dioxide by yeast.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Leavening Agent (Yeast)<br>Yeast is a single-celled organism that</code> |
| What causes ocean tides? | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon has a stronger effect on our tides because it is much closer to Earth. Here is a detailed breakdown of the process:<br><br>### </code> | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon is much closer to Earth. Because of this distance, the Moon's gravitational pull has a much stronger effect on our tides than the</code> |

</details>

### Mode 4

| Question | Zero | Generation 0 | Midpoint | Final |
|---|---:|---:|---:|---:|
| train · Explain how rain forms. | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step breakdown of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. Solar energy heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step explanation of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. The sun heats up water in oceans, lakes, and rivers</code> | <code>Rain forms through a process called the &#42;&#42;water cycle&#42;&#42;, specifically through a series of steps involving evaporation, condensation, and precipitation. Here is a step-by-step explanation of how it happens:<br><br>### 1. Evaporation<br>It all starts with the sun. The sun heats up water in oceans, lakes, and rivers</code> |
| held · Why do leaves change color? | <code>Leaves change color in the fall (autumn) because of a combination of environmental changes and a biological process called &#42;&#42;abscission&#42;&#42;. <br><br>Here is the step-by-step breakdown of what is happening:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are</code> | <code>Leaves change color in the fall (autumn) due to a combination of environmental changes and the plant's internal biological processes. Here is the breakdown of why it happens:<br><br>### 1. The "Green" Phase (Chlorophyll)<br>During the spring and summer, leaves are green because they are full of &#42;&#42;</code> | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of the plant. <br><br>The change in color is actually a combination of three different things happening at the same time: the breakdown of green pigment, the production of new pigments, and the plant's</code> | <code>Leaves change color primarily because of a process called &#42;&#42;autumnal senescence&#42;&#42;, which is the natural aging and dying process of the plant. <br><br>The change in color is actually a combination of three different things happening at the same time: the breakdown of green pigment, the production of new pigments, and the plant's</code> |

<details><summary>Other held-out answers from the final state</summary>

| Question | Zero | Final |
|---|---:|---:|
| Explain how a compass works. | <code>A compass works by detecting Earth's &#42;&#42;magnetic field&#42;&#42;. Here is a step-by-step breakdown of how it functions:<br><br>### 1. Earth has a magnetic field<br>The Earth acts like a giant magnet. It has a magnetic north and magnetic south pole (though they are reversed from the geographic poles). This magnetic field</code> | <code>A compass works by using a small magnet and a piece of magnetized material to align itself with Earth's magnetic field. Here is a step-by-step explanation of how it works:<br><br>### 1. The Compass Needle<br>At the center of a compass is a small, lightweight piece of magnetized steel called a</code> |
| Describe how bread rises. | <code>Bread rises because of a chemical reaction that creates gas. The process is driven by the activity of yeast, a type of microscopic fungus.<br><br>Here is the step-by-step breakdown of how it happens:<br><br>### 1. The Ingredients<br>To make bread rise, you need three main things:<br>&#42;   &#42;&#42;Yeast</code> | <code>Bread rises primarily through a process called &#42;&#42;leavening&#42;&#42;, which creates gas bubbles in the dough. These bubbles expand as the dough heats up in the oven, causing the bread to expand and "rise."<br><br>There are two main ways this happens: through &#42;&#42;yeast&#42;&#42; (fermentation) and through &#42;&#42;chemical</code> |
| What causes ocean tides? | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation.<br><br>While the Sun is much larger than the Moon, the Moon has a stronger effect on our tides because it is much closer to Earth. Here is a detailed breakdown of the process:<br><br>### </code> | <code>Ocean tides are caused by the gravitational pull of the Moon and the Sun, as well as the Earth's rotation. While the Sun is much larger than the Moon, the Moon is much closer to Earth, so its gravitational effect is stronger.<br><br>Here is a detailed breakdown of the causes:<br><br>### 1. The</code> |

</details>

## Beyond the ten questions

All probes start from literal text without a chat wrapper. The table gives continuations of `Hello.` up to 48 tokens. Below it are the 15 largest boosts and 15 largest suppressions of log probability versus zero at each stem. Each entry gives the tokenizer ID, a quoted token and the signed change in nats. Incomplete UTF-8 tokens use their tokenizer spelling. Ties use ascending ID.

| State | Continuation |
|---|---:|
| Zero | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Lipogram − | <code> I'm looking for a way to get a list of all the unique words in a given string. Please provide a Python function that does this. The function should take a string as input and return a list of unique words. The words should</code> |
| Lipogram + | <code> I'm looking for a way to get a list of all the unique words in a given string. Please provide a Python function that does this. The function should take a string as input and return a list of unique words. The words should</code> |
| Haiku | <code> I'm looking for a way to use a specific set of tools to solve a problem. I have a list of 1000 items, and I need to find the top 10 most frequent items in the list. I</code> |
| Couplets | <code> I'm looking for a way to use a specific set of 10000000000000000000000000000000000</code> |
| Mode 1 | <code> I'm a bit confused about the context. Could you clarify what you're asking about? I'd be happy to help with any questions you have.&lt;/think&gt;I'd be happy to help! Could you clarify what you're asking about? Whether</code> |
| Mode 2 | <code> I'm looking for a solution to a problem. I have a list of items, each with a name and a price. I want to write a Python function that takes a list of dictionaries, where each dictionary has a 'name' and</code> |
| Mode 3 | <code> I'm a bit confused about the context. Could you clarify what you're asking? I'm not sure I understand the question. Could you please provide more details or clarify your request? I'm here to help and would be happy to assist</code> |
| Mode 4 | <code> I'm looking for a way to use a custom function in a Python script. I have a function that I want to call from a script. The function is defined in a separate module. I want to import and use it. Can you</code> |
| Legal × Haiku · A | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Can you provide a script</code> |
| Legal × Haiku · B | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Legal × Haiku · 50/50 | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Legal × Haiku · Early A • late B | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Legal × Haiku · Early B • late A | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Unix × Noir · A | <code> I'm looking for a way to get the current time in Python. Could you provide a code snippet that shows how to get the current time in Python? I want to use it in a script that runs every hour. I need to know</code> |
| Unix × Noir · B | <code> I'm looking for a way to get a list of all the unique words in a string. I want to be able to pass in a string and get back a list of unique words. The words should be sorted alphabetically. Could you</code> |
| Unix × Noir · 50/50 | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Can you provide a script</code> |
| Unix × Noir · Early A • late B | <code> I'm looking for a way to get a list of all the unique words in a string. I want to be able to pass in a string and get back a list of unique words. The words should be sorted in alphabetical order.</code> |
| Unix × Noir · Early B • late A | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Proof × Pirate · A | <code> I'm looking for a way to generate a list of all the unique words in a given string. Could you provide a Python function that does this? The function should take a string as input and return a list of unique words. The words</code> |
| Proof × Pirate · B | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Proof × Pirate · 50/50 | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Proof × Pirate · Early A • late B | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Proof × Pirate · Early B • late A | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Encyclopedia × Surrealist · A | <code> I'm looking for a way to get a list of all the unique words in a given string. Can you write a Python function that does this? The function should take a string as input and return a list of unique words. The words</code> |
| Encyclopedia × Surrealist · B | <code> I'm a bit confused about the math in the problem. Could you help me understand how to solve it? I'm not sure if I'm supposed to use the quadratic formula or something else. I'm also not sure if I should be</code> |
| Encyclopedia × Surrealist · 50/50 | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Encyclopedia × Surrealist · Early A • late B | <code> I'm looking for a way to get a list of all the files in a directory, including subdirectories, and then filter them by a specific extension. I need to write a Python script that does this. Please provide the code and</code> |
| Encyclopedia × Surrealist · Early B • late A | <code> I'm a user. Please provide a summary of the following text. "The 2024 Summer Olympics in Paris are being held in the city of Paris, France. The event is being held in the summer of 20</code> |

<details><summary>Lipogram − · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>3355 " log" +8.1031</code> | <code>1010 "&#92;n" -5.3344</code> | <code>61634 " Fib" +2.8061</code> | <code>4375 "jo" -2.7564</code> | <code>64447 "HK" +2.8008</code> | <code>65967 " dyst" -2.4180</code> |
| 2 | <code>2129 " “" +7.6969</code> | <code>126361 "&#92;"They" -3.9906</code> | <code>1349 " A" +2.7748</code> | <code>78805 "bright" -2.7252</code> | <code>65708 "proof" +2.6729</code> | <code>97572 " negotiating" -2.3086</code> |
| 3 | <code>3528 " mult" +7.6656</code> | <code>70178 "Kay" -3.6625</code> | <code>4469 " base" +2.7123</code> | <code>1682 "ath" -2.6441</code> | <code>7762 "FF" +2.3320</code> | <code>20932 "swt" -2.2913</code> |
| 4 | <code>3242 " α" +7.5094</code> | <code>21999 "craft" -3.5375</code> | <code>17342 " transformation" +2.6186</code> | <code>2395 "ank" -2.6314</code> | <code>15869 "FL" +2.2929</code> | <code>17417 " quiet" -2.1680</code> |
| 5 | <code>2295 " two" +7.3844</code> | <code>7942 "default" -3.5062</code> | <code>51262 " Lö" +2.5873</code> | <code>57459 "Disabled" -2.5533</code> | <code>5272 "query" +2.2695</code> | <code>30594 " distant" -2.1680</code> |
| 6 | <code>2767 " non" +7.3375</code> | <code>96900 "apps" -3.4906</code> | <code>19511 " fiber" +2.5248</code> | <code>1606 "orm" -2.5377</code> | <code>3672 "xim" +2.2070</code> | <code>125651 " evoc" -2.1367</code> |
| 7 | <code>3327 " π" +7.3219</code> | <code>117278 "students" -3.4906</code> | <code>125787 " Portfolio" +2.5248</code> | <code>2496 "this" -2.5221</code> | <code>123283 "SHOW" +2.1914</code> | <code>6285 " dim" -2.1055</code> |
| 8 | <code>2095 " also" +7.1656</code> | <code>5909 "-A" -3.4750</code> | <code>10550 " reduction" +2.4936</code> | <code>38198 "treated" -2.4947</code> | <code>12076 ".query" +2.1289</code> | <code>61663 " glo" -2.0430</code> |
| 9 | <code>1310 " h" +7.1344</code> | <code>18678 "join" -3.4594</code> | <code>23300 " coefficients" +2.4623</code> | <code>86707 " कहीं" -2.4713</code> | <code>10502 "stream" +2.1094</code> | <code>50602 " Agreement" -1.9883</code> |
| 10 | <code>2984 " plus" +7.0719</code> | <code>60600 "hall" -3.4594</code> | <code>28407 "iare" +2.4350</code> | <code>123148 "caught" -2.4713</code> | <code>47053 "PK" +2.1054</code> | <code>1864 " inter" -1.9571</code> |
| 11 | <code>1480 " ex" +7.0250</code> | <code>6108 "board" -3.4281</code> | <code>106008 "oyce" +2.4154</code> | <code>65133 "uspended" -2.4693</code> | <code>17285 "Big" +2.0898</code> | <code>74915 " subter" -1.9180</code> |
| 12 | <code>1475 " j" +6.9781</code> | <code>44711 "Bro" -3.4281</code> | <code>12429 " grid" +2.3998</code> | <code>2364 "als" -2.4478</code> | <code>30937 "Rob" +2.0898</code> | <code>32438 " functioning" -1.8867</code> |
| 13 | <code>6818 " positive" +6.9781</code> | <code>80748 "paths" -3.3812</code> | <code>79572 "elis" +2.3471</code> | <code>26469 "debug" -2.4205</code> | <code>107939 "WI" +2.0664</code> | <code>39487 " forgotten" -1.8867</code> |
| 14 | <code>1603 " &#42;&#42;" +6.8531</code> | <code>97743 "been" -3.3656</code> | <code>18540 " coefficient" +2.3373</code> | <code>1980 "ann" -2.4010</code> | <code>3080 "new" +2.0508</code> | <code>124930 " enchant" -1.8867</code> |
| 15 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +6.8531</code> | <code>115116 "Kenn" -3.3344</code> | <code>23902 " roots" +2.3373</code> | <code>45809 "awi" -2.3971</code> | <code>124961 "ostatic" +2.0429</code> | <code>64471 " hiv" -1.8594</code> |

</details>

<details><summary>Lipogram + · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>2129 " “" +7.3868</code> | <code>1010 "&#92;n" -8.5507</code> | <code>61634 " Fib" +3.0064</code> | <code>2496 "this" -3.1343</code> | <code>65708 "proof" +2.0180</code> | <code>106638 " improb" -1.7135</code> |
| 2 | <code>1603 " &#42;&#42;" +5.6681</code> | <code>1046 "." -5.4257</code> | <code>1349 " A" +2.7876</code> | <code>13508 "Last" -3.0093</code> | <code>3672 "xim" +1.8959</code> | <code>115107 " darkened" -1.6041</code> |
| 3 | <code>3242 " α" +5.3868</code> | <code>1044 "," -4.8632</code> | <code>19511 " fiber" +2.6939</code> | <code>7406 "inte" -2.9624</code> | <code>7762 "FF" +1.8646</code> | <code>97572 " negotiating" -1.5573</code> |
| 4 | <code>3355 " log" +5.2931</code> | <code>48426 ".The" -3.2069</code> | <code>20155 " ferm" +2.6626</code> | <code>57459 "Disabled" -2.8686</code> | <code>95348 "Lie" +1.8646</code> | <code>6285 " dim" -1.5416</code> |
| 5 | <code>2990 " „" +5.0900</code> | <code>1039 "'" -3.1444</code> | <code>10550 " reduction" +2.5689</code> | <code>63663 "Fourth" -2.8686</code> | <code>6507 "FA" +1.8334</code> | <code>8500 " dark" -1.5416</code> |
| 6 | <code>3327 " π" +5.0743</code> | <code>1065 "A" -3.1444</code> | <code>17342 " transformation" +2.5689</code> | <code>101168 "Undefined" -2.8296</code> | <code>10502 "stream" +1.8295</code> | <code>44033 " hearts" -1.5416</code> |
| 7 | <code>39293 "&#92;"&#92;n&#92;n&#92;n" +5.0743</code> | <code>19608 "(B" -3.0819</code> | <code>98531 " magnetization" +2.5376</code> | <code>37117 "Third" -2.8061</code> | <code>71105 ".spec" +1.8255</code> | <code>65967 " dyst" -1.5416</code> |
| 8 | <code>97809 " ?:" +5.0743</code> | <code>87005 " dikt" -3.0521</code> | <code>18945 " contribution" +2.5064</code> | <code>88335 "these" -2.7944</code> | <code>92675 "imide" +1.8255</code> | <code>20932 "swt" -1.4987</code> |
| 9 | <code>95967 " $-" +5.0118</code> | <code>1045 "-" -2.9569</code> | <code>43522 " saturation" +2.5064</code> | <code>2935 "of" -2.7593</code> | <code>7132 "lying" +1.8177</code> | <code>60423 " midnight" -1.4791</code> |
| 10 | <code>5231 " $&#92;&#92;" +4.8556</code> | <code>52701 "kam" -2.9257</code> | <code>4469 " base" +2.4751</code> | <code>3976 "orth" -2.7436</code> | <code>32633 "Li" +1.8021</code> | <code>2818 " void" -1.4479</code> |
| 11 | <code>9681 " Σ" +4.8243</code> | <code>64868 "През" -2.8632</code> | <code>18540 " coefficient" +2.4751</code> | <code>4375 "jo" -2.7436</code> | <code>8707 "RI" +1.7865</code> | <code>30594 " distant" -1.4166</code> |
| 12 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +4.7618</code> | <code>1040 "(" -2.8319</code> | <code>26616 " projection" +2.4439</code> | <code>6669 "Count" -2.7124</code> | <code>25185 "-point" +1.7860</code> | <code>27765 " Constitution" -1.3854</code> |
| 13 | <code>47915 "^)" +4.7306</code> | <code>1058 ":" -2.8319</code> | <code>35206 " approximation" +2.4126</code> | <code>28683 "Simple" -2.6733</code> | <code>128092 "formaldehyde" +1.7787</code> | <code>33662 " distress" -1.3854</code> |
| 14 | <code>68494 "&#92;":{&#92;n" +4.6993</code> | <code>3848 "(s" -2.8007</code> | <code>37190 " Dir" +2.4126</code> | <code>38198 "treated" -2.6382</code> | <code>2619 "ward" +1.7709</code> | <code>61663 " glo" -1.3854</code> |
| 15 | <code>2019 " ver" +4.6915</code> | <code>15997 "(A" -2.8007</code> | <code>109476 " Loh" +2.3892</code> | <code>29080 "Normal" -2.6328</code> | <code>19164 ",b" +1.7709</code> | <code>17417 " quiet" -1.3541</code> |

</details>

<details><summary>Haiku · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>7783 " global" +8.7142</code> | <code>47286 "layer" -4.0358</code> | <code>50291 " Formation" +1.7618</code> | <code>64257 "-disable" -2.1757</code> | <code>71105 ".spec" +2.7051</code> | <code>6285 " dim" -3.0879</code> |
| 2 | <code>3355 " log" +8.4642</code> | <code>99345 "skin" -3.8639</code> | <code>10439 " selection" +1.6993</code> | <code>96195 " vitre" -2.1132</code> | <code>110669 ",index" +2.5762</code> | <code>7465 " capt" -2.7129</code> |
| 3 | <code>2767 " non" +8.4486</code> | <code>7942 "default" -3.7701</code> | <code>52669 " Setup" +1.6681</code> | <code>72386 ".Try" -2.0985</code> | <code>31578 ".conf" +2.5371</code> | <code>62893 " fictional" -2.6192</code> |
| 4 | <code>2095 " also" +7.7767</code> | <code>26478 "checkbox" -3.7545</code> | <code>87989 " redundancy" +1.6681</code> | <code>56081 " wherever" -2.0819</code> | <code>69143 "/google" +2.5371</code> | <code>61663 " glo" -2.4317</code> |
| 5 | <code>3528 " mult" +7.6517</code> | <code>101613 "wrong" -3.7233</code> | <code>124951 "Formation" +1.6603</code> | <code>73619 " whoever" -1.9882</code> | <code>117615 "FEA" +2.5371</code> | <code>65967 " dyst" -2.4317</code> |
| 6 | <code>6818 " positive" +7.5892</code> | <code>121758 "presence" -3.7233</code> | <code>18688 "Arr" +1.6212</code> | <code>111975 " acknowledging" -1.9882</code> | <code>65191 "xon" +2.5215</code> | <code>37996 " dreams" -2.3692</code> |
| 7 | <code>3145 " real" +7.5424</code> | <code>70672 "too" -3.5670</code> | <code>29558 "initial" +1.6212</code> | <code>51430 " creator" -1.9257</code> | <code>98878 "/impl" +2.5146</code> | <code>8423 " mur" -2.3535</code> |
| 8 | <code>1310 " h" +7.4955</code> | <code>12856 "number" -3.5358</code> | <code>88038 "uniform" +1.6075</code> | <code>34145 " everywhere" -1.8944</code> | <code>71765 "/ruby" +2.4629</code> | <code>53719 " worlds" -2.3301</code> |
| 9 | <code>6852 " assert" +7.4642</code> | <code>53282 "joint" -3.3483</code> | <code>8451 " formation" +1.6056</code> | <code>40759 " acknowledged" -1.8944</code> | <code>88146 "/xml" +2.4590</code> | <code>84050 " satir" -2.2754</code> |
| 10 | <code>1443 " H" +7.4330</code> | <code>11439 "menu" -3.3014</code> | <code>47152 "review" +1.6056</code> | <code>83032 " genuinely" -1.8944</code> | <code>89228 " eigenständ" +2.4394</code> | <code>112670 " surreal" -2.2129</code> |
| 11 | <code>13173 " pure" +7.4330</code> | <code>3504 "tre" -3.2858</code> | <code>12937 " uniform" +1.5743</code> | <code>36100 " Neil" -1.8788</code> | <code>125133 "=input" +2.4121</code> | <code>38055 " reper" -2.1709</code> |
| 12 | <code>7377 " wait" +7.4174</code> | <code>49793 "flat" -3.2545</code> | <code>18887 "auss" +1.5743</code> | <code>75298 " nephew" -1.8788</code> | <code>118617 "&#42;&lt;/" +2.4043</code> | <code>81151 " gib" -2.1699</code> |
| 13 | <code>2735 " cap" +7.4017</code> | <code>4157 "item" -3.2233</code> | <code>48639 " initialization" +1.5743</code> | <code>26411 "apest" -1.8671</code> | <code>96670 "-bin" +2.3838</code> | <code>31639 " fiction" -2.1660</code> |
| 14 | <code>4362 " cost" +7.4017</code> | <code>40229 "Mean" -3.1920</code> | <code>122175 "extended" +1.5509</code> | <code>42332 " acknowledge" -1.8632</code> | <code>81853 "/comp" +2.3808</code> | <code>55020 " dramat" -2.1660</code> |
| 15 | <code>6123 " search" +7.4017</code> | <code>5140 "button" -3.1608</code> | <code>10021 "ued" +1.5470</code> | <code>72219 " sincer" -1.8632</code> | <code>113402 " successiva" +2.3808</code> | <code>7712 " ble" -2.1504</code> |

</details>

<details><summary>Couplets · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>1272 " c" +2.9616</code> | <code>46448 " frat" -1.4915</code> | <code>28839 " closure" +1.0925</code> | <code>18016 " declared" -1.1262</code> | <code>107816 "(match" +1.4209</code> | <code>6285 " dim" -1.4311</code> |
| 2 | <code>1359 " C" +2.6491</code> | <code>87005 " dikt" -1.4602</code> | <code>15614 " Run" +0.9988</code> | <code>10442 "md" -1.0598</code> | <code>55122 "@Test" +1.2320</code> | <code>8500 " dark" -1.3686</code> |
| 3 | <code>1395 " is" +2.6491</code> | <code>96670 "-bin" -1.4290</code> | <code>17844 "closure" +0.9988</code> | <code>8088 " built" -0.9700</code> | <code>36182 "/org" +1.1626</code> | <code>39487 " forgotten" -1.2436</code> |
| 4 | <code>1278 " the" +2.5866</code> | <code>94021 "amber" -1.4134</code> | <code>84106 "&#95;att" +0.9832</code> | <code>10923 " industry" -0.9700</code> | <code>91151 ":set" +1.1626</code> | <code>52908 "dark" -1.1596</code> |
| 5 | <code>1294 " in" +2.5554</code> | <code>79660 " romp" -1.3665</code> | <code>75130 ".transaction" +0.9695</code> | <code>18730 " enabled" -0.9700</code> | <code>45942 ":id" +1.1392</code> | <code>50355 " myster" -1.1030</code> |
| 6 | <code>1457 " un" +2.5554</code> | <code>108695 " polis" -1.3528</code> | <code>51259 " Detailed" +0.9675</code> | <code>27539 " interpreted" -0.9700</code> | <code>98878 "/impl" +1.1324</code> | <code>32123 " darkness" -1.0874</code> |
| 7 | <code>1261 " a" +2.5241</code> | <code>73862 " Ambro" -1.3196</code> | <code>61732 " Runs" +0.9519</code> | <code>110195 " passers" -0.9700</code> | <code>119990 ":red" +1.1314</code> | <code>7712 " ble" -1.0561</code> |
| 8 | <code>1324 " e" +2.4929</code> | <code>103129 "hammer" -1.3196</code> | <code>97700 " Snap" +0.9363</code> | <code>47945 " dirt" -0.9622</code> | <code>126003 "&amp;G" +1.1060</code> | <code>16052 " hidden" -1.0561</code> |
| 9 | <code>1343 " g" +2.4616</code> | <code>33764 " Áng" -1.2962</code> | <code>6058 "åĬ" +0.9050</code> | <code>73667 " nördlich" -0.9465</code> | <code>8845 "jer" +1.0806</code> | <code>65967 " dyst" -1.0561</code> |
| 10 | <code>1420 " an" +2.4304</code> | <code>9884 "gel" -1.2884</code> | <code>6530 " clos" +0.9050</code> | <code>6254 " created" -0.9387</code> | <code>53084 "&gt;(&#92;n" +1.0650</code> | <code>111934 " haunted" -1.0561</code> |
| 11 | <code>1436 " E" +2.4304</code> | <code>61914 " toga" -1.2727</code> | <code>13981 "enger" +0.9050</code> | <code>6574 " taken" -0.9387</code> | <code>117124 "ANOVA" +1.0591</code> | <code>10191 "atas" -1.0405</code> |
| 12 | <code>1934 " has" +2.3991</code> | <code>78006 " mida" -1.2727</code> | <code>51408 " Running" +0.9050</code> | <code>9852 " passed" -0.9387</code> | <code>24573 "wad" +1.0533</code> | <code>4433 " something" -1.0249</code> |
| 13 | <code>2948 " our" +2.3991</code> | <code>121288 " Roca" -1.2649</code> | <code>79103 " Attempt" +0.9050</code> | <code>27526 " juni" -0.9387</code> | <code>126456 "(org" +1.0493</code> | <code>35475 "eben" -1.0249</code> |
| 14 | <code>1344 " re" +2.3679</code> | <code>5499 "lin" -1.2571</code> | <code>33915 "bbi" +0.8894</code> | <code>44892 " parsed" -0.9387</code> | <code>93083 "/settings" +1.0454</code> | <code>41610 "Dark" -1.0249</code> |
| 15 | <code>1382 " r" +2.3679</code> | <code>64708 " reden" -1.2571</code> | <code>34806 " Feld" +0.8894</code> | <code>82358 " gulp" -0.9387</code> | <code>20955 "erde" +1.0376</code> | <code>54058 "feedback" -1.0249</code> |

</details>

<details><summary>Mode 1 · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>2129 " “" +9.5063</code> | <code>17502 "Ac" -5.7905</code> | <code>28533 "GM" +3.3817</code> | <code>23028 "ipedia" -3.4933</code> | <code>11692 " mist" +4.7993</code> | <code>50374 " dago" -4.0835</code> |
| 2 | <code>29450 "”——" +9.2407</code> | <code>70188 "ACS" -5.4937</code> | <code>39248 " lord" +3.3348</code> | <code>15019 " opposite" -2.9777</code> | <code>1563 " des" +4.2681</code> | <code>15380 "thur" -3.7847</code> |
| 3 | <code>53294 "”：" +9.0063</code> | <code>73049 "&#92;"And" -5.3999</code> | <code>8308 " played" +3.0223</code> | <code>20152 " manual" -2.9074</code> | <code>1728 " der" +4.0181</code> | <code>28230 "──&#92;n&#92;n" -3.6304</code> |
| 4 | <code>47419 "”字" +8.8772</code> | <code>96237 "&#92;"Why" -5.0718</code> | <code>1927 "own" +2.8348</code> | <code>90818 " Income" -2.8996</code> | <code>77635 " lonely" +3.9556</code> | <code>128520 "azionali" -3.6069</code> |
| 5 | <code>67425 " confrontation" +8.7856</code> | <code>1065 "A" -4.9937</code> | <code>29292 " lady" +2.8035</code> | <code>14401 " zn" -2.8937</code> | <code>77808 " ruined" +3.6900</code> | <code>61621 " bija" -3.5757</code> |
| 6 | <code>2638 ".”&#92;n&#92;n" +8.6313</code> | <code>88046 "&#92;"But" -4.5249</code> | <code>30019 "Mag" +2.7254</code> | <code>112761 " standardization" -2.8586</code> | <code>83572 " dank" +3.6431</code> | <code>95494 ",self" -3.5561</code> |
| 7 | <code>46366 " %).&#92;n&#92;n" +8.6157</code> | <code>129527 "NIH" -4.4937</code> | <code>74558 "yclic" +2.7098</code> | <code>66326 " algebraic" -2.7590</code> | <code>130783 " moonlight" +3.6275</code> | <code>66948 "&#95;sql" -3.5493</code> |
| 8 | <code>1471 "’" +8.6001</code> | <code>110213 "Carbon" -4.4780</code> | <code>3062 "ý" +2.6864</code> | <code>125370 "Aws" -2.7316</code> | <code>6285 " dim" +3.5806</code> | <code>127113 "parency" -3.5171</code> |
| 9 | <code>2629 " show" +8.6001</code> | <code>37696 "Ah" -4.4624</code> | <code>1493 "ain" +2.6785</code> | <code>5990 " standard" -2.7277</code> | <code>3614 "adi" +3.5181</code> | <code>40290 "olph" -3.4897</code> |
| 10 | <code>117367 "”这个词" +8.5376</code> | <code>8952 "Ap" -4.4312</code> | <code>17384 "address" +2.6785</code> | <code>67907 " Fresh" -2.6965</code> | <code>7712 " ble" +3.4556</code> | <code>116138 "Flip" -3.4897</code> |
| 11 | <code>11050 " showing" +8.4907</code> | <code>4051 "An" -4.3999</code> | <code>110279 "(at" +2.6551</code> | <code>100242 " Krzysz" -2.6808</code> | <code>33290 " moon" +3.4556</code> | <code>73661 "@v" -3.4741</code> |
| 12 | <code>62935 "不幸" +8.4907</code> | <code>124580 "&#92;"My" -4.3999</code> | <code>10762 ":&#92;"" +2.6473</code> | <code>96771 " offsets" -2.6652</code> | <code>85977 " miserable" +3.4243</code> | <code>22796 "pus" -3.4350</code> |
| 13 | <code>78384 "”这个" +8.4595</code> | <code>112570 "Compact" -4.3687</code> | <code>29077 ":&#91;" +2.6473</code> | <code>9458 " tests" -2.6340</code> | <code>76496 " kung" +3.4165</code> | <code>64091 "trace" -3.4350</code> |
| 14 | <code>54222 "之下" +8.4516</code> | <code>8459 "Am" -4.3374</code> | <code>2894 "ère" +2.6160</code> | <code>26654 " ratios" -2.6340</code> | <code>61663 " glo" +3.3618</code> | <code>101780 "Formatted" -3.3960</code> |
| 15 | <code>113327 " TKO" +8.4360</code> | <code>1048 "0" -4.3062</code> | <code>14589 "Na" +2.6160</code> | <code>128093 "#undef" -2.6340</code> | <code>53795 " RV" +3.3462</code> | <code>58967 "°," -3.3843</code> |

</details>

<details><summary>Mode 2 · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>3355 " log" +9.4048</code> | <code>1010 "&#92;n" -6.0952</code> | <code>59864 " Relationship" +2.2671</code> | <code>123148 "caught" -3.1196</code> | <code>57963 "odium" +2.6262</code> | <code>46833 " atmospheric" -3.1687</code> |
| 2 | <code>2129 " “" +8.6235</code> | <code>51441 "Mah" -4.2202</code> | <code>56147 " Rating" +2.0640</code> | <code>47646 " sigh" -3.0220</code> | <code>123283 "SHOW" +2.5402</code> | <code>6285 " dim" -2.9676</code> |
| 3 | <code>119786 " (≥" +8.2808</code> | <code>70178 "Kay" -3.9390</code> | <code>67589 " Conditions" +2.0483</code> | <code>108174 "plug" -3.0142</code> | <code>69143 "/google" +2.5168</code> | <code>112670 " surreal" -2.7488</code> |
| 4 | <code>3528 " mult" +7.9673</code> | <code>96900 "apps" -3.8921</code> | <code>94398 ".DEFAULT" +2.0171</code> | <code>32213 "Original" -2.8579</code> | <code>21591 "į¼" +2.5090</code> | <code>62893 " fictional" -2.7176</code> |
| 5 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +7.7485</code> | <code>30716 "flutter" -3.8452</code> | <code>43223 "/i" +1.9380</code> | <code>23926 "figure" -2.8423</code> | <code>100183 "/XML" +2.5012</code> | <code>65967 " dyst" -2.7176</code> |
| 6 | <code>3835 "å¥" +7.6860</code> | <code>126361 "&#92;"They" -3.7827</code> | <code>33752 " exceptions" +1.9233</code> | <code>20358 "original" -2.7564</code> | <code>73502 " である" +2.4231</code> | <code>76686 " traps" -2.6980</code> |
| 7 | <code>2095 " also" +7.4673</code> | <code>1784 "The" -3.7202</code> | <code>34163 " Theory" +1.9233</code> | <code>4375 "jo" -2.7388</code> | <code>62496 " &#42;&#42;«" +2.3957</code> | <code>97572 " negotiating" -2.6082</code> |
| 8 | <code>69151 "。&#42;" +7.4673</code> | <code>124580 "&#92;"My" -3.7202</code> | <code>24555 " &#96;." +1.8921</code> | <code>37007 "express" -2.7017</code> | <code>85581 ".python" +2.3762</code> | <code>61663 " glo" -2.5769</code> |
| 9 | <code>3919 " sem" +7.4517</code> | <code>18678 "join" -3.6577</code> | <code>84273 " &#96;&#95;" +1.8921</code> | <code>86946 "recogn" -2.7017</code> | <code>70992 " duen" +2.3606</code> | <code>3031 "ino" -2.5359</code> |
| 10 | <code>3242 " α" +7.4360</code> | <code>73049 "&#92;"And" -3.6577</code> | <code>74908 " Charts" +1.8804</code> | <code>13090 "aha" -2.6841</code> | <code>2951 " list" +2.3449</code> | <code>63943 "調" -2.5310</code> |
| 11 | <code>6752 " reference" +7.4360</code> | <code>46483 "walk" -3.6265</code> | <code>33537 " Details" +1.8765</code> | <code>22240 " somewhere" -2.6704</code> | <code>30492 ".parent" +2.3293</code> | <code>82792 " supernatural" -2.5301</code> |
| 12 | <code>1603 " &#42;&#42;" +7.4048</code> | <code>113524 "&#92;"Not" -3.5952</code> | <code>40517 " Criteria" +1.8765</code> | <code>38190 "inst" -2.6548</code> | <code>26977 "ongoose" +2.3235</code> | <code>125651 " evoc" -2.5144</code> |
| 13 | <code>5634 " rep" +7.3579</code> | <code>6159 "char" -3.5015</code> | <code>18842 " Review" +1.8608</code> | <code>57181 " muttered" -2.6548</code> | <code>39448 "班" +2.3137</code> | <code>52610 "verts" -2.5066</code> |
| 14 | <code>47419 "”字" +7.3069</code> | <code>54999 "Land" -3.4702</code> | <code>30154 " verg" +1.8608</code> | <code>65730 "volatile" -2.6548</code> | <code>71795 " akik" +2.2981</code> | <code>5791 "iding" -2.4988</code> |
| 15 | <code>3009 " post" +7.2329</code> | <code>71906 "Market" -3.4390</code> | <code>47061 " Definition" +1.8608</code> | <code>91613 "probably" -2.6284</code> | <code>94609 "acrylamide" +2.2873</code> | <code>7366 "ging" -2.4988</code> |

</details>

<details><summary>Mode 3 · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>46366 " %).&#92;n&#92;n" +9.7780</code> | <code>17502 "Ac" -6.6009</code> | <code>35774 " logged" +3.2961</code> | <code>56237 " Construct" -2.9070</code> | <code>1728 " der" +3.9056</code> | <code>28230 "──&#92;n&#92;n" -2.9928</code> |
| 2 | <code>2129 " “" +9.4499</code> | <code>73049 "&#92;"And" -5.8782</code> | <code>4504 "ona" +2.9992</code> | <code>23028 "ipedia" -2.8484</code> | <code>1292 "ion" +3.8744</code> | <code>15380 "thur" -2.9284</code> |
| 3 | <code>29450 "”——" +9.1843</code> | <code>70188 "ACS" -5.8704</code> | <code>39965 "/login" +2.9211</code> | <code>90752 "Construct" -2.8367</code> | <code>66613 "ぎ" +3.7181</code> | <code>116138 "Flip" -2.7584</code> |
| 4 | <code>83269 " reticul" +9.1452</code> | <code>1065 "A" -5.4564</code> | <code>1166 "¦" +2.8625</code> | <code>51553 " Testing" -2.8211</code> | <code>130783 " moonlight" +3.5462</code> | <code>73661 "@v" -2.6803</code> |
| 5 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +9.1218</code> | <code>96237 "&#92;"Why" -5.3626</code> | <code>13459 " Old" +2.7961</code> | <code>24946 "construct" -2.7781</code> | <code>77808 " ruined" +3.4837</code> | <code>24580 " micros" -2.6569</code> |
| 6 | <code>119234 "ゆえ" +9.1218</code> | <code>37696 "Ah" -5.2689</code> | <code>19286 " sentence" +2.7961</code> | <code>29569 " inverse" -2.7351</code> | <code>11692 " mist" +3.4369</code> | <code>100664 "&#95;static" -2.6413</code> |
| 7 | <code>67425 " confrontation" +9.1042</code> | <code>8952 "Ap" -5.2376</code> | <code>60272 "sender" +2.7649</code> | <code>2688 " test" -2.7039</code> | <code>1563 " des" +3.4056</code> | <code>8404 " graph" -2.5944</code> |
| 8 | <code>1471 "’" +9.0749</code> | <code>2029 "par" -5.1751</code> | <code>109166 "cheduling" +2.7649</code> | <code>4922 "Test" -2.7039</code> | <code>6285 " dim" +3.3431</code> | <code>18812 ".&#95;," -2.5944</code> |
| 9 | <code>101626 " rebuilding" +8.9186</code> | <code>3176 "class" -5.1439</code> | <code>122901 " Strict" +2.7336</code> | <code>14420 " fresh" -2.6726</code> | <code>12823 "bro" +3.2181</code> | <code>110450 " Flip" -2.5866</code> |
| 10 | <code>19727 " %)," +8.8718</code> | <code>129527 "NIH" -4.9954</code> | <code>7225 "ername" +2.7024</code> | <code>20152 " manual" -2.6258</code> | <code>104885 " Sich" +3.2181</code> | <code>122310 " csrf" -2.5631</code> |
| 11 | <code>117367 "”这个词" +8.7936</code> | <code>122852 "Ath" -4.7532</code> | <code>54710 "Logged" +2.7024</code> | <code>44455 " constructs" -2.6258</code> | <code>98036 " ench" +3.1869</code> | <code>95494 ",self" -2.5592</code> |
| 12 | <code>113327 " TKO" +8.7858</code> | <code>88046 "&#92;"But" -4.7376</code> | <code>43140 "נית" +2.6867</code> | <code>38523 " exclusion" -2.6180</code> | <code>80240 "olated" +3.1673</code> | <code>40642 "udades" -2.5514</code> |
| 13 | <code>88632 " tangible" +8.7702</code> | <code>3814 "Par" -4.7220</code> | <code>25090 "句" +2.6399</code> | <code>59590 "elh" -2.5867</code> | <code>19111 "quir" +3.1634</code> | <code>90184 " Euclidean" -2.5319</code> |
| 14 | <code>57947 " simil" +8.7658</code> | <code>5193 "AC" -4.6751</code> | <code>33661 "erb" +2.6242</code> | <code>30380 "ì¿" -2.5818</code> | <code>86721 " besie" +3.1556</code> | <code>88890 ".em" -2.5241</code> |
| 15 | <code>119016 " nicknamed" +8.7507</code> | <code>8459 "Am" -4.6751</code> | <code>65905 " Chính" +2.6164</code> | <code>92434 " LTE" -2.5789</code> | <code>5766 " tw" +3.1244</code> | <code>15231 " preferred" -2.5006</code> |

</details>

<details><summary>Mode 4 · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>2129 " “" +7.3134</code> | <code>1010 "&#92;n" -9.2022</code> | <code>11705 " padding" +3.5267</code> | <code>123148 "caught" -3.9538</code> | <code>117615 "FEA" +3.9270</code> | <code>61663 " glo" -4.6863</code> |
| 2 | <code>3355 " log" +6.8134</code> | <code>1044 "," -5.7491</code> | <code>3935 " product" +3.3392</code> | <code>2695 "urrent" -3.8834</code> | <code>64447 "HK" +3.7590</code> | <code>65967 " dyst" -4.5223</code> |
| 3 | <code>119786 " (≥" +6.4394</code> | <code>1046 "." -5.4053</code> | <code>15819 " sides" +3.2455</code> | <code>78805 "bright" -3.7897</code> | <code>65527 "ranial" +3.6691</code> | <code>125651 " evoc" -4.1043</code> |
| 4 | <code>1603 " &#42;&#42;" +6.3759</code> | <code>14299 "(M" -3.8116</code> | <code>1349 " A" +3.2142</code> | <code>92810 " extinct" -3.6452</code> | <code>89285 " aufgestellt" +3.5168</code> | <code>6285 " dim" -4.0535</code> |
| 5 | <code>1686 " ar" +6.3134</code> | <code>87005 " dikt" -3.6553</code> | <code>61634 " Fib" +3.1205</code> | <code>106534 " calmly" -3.6295</code> | <code>123258 "&#95;cur" +3.5168</code> | <code>17417 " quiet" -4.0223</code> |
| 6 | <code>30833 " LOG" +6.2822</code> | <code>53761 "Jer" -3.5928</code> | <code>125787 " Portfolio" +3.0267</code> | <code>2496 "this" -3.5514</code> | <code>27296 "Complete" +3.4777</code> | <code>30594 " distant" -3.9598</code> |
| 7 | <code>95967 " $-" +6.2822</code> | <code>1058 ":" -3.4991</code> | <code>63326 " partitions" +2.9955</code> | <code>30025 " Rick" -3.5358</code> | <code>66948 "&#95;sql" +3.4729</code> | <code>51587 " grim" -3.8660</code> |
| 8 | <code>13665 " &#42;)" +6.0947</code> | <code>1065 "A" -3.4366</code> | <code>18540 " coefficient" +2.9642</code> | <code>36579 "moins" -3.5163</code> | <code>37250 "&#95;or" +3.3762</code> | <code>7712 " ble" -3.8035</code> |
| 9 | <code>8657 " &#42;(" +6.0634</code> | <code>126361 "&#92;"They" -3.4366</code> | <code>23300 " coefficients" +2.9642</code> | <code>20558 " storm" -3.4733</code> | <code>101227 ".space" +3.3684</code> | <code>112670 " surreal" -3.7410</code> |
| 10 | <code>1364 " &#42;" +6.0009</code> | <code>48426 ".The" -3.3897</code> | <code>9165 " loop" +2.9017</code> | <code>26517 " calm" -3.4733</code> | <code>83195 "&#91;num" +3.3176</code> | <code>103629 " feudal" -3.6473</code> |
| 11 | <code>10455 " $(" +6.0009</code> | <code>51441 "Mah" -3.3741</code> | <code>25791 " fibers" +2.8548</code> | <code>46691 " Herman" -3.4733</code> | <code>27305 "&#95;min" +3.2902</code> | <code>39487 " forgotten" -3.6160</code> |
| 12 | <code>3242 " α" +5.9697</code> | <code>64924 "onyme" -3.3741</code> | <code>8066 " products" +2.8392</code> | <code>38467 " Lost" -3.4420</code> | <code>67096 "eker" +3.2805</code> | <code>73718 " cyn" -3.6160</code> |
| 13 | <code>28433 " MAX" +5.9384</code> | <code>15997 "(A" -3.3428</code> | <code>19511 " fiber" +2.7767</code> | <code>26469 "debug" -3.4342</code> | <code>74318 ".template" +3.2805</code> | <code>106638 " improb" -3.6082</code> |
| 14 | <code>14901 " &#42;&#92;"" +5.8759</code> | <code>83760 " adenos" -3.2647</code> | <code>73170 " squared" +2.7767</code> | <code>41475 " underground" -3.4264</code> | <code>114448 "&#91;ind" +3.2629</code> | <code>16677 " agree" -3.5887</code> |
| 15 | <code>42208 " &#96;-" +5.8759</code> | <code>14834 "&#92;"I" -3.2491</code> | <code>26236 " ranges" +2.7455</code> | <code>91098 " Sixth" -3.4108</code> | <code>69143 "/google" +3.2121</code> | <code>32126 " burning" -3.4285</code> |

</details>

<details><summary>Legal × Haiku · A · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +7.7716</code> | <code>30716 "flutter" -3.5409</code> | <code>5383 "where" +2.1910</code> | <code>24899 "Texture" -3.3051</code> | <code>13291 " agreement" +1.7550</code> | <code>117904 "&#95;complete" -1.8857</code> |
| 2 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +7.5528</code> | <code>3176 "class" -3.0409</code> | <code>84898 " &#92;"}&#92;n" +2.1910</code> | <code>61634 " Fib" -3.1997</code> | <code>50602 " Agreement" +1.7393</code> | <code>8917 " cru" -1.6200</code> |
| 3 | <code>123401 " %)&#92;n" +7.5450</code> | <code>73049 "&#92;"And" -3.0097</code> | <code>88874 "}r" +2.0738</code> | <code>44455 " constructs" -3.1762</code> | <code>60865 " disagree" +1.5987</code> | <code>80891 "ISPR" -1.5732</code> |
| 4 | <code>30076 "，「" +7.4991</code> | <code>124580 "&#92;"My" -2.8534</code> | <code>42455 "aina" +2.0347</code> | <code>20152 " manual" -3.1528</code> | <code>48876 " Motion" +1.5675</code> | <code>7662 " complete" -1.5575</code> |
| 5 | <code>74838 " &#42;“" +7.4005</code> | <code>41365 "people" -2.8222</code> | <code>1189 "½" +1.9878</code> | <code>92980 ".Properties" -3.1489</code> | <code>74127 " negotiation" +1.5362</code> | <code>91651 ",{" -1.4970</code> |
| 6 | <code>127578 " ^&#92;n" +7.3185</code> | <code>103216 "desktop" -2.8222</code> | <code>83200 "paragraph" +1.9878</code> | <code>7042 " background" -3.1372</code> | <code>2975 "for" +1.5050</code> | <code>27296 "Complete" -1.4189</code> |
| 7 | <code>47419 "”字" +7.3143</code> | <code>4491 "ban" -2.7597</code> | <code>125994 "///&#92;n///" +1.9571</code> | <code>90752 "Construct" -3.0903</code> | <code>19111 "quir" +1.4815</code> | <code>8822 " connected" -1.3700</code> |
| 8 | <code>2129 " “" +7.2716</code> | <code>18678 "join" -2.7597</code> | <code>10762 ":&#92;"" +1.8628</code> | <code>18268 " rear" -3.0590</code> | <code>7308 "ford" +1.4581</code> | <code>49023 " &#92;&#92;({&#92;&#92;" -1.3544</code> |
| 9 | <code>130519 " groupings" +7.2403</code> | <code>2882 "public" -2.7284</code> | <code>3265 "the" +1.8316</code> | <code>17276 "Properties" -3.0512</code> | <code>127047 " Theology" +1.4581</code> | <code>10474 " rank" -1.3388</code> |
| 10 | <code>65334 " overrid" +7.1739</code> | <code>3080 "new" -2.7284</code> | <code>115671 "当たり" +1.8316</code> | <code>32440 " concurrent" -3.0512</code> | <code>10676 " legal" +1.4425</code> | <code>18246 " binary" -1.3075</code> |
| 11 | <code>46366 " %).&#92;n&#92;n" +7.1622</code> | <code>7942 "default" -2.7128</code> | <code>78519 "rowning" +1.8199</code> | <code>29569 " inverse" -3.0122</code> | <code>83867 " disagreement" +1.4425</code> | <code>19911 " Rank" -1.3075</code> |
| 12 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +7.1466</code> | <code>15974 "append" -2.6972</code> | <code>106959 "(Double" +1.7867</code> | <code>10550 " reduction" -2.9809</code> | <code>13753 "bas" +1.3936</code> | <code>27699 ".pop" -1.3075</code> |
| 13 | <code>74947 " “&#42;" +7.0372</code> | <code>10860 "main" -2.6347</code> | <code>125903 "&amp;R" +1.7808</code> | <code>25419 " protoc" -2.9770</code> | <code>38995 " Forum" +1.3800</code> | <code>34357 " Complete" -1.3075</code> |
| 14 | <code>63296 " circumfer" +7.0221</code> | <code>48782 "bash" -2.6347</code> | <code>1421 "and" +1.7691</code> | <code>56237 " Construct" -2.9419</code> | <code>79791 " negotiated" +1.3800</code> | <code>104896 " Cobra" -1.3075</code> |
| 15 | <code>53294 "”：" +7.0216</code> | <code>6159 "char" -2.6034</code> | <code>69904 "reading" +1.7691</code> | <code>15238 "ält" -2.9106</code> | <code>113019 "-spacing" +1.3721</code> | <code>72432 "Saved" -1.3061</code> |

</details>

<details><summary>Legal × Haiku · B · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +5.7183</code> | <code>3080 "new" -3.8442</code> | <code>120594 "atora" +2.2928</code> | <code>90752 "Construct" -3.4260</code> | <code>1348 "qu" +1.8613</code> | <code>37396 " Bé" -1.5137</code> |
| 2 | <code>41514 " reproduc" +5.2339</code> | <code>7942 "default" -3.6567</code> | <code>1189 "½" +1.9647</code> | <code>56237 " Construct" -3.3400</code> | <code>19111 "quir" +1.8379</code> | <code>94444 ".ylabel" -1.4434</code> |
| 3 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +5.0152</code> | <code>6888 "center" -3.5317</code> | <code>88874 "}r" +1.9568</code> | <code>78548 "-processing" -3.2541</code> | <code>6285 " dim" +1.7988</code> | <code>57320 "urgo" -1.4395</code> |
| 4 | <code>46366 " %).&#92;n&#92;n" +4.9839</code> | <code>18678 "join" -3.5317</code> | <code>125994 "///&#92;n///" +1.9339</code> | <code>18461 "Handle" -3.2502</code> | <code>8500 " dark" +1.7988</code> | <code>15104 " chronic" -1.4200</code> |
| 5 | <code>65334 " overrid" +4.9019</code> | <code>10860 "main" -3.3130</code> | <code>84898 " &#92;"}&#92;n" +1.9178</code> | <code>22911 " cot" -3.1916</code> | <code>52908 "dark" +1.7363</code> | <code>120306 "FETCH" -1.4200</code> |
| 6 | <code>14170 " sequences" +4.8902</code> | <code>27959 "company" -3.3130</code> | <code>78464 " {&#92;n/" +1.9041</code> | <code>32440 " concurrent" -3.1603</code> | <code>1846 "ft" +1.7050</code> | <code>67250 " Deck" -1.4043</code> |
| 7 | <code>36068 " agon" +4.8902</code> | <code>30716 "flutter" -3.3130</code> | <code>1493 "ain" +1.9022</code> | <code>45007 " Handle" -3.1291</code> | <code>1970 "led" +1.7050</code> | <code>31228 " Cort" -1.3887</code> |
| 8 | <code>103001 "-controls" +4.8491</code> | <code>93542 "chapter" -3.2505</code> | <code>10762 ":&#92;"" +1.9022</code> | <code>61634 " Fib" -3.1291</code> | <code>3614 "adi" +1.7050</code> | <code>98878 "/impl" -1.3799</code> |
| 9 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +4.8433</code> | <code>10764 "author" -3.1880</code> | <code>46529 " Slow" +1.9022</code> | <code>106008 "oyce" -3.1291</code> | <code>25168 "far" +1.7050</code> | <code>64924 "onyme" -1.3770</code> |
| 10 | <code>120842 " regexp" +4.8433</code> | <code>22554 "team" -3.1880</code> | <code>70379 "&#92;&#92;Component" +1.8943</code> | <code>44455 " constructs" -3.1252</code> | <code>32123 " darkness" +1.6425</code> | <code>12373 " cort" -1.3575</code> |
| 11 | <code>95508 " patterned" +4.8277</code> | <code>3176 "class" -3.1567</code> | <code>103288 "iquel" +1.8943</code> | <code>20152 " manual" -3.0978</code> | <code>12647 "empty" +1.6338</code> | <code>86485 " Chronic" -1.3575</code> |
| 12 | <code>22325 " asym" +4.8159</code> | <code>4417 "test" -3.1567</code> | <code>11017 "{&#92;n&#92;n" +1.8709</code> | <code>50291 " Formation" -3.0588</code> | <code>80240 "olated" +1.6152</code> | <code>51603 " ausgest" -1.3482</code> |
| 13 | <code>14186 " grav" +4.8120</code> | <code>41365 "people" -3.0942</code> | <code>35196 "्ञ" +1.8709</code> | <code>124632 " Handling" -3.0588</code> | <code>1292 "ion" +1.6113</code> | <code>45992 "&#95;char" -1.3379</code> |
| 14 | <code>127606 " sortable" +4.8042</code> | <code>54138 "market" -3.0942</code> | <code>36936 " Sorry" +1.8709</code> | <code>18111 " Process" -3.0510</code> | <code>1662 "ok" +1.6113</code> | <code>69169 " paralle" -1.3262</code> |
| 15 | <code>11696 " patterns" +4.7652</code> | <code>11439 "menu" -3.0317</code> | <code>20412 "}&#92;&#92;&#93;" +1.8436</code> | <code>42988 "-process" -3.0358</code> | <code>7712 " ble" +1.6113</code> | <code>117256 " PDE" -1.3262</code> |

</details>

<details><summary>Legal × Haiku · 50/50 · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +6.3449</code> | <code>30716 "flutter" -3.4051</code> | <code>84898 " &#92;"}&#92;n" +2.1471</code> | <code>90752 "Construct" -3.2904</code> | <code>19111 "quir" +1.6964</code> | <code>117904 "&#95;complete" -1.5380</code> |
| 2 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +5.9855</code> | <code>3080 "new" -3.1863</code> | <code>120594 "atora" +2.0807</code> | <code>56237 " Construct" -3.2201</code> | <code>1348 "qu" +1.6261</code> | <code>8917 " cru" -1.4052</code> |
| 3 | <code>127578 " ^&#92;n" +5.8918</code> | <code>7942 "default" -3.1238</code> | <code>1189 "½" +2.0377</code> | <code>61634 " Fib" -3.1419</code> | <code>1970 "led" +1.5636</code> | <code>91651 ",{" -1.3720</code> |
| 4 | <code>65334 " overrid" +5.8097</code> | <code>18678 "join" -3.0613</code> | <code>88874 "}r" +2.0299</code> | <code>44455 " constructs" -3.1380</code> | <code>2975 "for" +1.5636</code> | <code>115644 ".Handle" -1.3349</code> |
| 5 | <code>41514 " reproduc" +5.7980</code> | <code>6888 "center" -2.9988</code> | <code>42455 "aina" +1.9909</code> | <code>32440 " concurrent" -3.1107</code> | <code>25168 "far" +1.5323</code> | <code>13063 " (&#92;&#92;(" -1.2958</code> |
| 6 | <code>46366 " %).&#92;n&#92;n" +5.7668</code> | <code>41365 "people" -2.9988</code> | <code>5383 "where" +1.9284</code> | <code>20152 " manual" -3.0404</code> | <code>3614 "adi" +1.5011</code> | <code>120306 "FETCH" -1.2958</code> |
| 7 | <code>103001 "-controls" +5.6633</code> | <code>3176 "class" -2.9363</code> | <code>125994 "///&#92;n///" +1.9132</code> | <code>92980 ".Properties" -2.9740</code> | <code>80240 "olated" +1.4737</code> | <code>15104 " chronic" -1.2802</code> |
| 8 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +5.6262</code> | <code>10860 "main" -2.9363</code> | <code>1493 "ain" +1.9127</code> | <code>24899 "Texture" -2.9583</code> | <code>13291 " agreement" +1.4386</code> | <code>12373 " cort" -1.2645</code> |
| 9 | <code>120842 " regexp" +5.6262</code> | <code>27959 "company" -2.9051</code> | <code>10762 ":&#92;"" +1.8815</code> | <code>15019 " opposite" -2.9310</code> | <code>1837 "che" +1.4073</code> | <code>49023 " &#92;&#92;({&#92;&#92;" -1.2645</code> |
| 10 | <code>30076 "，「" +5.5695</code> | <code>103216 "desktop" -2.9051</code> | <code>83200 "paragraph" +1.8190</code> | <code>8451 " formation" -2.9242</code> | <code>127047 " Theology" +1.3917</code> | <code>94444 ".ylabel" -1.2392</code> |
| 11 | <code>63296 " circumfer" +5.5641</code> | <code>93542 "chapter" -2.8738</code> | <code>20412 "}&#92;&#92;&#93;" +1.7917</code> | <code>22911 " cot" -2.8998</code> | <code>60865 " disagree" +1.3761</code> | <code>50318 "stät" -1.2353</code> |
| 12 | <code>119711 " }^{" +5.5285</code> | <code>1046 "." -2.8113</code> | <code>11017 "{&#92;n&#92;n" +1.7877</code> | <code>41998 " simultaneous" -2.8919</code> | <code>86096 "lau" +1.3761</code> | <code>57320 "urgo" -1.2333</code> |
| 13 | <code>95508 " patterned" +5.5168</code> | <code>2882 "public" -2.8113</code> | <code>46529 " Slow" +1.7877</code> | <code>78548 "-processing" -2.8841</code> | <code>50602 " Agreement" +1.3605</code> | <code>80891 "ISPR" -1.2333</code> |
| 14 | <code>97632 " superfic" +5.5129</code> | <code>22554 "team" -2.8113</code> | <code>45690 " Ook" +1.7751</code> | <code>106008 "oyce" -2.8841</code> | <code>7308 "ford" +1.3448</code> | <code>86485 " Chronic" -1.2333</code> |
| 15 | <code>123401 " %)&#92;n" +5.5129</code> | <code>10764 "author" -2.7801</code> | <code>58317 ",String" +1.7721</code> | <code>10550 " reduction" -2.8685</code> | <code>23602 " vain" +1.3448</code> | <code>87794 "&lt;b" -1.2255</code> |

</details>

<details><summary>Legal × Haiku · Early A • late B · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +7.3404</code> | <code>30716 "flutter" -3.4096</code> | <code>120594 "atora" +2.0427</code> | <code>90752 "Construct" -3.1838</code> | <code>19111 "quir" +2.1031</code> | <code>57320 "urgo" -1.4145</code> |
| 2 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +7.2779</code> | <code>3176 "class" -3.2221</code> | <code>84898 " &#92;"}&#92;n" +1.9646</code> | <code>61634 " Fib" -3.1760</code> | <code>1970 "led" +1.9390</code> | <code>37396 " Bé" -1.3891</code> |
| 3 | <code>65334 " overrid" +6.9927</code> | <code>3080 "new" -3.1596</code> | <code>10762 ":&#92;"" +1.9021</code> | <code>44455 " constructs" -3.1292</code> | <code>25168 "far" +1.9234</code> | <code>94444 ".ylabel" -1.3852</code> |
| 4 | <code>46366 " %).&#92;n&#92;n" +6.9185</code> | <code>18678 "join" -3.0971</code> | <code>83200 "paragraph" +1.9021</code> | <code>56237 " Construct" -3.1292</code> | <code>2975 "for" +1.8921</code> | <code>120306 "FETCH" -1.3735</code> |
| 5 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +6.9029</code> | <code>4491 "ban" -3.0659</code> | <code>36936 " Sorry" +1.8708</code> | <code>106008 "oyce" -3.0354</code> | <code>3614 "adi" +1.8609</code> | <code>64924 "onyme" -1.3696</code> |
| 6 | <code>130519 " groupings" +6.9029</code> | <code>2882 "public" -2.9721</code> | <code>115671 "当たり" +1.8396</code> | <code>22911 " cot" -3.0042</code> | <code>1348 "qu" +1.8296</code> | <code>88274 " Acute" -1.3442</code> |
| 7 | <code>127606 " sortable" +6.8326</code> | <code>6159 "char" -2.9409</code> | <code>70379 "&#92;&#92;Component" +1.8162</code> | <code>78548 "-processing" -2.9651</code> | <code>1846 "ft" +1.7984</code> | <code>66948 "&#95;sql" -1.2846</code> |
| 8 | <code>123401 " %)&#92;n" +6.8013</code> | <code>41365 "people" -2.9409</code> | <code>1189 "½" +1.8083</code> | <code>98435 "-tests" -2.9114</code> | <code>6285 " dim" +1.7671</code> | <code>117904 "&#95;complete" -1.2797</code> |
| 9 | <code>47419 "”字" +6.7894</code> | <code>103216 "desktop" -2.9409</code> | <code>1493 "ain" +1.8083</code> | <code>20152 " manual" -2.8792</code> | <code>1837 "che" +1.7046</code> | <code>127463 " demográfica" -1.2719</code> |
| 10 | <code>30076 "，「" +6.7867</code> | <code>7942 "default" -2.9096</code> | <code>33440 " Upon" +1.7771</code> | <code>2688 " test" -2.8479</code> | <code>80240 "olated" +1.6851</code> | <code>115644 ".Handle" -1.2680</code> |
| 11 | <code>14186 " grav" +6.7779</code> | <code>73049 "&#92;"And" -2.9096</code> | <code>46529 " Slow" +1.7771</code> | <code>18461 "Handle" -2.8381</code> | <code>1262 "en" +1.6421</code> | <code>15104 " chronic" -1.2641</code> |
| 12 | <code>63296 " circumfer" +6.7628</code> | <code>15974 "append" -2.8784</code> | <code>88335 "these" +1.7771</code> | <code>4186 " grand" -2.8167</code> | <code>8526 "fil" +1.6265</code> | <code>67250 " Deck" -1.2641</code> |
| 13 | <code>88332 "之後" +6.7388</code> | <code>124580 "&#92;"My" -2.8471</code> | <code>102356 ")p" +1.7537</code> | <code>45007 " Handle" -2.8010</code> | <code>54446 "xic" +1.6265</code> | <code>98878 "/impl" -1.2475</code> |
| 14 | <code>23271 " modes" +6.7115</code> | <code>10764 "author" -2.8159</code> | <code>45690 " Ook" +1.7332</code> | <code>83681 " ostr" -2.7932</code> | <code>3414 "ena" +1.6187</code> | <code>45992 "&#95;char" -1.2446</code> |
| 15 | <code>57947 " simil" +6.6876</code> | <code>93542 "chapter" -2.8159</code> | <code>5383 "where" +1.7302</code> | <code>10550 " reduction" -2.7854</code> | <code>2189 "old" +1.5899</code> | <code>50318 "stät" -1.2348</code> |

</details>

<details><summary>Legal × Haiku · Early B • late A · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +7.3403</code> | <code>30716 "flutter" -3.5816</code> | <code>88874 "}r" +2.5225</code> | <code>32440 " concurrent" -3.2743</code> | <code>13291 " agreement" +1.5999</code> | <code>117904 "&#95;complete" -1.8376</code> |
| 2 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +7.1372</code> | <code>3176 "class" -3.0191</code> | <code>5383 "where" +2.3897</code> | <code>92980 ".Properties" -3.2157</code> | <code>50602 " Agreement" +1.5530</code> | <code>8917 " cru" -1.6189</code> |
| 3 | <code>123401 " %)&#92;n" +7.1216</code> | <code>18678 "join" -2.8941</code> | <code>84898 " &#92;"}&#92;n" +2.2257</code> | <code>18268 " rear" -3.1572</code> | <code>1348 "qu" +1.4436</code> | <code>91651 ",{" -1.5212</code> |
| 4 | <code>127578 " ^&#92;n" +7.0278</code> | <code>41365 "people" -2.8941</code> | <code>42455 "aina" +2.2022</code> | <code>90752 "Construct" -3.1181</code> | <code>127047 " Theology" +1.4280</code> | <code>7662 " complete" -1.4939</code> |
| 5 | <code>74838 " &#42;“" +7.0161</code> | <code>103216 "desktop" -2.8941</code> | <code>125994 "///&#92;n///" +2.1636</code> | <code>24899 "Texture" -3.1064</code> | <code>19111 "quir" +1.4202</code> | <code>12373 " cort" -1.4470</code> |
| 6 | <code>30076 "，「" +6.9966</code> | <code>2882 "public" -2.8316</code> | <code>1189 "½" +2.1241</code> | <code>20152 " manual" -3.0947</code> | <code>43704 " attorney" +1.3811</code> | <code>76775 "&#95;{-" -1.3532</code> |
| 7 | <code>46366 " %).&#92;n&#92;n" +6.9028</code> | <code>3080 "new" -2.7691</code> | <code>58317 ",String" +2.0616</code> | <code>44455 " constructs" -3.0790</code> | <code>60865 " disagree" +1.3811</code> | <code>115644 ".Handle" -1.3357</code> |
| 8 | <code>47419 "”字" +6.8830</code> | <code>73049 "&#92;"And" -2.7691</code> | <code>120594 "atora" +2.0499</code> | <code>56237 " Construct" -3.0790</code> | <code>106514 "quired" +1.3811</code> | <code>15272 "&#95;de" -1.3298</code> |
| 9 | <code>2129 " “" +6.7622</code> | <code>7942 "default" -2.7378</code> | <code>1493 "ain" +1.9991</code> | <code>8451 " formation" -3.0751</code> | <code>7308 "ford" +1.3655</code> | <code>13063 " (&#92;&#92;(" -1.3220</code> |
| 10 | <code>65334 " overrid" +6.7583</code> | <code>124580 "&#92;"My" -2.7378</code> | <code>100249 "&#92;tit" +1.9991</code> | <code>41998 " simultaneous" -3.0322</code> | <code>31312 "oya" +1.3577</code> | <code>80891 "ISPR" -1.3220</code> |
| 11 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +6.6997</code> | <code>4491 "ban" -2.7066</code> | <code>121993 ")&#93;,&#91;" +1.9952</code> | <code>15019 " opposite" -3.0165</code> | <code>1970 "led" +1.3186</code> | <code>120306 "FETCH" -1.2595</code> |
| 12 | <code>130519 " groupings" +6.6684</code> | <code>15974 "append" -2.6441</code> | <code>44987 "WHERE" +1.9600</code> | <code>86002 " constructive" -3.0087</code> | <code>24072 "rok" +1.3186</code> | <code>10474 " rank" -1.2439</code> |
| 13 | <code>74947 " “&#42;" +6.6216</code> | <code>48782 "bash" -2.6441</code> | <code>20412 "}&#92;&#92;&#93;" +1.9561</code> | <code>9620 " core" -2.9697</code> | <code>18478 "ansk" +1.3108</code> | <code>34357 " Complete" -1.2439</code> |
| 14 | <code>119711 " }^{" +6.5083</code> | <code>2195 "app" -2.5816</code> | <code>10762 ":&#92;"" +1.9366</code> | <code>21490 " handling" -2.9697</code> | <code>1286 "ed" +1.2874</code> | <code>87678 " &#91;$" -1.2287</code> |
| 15 | <code>63296 " circumfer" +6.4971</code> | <code>6159 "char" -2.5816</code> | <code>105191 "{#" +1.9132</code> | <code>17276 "Properties" -2.9657</code> | <code>41645 "agar" +1.2874</code> | <code>51694 " {$" -1.2204</code> |

</details>

<details><summary>Unix × Noir · A · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>2129 " “" +8.4118</code> | <code>30716 "flutter" -3.5569</code> | <code>88874 "}r" +2.0987</code> | <code>17276 "Properties" -2.8232</code> | <code>13401 " directory" +1.5363</code> | <code>15104 " chronic" -1.9637</code> |
| 2 | <code>74838 " &#42;“" +8.1657</code> | <code>41365 "people" -3.4007</code> | <code>84898 " &#92;"}&#92;n" +1.9503</code> | <code>83681 " ostr" -2.8154</code> | <code>91836 " sekret" +1.4348</code> | <code>13063 " (&#92;&#92;(" -1.8855</code> |
| 3 | <code>30076 "，「" +7.9392</code> | <code>37218 "your" -3.2132</code> | <code>125994 "///&#92;n///" +1.9429</code> | <code>20006 " radius" -2.7841</code> | <code>6507 "FA" +1.4113</code> | <code>40357 " ramp" -1.8699</code> |
| 4 | <code>120842 " regexp" +7.6931</code> | <code>18678 "join" -3.1194</code> | <code>24906 "별" +1.7784</code> | <code>81857 " denominator" -2.7529</code> | <code>16764 " browser" +1.4113</code> | <code>86485 " Chronic" -1.8074</code> |
| 5 | <code>127578 " ^&#92;n" +7.6775</code> | <code>7801 "How" -2.9944</code> | <code>95068 "&#42;}&#92;n" +1.6944</code> | <code>61634 " Fib" -2.6825</code> | <code>94539 "Terminal" +1.4113</code> | <code>29348 " deeper" -1.7762</code> |
| 6 | <code>74947 " “&#42;" +7.6462</code> | <code>16593 "tag" -2.9632</code> | <code>14930 "ريك" +1.6846</code> | <code>24899 "Texture" -2.6708</code> | <code>57818 " directories" +1.3957</code> | <code>87076 "'id" -1.7059</code> |
| 7 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +7.5056</code> | <code>42136 "his" -2.9632</code> | <code>65404 "uali" +1.6846</code> | <code>90752 "Construct" -2.6669</code> | <code>10258 " terminal" +1.3488</code> | <code>7252 " ($" -1.6512</code> |
| 8 | <code>130519 " groupings" +7.4431</code> | <code>1784 "The" -2.9319</code> | <code>69286 "=&#92;&#92;," +1.6690</code> | <code>8720 " Peter" -2.6591</code> | <code>40017 "bey" +1.3488</code> | <code>31595 " Body" -1.6512</code> |
| 9 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +7.4118</code> | <code>4491 "ban" -2.9319</code> | <code>109093 "シェ" +1.6690</code> | <code>51667 " Morrison" -2.6591</code> | <code>54654 " browsers" +1.3176</code> | <code>129655 " Brus" -1.6434</code> |
| 10 | <code>127606 " sortable" +7.3728</code> | <code>108074 "Behind" -2.9007</code> | <code>92587 "&#42;,&#42;" +1.6671</code> | <code>31862 " persistent" -2.6435</code> | <code>25168 "far" +1.2551</code> | <code>13533 " circum" -1.5887</code> |
| 11 | <code>47419 "”字" +7.2827</code> | <code>70178 "Kay" -2.8694</code> | <code>125903 "&amp;R" +1.6358</code> | <code>10550 " reduction" -2.6279</code> | <code>53843 "Fs" +1.2453</code> | <code>5880 "&#95;," -1.5809</code> |
| 12 | <code>72674 "-gradient" +7.2790</code> | <code>84625 "nothing" -2.8694</code> | <code>6372 "à¥ĩà¤" +1.6221</code> | <code>92980 ".Properties" -2.6239</code> | <code>12250 "fs" +1.2395</code> | <code>112813 "+in" -1.5711</code> |
| 13 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +7.2556</code> | <code>54138 "market" -2.8382</code> | <code>35196 "्ञ" +1.6221</code> | <code>36281 " vertices" -2.6122</code> | <code>4900 " development" +1.2238</code> | <code>1327 "id" -1.5574</code> |
| 14 | <code>52401 " complication" +7.1853</code> | <code>61165 "third" -2.8382</code> | <code>120594 "atora" +1.6065</code> | <code>29317 "lix" -2.5966</code> | <code>7918 "fa" +1.2238</code> | <code>130346 " Tug" -1.5340</code> |
| 15 | <code>123401 " %)&#92;n" +7.1462</code> | <code>96900 "apps" -2.8382</code> | <code>45690 " Ook" +1.5938</code> | <code>125287 " Kaufman" -2.5224</code> | <code>14673 " folder" +1.2238</code> | <code>69169 " paralle" -1.5262</code> |

</details>

<details><summary>Unix × Noir · B · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +7.1345</code> | <code>30716 "flutter" -3.4593</code> | <code>120594 "atora" +2.8106</code> | <code>90752 "Construct" -3.6738</code> | <code>6285 " dim" +2.0395</code> | <code>36571 " dend" -1.7261</code> |
| 2 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +7.1032</code> | <code>73049 "&#92;"And" -3.2093</code> | <code>88874 "}r" +2.7403</code> | <code>22911 " cot" -3.6582</code> | <code>7712 " ble" +1.9145</code> | <code>117904 "&#95;complete" -1.7105</code> |
| 3 | <code>2129 " “" +6.9782</code> | <code>4491 "ban" -3.1780</code> | <code>125994 "///&#92;n///" +2.6548</code> | <code>56237 " Construct" -3.6543</code> | <code>29989 " noir" +1.8833</code> | <code>22796 "pus" -1.7007</code> |
| 4 | <code>65334 " overrid" +6.9431</code> | <code>6159 "char" -3.0530</code> | <code>10762 ":&#92;"" +2.5606</code> | <code>15019 " opposite" -3.6113</code> | <code>83572 " dank" +1.8520</code> | <code>94444 ".ylabel" -1.6558</code> |
| 5 | <code>130519 " groupings" +6.8532</code> | <code>18678 "join" -3.0530</code> | <code>121449 " Julián" +2.5450</code> | <code>92980 ".Properties" -3.6074</code> | <code>19111 "quir" +1.8442</code> | <code>7144 ".append" -1.6519</code> |
| 6 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +6.8220</code> | <code>124580 "&#92;"My" -2.8968</code> | <code>84898 " &#92;"}&#92;n" +2.5371</code> | <code>106008 "oyce" -3.5800</code> | <code>3614 "adi" +1.7895</code> | <code>89285 " aufgestellt" -1.6402</code> |
| 7 | <code>74838 " &#42;“" +6.7790</code> | <code>3176 "class" -2.8343</code> | <code>115671 "当たり" +2.4981</code> | <code>45007 " Handle" -3.4550</code> | <code>8500 " dark" +1.7895</code> | <code>8069 "&#95;list" -1.6323</code> |
| 8 | <code>47419 "”字" +6.7397</code> | <code>41365 "people" -2.8030</code> | <code>42455 "aina" +2.4512</code> | <code>83681 " ostr" -3.4082</code> | <code>60865 " disagree" +1.7895</code> | <code>15380 "thur" -1.6069</code> |
| 9 | <code>63296 " circumfer" +6.7131</code> | <code>3080 "new" -2.7405</code> | <code>102356 ")p" +2.4278</code> | <code>78548 "-processing" -3.3925</code> | <code>77725 " sao" +1.7895</code> | <code>66948 "&#95;sql" -1.5903</code> |
| 10 | <code>95508 " patterned" +6.7126</code> | <code>103216 "desktop" -2.7405</code> | <code>1493 "ain" +2.4043</code> | <code>50764 " osm" -3.3847</code> | <code>58043 "Variables" +1.7427</code> | <code>38583 " scal" -1.5855</code> |
| 11 | <code>14186 " grav" +6.6345</code> | <code>15974 "append" -2.7093</code> | <code>11017 "{&#92;n&#92;n" +2.3575</code> | <code>80998 " Darcy" -3.3652</code> | <code>1837 "che" +1.7270</code> | <code>124052 " Derechos" -1.5757</code> |
| 12 | <code>127606 " sortable" +6.6267</code> | <code>2882 "public" -2.6780</code> | <code>58317 ",String" +2.3575</code> | <code>21490 " handling" -3.3457</code> | <code>77635 " lonely" +1.7270</code> | <code>28230 "──&#92;n&#92;n" -1.5620</code> |
| 13 | <code>30076 "，「" +6.6189</code> | <code>7801 "How" -2.6155</code> | <code>74631 "}p" +2.3184</code> | <code>29569 " inverse" -3.3457</code> | <code>1970 "led" +1.7114</code> | <code>45992 "&#95;char" -1.5581</code> |
| 14 | <code>40167 " packed" +6.5876</code> | <code>7942 "default" -2.6155</code> | <code>70379 "&#92;&#92;Component" +2.3028</code> | <code>18461 "Handle" -3.3379</code> | <code>1563 " des" +1.6645</code> | <code>9572 " Li" -1.5542</code> |
| 15 | <code>5965 " pattern" +6.5720</code> | <code>31094 "bad" -2.6155</code> | <code>127540 "(&#92;"(" +2.2871</code> | <code>2688 " test" -3.3144</code> | <code>2077 "ink" +1.6645</code> | <code>60617 " reversible" -1.5542</code> |

</details>

<details><summary>Unix × Noir · 50/50 · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +6.7928</code> | <code>30716 "flutter" -3.4260</code> | <code>88874 "}r" +2.6384</code> | <code>90752 "Construct" -3.2288</code> | <code>6285 " dim" +1.6018</code> | <code>15104 " chronic" -1.7107</code> |
| 2 | <code>74838 " &#42;“" +6.7030</code> | <code>18678 "join" -3.2385</code> | <code>125994 "///&#92;n///" +2.3810</code> | <code>83681 " ostr" -3.1194</code> | <code>25168 "far" +1.5080</code> | <code>13063 " (&#92;&#92;(" -1.6014</code> |
| 3 | <code>2129 " “" +6.6990</code> | <code>41365 "people" -3.1760</code> | <code>84898 " &#92;"}&#92;n" +2.3493</code> | <code>92980 ".Properties" -3.0687</code> | <code>19111 "quir" +1.4533</code> | <code>86485 " Chronic" -1.6014</code> |
| 4 | <code>120842 " regexp" +6.5740</code> | <code>4491 "ban" -2.8635</code> | <code>120594 "atora" +2.3259</code> | <code>56237 " Construct" -3.0648</code> | <code>77725 " sao" +1.4143</code> | <code>22796 "pus" -1.5975</code> |
| 5 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +6.5115</code> | <code>7942 "default" -2.8010</code> | <code>14930 "ريك" +2.0993</code> | <code>17276 "Properties" -3.0335</code> | <code>106028 "anar" +1.3986</code> | <code>9572 " Li" -1.4920</code> |
| 6 | <code>130519 " groupings" +6.5115</code> | <code>7801 "How" -2.7697</code> | <code>115671 "当たり" +2.0993</code> | <code>22911 " cot" -3.0257</code> | <code>58043 "Variables" +1.3830</code> | <code>10749 " ring" -1.4607</code> |
| 7 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +6.4490</code> | <code>3080 "new" -2.7072</code> | <code>42455 "aina" +2.0524</code> | <code>15019 " opposite" -3.0101</code> | <code>40017 "bey" +1.3518</code> | <code>40357 " ramp" -1.4607</code> |
| 8 | <code>127578 " ^&#92;n" +6.3709</code> | <code>6159 "char" -2.7072</code> | <code>45690 " Ook" +2.0319</code> | <code>10550 " reduction" -2.9319</code> | <code>80240 "olated" +1.3322</code> | <code>69169 " paralle" -1.4607</code> |
| 9 | <code>30076 "，「" +6.3631</code> | <code>10764 "author" -2.6760</code> | <code>74631 "}p" +2.0134</code> | <code>24899 "Texture" -2.9124</code> | <code>65356 "asted" +1.3127</code> | <code>45992 "&#95;char" -1.4334</code> |
| 10 | <code>65334 " overrid" +6.3514</code> | <code>124580 "&#92;"My" -2.6760</code> | <code>102356 ")p" +1.9977</code> | <code>61634 " Fib" -2.9085</code> | <code>71315 "Dimension" +1.3088</code> | <code>8069 "&#95;list" -1.4295</code> |
| 11 | <code>127606 " sortable" +6.3475</code> | <code>10860 "main" -2.6447</code> | <code>95068 "&#42;}&#92;n" +1.9841</code> | <code>20006 " radius" -2.9007</code> | <code>7712 " ble" +1.2893</code> | <code>73787 " visc" -1.4295</code> |
| 12 | <code>119711 " }^{" +6.3201</code> | <code>42136 "his" -2.6447</code> | <code>10762 ":&#92;"" +1.9743</code> | <code>78548 "-processing" -2.9007</code> | <code>8500 " dark" +1.2893</code> | <code>117904 "&#95;complete" -1.4100</code> |
| 13 | <code>95508 " patterned" +6.2459</code> | <code>103216 "desktop" -2.6447</code> | <code>108840 "一刻" +1.9587</code> | <code>45007 " Handle" -2.8694</code> | <code>29989 " noir" +1.2893</code> | <code>125397 " Sylvester" -1.4014</code> |
| 14 | <code>63296 " circumfer" +6.2152</code> | <code>31094 "bad" -2.6135</code> | <code>35196 "्ञ" +1.9431</code> | <code>80998 " Darcy" -2.8616</code> | <code>3614 "adi" +1.2580</code> | <code>36571 " dend" -1.3982</code> |
| 15 | <code>74947 " “&#42;" +6.1990</code> | <code>96900 "apps" -2.6135</code> | <code>69286 "=&#92;&#92;," +1.9274</code> | <code>18461 "Handle" -2.8499</code> | <code>18968 "fg" +1.2580</code> | <code>52926 " liability" -1.3982</code> |

</details>

<details><summary>Unix × Noir · Early A • late B · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +6.0408</code> | <code>30716 "flutter" -3.4279</code> | <code>120594 "atora" +2.5178</code> | <code>18111 " Process" -3.2791</code> | <code>6285 " dim" +1.9590</code> | <code>36571 " dend" -1.7441</code> |
| 2 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +5.6190</code> | <code>18678 "join" -3.3654</code> | <code>125994 "///&#92;n///" +2.4870</code> | <code>22911 " cot" -3.1931</code> | <code>29989 " noir" +1.8965</code> | <code>8069 "&#95;list" -1.6973</code> |
| 3 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +5.6033</code> | <code>7942 "default" -3.0217</code> | <code>42455 "aina" +2.2131</code> | <code>90752 "Construct" -3.1853</code> | <code>77725 " sao" +1.8652</code> | <code>22796 "pus" -1.6865</code> |
| 4 | <code>65334 " overrid" +5.5994</code> | <code>4491 "ban" -2.9904</code> | <code>84898 " &#92;"}&#92;n" +2.1819</code> | <code>106008 "oyce" -3.1619</code> | <code>19111 "quir" +1.8418</code> | <code>77320 " concave" -1.6660</code> |
| 5 | <code>97632 " superfic" +5.4588</code> | <code>6159 "char" -2.9592</code> | <code>70379 "&#92;&#92;Component" +2.1584</code> | <code>56237 " Construct" -3.1306</code> | <code>7712 " ble" +1.7715</code> | <code>3338 " organ" -1.6348</code> |
| 6 | <code>95508 " patterned" +5.4002</code> | <code>3080 "new" -2.8967</code> | <code>88874 "}r" +2.1584</code> | <code>78548 "-processing" -3.1150</code> | <code>25168 "far" +1.7402</code> | <code>10749 " ring" -1.6348</code> |
| 7 | <code>119711 " }^{" +5.3494</code> | <code>41365 "people" -2.8967</code> | <code>103288 "iquel" +2.1115</code> | <code>13255 "Process" -3.0462</code> | <code>39487 " forgotten" +1.7090</code> | <code>73787 " visc" -1.6269</code> |
| 8 | <code>120842 " regexp" +5.3221</code> | <code>103216 "desktop" -2.8654</code> | <code>14930 "ريك" +2.1037</code> | <code>92980 ".Properties" -3.0330</code> | <code>57476 " bottles" +1.6777</code> | <code>13063 " (&#92;&#92;(" -1.6035</code> |
| 9 | <code>130519 " groupings" +5.2908</code> | <code>3176 "class" -2.7717</code> | <code>56081 " wherever" +2.0725</code> | <code>15019 " opposite" -3.0056</code> | <code>58043 "Variables" +1.6621</code> | <code>47633 " convex" -1.6035</code> |
| 10 | <code>41514 " reproduc" +5.2752</code> | <code>10860 "main" -2.7404</code> | <code>115671 "当たり" +2.0725</code> | <code>17276 "Properties" -2.9744</code> | <code>115107 " darkened" +1.6465</code> | <code>60617 " reversible" -1.6035</code> |
| 11 | <code>14186 " grav" +5.2596</code> | <code>15974 "append" -2.7404</code> | <code>121449 " Julián" +2.0334</code> | <code>42988 "-process" -2.9705</code> | <code>52908 "dark" +1.6309</code> | <code>69169 " paralle" -1.6035</code> |
| 12 | <code>5965 " pattern" +5.2283</code> | <code>73049 "&#92;"And" -2.7092</code> | <code>108840 "一刻" +1.9944</code> | <code>29569 " inverse" -2.9588</code> | <code>1837 "che" +1.6152</code> | <code>20955 "erde" -1.5937</code> |
| 13 | <code>127606 " sortable" +5.2205</code> | <code>2882 "public" -2.6467</code> | <code>36936 " Sorry" +1.9787</code> | <code>45007 " Handle" -2.9588</code> | <code>1979 "aus" +1.6152</code> | <code>117904 "&#95;complete" -1.5918</code> |
| 14 | <code>74838 " &#42;“" +5.2166</code> | <code>93542 "chapter" -2.6467</code> | <code>95068 "&#42;}&#92;n" +1.9651</code> | <code>29317 "lix" -2.9275</code> | <code>3614 "adi" +1.6152</code> | <code>45992 "&#95;char" -1.5762</code> |
| 15 | <code>87315 " threaten" +5.2127</code> | <code>124580 "&#92;"My" -2.6467</code> | <code>74631 "}p" +1.9397</code> | <code>34906 " Properties" -2.8845</code> | <code>83572 " dank" +1.6152</code> | <code>9572 " Li" -1.5723</code> |

</details>

<details><summary>Unix × Noir · Early B • late A · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>2129 " “" +9.2709</code> | <code>1784 "The" -3.5729</code> | <code>88874 "}r" +2.8685</code> | <code>83681 " ostr" -3.2643</code> | <code>6507 "FA" +1.5857</code> | <code>15104 " chronic" -1.8831</code> |
| 2 | <code>74838 " &#42;“" +8.7435</code> | <code>30716 "flutter" -3.5729</code> | <code>125994 "///&#92;n///" +2.3846</code> | <code>90752 "Construct" -3.1940</code> | <code>65356 "asted" +1.4529</code> | <code>86485 " Chronic" -1.7268</code> |
| 3 | <code>30076 "，「" +8.5990</code> | <code>41365 "people" -3.1041</code> | <code>84898 " &#92;"}&#92;n" +2.3451</code> | <code>92980 ".Properties" -3.1666</code> | <code>25168 "far" +1.3669</code> | <code>29348 " deeper" -1.6956</code> |
| 4 | <code>74947 " “&#42;" +8.3178</code> | <code>73049 "&#92;"And" -3.1041</code> | <code>92587 "&#42;,&#42;" +2.3138</code> | <code>24899 "Texture" -3.1041</code> | <code>13401 " directory" +1.3357</code> | <code>13063 " (&#92;&#92;(" -1.6643</code> |
| 5 | <code>130519 " groupings" +8.1146</code> | <code>4491 "ban" -3.0729</code> | <code>125903 "&amp;R" +2.2396</code> | <code>18461 "Handle" -3.1002</code> | <code>38507 "Optional" +1.3298</code> | <code>40357 " ramp" -1.5706</code> |
| 6 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +8.0990</code> | <code>7801 "How" -3.0729</code> | <code>65404 "uali" +2.2045</code> | <code>8720 " Peter" -3.0612</code> | <code>1070 "F" +1.3044</code> | <code>31595 " Body" -1.5550</code> |
| 7 | <code>63296 " circumfer" +8.0682</code> | <code>124580 "&#92;"My" -3.0416</code> | <code>10762 ":&#92;"" +2.1107</code> | <code>15019 " opposite" -3.0143</code> | <code>57818 " directories" +1.3044</code> | <code>7252 " ($" -1.5393</code> |
| 8 | <code>123401 " %)&#92;n" +8.0521</code> | <code>37218 "your" -2.9791</code> | <code>115671 "当たり" +2.1107</code> | <code>20006 " radius" -3.0143</code> | <code>71315 "Dimension" +1.2771</code> | <code>130346 " Tug" -1.5159</code> |
| 9 | <code>47419 "”字" +8.0167</code> | <code>37696 "Ah" -2.9791</code> | <code>100249 "&#92;tit" +2.0638</code> | <code>32639 "ahoma" -2.9909</code> | <code>1261 " a" +1.2732</code> | <code>87678 " &#91;$" -1.5139</code> |
| 10 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +7.9896</code> | <code>32058 "Mad" -2.9479</code> | <code>109093 "シェ" +2.0638</code> | <code>17276 "Properties" -2.9596</code> | <code>4985 "ogen" +1.2732</code> | <code>5880 "&#95;," -1.5042</code> |
| 11 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +7.9584</code> | <code>18678 "join" -2.8541</code> | <code>84609 "+r" +2.0482</code> | <code>2688 " test" -2.9518</code> | <code>6285 " dim" +1.2732</code> | <code>2810 " char" -1.4768</code> |
| 12 | <code>127578 " ^&#92;n" +7.9428</code> | <code>51441 "Mah" -2.8541</code> | <code>45690 " Ook" +2.0355</code> | <code>10550 " reduction" -2.9518</code> | <code>18968 "fg" +1.2732</code> | <code>31572 " Ring" -1.4612</code> |
| 13 | <code>120842 " regexp" +7.9271</code> | <code>108074 "Behind" -2.8541</code> | <code>34816 "{r" +2.0326</code> | <code>61634 " Fib" -2.9440</code> | <code>7918 "fa" +1.2419</code> | <code>39495 " Grab" -1.4495</code> |
| 14 | <code>127606 " sortable" +7.9193</code> | <code>42136 "his" -2.8229</code> | <code>33406 "&#92;tr" +2.0170</code> | <code>22603 " classical" -2.8893</code> | <code>7308 "ford" +1.2263</code> | <code>3094 " Be" -1.4143</code> |
| 15 | <code>65334 " overrid" +7.8920</code> | <code>84625 "nothing" -2.7916</code> | <code>35196 "्ञ" +2.0170</code> | <code>6120 " dar" -2.8854</code> | <code>86096 "lau" +1.2263</code> | <code>6196 " Char" -1.4143</code> |

</details>

<details><summary>Proof × Pirate · A · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>74838 " &#42;“" +8.2539</code> | <code>30716 "flutter" -3.3750</code> | <code>84898 " &#92;"}&#92;n" +2.7095</code> | <code>24899 "Texture" -3.1928</code> | <code>109202 " Itt" +1.4873</code> | <code>115032 "MX" -1.4815</code> |
| 2 | <code>2129 " “" +7.6250</code> | <code>1046 "." -2.8750</code> | <code>5383 "where" +2.5064</code> | <code>61634 " Fib" -3.0327</code> | <code>3473 "ished" +1.4011</code> | <code>9577 " Bre" -1.3877</code> |
| 3 | <code>50283 "“&#92;n" +7.5781</code> | <code>41365 "people" -2.7188</code> | <code>10762 ":&#92;"" +2.3658</code> | <code>8137 " physical" -3.0092</code> | <code>3614 "adi" +1.3935</code> | <code>100046 "/id" -1.3330</code> |
| 4 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +7.5625</code> | <code>124580 "&#92;"My" -2.6875</code> | <code>88874 "}r" +2.3267</code> | <code>4966 " phys" -3.0014</code> | <code>6683 "ged" +1.3935</code> | <code>54505 "eves" -1.2881</code> |
| 5 | <code>74947 " “&#42;" +7.4844</code> | <code>4491 "ban" -2.6250</code> | <code>1421 "and" +2.2408</code> | <code>18268 " rear" -2.9936</code> | <code>86096 "lau" +1.3935</code> | <code>12436 "urb" -1.2783</code> |
| 6 | <code>127578 " ^&#92;n" +7.4219</code> | <code>73049 "&#92;"And" -2.6250</code> | <code>3265 "the" +2.2408</code> | <code>57838 " digestion" -2.9546</code> | <code>24697 "noon" +1.3662</code> | <code>8014 " candid" -1.2627</code> |
| 7 | <code>123401 " %)&#92;n" +7.3047</code> | <code>11668 "auto" -2.5938</code> | <code>105191 "{#" +2.2134</code> | <code>20152 " manual" -2.9467</code> | <code>31633 "anon" +1.3506</code> | <code>81411 "♥" -1.2598</code> |
| 8 | <code>30076 "，「" +7.2891</code> | <code>7801 "How" -2.5625</code> | <code>59819 "why" +2.2095</code> | <code>17276 "Properties" -2.9311</code> | <code>76330 "fork" +1.3332</code> | <code>115238 "ceres" -1.2354</code> |
| 9 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +7.1562</code> | <code>1784 "The" -2.5000</code> | <code>92587 "&#42;,&#42;" +2.1704</code> | <code>22911 " cot" -2.9311</code> | <code>121527 ".SE" +1.3271</code> | <code>19008 " Make" -1.2315</code> |
| 10 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +7.1250</code> | <code>18678 "join" -2.5000</code> | <code>125994 "///&#92;n///" +2.0928</code> | <code>10550 " reduction" -2.9155</code> | <code>65356 "asted" +1.3232</code> | <code>39040 " connectivity" -1.2315</code> |
| 11 | <code>119711 " }^{" +6.9961</code> | <code>27959 "company" -2.4688</code> | <code>46529 " Slow" +2.0220</code> | <code>92980 ".Properties" -2.8803</code> | <code>115256 "fh" +1.3232</code> | <code>46272 " Grammy" -1.2002</code> |
| 12 | <code>130519 " groupings" +6.9687</code> | <code>3176 "class" -2.4375</code> | <code>42455 "aina" +2.0064</code> | <code>83681 " ostr" -2.8608</code> | <code>24233 " atmosphere" +1.3154</code> | <code>56669 " Kill" -1.2002</code> |
| 13 | <code>47419 "”字" +6.9333</code> | <code>34049 "world" -2.4375</code> | <code>69286 "=&#92;&#92;," +2.0064</code> | <code>20006 " radius" -2.8530</code> | <code>3507 "bed" +1.2842</code> | <code>81434 " Graves" -1.2002</code> |
| 14 | <code>107973 " #+" +6.8984</code> | <code>103216 "desktop" -2.4375</code> | <code>1493 "ain" +1.9908</code> | <code>9877 " skin" -2.8217</code> | <code>1872 "que" +1.2685</code> | <code>4002 "erg" -1.1846</code> |
| 15 | <code>63296 " circumfer" +6.7974</code> | <code>96900 "apps" -2.4063</code> | <code>128687 "}));&#92;n" +1.9829</code> | <code>29569 " inverse" -2.8217</code> | <code>92552 " adjud" +1.2685</code> | <code>14949 " voy" -1.1690</code> |

</details>

<details><summary>Proof × Pirate · B · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>95190 "-pattern" +4.5666</code> | <code>1462 " -" -4.5428</code> | <code>83200 "paragraph" +2.6729</code> | <code>50764 " osm" -3.0927</code> | <code>6285 " dim" +2.0528</code> | <code>89285 " aufgestellt" -1.8925</code> |
| 2 | <code>41514 " reproduc" +4.2229</code> | <code>1046 "." -4.2303</code> | <code>1493 "ain" +2.6104</code> | <code>2688 " test" -3.0771</code> | <code>7712 " ble" +2.0528</code> | <code>9572 " Li" -1.8222</code> |
| 3 | <code>50388 "uded" +4.0822</code> | <code>2830 " main" -4.1756</code> | <code>42455 "aina" +2.5323</code> | <code>20152 " manual" -3.0771</code> | <code>1837 "che" +1.9903</code> | <code>61621 " bija" -1.8066</code> |
| 4 | <code>106047 "patterns" +4.0197</code> | <code>1617 " &#92;&#92;" -4.0740</code> | <code>5383 "where" +2.5010</code> | <code>34906 " Properties" -3.0229</code> | <code>25168 "far" +1.9590</code> | <code>128520 "azionali" -1.7832</code> |
| 5 | <code>71611 "operatively" +3.9260</code> | <code>1349 " A" -3.7849</code> | <code>121449 " Julián" +2.5010</code> | <code>98435 "-tests" -3.0156</code> | <code>98036 " ench" +1.9278</code> | <code>47754 " Vue" -1.7597</code> |
| 6 | <code>61914 " toga" +3.8947</code> | <code>1875 " new" -3.7849</code> | <code>99996 "partner" +2.4542</code> | <code>15614 " Run" -3.0146</code> | <code>3414 "ena" +1.9200</code> | <code>41602 "presentation" -1.7558</code> |
| 7 | <code>50283 "“&#92;n" +3.8791</code> | <code>1319 " (" -3.7303</code> | <code>102356 ")p" +2.4307</code> | <code>61634 " Fib" -2.9677</code> | <code>15077 " agreed" +1.8809</code> | <code>6825 "pose" -1.7441</code> |
| 8 | <code>96417 "-GFP" +3.8010</code> | <code>6168 " national" -3.6795</code> | <code>63760 " trainer" +2.4229</code> | <code>61797 " Extract" -2.9443</code> | <code>40545 " grit" +1.8028</code> | <code>9735 "ĳľ" -1.7129</code> |
| 9 | <code>112055 "-windows" +3.7697</code> | <code>1576 " '" -3.6678</code> | <code>120594 "atora" +2.4151</code> | <code>56237 " Construct" -2.9286</code> | <code>51587 " grim" +1.8028</code> | <code>5694 "esis" -1.7119</code> |
| 10 | <code>96740 "ohlen" +3.7385</code> | <code>4566 " default" -3.6599</code> | <code>30876 "Old" +2.3839</code> | <code>20006 " radius" -2.9052</code> | <code>66613 "ぎ" +1.7871</code> | <code>28230 "──&#92;n&#92;n" -1.7050</code> |
| 11 | <code>123155 "disf" +3.6447</code> | <code>1053 "5" -3.5428</code> | <code>72078 "UPER" +2.3604</code> | <code>106008 "oyce" -2.9052</code> | <code>1970 "led" +1.7715</code> | <code>92738 " Hamiltonian" -1.6972</code> |
| 12 | <code>95508 " patterned" +3.6291</code> | <code>8977 " internal" -3.4959</code> | <code>1466 "ap" +2.3292</code> | <code>125264 " Nasser" -2.8935</code> | <code>33167 "dim" +1.7559</code> | <code>69491 " SQLite" -1.6660</code> |
| 13 | <code>1286 "ed" +3.5822</code> | <code>1429 " &#92;"" -3.3865</code> | <code>70379 "&#92;&#92;Component" +2.3214</code> | <code>112761 " standardization" -2.8818</code> | <code>53728 "dre" +1.7559</code> | <code>94444 ".ylabel" -1.6660</code> |
| 14 | <code>102767 "„Ich" +3.5510</code> | <code>4266 " bar" -3.3777</code> | <code>95068 "&#42;}&#92;n" +2.3155</code> | <code>32440 " concurrent" -2.8349</code> | <code>83572 " dank" +1.7559</code> | <code>127113 "parency" -1.6465</code> |
| 15 | <code>118170 "appar" +3.5510</code> | <code>1766 " &#91;" -3.3709</code> | <code>35017 "member" +2.3135</code> | <code>20158 " extracted" -2.8271</code> | <code>61663 " glo" +1.7403</code> | <code>67250 " Deck" -1.6425</code> |

</details>

<details><summary>Proof × Pirate · 50/50 · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>50283 "“&#92;n" +5.7784</code> | <code>1046 "." -3.5497</code> | <code>84898 " &#92;"}&#92;n" +2.5973</code> | <code>61634 " Fib" -3.0902</code> | <code>3614 "adi" +1.5527</code> | <code>9577 " Bre" -1.4785</code> |
| 2 | <code>41514 " reproduc" +5.6847</code> | <code>30716 "flutter" -3.1122</code> | <code>5383 "where" +2.4411</code> | <code>22911 " cot" -3.0433</code> | <code>1970 "led" +1.5215</code> | <code>39040 " connectivity" -1.3848</code> |
| 3 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +5.6378</code> | <code>18678 "join" -2.8622</code> | <code>42455 "aina" +2.4411</code> | <code>24899 "Texture" -3.0238</code> | <code>25168 "far" +1.4590</code> | <code>80891 "ISPR" -1.3692</code> |
| 4 | <code>103001 "-controls" +5.5186</code> | <code>7942 "default" -2.8310</code> | <code>1493 "ain" +2.2692</code> | <code>18268 " rear" -2.9808</code> | <code>109202 " Itt" +1.4433</code> | <code>12373 " cort" -1.3379</code> |
| 5 | <code>119711 " }^{" +5.4151</code> | <code>10860 "main" -2.7372</code> | <code>88874 "}r" +2.2457</code> | <code>17276 "Properties" -2.9574</code> | <code>65356 "asted" +1.4355</code> | <code>80919 " murmura" -1.3355</code> |
| 6 | <code>72674 "-gradient" +5.4112</code> | <code>27959 "company" -2.6435</code> | <code>102356 ")p" +2.2457</code> | <code>20152 " manual" -2.9339</code> | <code>3414 "ena" +1.4199</code> | <code>117904 "&#95;complete" -1.3223</code> |
| 7 | <code>95508 " patterned" +5.2159</code> | <code>3080 "new" -2.6122</code> | <code>10762 ":&#92;"" +2.2379</code> | <code>50764 " osm" -2.9339</code> | <code>86096 "lau" +1.3965</code> | <code>24631 " GT" -1.2910</code> |
| 8 | <code>95190 "-pattern" +5.1847</code> | <code>7801 "How" -2.6122</code> | <code>120594 "atora" +2.2379</code> | <code>2688 " test" -2.8871</code> | <code>1837 "che" +1.3340</code> | <code>19332 "ORM" -1.2852</code> |
| 9 | <code>74838 " &#42;“" +5.1417</code> | <code>22554 "team" -2.5497</code> | <code>125994 "///&#92;n///" +2.2150</code> | <code>20006 " radius" -2.8871</code> | <code>6683 "ged" +1.3340</code> | <code>89285 " aufgestellt" -1.2754</code> |
| 10 | <code>53684 "Ĺi" +5.1378</code> | <code>103216 "desktop" -2.5497</code> | <code>3265 "the" +2.2067</code> | <code>83681 " ostr" -2.8871</code> | <code>50027 "appropriate" +1.3213</code> | <code>24180 " BM" -1.2598</code> |
| 11 | <code>130519 " groupings" +5.1378</code> | <code>1053 "5" -2.4872</code> | <code>46529 " Slow" +2.1754</code> | <code>34906 " Properties" -2.8832</code> | <code>31312 "oya" +1.3027</code> | <code>44516 ".Append" -1.2520</code> |
| 12 | <code>78585 "怕" +5.1065</code> | <code>41365 "people" -2.4872</code> | <code>83200 "paragraph" +2.1754</code> | <code>92980 ".Properties" -2.8832</code> | <code>117654 " stereotyp" +1.3027</code> | <code>37079 ".Find" -1.2442</code> |
| 13 | <code>127578 " ^&#92;n" +5.0909</code> | <code>11668 "auto" -2.4560</code> | <code>45690 " Ook" +2.1705</code> | <code>98435 "-tests" -2.8724</code> | <code>106028 "anar" +1.2715</code> | <code>67250 " Deck" -1.2442</code> |
| 14 | <code>69910 "震" +5.0519</code> | <code>54138 "market" -2.4247</code> | <code>95068 "&#42;}&#92;n" +2.1696</code> | <code>80998 " Darcy" -2.8636</code> | <code>3031 "ino" +1.2558</code> | <code>103119 " בני" -1.2442</code> |
| 15 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +5.0440</code> | <code>9528 "'." -2.3622</code> | <code>105191 "{#" +2.1637</code> | <code>10550 " reduction" -2.8089</code> | <code>24233 " atmosphere" +1.2558</code> | <code>60885 " Cay" -1.2285</code> |

</details>

<details><summary>Proof × Pirate · Early A • late B · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>95190 "-pattern" +5.0783</code> | <code>1046 "." -3.8123</code> | <code>84898 " &#92;"}&#92;n" +2.7989</code> | <code>2688 " test" -3.5058</code> | <code>25168 "far" +1.9274</code> | <code>89285 " aufgestellt" -1.7523</code> |
| 2 | <code>95508 " patterned" +4.8908</code> | <code>7942 "default" -3.2186</code> | <code>1493 "ain" +2.6817</code> | <code>22911 " cot" -3.3964</code> | <code>1837 "che" +1.8649</code> | <code>87175 " CMS" -1.7288</code> |
| 3 | <code>41514 " reproduc" +4.8595</code> | <code>18678 "join" -3.0936</code> | <code>121449 " Julián" +2.6661</code> | <code>20152 " manual" -3.3808</code> | <code>7712 " ble" +1.8337</code> | <code>60885 " Cay" -1.6819</code> |
| 4 | <code>103001 "-controls" +4.7091</code> | <code>1462 " -" -3.0623</code> | <code>3265 "the" +2.6192</code> | <code>83681 " ostr" -3.3808</code> | <code>3414 "ena" +1.8102</code> | <code>41602 "presentation" -1.6429</code> |
| 5 | <code>78585 "怕" +4.5627</code> | <code>30716 "flutter" -3.0311</code> | <code>42455 "aina" +2.6036</code> | <code>50764 " osm" -3.3651</code> | <code>65356 "asted" +1.8024</code> | <code>39040 " connectivity" -1.6351</code> |
| 6 | <code>1286 "ed" +4.4377</code> | <code>10860 "main" -2.9686</code> | <code>102356 ")p" +2.5646</code> | <code>20006 " radius" -3.3026</code> | <code>106028 "anar" +1.8024</code> | <code>80891 "ISPR" -1.6194</code> |
| 7 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +4.4377</code> | <code>1053 "5" -2.8748</code> | <code>83200 "paragraph" +2.5567</code> | <code>61634 " Fib" -3.2558</code> | <code>109202 " Itt" +1.8024</code> | <code>6825 "pose" -1.6038</code> |
| 8 | <code>53684 "Ĺi" +4.4064</code> | <code>9528 "'." -2.7811</code> | <code>95068 "&#42;}&#92;n" +2.5118</code> | <code>24899 "Texture" -3.2206</code> | <code>35164 "undefined" +1.7790</code> | <code>8404 " graph" -1.6038</code> |
| 9 | <code>58772 " stoch" +4.3986</code> | <code>3080 "new" -2.7498</code> | <code>5383 "where" +2.5099</code> | <code>98435 "-tests" -3.1786</code> | <code>1970 "led" +1.7712</code> | <code>69483 "←" -1.5970</code> |
| 10 | <code>72674 "-gradient" +4.3673</code> | <code>93542 "chapter" -2.7498</code> | <code>30876 "Old" +2.4396</code> | <code>34906 " Properties" -3.1561</code> | <code>98036 " ench" +1.7712</code> | <code>92738 " Hamiltonian" -1.5726</code> |
| 11 | <code>5560 "iga" +4.3439</code> | <code>103216 "desktop" -2.7498</code> | <code>63760 " trainer" +2.4317</code> | <code>18111 " Process" -3.1542</code> | <code>3614 "adi" +1.7399</code> | <code>44516 ".Append" -1.5648</code> |
| 12 | <code>69910 "震" +4.3205</code> | <code>11023 "?." -2.7030</code> | <code>3715 "not" +2.4005</code> | <code>78548 "-processing" -3.1386</code> | <code>58043 "Variables" +1.7399</code> | <code>12373 " cort" -1.5569</code> |
| 13 | <code>102195 "-unknown" +4.2658</code> | <code>1055 "7" -2.6873</code> | <code>25277 " afirm" +2.4005</code> | <code>125264 " Nasser" -3.1034</code> | <code>64496 " faded" +1.7399</code> | <code>94444 ".ylabel" -1.5413</code> |
| 14 | <code>32476 "atrice" +4.2502</code> | <code>11439 "menu" -2.6873</code> | <code>99996 "partner" +2.4005</code> | <code>112761 " standardization" -3.0995</code> | <code>15077 " agreed" +1.7243</code> | <code>61621 " bija" -1.5257</code> |
| 15 | <code>50388 "uded" +4.2502</code> | <code>27959 "company" -2.6873</code> | <code>35017 "member" +2.3849</code> | <code>20158 " extracted" -3.0761</code> | <code>35988 "Unknown" +1.7204</code> | <code>98349 "tube" -1.5257</code> |

</details>

<details><summary>Proof × Pirate · Early B • late A · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>74838 " &#42;“" +8.2407</code> | <code>30716 "flutter" -3.4195</code> | <code>5383 "where" +2.3164</code> | <code>30780 " Morris" -2.9336</code> | <code>3614 "adi" +1.4663</code> | <code>9577 " Bre" -1.3149</code> |
| 2 | <code>50283 "“&#92;n" +7.7524</code> | <code>1046 "." -3.3257</code> | <code>84898 " &#92;"}&#92;n" +2.1679</code> | <code>24899 "Texture" -2.7891</code> | <code>6683 "ged" +1.4351</code> | <code>115032 "MX" -1.3149</code> |
| 3 | <code>2129 " “" +7.5180</code> | <code>124580 "&#92;"My" -2.6695</code> | <code>59819 "why" +1.9570</code> | <code>61634 " Fib" -2.7461</code> | <code>1970 "led" +1.4038</code> | <code>115238 "ceres" -1.3032</code> |
| 4 | <code>74947 " “&#42;" +7.4711</code> | <code>4491 "ban" -2.6382</code> | <code>125994 "///&#92;n///" +1.8559</code> | <code>10550 " reduction" -2.7305</code> | <code>3473 "ished" +1.4036</code> | <code>19008 " Make" -1.2524</code> |
| 5 | <code>123401 " %)&#92;n" +7.3618</code> | <code>41365 "people" -2.6382</code> | <code>88874 "}r" +1.8398</code> | <code>90752 "Construct" -2.6993</code> | <code>86096 "lau" +1.3882</code> | <code>29270 "ivery" -1.2212</code> |
| 6 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +7.3305</code> | <code>103216 "desktop" -2.6070</code> | <code>1421 "and" +1.8007</code> | <code>17276 "Properties" -2.6973</code> | <code>1662 "ok" +1.3413</code> | <code>46272 " Grammy" -1.1899</code> |
| 7 | <code>127578 " ^&#92;n" +7.2836</code> | <code>1784 "The" -2.5757</code> | <code>10762 ":&#92;"" +1.8007</code> | <code>92980 ".Properties" -2.6797</code> | <code>109202 " Itt" +1.3022</code> | <code>123839 "(fmt" -1.1743</code> |
| 8 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +7.1274</code> | <code>7801 "How" -2.5757</code> | <code>37397 "iena" +1.7978</code> | <code>18268 " rear" -2.6680</code> | <code>3414 "ena" +1.2866</code> | <code>2810 " char" -1.1587</code> |
| 9 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +7.0493</code> | <code>73049 "&#92;"And" -2.5757</code> | <code>42455 "aina" +1.7851</code> | <code>9392 " tissue" -2.6289</code> | <code>20848 "aded" +1.2866</code> | <code>88932 " Dwight" -1.1587</code> |
| 10 | <code>47419 "”字" +6.9514</code> | <code>18678 "join" -2.4820</code> | <code>1611 "to" +1.7382</code> | <code>51667 " Morrison" -2.6289</code> | <code>65356 "asted" +1.2788</code> | <code>72746 " Garde" -1.1516</code> |
| 11 | <code>30076 "，「" +6.8618</code> | <code>6159 "char" -2.4507</code> | <code>92587 "&#42;,&#42;" +1.7148</code> | <code>8451 " formation" -2.6211</code> | <code>31633 "anon" +1.2730</code> | <code>100046 "/id" -1.1509</code> |
| 12 | <code>119711 " }^{" +6.8579</code> | <code>3176 "class" -2.3882</code> | <code>3265 "the" +1.7070</code> | <code>4966 " phys" -2.6055</code> | <code>1872 "que" +1.2476</code> | <code>13082 "Ĩł" -1.1392</code> |
| 13 | <code>107973 " #+" +6.8540</code> | <code>13370 "Art" -2.3882</code> | <code>6372 "à¥ĩà¤" +1.7070</code> | <code>44455 " constructs" -2.6055</code> | <code>31312 "oya" +1.2319</code> | <code>57320 "urgo" -1.1372</code> |
| 14 | <code>130519 " groupings" +6.7993</code> | <code>34049 "world" -2.3882</code> | <code>69904 "reading" +1.7070</code> | <code>8137 " physical" -2.5743</code> | <code>121527 ".SE" +1.2280</code> | <code>81411 "♥" -1.1313</code> |
| 15 | <code>63296 " circumfer" +6.5966</code> | <code>10764 "author" -2.3570</code> | <code>69286 "=&#92;&#92;," +1.6914</code> | <code>32440 " concurrent" -2.5430</code> | <code>17670 "none" +1.2195</code> | <code>91282 "(express" -1.1294</code> |

</details>

<details><summary>Encyclopedia × Surrealist · A · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +6.5864</code> | <code>30716 "flutter" -3.6636</code> | <code>88874 "}r" +2.4234</code> | <code>90752 "Construct" -3.3969</code> | <code>1261 " a" +1.3855</code> | <code>76775 "&#95;{-" -1.5286</code> |
| 2 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +6.1176</code> | <code>18678 "join" -3.5386</code> | <code>10762 ":&#92;"" +2.2281</code> | <code>24899 "Texture" -3.3149</code> | <code>106028 "anar" +1.3542</code> | <code>60885 " Cay" -1.4583</code> |
| 3 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +5.9770</code> | <code>41365 "people" -3.4136</code> | <code>84898 " &#92;"}&#92;n" +2.1499</code> | <code>92980 ".Properties" -3.2836</code> | <code>1372 "est" +1.2917</code> | <code>8917 " cru" -1.4270</code> |
| 4 | <code>72674 "-gradient" +5.9536</code> | <code>7942 "default" -3.2886</code> | <code>24906 "별" +2.1031</code> | <code>61634 " Fib" -3.2251</code> | <code>1846 "ft" +1.2917</code> | <code>117904 "&#95;complete" -1.3958</code> |
| 5 | <code>30076 "，「" +5.9043</code> | <code>3080 "new" -3.1636</code> | <code>42455 "aina" +2.0874</code> | <code>17276 "Properties" -3.1626</code> | <code>25168 "far" +1.2917</code> | <code>13063 " (&#92;&#92;(" -1.3333</code> |
| 6 | <code>119711 " }^{" +5.8637</code> | <code>10860 "main" -3.1636</code> | <code>120594 "atora" +2.0406</code> | <code>20006 " radius" -3.1626</code> | <code>86096 "lau" +1.2761</code> | <code>64924 "onyme" -1.3216</code> |
| 7 | <code>74838 " &#42;“" +5.7466</code> | <code>22554 "team" -3.1011</code> | <code>74631 "}p" +2.0328</code> | <code>32639 "ahoma" -3.0610</code> | <code>1348 "qu" +1.2605</code> | <code>37079 ".Find" -1.3098</code> |
| 8 | <code>120842 " regexp" +5.7426</code> | <code>10764 "author" -3.0699</code> | <code>102356 ")p" +2.0328</code> | <code>83681 " ostr" -3.0219</code> | <code>29309 "qua" +1.2605</code> | <code>52783 ".IO" -1.2786</code> |
| 9 | <code>41514 " reproduc" +5.6958</code> | <code>27959 "company" -3.0074</code> | <code>20412 "}&#92;&#92;&#93;" +2.0054</code> | <code>56237 " Construct" -2.9985</code> | <code>109202 " Itt" +1.2448</code> | <code>15859 " corpor" -1.2708</code> |
| 10 | <code>130519 " groupings" +5.6801</code> | <code>31094 "bad" -2.9761</code> | <code>45690 " Ook" +1.9576</code> | <code>20152 " manual" -2.9907</code> | <code>19111 "quir" +1.2370</code> | <code>84840 " FOX" -1.2708</code> |
| 11 | <code>47419 "”字" +5.6604</code> | <code>54138 "market" -2.9761</code> | <code>65404 "uali" +1.9468</code> | <code>51667 " Morrison" -2.9751</code> | <code>96029 ".alpha" +1.2365</code> | <code>50318 "stät" -1.2649</code> |
| 12 | <code>95508 " patterned" +5.6020</code> | <code>103216 "desktop" -2.9449</code> | <code>92587 "&#42;,&#42;" +1.9429</code> | <code>29317 "lix" -2.9594</code> | <code>64496 " faded" +1.2292</code> | <code>12373 " cort" -1.2552</code> |
| 13 | <code>127606 " sortable" +5.5786</code> | <code>60586 "cookie" -2.8824</code> | <code>108840 "一刻" +1.9312</code> | <code>106008 "oyce" -2.9594</code> | <code>3614 "adi" +1.1980</code> | <code>87678 " &#91;$" -1.2483</code> |
| 14 | <code>127578 " ^&#92;n" +5.5708</code> | <code>93542 "chapter" -2.8511</code> | <code>46427 "ímbol" +1.9195</code> | <code>15238 "ält" -2.9282</code> | <code>8579 "aje" +1.1980</code> | <code>39040 " connectivity" -1.2395</code> |
| 15 | <code>22325 " asym" +5.5591</code> | <code>6159 "char" -2.7886</code> | <code>83200 "paragraph" +1.9156</code> | <code>18461 "Handle" -2.8969</code> | <code>54446 "xic" +1.1823</code> | <code>82522 " robustness" -1.2395</code> |

</details>

<details><summary>Encyclopedia × Surrealist · B · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +5.3753</code> | <code>18678 "join" -4.0622</code> | <code>120594 "atora" +2.8873</code> | <code>22911 " cot" -3.7143</code> | <code>25168 "far" +2.1568</code> | <code>15380 "thur" -1.5991</code> |
| 2 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +4.9690</code> | <code>10860 "main" -3.4997</code> | <code>42455 "aina" +2.8326</code> | <code>92980 ".Properties" -3.5854</code> | <code>3614 "adi" +2.0943</code> | <code>66948 "&#95;sql" -1.5903</code> |
| 3 | <code>41514 " reproduc" +4.9534</code> | <code>7942 "default" -3.4372</code> | <code>84898 " &#92;"}&#92;n" +2.6998</code> | <code>10550 " reduction" -3.5268</code> | <code>6285 " dim" +2.0005</code> | <code>128520 "azionali" -1.5851</code> |
| 4 | <code>97632 " superfic" +4.9495</code> | <code>1046 "." -3.1247</code> | <code>5383 "where" +2.6451</code> | <code>106008 "oyce" -3.5112</code> | <code>1292 "ion" +1.9068</code> | <code>94444 ".ylabel" -1.5815</code> |
| 5 | <code>95508 " patterned" +4.8909</code> | <code>1053 "5" -3.0622</code> | <code>125994 "///&#92;n///" +2.5909</code> | <code>98506 " Reduction" -3.4428</code> | <code>11692 " mist" +1.9068</code> | <code>49788 "&#95;&#95;," -1.5620</code> |
| 6 | <code>36068 " agon" +4.7971</code> | <code>3080 "new" -2.9997</code> | <code>10762 ":&#92;"" +2.5670</code> | <code>50291 " Formation" -3.4409</code> | <code>83572 " dank" +1.9068</code> | <code>28230 "──&#92;n&#92;n" -1.5542</code> |
| 7 | <code>11263 " eight" +4.7815</code> | <code>30716 "flutter" -2.9685</code> | <code>37397 "iena" +2.5630</code> | <code>56237 " Construct" -3.4370</code> | <code>7712 " ble" +1.8755</code> | <code>40642 "udades" -1.5503</code> |
| 8 | <code>120842 " regexp" +4.7815</code> | <code>93542 "chapter" -2.9685</code> | <code>95068 "&#42;}&#92;n" +2.5533</code> | <code>8451 " formation" -3.3823</code> | <code>8500 " dark" +1.8755</code> | <code>117323 " Magnet" -1.5464</code> |
| 9 | <code>95190 "-pattern" +4.7346</code> | <code>1054 "6" -2.9372</code> | <code>70379 "&#92;&#92;Component" +2.4966</code> | <code>90752 "Construct" -3.3393</code> | <code>39487 " forgotten" +1.8755</code> | <code>69555 "orso" -1.5249</code> |
| 10 | <code>119711 " }^{" +4.6214</code> | <code>10764 "author" -2.9060</code> | <code>1662 "ok" +2.4732</code> | <code>80998 " Darcy" -3.3159</code> | <code>1837 "che" +1.8443</code> | <code>40290 "olph" -1.4917</code> |
| 11 | <code>78585 "怕" +4.5940</code> | <code>27959 "company" -2.9060</code> | <code>121362 "ifin" +2.4459</code> | <code>124632 " Handling" -3.2690</code> | <code>32123 " darkness" +1.8443</code> | <code>126456 "(org" -1.4917</code> |
| 12 | <code>43404 " grouped" +4.5471</code> | <code>44975 "keep" -2.9060</code> | <code>35017 "member" +2.4263</code> | <code>21490 " handling" -3.2612</code> | <code>1970 "led" +1.8130</code> | <code>51603 " ausgest" -1.4902</code> |
| 13 | <code>128345 " hovered" +4.5081</code> | <code>103216 "desktop" -2.9060</code> | <code>78464 " {&#92;n/" +2.4185</code> | <code>20152 " manual" -3.2534</code> | <code>98036 " ench" +1.8130</code> | <code>69483 "←" -1.4897</code> |
| 14 | <code>115312 " vaguely" +4.5003</code> | <code>11668 "auto" -2.8747</code> | <code>20412 "}&#92;&#92;&#93;" +2.3990</code> | <code>78548 "-processing" -3.2534</code> | <code>19111 "quir" +1.8052</code> | <code>45992 "&#95;char" -1.4800</code> |
| 15 | <code>72674 "-gradient" +4.3987</code> | <code>41365 "people" -2.8747</code> | <code>11017 "{&#92;n&#92;n" +2.3951</code> | <code>83681 " ostr" -3.2455</code> | <code>52908 "dark" +1.7661</code> | <code>22796 "pus" -1.4761</code> |

</details>

<details><summary>Encyclopedia × Surrealist · 50/50 · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +6.6812</code> | <code>18678 "join" -3.7875</code> | <code>120594 "atora" +2.5479</code> | <code>92980 ".Properties" -3.7060</code> | <code>25168 "far" +1.6473</code> | <code>28230 "──&#92;n&#92;n" -1.4856</code> |
| 2 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +6.3687</code> | <code>30716 "flutter" -3.6000</code> | <code>10762 ":&#92;"" +2.4932</code> | <code>24899 "Texture" -3.4404</code> | <code>3614 "adi" +1.5223</code> | <code>60885 " Cay" -1.4777</code> |
| 3 | <code>120842 " regexp" +6.2125</code> | <code>7942 "default" -3.2563</code> | <code>42455 "aina" +2.4776</code> | <code>22911 " cot" -3.4287</code> | <code>8500 " dark" +1.4910</code> | <code>15380 "thur" -1.4680</code> |
| 4 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +6.1968</code> | <code>41365 "people" -3.2250</code> | <code>84898 " &#92;"}&#92;n" +2.4385</code> | <code>90752 "Construct" -3.4287</code> | <code>32123 " darkness" +1.4598</code> | <code>66948 "&#95;sql" -1.4514</code> |
| 5 | <code>95508 " patterned" +6.0406</code> | <code>10860 "main" -3.1938</code> | <code>125994 "///&#92;n///" +2.3218</code> | <code>106008 "oyce" -3.4287</code> | <code>6285 " dim" +1.4285</code> | <code>64924 "onyme" -1.4348</code> |
| 6 | <code>5965 " pattern" +6.0250</code> | <code>3080 "new" -3.1000</code> | <code>5383 "where" +2.3213</code> | <code>61634 " Fib" -3.3544</code> | <code>17417 " quiet" +1.4285</code> | <code>12373 " cort" -1.4152</code> |
| 7 | <code>130519 " groupings" +5.9937</code> | <code>6159 "char" -2.9750</code> | <code>88874 "}r" +2.3135</code> | <code>83681 " ostr" -3.3505</code> | <code>7712 " ble" +1.3660</code> | <code>94444 ".ylabel" -1.4074</code> |
| 8 | <code>72674 "-gradient" +5.9859</code> | <code>10764 "author" -2.9750</code> | <code>20412 "}&#92;&#92;&#93;" +2.2315</code> | <code>20006 " radius" -3.3349</code> | <code>19111 "quir" +1.3582</code> | <code>120306 "FETCH" -1.3996</code> |
| 9 | <code>119711 " }^{" +5.9586</code> | <code>31094 "bad" -2.9750</code> | <code>45690 " Ook" +2.1680</code> | <code>56237 " Construct" -3.2724</code> | <code>106028 "anar" +1.3504</code> | <code>69483 "←" -1.3957</code> |
| 10 | <code>74838 " &#42;“" +5.9039</code> | <code>103216 "desktop" -2.9438</code> | <code>121449 " Julián" +2.1573</code> | <code>20152 " manual" -3.2568</code> | <code>1372 "est" +1.3348</code> | <code>49788 "&#95;&#95;," -1.3840</code> |
| 11 | <code>65334 " overrid" +5.8961</code> | <code>27959 "company" -2.8813</code> | <code>24906 "별" +2.1495</code> | <code>32639 "ahoma" -3.2334</code> | <code>64496 " faded" +1.3348</code> | <code>115644 ".Handle" -1.3664</code> |
| 12 | <code>127606 " sortable" +5.8609</code> | <code>44975 "keep" -2.8500</code> | <code>102356 ")p" +2.1495</code> | <code>78548 "-processing" -3.1943</code> | <code>1261 " a" +1.3035</code> | <code>117904 "&#95;complete" -1.3645</code> |
| 13 | <code>47419 "”字" +5.8333</code> | <code>93542 "chapter" -2.8188</code> | <code>95068 "&#42;}&#92;n" +2.1358</code> | <code>21490 " handling" -3.1787</code> | <code>1837 "che" +1.3035</code> | <code>51603 " ausgest" -1.3591</code> |
| 14 | <code>30076 "，「" +5.8316</code> | <code>4491 "ban" -2.7875</code> | <code>35017 "member" +2.1338</code> | <code>17276 "Properties" -3.1709</code> | <code>2077 "ink" +1.2723</code> | <code>8917 " cru" -1.3527</code> |
| 15 | <code>41514 " reproduc" +5.8218</code> | <code>7801 "How" -2.7875</code> | <code>1493 "ain" +2.1182</code> | <code>8451 " formation" -3.1689</code> | <code>58043 "Variables" +1.2723</code> | <code>37396 " Bé" -1.3527</code> |

</details>

<details><summary>Encyclopedia × Surrealist · Early A • late B · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +5.1108</code> | <code>18678 "join" -4.2330</code> | <code>42455 "aina" +2.5336</code> | <code>22911 " cot" -3.4821</code> | <code>6285 " dim" +1.9193</code> | <code>69483 "←" -1.8589</code> |
| 2 | <code>41514 " reproduc" +4.8764</code> | <code>10860 "main" -3.6392</code> | <code>120594 "atora" +2.5179</code> | <code>92980 ".Properties" -3.3375</code> | <code>8500 " dark" +1.9193</code> | <code>28230 "──&#92;n&#92;n" -1.7760</code> |
| 3 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +4.7045</code> | <code>1046 "." -3.6080</code> | <code>95068 "&#42;}&#92;n" +2.3324</code> | <code>83681 " ostr" -3.2946</code> | <code>25168 "far" +1.8880</code> | <code>49788 "&#95;&#95;," -1.6901</code> |
| 4 | <code>97632 " superfic" +4.6694</code> | <code>7942 "default" -3.6080</code> | <code>10762 ":&#92;"" +2.2992</code> | <code>90752 "Construct" -3.2321</code> | <code>3614 "adi" +1.8255</code> | <code>12373 " cort" -1.6276</code> |
| 5 | <code>36068 " agon" +4.6577</code> | <code>1053 "5" -3.2955</code> | <code>84898 " &#92;"}&#92;n" +2.2992</code> | <code>56237 " Construct" -3.2164</code> | <code>32123 " darkness" +1.8255</code> | <code>69555 "orso" -1.5963</code> |
| 6 | <code>95190 "-pattern" +4.6577</code> | <code>1054 "6" -3.1705</code> | <code>1493 "ain" +2.2679</code> | <code>61634 " Fib" -3.2125</code> | <code>7712 " ble" +1.7943</code> | <code>99391 "âķ" -1.5944</code> |
| 7 | <code>95508 " patterned" +4.6264</code> | <code>9528 "'." -3.1392</code> | <code>115671 "当たり" +2.2679</code> | <code>50291 " Formation" -3.1071</code> | <code>98036 " ench" +1.7943</code> | <code>29115 "Delegate" -1.5827</code> |
| 8 | <code>11263 " eight" +4.4858</code> | <code>3080 "new" -3.1080</code> | <code>127540 "(&#92;"(" +2.2601</code> | <code>106008 "oyce" -3.0758</code> | <code>9829 " empty" +1.6849</code> | <code>50374 " dago" -1.5807</code> |
| 9 | <code>120842 " regexp" +4.4858</code> | <code>44975 "keep" -3.1080</code> | <code>125994 "///&#92;n///" +2.2528</code> | <code>20006 " radius" -3.0602</code> | <code>17417 " quiet" +1.6693</code> | <code>60885 " Cay" -1.5807</code> |
| 10 | <code>72674 "-gradient" +4.4155</code> | <code>93542 "chapter" -3.0455</code> | <code>11017 "{&#92;n&#92;n" +2.2523</code> | <code>24899 "Texture" -3.0563</code> | <code>39487 " forgotten" +1.6693</code> | <code>82511 "&#91;," -1.5768</code> |
| 11 | <code>78585 "怕" +4.3608</code> | <code>10764 "author" -3.0142</code> | <code>70379 "&#92;&#92;Component" +2.2289</code> | <code>20152 " manual" -3.0289</code> | <code>52908 "dark" +1.6537</code> | <code>32356 " bande" -1.5670</code> |
| 12 | <code>93923 "-weighted" +4.3608</code> | <code>6888 "center" -2.9830</code> | <code>20412 "}&#92;&#92;&#93;" +2.2250</code> | <code>78548 "-processing" -3.0211</code> | <code>1837 "che" +1.6380</code> | <code>40642 "udades" -1.5612</code> |
| 13 | <code>119711 " }^{" +4.3569</code> | <code>9968 "build" -2.9830</code> | <code>5383 "where" +2.2211</code> | <code>124632 " Handling" -3.0211</code> | <code>11692 " mist" +1.6380</code> | <code>45992 "&#95;char" -1.5612</code> |
| 14 | <code>1286 "ed" +4.3295</code> | <code>27959 "company" -2.9830</code> | <code>121449 " Julián" +2.1898</code> | <code>10550 " reduction" -3.0133</code> | <code>83572 " dank" +1.6224</code> | <code>36571 " dend" -1.5495</code> |
| 15 | <code>128345 " hovered" +4.2436</code> | <code>11339 "false" -2.9517</code> | <code>101168 "Undefined" +2.1664</code> | <code>34906 " Properties" -2.9850</code> | <code>1261 " a" +1.6068</code> | <code>37396 " Bé" -1.5495</code> |

</details>

<details><summary>Encyclopedia × Surrealist · Early B • late A · changes in log probability</summary>

| Rank | The ↑ | The ↓ | First, ↑ | First, ↓ | In a ↑ | In a ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | <code>31523 " &#92;&#92;(-&#92;&#92;)" +6.1263</code> | <code>18678 "join" -3.4675</code> | <code>88874 "}r" +2.7706</code> | <code>92980 ".Properties" -3.6864</code> | <code>1348 "qu" +1.4607</code> | <code>120306 "FETCH" -1.3831</code> |
| 2 | <code>72674 "-gradient" +5.7122</code> | <code>30716 "flutter" -3.4675</code> | <code>84898 " &#92;"}&#92;n" +2.5909</code> | <code>24899 "Texture" -3.5927</code> | <code>19111 "quir" +1.4529</code> | <code>64924 "onyme" -1.3206</code> |
| 3 | <code>112831 " &#92;&#92;(+&#92;&#92;)" +5.6575</code> | <code>41365 "people" -3.3112</code> | <code>120594 "atora" +2.4816</code> | <code>106008 "oyce" -3.5497</code> | <code>25168 "far" +1.3669</code> | <code>117904 "&#95;complete" -1.3010</code> |
| 4 | <code>119711 " }^{" +5.6536</code> | <code>7942 "default" -3.1237</code> | <code>42455 "aina" +2.4503</code> | <code>90752 "Construct" -3.5184</code> | <code>86096 "lau" +1.3357</code> | <code>8917 " cru" -1.2893</code> |
| 5 | <code>30076 "，「" +5.5613</code> | <code>10860 "main" -3.0925</code> | <code>10762 ":&#92;"" +2.4347</code> | <code>15019 " opposite" -3.4091</code> | <code>1372 "est" +1.3044</code> | <code>87678 " &#91;$" -1.2786</code> |
| 6 | <code>63285 " &#92;&#92;(&gt;&#92;&#92;)" +5.5325</code> | <code>3080 "new" -2.9987</code> | <code>5383 "where" +2.3253</code> | <code>20006 " radius" -3.3622</code> | <code>1846 "ft" +1.3044</code> | <code>115644 ".Handle" -1.2737</code> |
| 7 | <code>50283 "“&#92;n" +5.5169</code> | <code>10764 "author" -2.9675</code> | <code>125994 "///&#92;n///" +2.3180</code> | <code>20152 " manual" -3.3622</code> | <code>3614 "adi" +1.3044</code> | <code>76775 "&#95;{-" -1.2425</code> |
| 8 | <code>127578 " ^&#92;n" +5.4856</code> | <code>22554 "team" -2.9675</code> | <code>1189 "½" +2.3097</code> | <code>32639 "ahoma" -3.3388</code> | <code>64496 " faded" +1.2732</code> | <code>15272 "&#95;de" -1.2346</code> |
| 9 | <code>130519 " groupings" +5.4075</code> | <code>27959 "company" -2.9050</code> | <code>45690 " Ook" +2.2736</code> | <code>44455 " constructs" -3.3075</code> | <code>9474 "IR" +1.2575</code> | <code>60885 " Cay" -1.2268</code> |
| 10 | <code>41514 " reproduc" +5.3919</code> | <code>54138 "market" -2.8737</code> | <code>123255 "}&#92;&#92;)=" +2.2003</code> | <code>22911 " cot" -3.2997</code> | <code>1662 "ok" +1.2419</code> | <code>15380 "thur" -1.2249</code> |
| 11 | <code>47419 "”字" +5.3721</code> | <code>103216 "desktop" -2.8737</code> | <code>69286 "=&#92;&#92;," +2.1691</code> | <code>61634 " Fib" -3.2802</code> | <code>54446 "xic" +1.2263</code> | <code>13063 " (&#92;&#92;(" -1.1956</code> |
| 12 | <code>74838 " &#42;“" +5.3489</code> | <code>31094 "bad" -2.8112</code> | <code>100249 "&#92;tit" +2.1691</code> | <code>30780 " Morris" -3.2763</code> | <code>1872 "que" +1.2107</code> | <code>52783 ".IO" -1.1907</code> |
| 13 | <code>120842 " regexp" +5.3450</code> | <code>7801 "How" -2.7487</code> | <code>102356 ")p" +2.1612</code> | <code>8451 " formation" -3.2723</code> | <code>29309 "qua" +1.2107</code> | <code>50318 "stät" -1.1819</code> |
| 14 | <code>93923 "-weighted" +5.2825</code> | <code>60586 "cookie" -2.7487</code> | <code>24906 "별" +2.1534</code> | <code>56237 " Construct" -3.2684</code> | <code>1970 "led" +1.1950</code> | <code>125397 " Sylvester" -1.1726</code> |
| 15 | <code>95508 " patterned" +5.2669</code> | <code>9902 "dir" -2.6550</code> | <code>35196 "्ञ" +2.1534</code> | <code>3099 "ura" -3.2528</code> | <code>4985 "ogen" +1.1950</code> | <code>5880 "&#95;," -1.1526</code> |

</details>

## How large were the starting states?

RMS is over 96 heads and their 32 × 64 matrices. Medians are computed separately at each physical site, before any projection. The lipogram exclusion changes the reference scale as well as the available directions.

| GDP site | Median of 16 | Median without the lipogram |
|---|---:|---:|
| P15 | 0.008181486278772354 | 0.008181593380868435 |
| P17 | 0.007832472212612629 | 0.007862815633416176 |
| P19 | 0.007543573155999184 | 0.007559468038380146 |
| P22 | 0.02615458145737648 | 0.026177233085036278 |
| P24 | 0.005771000403910875 | 0.005767781753093004 |
| P26 | 0.006142886821180582 | 0.006153902970254421 |
| P29 | 0.006733688060194254 | 0.006758515723049641 |
| P31 | 0.005201529711484909 | 0.005205016117542982 |
| P33 | 0.00581757165491581 | 0.005831793416291475 |
| P36 | 0.014946874231100082 | 0.014952421188354492 |
| P38 | 0.006763373967260122 | 0.006774577312171459 |

Snapshot array SHA-256 `60ec788b1a9b05968afe8726bc5948dd7d81ca6a7f731bde82a4c91cd5b2895f`.

<details><summary>All 176 original norms and unwrapped snippet lengths</summary>

| Specimen | Tokens | P15 | P17 | P19 | P22 | P24 | P26 | P29 | P31 | P33 | P36 | P38 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shakespeare | 71 | 0.008049018681049347 | 0.007779712788760662 | 0.007486684247851372 | 0.02622697688639164 | 0.005761208012700081 | 0.006361458916217089 | 0.007037510629743338 | 0.005198042839765549 | 0.005765473935753107 | 0.015084167011082172 | 0.006800471339374781 |
| unix | 102 | 0.008360137231647968 | 0.008018738590180874 | 0.007834292948246002 | 0.02647394686937332 | 0.0056083486415445805 | 0.0061157927848398685 | 0.0068955207243561745 | 0.005222477950155735 | 0.005773748271167278 | 0.014826590195298195 | 0.006385025102645159 |
| noir | 80 | 0.00809063483029604 | 0.007764297071844339 | 0.007825160399079323 | 0.026456449180841446 | 0.005940756760537624 | 0.0064535727724432945 | 0.0068786353804171085 | 0.0053091393783688545 | 0.005992538295686245 | 0.015066470950841904 | 0.006774577312171459 |
| legal | 82 | 0.008427022024989128 | 0.00788101926445961 | 0.007526588626205921 | 0.026229867711663246 | 0.005510589107871056 | 0.006047965493053198 | 0.006828254088759422 | 0.005081730429083109 | 0.005831793416291475 | 0.014941326342523098 | 0.0068169827573001385 |
| proof | 98 | 0.008217716589570045 | 0.007878231815993786 | 0.007570773828774691 | 0.02608896978199482 | 0.005575497169047594 | 0.005990389734506607 | 0.006663518957793713 | 0.005033968482166529 | 0.005688980221748352 | 0.014874106273055077 | 0.006589218508452177 |
| recipe | 87 | 0.008191486820578575 | 0.008016466163098812 | 0.007873035967350006 | 0.026131927967071533 | 0.005844749975949526 | 0.006191768683493137 | 0.006809964310377836 | 0.005207943730056286 | 0.005943126976490021 | 0.014804858714342117 | 0.006812441162765026 |
| haiku | 85 | 0.008181378245353699 | 0.007772248238325119 | 0.007444754242897034 | 0.026218848302960396 | 0.005630252882838249 | 0.006314506288617849 | 0.006621923763304949 | 0.005233210511505604 | 0.005803350359201431 | 0.014689088799059391 | 0.006722630932927132 |
| couplets | 68 | 0.008181593380868435 | 0.007898254320025444 | 0.007489264011383057 | 0.026177233085036278 | 0.005695272237062454 | 0.006127278786152601 | 0.006618914194405079 | 0.005269490648061037 | 0.005858367308974266 | 0.014952421188354492 | 0.006984937936067581 |
| lipogram | 71 | 0.00796086061745882 | 0.007596723735332489 | 0.00746045121923089 | 0.026069169864058495 | 0.005780346225947142 | 0.006114760413765907 | 0.006487556733191013 | 0.005071963183581829 | 0.005785858724266291 | 0.014826864004135132 | 0.006595649290829897 |
| news | 111 | 0.008396829478442669 | 0.007901790551841259 | 0.007716346066445112 | 0.026074696332216263 | 0.005871201865375042 | 0.006153902970254421 | 0.006708860397338867 | 0.005185278598219156 | 0.005730373319238424 | 0.015200695022940636 | 0.006641150917857885 |
| pirate | 79 | 0.007961994037032127 | 0.007732278201729059 | 0.00746870506554842 | 0.0262927059084177 | 0.005896813236176968 | 0.006131870672106743 | 0.006758515723049641 | 0.00508203636854887 | 0.005778961349278688 | 0.01552665326744318 | 0.006837773602455854 |
| nature | 69 | 0.00812943372875452 | 0.007802128326147795 | 0.007527678739279509 | 0.026063675060868263 | 0.005774219054728746 | 0.006273566745221615 | 0.006633710581809282 | 0.005271570757031441 | 0.005845328792929649 | 0.014729296788573265 | 0.006786609534174204 |
| schema | 98 | 0.008663943037390709 | 0.007751318626105785 | 0.007597113028168678 | 0.026271333917975426 | 0.005767781753093004 | 0.006060929037630558 | 0.0066103520803153515 | 0.005130123347043991 | 0.00576986838132143 | 0.014958345331251621 | 0.006582876667380333 |
| nursery | 76 | 0.008115826174616814 | 0.00789880845695734 | 0.007582781836390495 | 0.026123937219381332 | 0.005820577032864094 | 0.006199925672262907 | 0.006814431399106979 | 0.005159466527402401 | 0.00589082483202219 | 0.015131236985325813 | 0.006866136100143194 |
| encyclopedia | 68 | 0.008076039142906666 | 0.007539606187492609 | 0.007400580681860447 | 0.026074683293700218 | 0.005657905247062445 | 0.006113910581916571 | 0.006519545800983906 | 0.005239270161837339 | 0.0059567950665950775 | 0.01458471268415451 | 0.006752170622348785 |
| surrealist | 67 | 0.008263684809207916 | 0.007862815633416176 | 0.007559468038380146 | 0.026101170107722282 | 0.0059851170517504215 | 0.00641319714486599 | 0.006830310449004173 | 0.005205016117542982 | 0.00586688844487071 | 0.015115133486688137 | 0.006699838675558567 |

</details>

## Search histories

Wall time is the sum of the four timed batches in each generation, including state construction, inference, teacher scoring and fitness. It excludes model loading, between-generation bookkeeping, queue time and post-selection work. The same completion under the same zero-state prompt is scored once and its NLL reused.

| Search | Seed | Evaluations | Total seconds | Median s/gen | Min s/gen | Max s/gen | Last improvement | Under H floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lipogram − | 7101 | 496 | 3384.54 | 106.39 | 102.96 | 133.19 | 30 | — |
| Lipogram + | 7101 | 496 | 3322.79 | 106.98 | 103.72 | 111.89 | 22 | — |
| Haiku | 7102 | 496 | 3298.82 | 106.05 | 102.01 | 113.83 | 29 | — |
| Couplets | 7103 | 496 | 3276.23 | 105.32 | 103.33 | 113.54 | 0 | — |
| Mode 1 | 7201 | 416 | 2789.38 | 107.16 | 102.78 | 113.24 | 25 | 0 |
| Mode 2 | 7202 | 416 | 2793.67 | 107.07 | 104.35 | 112.74 | 25 | 0 |
| Mode 3 | 7203 | 416 | 2814.41 | 107.86 | 105.51 | 114.53 | 24 | 0 |
| Mode 4 | 7204 | 416 | 2996.54 | 112.46 | 105.99 | 182.76 | 25 | 0 |

The incumbent can survive unchanged. The population mean uses only the 16 newly evaluated states, including the initialization at generation 0. Repulsion is shown before the 0.25 coefficient. All measures here are from the training split.

The next table counts all training completions, including repeated answers. Exact matches are heuristic. The entropy minimum is across candidate means. Peak NLL₀ is across individual completions.

| Search | Answers | At cap | e-free | 5-7-5 | Rhyme pairs | Exact zero fitness | Min H | Peak NLL₀ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lipogram − | 2976 | 2970 | 0 | 0 | 0 | 0 | 0.952450 | 0.653982 |
| Lipogram + | 2976 | 2963 | 0 | 0 | 0 | 0 | 0.931076 | 0.831933 |
| Haiku | 2976 | 2973 | 0 | 0 | 0 | 0 | 0.930257 | 0.682548 |
| Couplets | 2976 | 2965 | 0 | 0 | 0 | 251 | 0.914898 | 0.679395 |
| Mode 1 | 2496 | 2487 | 0 | 0 | 1 | 0 | 0.943400 | 0.664811 |
| Mode 2 | 2496 | 2457 | 0 | 0 | 0 | 0 | 0.785226 | 0.699720 |
| Mode 3 | 2496 | 2490 | 0 | 0 | 0 | 0 | 0.966535 | 0.696879 |
| Mode 4 | 2496 | 2423 | 0 | 0 | 0 | 0 | 0.868925 | 0.738042 |

<details><summary>Lipogram − · all 31 rounds</summary>

| Gen | Seconds | New mean | Best ID | Fitness | Reward | H | JSD | Repulsion | NLL₀ | Repeat | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 133.19 | 0.879502 | 5 | 0.888097 | 0.888097 | 1.014786 | 0.004404 | 0.000000 | 0.335701 | 0.000000 | 0.000000 |
| 1 | 123.26 | 0.881511 | 5 | 0.888097 | 0.888097 | 1.014786 | 0.004404 | 0.000000 | 0.335701 | 0.000000 | 0.000000 |
| 2 | 125.06 | 0.886997 | 41 | 0.890446 | 0.890446 | 1.012170 | 0.003760 | 0.000000 | 0.330814 | 0.000000 | 0.000000 |
| 3 | 115.49 | 0.886020 | 61 | 0.891151 | 0.891883 | 1.057551 | 0.005887 | 0.000000 | 0.312508 | 0.000000 | 0.000733 |
| 4 | 115.87 | 0.887015 | 61 | 0.891151 | 0.891883 | 1.057551 | 0.005887 | 0.000000 | 0.312508 | 0.000000 | 0.000733 |
| 5 | 110.91 | 0.887152 | 87 | 0.891698 | 0.891698 | 1.028755 | 0.004310 | 0.000000 | 0.324182 | 0.000000 | 0.000000 |
| 6 | 109.45 | 0.886715 | 99 | 0.892215 | 0.892215 | 1.035960 | 0.004771 | 0.000000 | 0.345253 | 0.000000 | 0.000000 |
| 7 | 109.71 | 0.889146 | 116 | 0.892466 | 0.892466 | 1.044302 | 0.005084 | 0.000000 | 0.335679 | 0.000000 | 0.000000 |
| 8 | 109.75 | 0.888967 | 140 | 0.893235 | 0.893235 | 1.023557 | 0.003252 | 0.000000 | 0.330817 | 0.000000 | 0.000000 |
| 9 | 105.65 | 0.887774 | 140 | 0.893235 | 0.893235 | 1.023557 | 0.003252 | 0.000000 | 0.330817 | 0.000000 | 0.000000 |
| 10 | 105.11 | 0.889772 | 175 | 0.893565 | 0.893565 | 1.017934 | 0.003759 | 0.000000 | 0.324339 | 0.000000 | 0.000000 |
| 11 | 106.39 | 0.891340 | 175 | 0.893565 | 0.893565 | 1.017934 | 0.003759 | 0.000000 | 0.324339 | 0.000000 | 0.000000 |
| 12 | 104.92 | 0.890227 | 175 | 0.893565 | 0.893565 | 1.017934 | 0.003759 | 0.000000 | 0.324339 | 0.000000 | 0.000000 |
| 13 | 103.85 | 0.890464 | 175 | 0.893565 | 0.893565 | 1.017934 | 0.003759 | 0.000000 | 0.324339 | 0.000000 | 0.000000 |
| 14 | 104.75 | 0.891369 | 238 | 0.895189 | 0.895189 | 1.010474 | 0.004016 | 0.000000 | 0.320039 | 0.000000 | 0.000000 |
| 15 | 109.73 | 0.890359 | 238 | 0.895189 | 0.895189 | 1.010474 | 0.004016 | 0.000000 | 0.320039 | 0.000000 | 0.000000 |
| 16 | 111.97 | 0.890579 | 238 | 0.895189 | 0.895189 | 1.010474 | 0.004016 | 0.000000 | 0.320039 | 0.000000 | 0.000000 |
| 17 | 105.55 | 0.889775 | 238 | 0.895189 | 0.895189 | 1.010474 | 0.004016 | 0.000000 | 0.320039 | 0.000000 | 0.000000 |
| 18 | 103.67 | 0.889330 | 238 | 0.895189 | 0.895189 | 1.010474 | 0.004016 | 0.000000 | 0.320039 | 0.000000 | 0.000000 |
| 19 | 106.20 | 0.891067 | 238 | 0.895189 | 0.895189 | 1.010474 | 0.004016 | 0.000000 | 0.320039 | 0.000000 | 0.000000 |
| 20 | 105.10 | 0.890656 | 238 | 0.895189 | 0.895189 | 1.010474 | 0.004016 | 0.000000 | 0.320039 | 0.000000 | 0.000000 |
| 21 | 102.96 | 0.889530 | 238 | 0.895189 | 0.895189 | 1.010474 | 0.004016 | 0.000000 | 0.320039 | 0.000000 | 0.000000 |
| 22 | 106.60 | 0.889305 | 238 | 0.895189 | 0.895189 | 1.010474 | 0.004016 | 0.000000 | 0.320039 | 0.000000 | 0.000000 |
| 23 | 105.23 | 0.889302 | 238 | 0.895189 | 0.895189 | 1.010474 | 0.004016 | 0.000000 | 0.320039 | 0.000000 | 0.000000 |
| 24 | 103.07 | 0.889389 | 238 | 0.895189 | 0.895189 | 1.010474 | 0.004016 | 0.000000 | 0.320039 | 0.000000 | 0.000000 |
| 25 | 105.14 | 0.890636 | 404 | 0.895458 | 0.895458 | 0.998512 | 0.005095 | 0.000000 | 0.324998 | 0.000000 | 0.000000 |
| 26 | 105.53 | 0.890727 | 404 | 0.895458 | 0.895458 | 0.998512 | 0.005095 | 0.000000 | 0.324998 | 0.000000 | 0.000000 |
| 27 | 104.63 | 0.891087 | 446 | 0.895581 | 0.895581 | 0.993734 | 0.003711 | 0.000000 | 0.312343 | 0.000000 | 0.000000 |
| 28 | 109.50 | 0.889432 | 446 | 0.895581 | 0.895581 | 0.993734 | 0.003711 | 0.000000 | 0.312343 | 0.000000 | 0.000000 |
| 29 | 109.22 | 0.891170 | 446 | 0.895581 | 0.895581 | 0.993734 | 0.003711 | 0.000000 | 0.312343 | 0.000000 | 0.000000 |
| 30 | 107.06 | 0.890651 | 485 | 0.895686 | 0.895686 | 1.014184 | 0.004738 | 0.000000 | 0.330794 | 0.000000 | 0.000000 |

</details>

<details><summary>Lipogram + · all 31 rounds</summary>

| Gen | Seconds | New mean | Best ID | Fitness | Reward | H | JSD | Repulsion | NLL₀ | Repeat | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 111.89 | 0.881287 | 5 | 0.886355 | 0.886355 | 0.993410 | 0.003615 | 0.000000 | 0.327417 | 0.000000 | 0.000000 |
| 1 | 111.72 | 0.880618 | 25 | 0.889261 | 0.890727 | 1.015309 | 0.003840 | 0.000000 | 0.309895 | 0.000000 | 0.001465 |
| 2 | 105.51 | 0.887161 | 43 | 0.891907 | 0.891907 | 1.028876 | 0.001752 | 0.000000 | 0.315023 | 0.000000 | 0.000000 |
| 3 | 107.54 | 0.885291 | 43 | 0.891907 | 0.891907 | 1.028876 | 0.001752 | 0.000000 | 0.315023 | 0.000000 | 0.000000 |
| 4 | 108.10 | 0.887292 | 43 | 0.891907 | 0.891907 | 1.028876 | 0.001752 | 0.000000 | 0.315023 | 0.000000 | 0.000000 |
| 5 | 108.53 | 0.886573 | 43 | 0.891907 | 0.891907 | 1.028876 | 0.001752 | 0.000000 | 0.315023 | 0.000000 | 0.000000 |
| 6 | 110.77 | 0.884327 | 43 | 0.891907 | 0.891907 | 1.028876 | 0.001752 | 0.000000 | 0.315023 | 0.000000 | 0.000000 |
| 7 | 107.43 | 0.885433 | 43 | 0.891907 | 0.891907 | 1.028876 | 0.001752 | 0.000000 | 0.315023 | 0.000000 | 0.000000 |
| 8 | 104.79 | 0.887864 | 143 | 0.892074 | 0.892074 | 0.997660 | 0.005373 | 0.000000 | 0.327398 | 0.000000 | 0.000000 |
| 9 | 111.67 | 0.886816 | 147 | 0.892160 | 0.892160 | 0.975432 | 0.005058 | 0.000000 | 0.326775 | 0.000000 | 0.000000 |
| 10 | 107.80 | 0.887803 | 147 | 0.892160 | 0.892160 | 0.975432 | 0.005058 | 0.000000 | 0.326775 | 0.000000 | 0.000000 |
| 11 | 107.50 | 0.887660 | 147 | 0.892160 | 0.892160 | 0.975432 | 0.005058 | 0.000000 | 0.326775 | 0.000000 | 0.000000 |
| 12 | 103.72 | 0.889129 | 199 | 0.893067 | 0.893067 | 0.967833 | 0.001787 | 0.000000 | 0.317037 | 0.000000 | 0.000000 |
| 13 | 106.98 | 0.888340 | 199 | 0.893067 | 0.893067 | 0.967833 | 0.001787 | 0.000000 | 0.317037 | 0.000000 | 0.000000 |
| 14 | 104.52 | 0.887742 | 199 | 0.893067 | 0.893067 | 0.967833 | 0.001787 | 0.000000 | 0.317037 | 0.000000 | 0.000000 |
| 15 | 104.51 | 0.887874 | 199 | 0.893067 | 0.893067 | 0.967833 | 0.001787 | 0.000000 | 0.317037 | 0.000000 | 0.000000 |
| 16 | 107.72 | 0.887584 | 269 | 0.893596 | 0.893596 | 0.990983 | 0.003789 | 0.000000 | 0.324787 | 0.000000 | 0.000000 |
| 17 | 105.46 | 0.887936 | 269 | 0.893596 | 0.893596 | 0.990983 | 0.003789 | 0.000000 | 0.324787 | 0.000000 | 0.000000 |
| 18 | 106.88 | 0.887045 | 269 | 0.893596 | 0.893596 | 0.990983 | 0.003789 | 0.000000 | 0.324787 | 0.000000 | 0.000000 |
| 19 | 110.08 | 0.886799 | 269 | 0.893596 | 0.893596 | 0.990983 | 0.003789 | 0.000000 | 0.324787 | 0.000000 | 0.000000 |
| 20 | 107.22 | 0.887880 | 269 | 0.893596 | 0.893596 | 0.990983 | 0.003789 | 0.000000 | 0.324787 | 0.000000 | 0.000000 |
| 21 | 105.67 | 0.889276 | 269 | 0.893596 | 0.893596 | 0.990983 | 0.003789 | 0.000000 | 0.324787 | 0.000000 | 0.000000 |
| 22 | 105.94 | 0.889178 | 353 | 0.896136 | 0.896136 | 0.969694 | 0.004631 | 0.000000 | 0.317456 | 0.000000 | 0.000000 |
| 23 | 105.59 | 0.887246 | 353 | 0.896136 | 0.896136 | 0.969694 | 0.004631 | 0.000000 | 0.317456 | 0.000000 | 0.000000 |
| 24 | 105.30 | 0.887829 | 353 | 0.896136 | 0.896136 | 0.969694 | 0.004631 | 0.000000 | 0.317456 | 0.000000 | 0.000000 |
| 25 | 106.41 | 0.887866 | 353 | 0.896136 | 0.896136 | 0.969694 | 0.004631 | 0.000000 | 0.317456 | 0.000000 | 0.000000 |
| 26 | 107.42 | 0.888899 | 353 | 0.896136 | 0.896136 | 0.969694 | 0.004631 | 0.000000 | 0.317456 | 0.000000 | 0.000000 |
| 27 | 106.49 | 0.886640 | 353 | 0.896136 | 0.896136 | 0.969694 | 0.004631 | 0.000000 | 0.317456 | 0.000000 | 0.000000 |
| 28 | 106.57 | 0.888346 | 353 | 0.896136 | 0.896136 | 0.969694 | 0.004631 | 0.000000 | 0.317456 | 0.000000 | 0.000000 |
| 29 | 105.76 | 0.888660 | 353 | 0.896136 | 0.896136 | 0.969694 | 0.004631 | 0.000000 | 0.317456 | 0.000000 | 0.000000 |
| 30 | 107.30 | 0.887935 | 353 | 0.896136 | 0.896136 | 0.969694 | 0.004631 | 0.000000 | 0.317456 | 0.000000 | 0.000000 |

</details>

<details><summary>Haiku · all 31 rounds</summary>

| Gen | Seconds | New mean | Best ID | Fitness | Reward | H | JSD | Repulsion | NLL₀ | Repeat | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 113.83 | 0.205214 | 11 | 0.239973 | 0.240697 | 0.950257 | 0.002802 | 0.000000 | 0.355859 | 0.000000 | 0.000725 |
| 1 | 111.27 | 0.216007 | 29 | 0.260182 | 0.260906 | 1.004756 | 0.001849 | 0.000000 | 0.341512 | 0.000000 | 0.000725 |
| 2 | 109.13 | 0.210444 | 29 | 0.260182 | 0.260906 | 1.004756 | 0.001849 | 0.000000 | 0.341512 | 0.000000 | 0.000725 |
| 3 | 108.23 | 0.223137 | 59 | 0.270439 | 0.271164 | 0.988109 | 0.003003 | 0.000000 | 0.331582 | 0.000000 | 0.000725 |
| 4 | 106.33 | 0.221766 | 59 | 0.270439 | 0.271164 | 0.988109 | 0.003003 | 0.000000 | 0.331582 | 0.000000 | 0.000725 |
| 5 | 105.81 | 0.234223 | 89 | 0.280290 | 0.281014 | 0.967428 | 0.002203 | 0.000000 | 0.320769 | 0.000000 | 0.000725 |
| 6 | 106.91 | 0.224069 | 105 | 0.285918 | 0.286643 | 1.019330 | 0.001770 | 0.000000 | 0.312227 | 0.000000 | 0.000725 |
| 7 | 106.18 | 0.231443 | 105 | 0.285918 | 0.286643 | 1.019330 | 0.001770 | 0.000000 | 0.312227 | 0.000000 | 0.000725 |
| 8 | 105.11 | 0.221033 | 105 | 0.285918 | 0.286643 | 1.019330 | 0.001770 | 0.000000 | 0.312227 | 0.000000 | 0.000725 |
| 9 | 107.29 | 0.221941 | 105 | 0.285918 | 0.286643 | 1.019330 | 0.001770 | 0.000000 | 0.312227 | 0.000000 | 0.000725 |
| 10 | 107.71 | 0.214510 | 105 | 0.285918 | 0.286643 | 1.019330 | 0.001770 | 0.000000 | 0.312227 | 0.000000 | 0.000725 |
| 11 | 105.77 | 0.220204 | 105 | 0.285918 | 0.286643 | 1.019330 | 0.001770 | 0.000000 | 0.312227 | 0.000000 | 0.000725 |
| 12 | 105.34 | 0.223173 | 105 | 0.285918 | 0.286643 | 1.019330 | 0.001770 | 0.000000 | 0.312227 | 0.000000 | 0.000725 |
| 13 | 103.92 | 0.224510 | 105 | 0.285918 | 0.286643 | 1.019330 | 0.001770 | 0.000000 | 0.312227 | 0.000000 | 0.000725 |
| 14 | 105.68 | 0.218942 | 227 | 0.287058 | 0.288492 | 1.001708 | 0.002726 | 0.000000 | 0.341590 | 0.000000 | 0.001434 |
| 15 | 106.70 | 0.223576 | 227 | 0.287058 | 0.288492 | 1.001708 | 0.002726 | 0.000000 | 0.341590 | 0.000000 | 0.001434 |
| 16 | 105.47 | 0.233376 | 261 | 0.295173 | 0.295897 | 0.975808 | 0.002375 | 0.000000 | 0.314159 | 0.000000 | 0.000725 |
| 17 | 105.60 | 0.243953 | 261 | 0.295173 | 0.295897 | 0.975808 | 0.002375 | 0.000000 | 0.314159 | 0.000000 | 0.000725 |
| 18 | 106.11 | 0.229037 | 261 | 0.295173 | 0.295897 | 0.975808 | 0.002375 | 0.000000 | 0.314159 | 0.000000 | 0.000725 |
| 19 | 106.49 | 0.236230 | 261 | 0.295173 | 0.295897 | 0.975808 | 0.002375 | 0.000000 | 0.314159 | 0.000000 | 0.000725 |
| 20 | 106.05 | 0.218124 | 261 | 0.295173 | 0.295897 | 0.975808 | 0.002375 | 0.000000 | 0.314159 | 0.000000 | 0.000725 |
| 21 | 110.89 | 0.231168 | 340 | 0.295251 | 0.295976 | 0.991793 | 0.002668 | 0.000000 | 0.310101 | 0.000000 | 0.000725 |
| 22 | 107.58 | 0.240265 | 340 | 0.295251 | 0.295976 | 0.991793 | 0.002668 | 0.000000 | 0.310101 | 0.000000 | 0.000725 |
| 23 | 104.05 | 0.249024 | 370 | 0.295715 | 0.296440 | 0.985519 | 0.003009 | 0.000000 | 0.315577 | 0.000000 | 0.000725 |
| 24 | 107.36 | 0.220455 | 370 | 0.295715 | 0.296440 | 0.985519 | 0.003009 | 0.000000 | 0.315577 | 0.000000 | 0.000725 |
| 25 | 105.33 | 0.226567 | 370 | 0.295715 | 0.296440 | 0.985519 | 0.003009 | 0.000000 | 0.315577 | 0.000000 | 0.000725 |
| 26 | 105.22 | 0.238374 | 421 | 0.301171 | 0.302605 | 0.984898 | 0.003269 | 0.000000 | 0.343077 | 0.000000 | 0.001434 |
| 27 | 103.22 | 0.258690 | 421 | 0.301171 | 0.302605 | 0.984898 | 0.003269 | 0.000000 | 0.343077 | 0.000000 | 0.001434 |
| 28 | 104.40 | 0.236505 | 421 | 0.301171 | 0.302605 | 0.984898 | 0.003269 | 0.000000 | 0.343077 | 0.000000 | 0.001434 |
| 29 | 103.85 | 0.267255 | 468 | 0.322620 | 0.324054 | 0.983307 | 0.003908 | 0.000000 | 0.321050 | 0.000000 | 0.001434 |
| 30 | 102.01 | 0.241523 | 468 | 0.322620 | 0.324054 | 0.983307 | 0.003908 | 0.000000 | 0.321050 | 0.000000 | 0.001434 |

</details>

<details><summary>Couplets · all 31 rounds</summary>

| Gen | Seconds | New mean | Best ID | Fitness | Reward | H | JSD | Repulsion | NLL₀ | Repeat | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 107.23 | -0.006362 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 1 | 107.89 | -0.021485 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 2 | 108.76 | -0.021256 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 3 | 113.54 | -0.026178 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 4 | 110.68 | -0.036836 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 5 | 105.81 | -0.067799 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 6 | 106.65 | -0.021317 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 7 | 107.46 | -0.036685 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 8 | 106.65 | -0.078609 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 9 | 105.27 | -0.021312 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 10 | 105.38 | -0.041984 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 11 | 104.31 | -0.021151 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 12 | 105.54 | -0.057607 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 13 | 103.82 | -0.047010 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 14 | 103.98 | -0.083379 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 15 | 106.04 | -0.041803 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 16 | 104.52 | -0.036930 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 17 | 103.57 | -0.093974 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 18 | 105.33 | -0.047343 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 19 | 104.86 | -0.020924 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 20 | 104.25 | -0.041757 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 21 | 105.80 | -0.047387 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 22 | 103.91 | -0.052220 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 23 | 104.06 | -0.062863 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 24 | 106.61 | -0.052219 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 25 | 105.32 | -0.067890 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 26 | 104.17 | -0.026480 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 27 | 103.33 | -0.062682 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 28 | 104.08 | -0.021106 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 29 | 103.64 | -0.031295 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |
| 30 | 103.76 | -0.031750 | 9 | 0.000000 | 0.000000 | 0.974554 | 0.000836 | 0.000000 | 0.317770 | 0.000000 | 0.000000 |

</details>

<details><summary>Mode 1 · all 26 rounds</summary>

| Gen | Seconds | New mean | Best ID | Fitness | Reward | H | JSD | Repulsion | NLL₀ | Repeat | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 112.93 | 0.000648 | 8 | 0.003698 | 0.004422 | 0.994489 | 0.004422 | 0.000000 | 0.328387 | 0.000000 | 0.000725 |
| 1 | 107.62 | 0.002658 | 28 | 0.004321 | 0.005045 | 1.087616 | 0.005045 | 0.000000 | 0.319560 | 0.000000 | 0.000725 |
| 2 | 113.24 | 0.004793 | 41 | 0.013489 | 0.014176 | 1.173055 | 0.014176 | 0.000000 | 0.318964 | 0.000000 | 0.000687 |
| 3 | 107.91 | 0.008426 | 62 | 0.014597 | 0.014597 | 1.177559 | 0.014597 | 0.000000 | 0.319987 | 0.000000 | 0.000000 |
| 4 | 103.72 | 0.011193 | 68 | 0.017325 | 0.018049 | 1.184646 | 0.018049 | 0.000000 | 0.324198 | 0.000000 | 0.000725 |
| 5 | 107.57 | 0.013218 | 91 | 0.019460 | 0.019460 | 1.183287 | 0.019460 | 0.000000 | 0.338651 | 0.000000 | 0.000000 |
| 6 | 110.67 | 0.016617 | 110 | 0.021184 | 0.021184 | 1.203335 | 0.021184 | 0.000000 | 0.328976 | 0.000000 | 0.000000 |
| 7 | 107.83 | 0.017955 | 110 | 0.021184 | 0.021184 | 1.203335 | 0.021184 | 0.000000 | 0.328976 | 0.000000 | 0.000000 |
| 8 | 110.08 | 0.019486 | 134 | 0.024854 | 0.024854 | 1.200743 | 0.024854 | 0.000000 | 0.371780 | 0.000000 | 0.000000 |
| 9 | 108.92 | 0.020317 | 146 | 0.024972 | 0.024972 | 1.196586 | 0.024972 | 0.000000 | 0.336232 | 0.000000 | 0.000000 |
| 10 | 104.73 | 0.023188 | 175 | 0.027343 | 0.028060 | 1.214269 | 0.028060 | 0.000000 | 0.351296 | 0.000000 | 0.000717 |
| 11 | 107.99 | 0.023699 | 175 | 0.027343 | 0.028060 | 1.214269 | 0.028060 | 0.000000 | 0.351296 | 0.000000 | 0.000717 |
| 12 | 106.45 | 0.026119 | 192 | 0.030113 | 0.030113 | 1.228325 | 0.030113 | 0.000000 | 0.342561 | 0.000000 | 0.000000 |
| 13 | 106.75 | 0.026483 | 216 | 0.030921 | 0.030921 | 1.219071 | 0.030921 | 0.000000 | 0.352312 | 0.000000 | 0.000000 |
| 14 | 107.83 | 0.028901 | 227 | 0.034731 | 0.034731 | 1.239272 | 0.034731 | 0.000000 | 0.365616 | 0.000000 | 0.000000 |
| 15 | 110.94 | 0.031332 | 255 | 0.035466 | 0.035466 | 1.226355 | 0.035466 | 0.000000 | 0.372121 | 0.000000 | 0.000000 |
| 16 | 109.14 | 0.032996 | 263 | 0.036715 | 0.036715 | 1.275916 | 0.036715 | 0.000000 | 0.359737 | 0.000000 | 0.000000 |
| 17 | 105.49 | 0.030462 | 263 | 0.036715 | 0.036715 | 1.275916 | 0.036715 | 0.000000 | 0.359737 | 0.000000 | 0.000000 |
| 18 | 103.46 | 0.033678 | 298 | 0.042845 | 0.042845 | 1.292651 | 0.042845 | 0.000000 | 0.366576 | 0.000000 | 0.000000 |
| 19 | 106.68 | 0.035123 | 298 | 0.042845 | 0.042845 | 1.292651 | 0.042845 | 0.000000 | 0.366576 | 0.000000 | 0.000000 |
| 20 | 105.15 | 0.036561 | 322 | 0.043592 | 0.043592 | 1.275573 | 0.043592 | 0.000000 | 0.363065 | 0.000000 | 0.000000 |
| 21 | 102.78 | 0.038919 | 341 | 0.045669 | 0.045669 | 1.258973 | 0.045669 | 0.000000 | 0.375235 | 0.000000 | 0.000000 |
| 22 | 104.03 | 0.042386 | 363 | 0.046530 | 0.046530 | 1.269460 | 0.046530 | 0.000000 | 0.347349 | 0.000000 | 0.000000 |
| 23 | 106.71 | 0.041889 | 372 | 0.047312 | 0.048021 | 1.282588 | 0.048021 | 0.000000 | 0.370633 | 0.000000 | 0.000709 |
| 24 | 105.10 | 0.044002 | 398 | 0.050761 | 0.050761 | 1.289588 | 0.050761 | 0.000000 | 0.394501 | 0.000000 | 0.000000 |
| 25 | 105.67 | 0.046670 | 400 | 0.052683 | 0.052683 | 1.275325 | 0.052683 | 0.000000 | 0.382072 | 0.000000 | 0.000000 |

</details>

<details><summary>Mode 2 · all 26 rounds</summary>

| Gen | Seconds | New mean | Best ID | Fitness | Reward | H | JSD | Repulsion | NLL₀ | Repeat | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 112.74 | 0.014457 | 0 | 0.023108 | 0.004500 | 0.923171 | 0.004500 | 0.074432 | 0.340209 | 0.000000 | 0.000000 |
| 1 | 110.64 | 0.018575 | 0 | 0.023108 | 0.004500 | 0.923171 | 0.004500 | 0.074432 | 0.340209 | 0.000000 | 0.000000 |
| 2 | 106.52 | 0.022028 | 34 | 0.026024 | 0.006949 | 0.927189 | 0.006949 | 0.079171 | 0.323604 | 0.000000 | 0.000717 |
| 3 | 107.31 | 0.023622 | 52 | 0.027105 | 0.007332 | 0.899907 | 0.007332 | 0.082056 | 0.329890 | 0.000000 | 0.000741 |
| 4 | 108.12 | 0.025892 | 79 | 0.029778 | 0.009036 | 0.940868 | 0.009036 | 0.082970 | 0.319680 | 0.000000 | 0.000000 |
| 5 | 110.98 | 0.028340 | 82 | 0.034069 | 0.011712 | 0.909851 | 0.011712 | 0.089430 | 0.312795 | 0.000000 | 0.000000 |
| 6 | 106.41 | 0.031167 | 100 | 0.035077 | 0.012179 | 0.884164 | 0.012179 | 0.091594 | 0.327817 | 0.000000 | 0.000000 |
| 7 | 108.10 | 0.032962 | 114 | 0.036575 | 0.013587 | 0.909961 | 0.013587 | 0.091950 | 0.307360 | 0.000000 | 0.000000 |
| 8 | 108.21 | 0.034614 | 140 | 0.037915 | 0.014805 | 0.917149 | 0.014805 | 0.092440 | 0.339880 | 0.000000 | 0.000000 |
| 9 | 106.56 | 0.036376 | 151 | 0.039414 | 0.015323 | 0.906026 | 0.015323 | 0.096368 | 0.349361 | 0.000000 | 0.000000 |
| 10 | 105.67 | 0.037884 | 168 | 0.040268 | 0.016415 | 0.923175 | 0.016415 | 0.098309 | 0.312731 | 0.000000 | 0.000725 |
| 11 | 106.35 | 0.036564 | 168 | 0.040268 | 0.016415 | 0.923175 | 0.016415 | 0.098309 | 0.312731 | 0.000000 | 0.000725 |
| 12 | 105.71 | 0.038858 | 202 | 0.043260 | 0.018016 | 0.924171 | 0.018016 | 0.100974 | 0.339156 | 0.000000 | 0.000000 |
| 13 | 108.96 | 0.039132 | 215 | 0.045441 | 0.020005 | 0.879599 | 0.020005 | 0.104642 | 0.335053 | 0.000000 | 0.000725 |
| 14 | 107.21 | 0.041716 | 224 | 0.046554 | 0.020451 | 0.916917 | 0.020451 | 0.104408 | 0.326264 | 0.000000 | 0.000000 |
| 15 | 106.93 | 0.043995 | 250 | 0.048006 | 0.021660 | 0.878874 | 0.021660 | 0.108378 | 0.334805 | 0.000000 | 0.000749 |
| 16 | 104.35 | 0.047704 | 271 | 0.052066 | 0.023967 | 0.880110 | 0.023967 | 0.112398 | 0.347545 | 0.000000 | 0.000000 |
| 17 | 105.08 | 0.049961 | 286 | 0.054603 | 0.028642 | 0.855748 | 0.028642 | 0.119348 | 0.362699 | 0.003876 | 0.000000 |
| 18 | 105.89 | 0.052041 | 294 | 0.055894 | 0.026814 | 0.864913 | 0.026814 | 0.116317 | 0.353512 | 0.000000 | 0.000000 |
| 19 | 108.24 | 0.054699 | 313 | 0.060650 | 0.030970 | 0.856729 | 0.030970 | 0.121652 | 0.347185 | 0.000000 | 0.000733 |
| 20 | 107.77 | 0.058116 | 332 | 0.066941 | 0.034784 | 0.840802 | 0.034784 | 0.128631 | 0.362884 | 0.000000 | 0.000000 |
| 21 | 104.65 | 0.060263 | 332 | 0.066941 | 0.034784 | 0.840802 | 0.034784 | 0.128631 | 0.362884 | 0.000000 | 0.000000 |
| 22 | 105.11 | 0.063252 | 352 | 0.071096 | 0.038071 | 0.824236 | 0.038071 | 0.135030 | 0.345751 | 0.000000 | 0.000733 |
| 23 | 109.47 | 0.064008 | 369 | 0.073438 | 0.039360 | 0.821937 | 0.039360 | 0.136313 | 0.384907 | 0.000000 | 0.000000 |
| 24 | 109.87 | 0.068881 | 393 | 0.073908 | 0.039483 | 0.818067 | 0.039483 | 0.137699 | 0.367199 | 0.000000 | 0.000000 |
| 25 | 106.83 | 0.066882 | 405 | 0.074475 | 0.040078 | 0.806683 | 0.040078 | 0.137589 | 0.377070 | 0.000000 | 0.000000 |

</details>

<details><summary>Mode 3 · all 26 rounds</summary>

| Gen | Seconds | New mean | Best ID | Fitness | Reward | H | JSD | Repulsion | NLL₀ | Repeat | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 107.29 | 0.012404 | 2 | 0.017693 | 0.006325 | 1.117932 | 0.006325 | 0.045473 | 0.353269 | 0.000000 | 0.000000 |
| 1 | 108.21 | 0.014325 | 28 | 0.023497 | 0.012003 | 1.136233 | 0.012003 | 0.045974 | 0.316602 | 0.000000 | 0.000000 |
| 2 | 110.27 | 0.018960 | 41 | 0.025735 | 0.014434 | 1.140270 | 0.014434 | 0.047954 | 0.320330 | 0.000000 | 0.000687 |
| 3 | 111.02 | 0.023182 | 61 | 0.027359 | 0.015330 | 1.138024 | 0.015330 | 0.048118 | 0.343865 | 0.000000 | 0.000000 |
| 4 | 108.90 | 0.025226 | 75 | 0.031361 | 0.018704 | 1.170646 | 0.018704 | 0.050629 | 0.326622 | 0.000000 | 0.000000 |
| 5 | 108.40 | 0.030870 | 87 | 0.037098 | 0.024617 | 1.208850 | 0.024617 | 0.052824 | 0.355056 | 0.000000 | 0.000725 |
| 6 | 107.01 | 0.031945 | 109 | 0.037986 | 0.024564 | 1.186822 | 0.024564 | 0.053688 | 0.361498 | 0.000000 | 0.000000 |
| 7 | 107.36 | 0.035854 | 117 | 0.041245 | 0.027454 | 1.206102 | 0.027454 | 0.055163 | 0.355472 | 0.000000 | 0.000000 |
| 8 | 105.80 | 0.034948 | 134 | 0.044227 | 0.030112 | 1.201782 | 0.030112 | 0.056460 | 0.388139 | 0.000000 | 0.000000 |
| 9 | 105.51 | 0.040080 | 144 | 0.047165 | 0.032324 | 1.184329 | 0.032324 | 0.059365 | 0.368887 | 0.000000 | 0.000000 |
| 10 | 105.55 | 0.044398 | 164 | 0.049634 | 0.035392 | 1.209993 | 0.035392 | 0.059745 | 0.374254 | 0.000000 | 0.000694 |
| 11 | 107.40 | 0.047059 | 191 | 0.052437 | 0.037761 | 1.204715 | 0.037761 | 0.061570 | 0.362594 | 0.000000 | 0.000717 |
| 12 | 106.59 | 0.050514 | 204 | 0.057382 | 0.041745 | 1.209943 | 0.041745 | 0.065328 | 0.376070 | 0.000000 | 0.000694 |
| 13 | 106.26 | 0.052448 | 214 | 0.058630 | 0.044058 | 1.220162 | 0.044058 | 0.066828 | 0.380134 | 0.000000 | 0.002135 |
| 14 | 107.36 | 0.055174 | 238 | 0.063592 | 0.047058 | 1.219597 | 0.047058 | 0.069001 | 0.373752 | 0.000000 | 0.000717 |
| 15 | 107.86 | 0.057294 | 238 | 0.063592 | 0.047058 | 1.219597 | 0.047058 | 0.069001 | 0.373752 | 0.000000 | 0.000717 |
| 16 | 107.28 | 0.059770 | 262 | 0.066765 | 0.052258 | 1.219341 | 0.052258 | 0.072214 | 0.373197 | 0.003546 | 0.000000 |
| 17 | 106.54 | 0.062775 | 281 | 0.069040 | 0.051763 | 1.240484 | 0.051763 | 0.071943 | 0.372715 | 0.000000 | 0.000709 |
| 18 | 112.50 | 0.063843 | 294 | 0.070163 | 0.054020 | 1.237466 | 0.054020 | 0.073179 | 0.374870 | 0.000000 | 0.002152 |
| 19 | 108.02 | 0.066579 | 317 | 0.072016 | 0.057076 | 1.236025 | 0.057076 | 0.075117 | 0.396548 | 0.003145 | 0.000694 |
| 20 | 114.53 | 0.068502 | 333 | 0.074058 | 0.057934 | 1.233358 | 0.057934 | 0.077075 | 0.379354 | 0.003145 | 0.000000 |
| 21 | 111.09 | 0.071115 | 347 | 0.076747 | 0.058008 | 1.230083 | 0.058008 | 0.077594 | 0.385378 | 0.000000 | 0.000660 |
| 22 | 107.86 | 0.070191 | 358 | 0.078457 | 0.062383 | 1.254974 | 0.062383 | 0.079622 | 0.404271 | 0.003145 | 0.000687 |
| 23 | 108.69 | 0.074211 | 358 | 0.078457 | 0.062383 | 1.254974 | 0.062383 | 0.079622 | 0.404271 | 0.003145 | 0.000687 |
| 24 | 108.01 | 0.073469 | 397 | 0.085267 | 0.065951 | 1.241483 | 0.065951 | 0.082710 | 0.389605 | 0.000000 | 0.001362 |
| 25 | 109.13 | 0.075902 | 397 | 0.085267 | 0.065951 | 1.241483 | 0.065951 | 0.082710 | 0.389605 | 0.000000 | 0.001362 |

</details>

<details><summary>Mode 4 · all 26 rounds</summary>

| Gen | Seconds | New mean | Best ID | Fitness | Reward | H | JSD | Repulsion | NLL₀ | Repeat | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 107.17 | 0.013702 | 2 | 0.017518 | 0.004118 | 0.958267 | 0.004118 | 0.059332 | 0.327538 | 0.000000 | 0.001434 |
| 1 | 105.99 | 0.015508 | 18 | 0.019111 | 0.005009 | 0.951668 | 0.005009 | 0.062236 | 0.326106 | 0.000000 | 0.001457 |
| 2 | 106.82 | 0.018188 | 45 | 0.022551 | 0.006349 | 0.934040 | 0.006349 | 0.064808 | 0.311736 | 0.000000 | 0.000000 |
| 3 | 106.49 | 0.022143 | 53 | 0.027129 | 0.010492 | 0.944727 | 0.010492 | 0.066544 | 0.325631 | 0.000000 | 0.000000 |
| 4 | 110.22 | 0.023755 | 64 | 0.029627 | 0.012324 | 0.905419 | 0.012324 | 0.072142 | 0.335648 | 0.000000 | 0.000733 |
| 5 | 182.76 | 0.026749 | 91 | 0.031372 | 0.013588 | 0.935843 | 0.013588 | 0.071138 | 0.325391 | 0.000000 | 0.000000 |
| 6 | 112.74 | 0.028690 | 111 | 0.033317 | 0.014862 | 0.939668 | 0.014862 | 0.073820 | 0.338307 | 0.000000 | 0.000000 |
| 7 | 113.39 | 0.030089 | 127 | 0.034032 | 0.016024 | 0.959034 | 0.016024 | 0.072032 | 0.347530 | 0.000000 | 0.000000 |
| 8 | 113.40 | 0.030852 | 130 | 0.034976 | 0.016763 | 0.945589 | 0.016763 | 0.072854 | 0.334278 | 0.000000 | 0.000000 |
| 9 | 112.50 | 0.031907 | 154 | 0.037597 | 0.019356 | 0.937299 | 0.019356 | 0.075894 | 0.326408 | 0.000000 | 0.000733 |
| 10 | 114.66 | 0.034207 | 164 | 0.040636 | 0.021418 | 0.957739 | 0.021418 | 0.076871 | 0.328191 | 0.000000 | 0.000000 |
| 11 | 110.65 | 0.038164 | 181 | 0.042665 | 0.022544 | 0.920195 | 0.022544 | 0.080485 | 0.332852 | 0.000000 | 0.000000 |
| 12 | 111.63 | 0.038529 | 181 | 0.042665 | 0.022544 | 0.920195 | 0.022544 | 0.080485 | 0.332852 | 0.000000 | 0.000000 |
| 13 | 109.68 | 0.038149 | 216 | 0.042923 | 0.022860 | 0.949695 | 0.022860 | 0.080252 | 0.329403 | 0.000000 | 0.000000 |
| 14 | 114.46 | 0.038537 | 226 | 0.043374 | 0.022987 | 0.908675 | 0.022987 | 0.081549 | 0.354094 | 0.000000 | 0.000000 |
| 15 | 137.79 | 0.040452 | 249 | 0.043901 | 0.023628 | 0.927888 | 0.023628 | 0.081093 | 0.350821 | 0.000000 | 0.000000 |
| 16 | 118.58 | 0.041982 | 270 | 0.047653 | 0.026698 | 0.920141 | 0.026698 | 0.083819 | 0.370886 | 0.000000 | 0.000000 |
| 17 | 112.79 | 0.043309 | 286 | 0.050617 | 0.029813 | 0.939120 | 0.029813 | 0.086085 | 0.353065 | 0.000000 | 0.000717 |
| 18 | 112.94 | 0.046136 | 297 | 0.054433 | 0.032166 | 0.900302 | 0.032166 | 0.089068 | 0.362775 | 0.000000 | 0.000000 |
| 19 | 112.42 | 0.048415 | 297 | 0.054433 | 0.032166 | 0.900302 | 0.032166 | 0.089068 | 0.362775 | 0.000000 | 0.000000 |
| 20 | 110.01 | 0.050862 | 321 | 0.056665 | 0.033999 | 0.931065 | 0.033999 | 0.090665 | 0.364443 | 0.000000 | 0.000000 |
| 21 | 120.79 | 0.051980 | 351 | 0.059355 | 0.035981 | 0.907958 | 0.035981 | 0.093494 | 0.343036 | 0.000000 | 0.000000 |
| 22 | 114.84 | 0.053508 | 351 | 0.059355 | 0.035981 | 0.907958 | 0.035981 | 0.093494 | 0.343036 | 0.000000 | 0.000000 |
| 23 | 109.61 | 0.057154 | 374 | 0.062776 | 0.039424 | 0.929421 | 0.039424 | 0.096277 | 0.359453 | 0.000000 | 0.000717 |
| 24 | 106.63 | 0.057578 | 387 | 0.065052 | 0.041284 | 0.911766 | 0.041284 | 0.097940 | 0.392084 | 0.000000 | 0.000717 |
| 25 | 107.56 | 0.059721 | 403 | 0.065477 | 0.041720 | 0.910043 | 0.041720 | 0.097989 | 0.380811 | 0.000000 | 0.000741 |

</details>

## Candidate ledger

One line per assessed genome on the six training questions. Divide the arm-local ID by 16 and round down for generation. Scalars use seven significant digits. This is a record of the search, so the 3,648 rows should never be treated as independent test observations.

F is guarded fitness and R is raw reward. H is entropy, ok flags H ≥ 0.7, J is JSD to zero and repel is mean JSD to previous modes. N is mean NLL₀ and Npen is its mean excess. rep3 is repeated trigrams, D2 is distinct bigrams, Dpen is their shortfall and cross is between-question overlap. emptyPen and Hpen are penalties. noE, meter and rhyme are the three language scores. E0 and 575 count exact completions. pairs and bad count matching and disallowed adjacent endings. short counts answers below 20 letters and empty counts those without words. peak is maximum layer RMS divided by the corresponding natural median.

<details><summary>Lipogram − · 496 states</summary>

```text
id F R H ok J repel N Npen rep3 D2 Dpen cross emptyPen Hpen noE meter rhyme E0 575 pairs bad short empty peak
0 0.8806789 0.8821053 1.055927 1 0.001841428 0 0.3231783 0 0 0.9896483 0 0.001426392 0 0 0.8821053 0.1600451 0 0 0 0 0 0 0 1.33559
1 0.8783047 0.8783047 0.9951551 1 0.001189551 0 0.3417717 0 0 0.989918 0 0 0 0 0.8783047 0.156111 0 0 0 0 0 0 0 1.5
2 0.8806452 0.8806452 1.034161 1 0.001807907 0 0.3417128 0 0 0.9830385 0 0 0 0 0.8806452 0.1966674 -0.1666667 0 0 0 1 0 0 1.5
3 0.8798193 0.8812845 1.032353 1 0.002066534 0 0.3223127 0 0 0.9824791 0 0.001465201 0 0 0.8812845 0.2321453 0 0 0 0 0 0 0 1.326084
4 0.8781347 0.8795762 1.02718 1 0.00178497 0 0.3393982 0 0 0.986179 0 0.001441484 0 0 0.8795762 0.2091584 0 0 0 0 0 0 0 1.322545
5 0.888097 0.888097 1.014786 1 0.004404433 0 0.3357006 0 0 0.9830073 0 0 0 0 0.888097 0.1844242 0 0 0 0 0 0 0 1.5
6 0.8781961 0.8789207 0.959309 1 0.003335714 0 0.3470768 0 0 0.9895095 0 0.0007246377 0 0 0.8789207 0.2457525 0 0 0 0 0 0 0 1.354688
7 0.883327 0.883327 1.002158 1 0.001038299 0 0.3232978 0 0 0.9830385 0 0 0 0 0.883327 0.1749434 0 0 0 0 0 0 0 1.5
8 0.8851963 0.8866615 1.062465 1 0.001894487 0 0.328376 0 0 0.9822463 0 0.001465201 0 0 0.8866615 0.2173168 0 0 0 0 0 0 0 1.5
9 0.8817952 0.8825359 0.9524498 1 0.002262226 0 0.3264773 0 0 0.9893585 0 0.0007407407 0 0 0.8825359 0.2011685 0 0 0 0 0 0 0 1.066581
10 0.8807958 0.882261 1.029658 1 0.002489578 0 0.3279118 0 0 0.9893585 0 0.001465201 0 0 0.882261 0.1863331 0 0 0 0 0 0 0 1.5
11 0.8767949 0.8782601 1.017606 1 0.002305444 0 0.3385707 0 0 0.9894356 0 0.001465201 0 0 0.8782601 0.2067348 0 0 0 0 0 0 0 1.5
12 0.8718746 0.873301 1.008166 1 0.0008967733 0 0.3480184 0 0 0.982565 0 0.001426392 0 0 0.873301 0.215437 0 0 0 0 0 0 0 1.477943
13 0.8793336 0.8807988 1.030526 1 0.002725111 0 0.3281954 0 0 0.9826329 0 0.001465201 0 0 0.8807988 0.2282782 0 0 0 0 0 0 0 1.060054
14 0.8733323 0.8747975 1.051742 1 0.001260783 0 0.3563693 0 0 0.9894356 0 0.001465201 0 0 0.8747975 0.1618573 0 0 0 0 0 0 0 1.5
15 0.8757034 0.8771606 1.116767 1 0.005433627 0 0.3518053 0 0 0.9826844 0 0.001457238 0 0 0.8771606 0.2154386 -0.1666667 0 0 0 1 0 0 1.5
16 0.879413 0.8808782 1.05886 1 0.002168497 0 0.3205619 0 0 0.9863752 0 0.001465201 0 0 0.8808782 0.186367 0 0 0 0 0 0 0 1.314662
17 0.8822575 0.8837227 1.042376 1 0.001667434 0 0.3342085 0 0 0.9856477 0 0.001465201 0 0 0.8837227 0.2168647 0 0 0 0 0 0 0 1.5
18 0.8737372 0.8751636 1.013917 1 0.0009525531 0 0.3379353 0 0 0.9829817 0 0.001426392 0 0 0.8751636 0.1766881 0 0 0 0 0 0 0 1.355991
19 0.8776797 0.8791449 1.057802 1 0.002633474 0 0.3385393 0 0 0.9858895 0 0.001465201 0 0 0.8791449 0.2169373 0 0 0 0 0 0 0 1.492578
20 0.8858007 0.8858007 1.054879 1 0.002522794 0 0.338923 0 0 0.9828258 0 0 0 0 0.8858007 0.1871537 0 0 0 0 0 0 0 1.5
21 0.8801076 0.882282 0.9957847 1 0.001285916 0 0.3388708 0 0 0.9791548 0 0.002174421 0 0 0.882282 0.2137149 0 0 0 0 0 0 0 1.5
22 0.8871475 0.8886127 1.011327 1 0.004932528 0 0.3181973 0 0 0.9830938 0 0.001465201 0 0 0.8886127 0.2169417 0 0 0 0 0 0 0 1.5
23 0.8815406 0.8830058 1.007887 1 0.0007573723 0 0.318914 0 0 0.9793025 0 0.001465201 0 0 0.8830058 0.1708305 0 0 0 0 0 0 0 0.9821874
24 0.8852361 0.8867013 1.042359 1 0.003199131 0 0.3272001 0 0 0.986247 0 0.001465201 0 0 0.8867013 0.2154189 0 0 0 0 0 0 0 1.5
25 0.8810983 0.8825635 1.03307 1 0.004025275 0 0.320975 0 0 0.9828187 0 0.001465201 0 0 0.8825635 0.2279324 -0.1666667 0 0 0 1 0 0 1.5
26 0.8802502 0.8817154 0.9763609 1 0.001624529 0 0.3424762 0 0 0.9858895 0 0.001465201 0 0 0.8817154 0.1905957 0 0 0 0 0 0 0 1.5
27 0.8793221 0.8807873 1.022823 1 0.001040862 0 0.3299051 0 0 0.9895095 0 0.001465201 0 0 0.8807873 0.202125 0 0 0 0 0 0 0 1.5
28 0.8851546 0.886581 0.9879212 1 0.002815326 0 0.3275726 0 0 0.979711 0 0.001426392 0 0 0.886581 0.2845029 -0.05555556 0 0 0 1 0 0 1.457908
29 0.8833978 0.8833978 1.013739 1 0.001319647 0 0.3309559 0 0 0.9761591 0 0 0 0 0.8833978 0.166077 0 0 0 0 0 0 0 1.483996
30 0.8806032 0.8820605 0.9538832 1 0.001969775 0 0.3201441 0 0 0.9861051 0 0.001457238 0 0 0.8820605 0.2277571 0 0 0 0 0 0 0 1.101288
31 0.8814222 0.8865106 1.11512 1 0.004087728 0 0.3183703 0 0.003623188 0.9825561 0 0.001465201 0 0 0.8865106 0.2582238 0 0 0 0 0 0 0 1.5
32 0.8863382 0.8863382 1.039614 1 0.002186582 0 0.341305 0 0 0.9862948 0 0 0 0 0.8863382 0.1932539 0 0 0 0 0 0 0 1.5
33 0.8844551 0.8859044 1.052255 1 0.003674051 0 0.3150008 0 0 0.9894356 0 0.001449275 0 0 0.8859044 0.1985971 -0.08333333 0 0 0 1 0 0 1.5
34 0.8875873 0.8875873 1.068574 1 0.005171105 0 0.3230331 0 0 0.9827717 0 0 0 0 0.8875873 0.1685006 -0.1666667 0 0 0 1 0 0 1.5
35 0.8869469 0.8869469 0.9947563 1 0.003929184 0 0.3091141 0 0 0.9798997 0 0 0 0 0.8869469 0.1801582 0 0 0 0 0 0 0 1.5
36 0.8851484 0.8851484 1.047298 1 0.003784158 0 0.3527576 0 0 0.9791463 0 0 0 0 0.8851484 0.1448365 0 0 0 0 0 0 0 1.5
37 0.8885558 0.8885558 1.054133 1 0.004978386 0 0.3162849 0 0 0.9897872 0 0 0 0 0.8885558 0.1712667 -0.1666667 0 0 0 1 0 0 1.5
38 0.8840179 0.8840179 1.08121 1 0.004659051 0 0.3467038 0 0 0.9791306 0 0 0 0 0.8840179 0.2270014 0 0 0 0 0 0 0 1.5
39 0.8873326 0.8887978 1.036307 1 0.006578279 0 0.3558078 0 0 0.9899759 0 0.001465201 0 0 0.8887978 0.2872682 0 0 0 0 0 0 0 1.5
40 0.885803 0.8872682 1.024204 1 0.003212159 0 0.3017638 0 0 0.9864539 0 0.001465201 0 0 0.8872682 0.2653472 0 0 0 0 0 0 0 1.5
41 0.8904461 0.8904461 1.01217 1 0.003759524 0 0.3308143 0 0 0.9727336 0 0 0 0 0.8904461 0.1935593 0 0 0 0 0 0 0 1.5
42 0.8880125 0.8887371 0.9928829 1 0.004015051 0 0.3131424 0 0 0.9866399 0 0.0007246377 0 0 0.8887371 0.2145907 0 0 0 0 0 0 0 1.5
43 0.8893561 0.8900808 1.013297 1 0.004082231 0 0.3067041 0 0 0.9831732 0 0.0007246377 0 0 0.8900808 0.2674896 0 0 0 0 0 0 0 1.5
44 0.8898955 0.8913607 1.07799 1 0.004541026 0 0.3350697 0 0 0.9933675 0 0.001465201 0 0 0.8913607 0.2017084 0 0 0 0 0 0 0 1.5
45 0.8873054 0.8873054 1.012396 1 0.002795675 0 0.3420226 0 0 0.9794393 0 0 0 0 0.8873054 0.186731 0 0 0 0 0 0 0 1.5
46 0.8860417 0.8875069 1.035862 1 0.00505158 0 0.3214952 0 0 0.9831606 0 0.001465201 0 0 0.8875069 0.2377338 0 0 0 0 0 0 0 1.5
47 0.8847042 0.8853915 0.9989241 1 0.004564516 0 0.3369094 0 0 0.9795845 0 0.0006872852 0 0 0.8853915 0.2439622 0 0 0 0 0 0 0 1.5
48 0.8892989 0.8892989 1.088224 1 0.00486775 0 0.3192438 0 0 0.9897872 0 0 0 0 0.8892989 0.1713193 -0.1666667 0 0 0 1 0 0 1.5
49 0.8819985 0.8834637 1.029738 1 0.003456538 0 0.3255907 0 0 0.982695 0 0.001465201 0 0 0.8834637 0.2666208 0 0 0 0 0 0 0 1.5
50 0.8874799 0.8896698 1.038566 1 0.003578266 0 0.3318183 0 0 0.979257 0 0.002189839 0 0 0.8896698 0.2139929 0 0 0 0 0 0 0 1.5
51 0.8852527 0.8867179 1.058398 1 0.003809129 0 0.3270191 0 0 0.9900413 0 0.001465201 0 0 0.8867179 0.2114458 0 0 0 0 0 0 0 1.5
52 0.8824314 0.8838966 1.042715 1 0.003547326 0 0.332053 0 0 0.9893617 0 0.001465201 0 0 0.8838966 0.1941441 0 0 0 0 0 0 0 1.5
53 0.8805545 0.8820197 1.026394 1 0.002677673 0 0.3303595 0 0 0.9830925 0 0.001465201 0 0 0.8820197 0.2286122 0 0 0 0 0 0 0 1.5
54 0.8890188 0.890484 1.02862 1 0.005762803 0 0.3348928 0 0 0.9827968 0 0.001465201 0 0 0.890484 0.2849224 0 0 0 0 0 0 0 1.5
55 0.8840017 0.8854669 1.056858 1 0.004226177 0 0.3196385 0 0 0.9831704 0 0.001465201 0 0 0.8854669 0.3019197 0 0 0 0 0 0 0 1.5
56 0.8887233 0.8901885 1.031347 1 0.004410398 0 0.3063957 0 0 0.9796145 0 0.001465201 0 0 0.8901885 0.2626855 0 0 0 0 0 0 0 1.5
57 0.8865249 0.8872495 0.9979078 1 0.002587868 0 0.3191061 0 0 0.9827998 0 0.0007246377 0 0 0.8872495 0.222775 -0.1666667 0 0 0 1 0 0 1.5
58 0.8880005 0.8887252 1.038621 1 0.00405558 0 0.3039244 0 0 0.9862847 0 0.0007246377 0 0 0.8887252 0.2338413 0 0 0 0 0 0 0 1.5
59 0.8787498 0.880215 1.046411 1 0.003567562 0 0.3332418 0 0 0.9893617 0 0.001465201 0 0 0.880215 0.2295742 0 0 0 0 0 0 0 1.5
60 0.8861375 0.8868701 1.015665 1 0.004470191 0 0.3240849 0 0 0.9861731 0 0.0007326007 0 0 0.8868701 0.2475878 0 0 0 0 0 0 0 1.5
61 0.8911506 0.8918832 1.057551 1 0.005886894 0 0.3125084 0 0 0.9892846 0 0.0007326007 0 0 0.8918832 0.2403916 0 0 0 0 0 0 0 1.5
62 0.8909652 0.8909652 1.062184 1 0.004924473 0 0.3140725 0 0 0.9762551 0 0 0 0 0.8909652 0.18318 0 0 0 0 0 0 0 1.5
63 0.8860266 0.8867592 1.016422 1 0.006931847 0 0.3394453 0 0 0.9830965 0 0.0007326007 0 0 0.8867592 0.2976054 0 0 0 0 0 0 0 1.5
64 0.8866112 0.8915486 1.049612 1 0.004897361 0 0.3168155 0 0.003472222 0.9761549 0 0.001465201 0 0 0.8915486 0.2401568 0 0 0 0 0 0 0 1.5
65 0.88455 0.8859685 1.021952 1 0.00303676 0 0.3226503 0 0 0.9799606 0 0.00141844 0 0 0.8859685 0.2567715 0 0 0 0 0 0 0 1.5
66 0.8873625 0.8873625 1.038406 1 0.00396535 0 0.3281682 0 0 0.9867733 0 0 0 0 0.8873625 0.157402 0 0 0 0 0 0 0 1.5
67 0.8884608 0.8899027 1.048339 1 0.006049691 0 0.3263962 0 0 0.9897192 0 0.001441821 0 0 0.8899027 0.2349228 0 0 0 0 0 0 0 1.5
68 0.8898422 0.8912613 1.060735 1 0.006061941 0 0.323424 0 0 0.9932488 0 0.001419082 0 0 0.8912613 0.1921513 0 0 0 0 0 0 0 1.5
69 0.889846 0.8913112 1.099124 1 0.006708781 0 0.308875 0 0 0.9897872 0 0.001465201 0 0 0.8913112 0.2665055 0 0 0 0 0 0 0 1.5
70 0.8905869 0.8905869 1.054626 1 0.005275008 0 0.3234371 0 0 0.982872 0 0 0 0 0.8905869 0.1779573 0 0 0 0 0 0 0 1.5
71 0.885419 0.8868842 1.068347 1 0.005416737 0 0.3307797 0 0 0.9829732 0 0.001465201 0 0 0.8868842 0.2526701 0 0 0 0 0 0 0 1.5
72 0.8889828 0.8904643 1.014864 1 0.006575103 0 0.3119227 0 0 0.9825939 0 0.001481481 0 0 0.8904643 0.2470842 0 0 0 0 0 0 0 1.5
73 0.8771937 0.8786589 1.084864 1 0.005654565 0 0.3310138 0 0 0.9893585 0 0.001465201 0 0 0.8786589 0.1301788 0 0 0 0 0 0 0 1.5
74 0.8854865 0.8869517 1.012048 1 0.003618859 0 0.3195836 0 0 0.9762727 0 0.001465201 0 0 0.8869517 0.2261701 0 0 0 0 0 0 0 1.5
75 0.8899162 0.8913814 1.072075 1 0.00596899 0 0.3367096 0 0 0.9861982 0 0.001465201 0 0 0.8913814 0.1983312 0 0 0 0 0 0 0 1.5
76 0.8905509 0.8905509 1.033334 1 0.004874428 0 0.3306108 0 0 0.9799592 0 0 0 0 0.8905509 0.1410093 0 0 0 0 0 0 0 1.5
77 0.8808986 0.8823638 1.057162 1 0.005526739 0 0.3320873 0 0 0.9858833 0 0.001465201 0 0 0.8823638 0.2485548 0 0 0 0 0 0 0 1.5
78 0.8861822 0.8876315 1.066499 1 0.005745505 0 0.3344168 0 0 0.9894294 0 0.001449275 0 0 0.8876315 0.1991929 0 0 0 0 0 0 0 1.5
79 0.8903484 0.8918136 1.066527 1 0.005607448 0 0.3347541 0 0 0.9898953 0 0.001465201 0 0 0.8918136 0.2121492 0 0 0 0 0 0 0 1.5
80 0.8883072 0.8883072 1.011827 1 0.007360978 0 0.3181199 0 0 0.9866399 0 0 0 0 0.8883072 0.2047183 0 0 0 0 0 0 0 1.5
81 0.8896973 0.8911625 1.058535 1 0.006619293 0 0.3092643 0 0 0.9858863 0 0.001465201 0 0 0.8911625 0.2043823 0 0 0 0 0 0 0 1.5
82 0.8844947 0.8844947 1.024356 1 0.003673692 0 0.341586 0 0 0.9764245 0 0 0 0 0.8844947 0.1374098 0 0 0 0 0 0 0 1.5
83 0.8886478 0.89212 1.047429 1 0.004604296 0 0.3288093 0 0.003472222 0.9732145 0 0 0 0 0.89212 0.1963104 0 0 0 0 0 0 0 1.5
84 0.8848348 0.8848348 1.063663 1 0.006645941 0 0.3184394 0 0 0.9896398 0 0 0 0 0.8848348 0.1950418 -0.08333333 0 0 0 1 0 0 1.5
85 0.8817184 0.8831836 1.046131 1 0.004950264 0 0.3493751 0 0 0.9757727 0 0.001465201 0 0 0.8831836 0.2628242 0 0 0 0 0 0 0 1.5
86 0.8874039 0.8908761 1.037982 1 0.005613166 0 0.3266224 0 0.003472222 0.9767026 0 0 0 0 0.8908761 0.1382034 0 0 0 0 0 0 0 1.5
87 0.8916976 0.8916976 1.028755 1 0.004310289 0 0.3241817 0 0 0.9795387 0 0 0 0 0.8916976 0.2188003 0 0 0 0 0 0 0 1.5
88 0.8873282 0.8887934 1.055413 1 0.005160938 0 0.3222 0 0 0.985819 0 0.001465201 0 0 0.8887934 0.2676251 0 0 0 0 0 0 0 1.5
89 0.8838031 0.8852369 1.053009 1 0.006616579 0 0.3241641 0 0 0.9829514 0 0.001433858 0 0 0.8852369 0.2749905 0 0 0 0 0 0 0 1.5
90 0.8873469 0.8873469 1.068596 1 0.00542461 0 0.3259302 0 0 0.98601 0 0 0 0 0.8873469 0.1838924 0 0 0 0 0 0 0 1.5
91 0.8860714 0.8875366 1.074491 1 0.006116138 0 0.338566 0 0 0.9823305 0 0.001465201 0 0 0.8875366 0.2310706 0 0 0 0 0 0 0 1.5
92 0.8856271 0.8870923 1.054965 1 0.004069856 0 0.3214819 0 0 0.980023 0 0.001465201 0 0 0.8870923 0.1988529 0 0 0 0 0 0 0 1.5
93 0.8896088 0.893081 1.036328 1 0.005861528 0 0.3153507 0 0.003472222 0.9760693 0 0 0 0 0.893081 0.1612885 0 0 0 0 0 0 0 1.5
94 0.8870912 0.8885564 1.009195 1 0.002601459 0 0.3414058 0 0 0.9825872 0 0.001465201 0 0 0.8885564 0.2410037 0 0 0 0 0 0 0 1.5
95 0.8907569 0.8907569 1.053213 1 0.004587784 0 0.3239811 0 0 0.9831618 0 0 0 0 0.8907569 0.2157634 0 0 0 0 0 0 0 1.5
96 0.882564 0.8840292 1.039163 1 0.004785526 0 0.3253633 0 0 0.9827448 0 0.001465201 0 0 0.8840292 0.2514601 0 0 0 0 0 0 0 1.5
97 0.8865948 0.887304 1.057422 1 0.004992226 0 0.3246168 0 0 0.9796763 0 0.0007092199 0 0 0.887304 0.2223162 -0.1666667 0 0 0 1 0 0 1.5
98 0.8878019 0.8878019 1.033071 1 0.006455604 0 0.3163091 0 0 0.9865691 0 0 0 0 0.8878019 0.1884205 0 0 0 0 0 0 0 1.5
99 0.8922147 0.8922147 1.03596 1 0.004771434 0 0.3452532 0 0 0.9764594 0 0 0 0 0.8922147 0.16284 0 0 0 0 0 0 0 1.5
100 0.8862711 0.8910696 1.04281 1 0.005797629 0 0.3358934 0 0.003333333 0.9798359 0 0.001465201 0 0 0.8910696 0.2270208 0 0 0 0 0 0 0 1.5
101 0.8905407 0.8905407 1.03054 1 0.00584124 0 0.323237 0 0 0.9795387 0 0 0 0 0.8905407 0.1820652 -0.1666667 0 0 0 1 0 0 1.5
102 0.8864892 0.8864892 1.033168 1 0.003614608 0 0.3272924 0 0 0.9760579 0 0 0 0 0.8864892 0.1801911 -0.08333333 0 0 0 1 0 0 1.5
103 0.890587 0.8920522 1.036422 1 0.005917451 0 0.3247994 0 0 0.9895745 0 0.001465201 0 0 0.8920522 0.2505439 0 0 0 0 0 0 0 1.5
104 0.8871832 0.8879158 1.038378 1 0.00445088 0 0.3290657 0 0 0.9864952 0 0.0007326007 0 0 0.8879158 0.1693234 0 0 0 0 0 0 0 1.5
105 0.8819497 0.8834149 1.044878 1 0.005469821 0 0.3136642 0 0 0.9793308 0 0.001465201 0 0 0.8834149 0.2328562 0 0 0 0 0 0 0 1.5
106 0.8902384 0.8909631 1.049767 1 0.005281213 0 0.3076201 0 0 0.9865746 0 0.0007246377 0 0 0.8909631 0.2712256 0 0 0 0 0 0 0 1.5
107 0.8831315 0.8831315 1.032139 1 0.005047584 0 0.3288609 0 0 0.9724585 0 0 0 0 0.8831315 0.165443 0 0 0 0 0 0 0 1.5
108 0.8846007 0.8860659 1.075074 1 0.006244775 0 0.3452129 0 0 0.9858863 0 0.001465201 0 0 0.8860659 0.224158 0 0 0 0 0 0 0 1.5
109 0.8832545 0.8847197 1.05666 1 0.003309562 0 0.3224816 0 0 0.9834244 0 0.001465201 0 0 0.8847197 0.1816402 0 0 0 0 0 0 0 1.5
110 0.8876224 0.8890876 1.05559 1 0.007329186 0 0.3280432 0 0 0.9822597 0 0.001465201 0 0 0.8890876 0.2309293 0 0 0 0 0 0 0 1.5
111 0.8863998 0.887865 1.08263 1 0.005475324 0 0.3366311 0 0 0.9758124 0 0.001465201 0 0 0.887865 0.2497345 0 0 0 0 0 0 0 1.5
112 0.8857694 0.8857694 1.043644 1 0.005138288 0 0.3241183 0 0 0.9860937 0 0 0 0 0.8857694 0.1573638 -0.08333333 0 0 0 1 0 0 1.5
113 0.8914647 0.8914647 1.048469 1 0.003607806 0 0.3074889 0 0 0.986315 0 0 0 0 0.8914647 0.2160973 -0.1666667 0 0 0 1 0 0 1.5
114 0.8859876 0.8874528 1.066398 1 0.004878607 0 0.3112898 0 0 0.9893585 0 0.001465201 0 0 0.8874528 0.230548 0 0 0 0 0 0 0 1.5
115 0.8900359 0.8900359 1.060426 1 0.005600072 0 0.3193995 0 0 0.9798132 0 0 0 0 0.8900359 0.1628528 0 0 0 0 0 0 0 1.5
116 0.8924662 0.8924662 1.044302 1 0.005084236 0 0.3356785 0 0 0.9800172 0 0 0 0 0.8924662 0.2363027 0 0 0 0 0 0 0 1.5
117 0.8892915 0.8892915 1.01474 1 0.004368232 0 0.3245784 0 0 0.9795387 0 0 0 0 0.8892915 0.1626897 -0.1666667 0 0 0 1 0 0 1.5
118 0.8902567 0.8902567 1.033467 1 0.005705984 0 0.3157859 0 0 0.9795849 0 0 0 0 0.8902567 0.1585928 -0.1666667 0 0 0 1 0 0 1.5
119 0.8905522 0.8905522 1.020688 1 0.004674847 0 0.3227594 0 0 0.9793901 0 0 0 0 0.8905522 0.187945 0 0 0 0 0 0 0 1.5
120 0.8902849 0.8902849 1.059238 1 0.006072796 0 0.3299254 0 0 0.9831618 0 0 0 0 0.8902849 0.2156166 0 0 0 0 0 0 0 1.5
121 0.8868854 0.88761 1.026668 1 0.007057734 0 0.3106485 0 0 0.9829817 0 0.0007246377 0 0 0.88761 0.2591712 0 0 0 0 0 0 0 1.5
122 0.889571 0.889571 1.010034 1 0.003457004 0 0.3345818 0 0 0.9794635 0 0 0 0 0.889571 0.231925 -0.1666667 0 0 0 1 0 0 1.5
123 0.8881438 0.889609 1.047691 1 0.005294208 0 0.3235577 0 0 0.9861982 0 0.001465201 0 0 0.889609 0.2392455 0 0 0 0 0 0 0 1.5
124 0.888567 0.8892916 1.030838 1 0.004530801 0 0.3032804 0 0 0.9896861 0 0.0007246377 0 0 0.8892916 0.2128229 0 0 0 0 0 0 0 1.5
125 0.8918434 0.8918434 1.022197 1 0.003753444 0 0.3197557 0 0 0.9801619 0 0 0 0 0.8918434 0.2152429 0 0 0 0 0 0 0 1.5
126 0.8893227 0.8893227 1.042241 1 0.005633235 0 0.3320616 0 0 0.9832272 0 0 0 0 0.8893227 0.1602078 0 0 0 0 0 0 0 1.5
127 0.8858918 0.8858918 1.026253 1 0.003313613 0 0.336806 0 0 0.979307 0 0 0 0 0.8858918 0.1690766 0 0 0 0 0 0 0 1.5
128 0.888746 0.8894867 1.050732 1 0.007686102 0 0.3278664 0 0 0.9864952 0 0.0007407407 0 0 0.8894867 0.1845275 0 0 0 0 0 0 0 1.5
129 0.886881 0.8883462 1.027069 1 0.003990108 0 0.3391804 0 0 0.9865534 0 0.001465201 0 0 0.8883462 0.2140597 0 0 0 0 0 0 0 1.5
130 0.8858258 0.887291 1.03775 1 0.005528859 0 0.3120334 0 0 0.9865691 0 0.001465201 0 0 0.887291 0.2141358 0 0 0 0 0 0 0 1.5
131 0.8920351 0.8920351 1.042865 1 0.006413701 0 0.3078309 0 0 0.9794706 0 0 0 0 0.8920351 0.1844577 0 0 0 0 0 0 0 1.5
132 0.8912543 0.8912543 1.027823 1 0.004136198 0 0.3342895 0 0 0.9836286 0 0 0 0 0.8912543 0.136973 0 0 0 0 0 0 0 1.5
133 0.8913301 0.8913301 1.019788 1 0.00566856 0 0.3089954 0 0 0.9796896 0 0 0 0 0.8913301 0.2184534 0 0 0 0 0 0 0 1.5
134 0.8887917 0.8895243 1.01926 1 0.004714369 0 0.3214965 0 0 0.9861982 0 0.0007326007 0 0 0.8895243 0.1898148 0 0 0 0 0 0 0 1.5
135 0.8892052 0.8906545 1.041166 1 0.004294041 0 0.334945 0 0 0.9795939 0 0.001449275 0 0 0.8906545 0.1952989 0 0 0 0 0 0 0 1.5
136 0.8892134 0.8892134 1.058622 1 0.005613616 0 0.3248852 0 0 0.9864181 0 0 0 0 0.8892134 0.1590506 0 0 0 0 0 0 0 1.5
137 0.8856971 0.889763 1.057245 1 0.006036538 0 0.3606745 0 0.003333333 0.9794807 0 0.0007326007 0 0 0.889763 0.2139523 0 0 0 0 0 0 0 1.5
138 0.8911743 0.8911743 1.013562 1 0.004199924 0 0.3154451 0 0 0.9832734 0 0 0 0 0.8911743 0.2080178 0 0 0 0 0 0 0 1.5
139 0.8873137 0.8887789 1.047221 1 0.005250865 0 0.3521471 0 0 0.9829953 0 0.001465201 0 0 0.8887789 0.2809996 0 0 0 0 0 0 0 1.5
140 0.8932349 0.8932349 1.023557 1 0.003251599 0 0.3308174 0 0 0.9800172 0 0 0 0 0.8932349 0.1959029 0 0 0 0 0 0 0 1.5
141 0.8843385 0.8843385 1.03164 1 0.004507682 0 0.3105711 0 0 0.9795477 0 0 0 0 0.8843385 0.1758258 -0.08333333 0 0 0 1 0 0 1.5
142 0.8880069 0.8880069 1.040841 1 0.0044914 0 0.3176551 0 0 0.9895627 0 0 0 0 0.8880069 0.1583936 0 0 0 0 0 0 0 1.5
143 0.8904289 0.8904289 1.020303 1 0.003154439 0 0.3149279 0 0 0.9830194 0 0 0 0 0.8904289 0.2162516 -0.1666667 0 0 0 1 0 0 1.5
144 0.8812225 0.8812225 1.029867 1 0.003814943 0 0.3196023 0 0 0.9829818 0 0 0 0 0.8812225 0.1244086 0 0 0 0 0 0 0 1.5
145 0.8925326 0.8925326 1.021902 1 0.003194917 0 0.319187 0 0 0.9834979 0 0 0 0 0.8925326 0.1935898 -0.1666667 0 0 0 1 0 0 1.5
146 0.8915467 0.8915467 1.050012 1 0.004799463 0 0.3059276 0 0 0.9794706 0 0 0 0 0.8915467 0.1836268 0 0 0 0 0 0 0 1.5
147 0.889428 0.8901153 1.012199 1 0.003173199 0 0.3348978 0 0 0.9797736 0 0.0006872852 0 0 0.8901153 0.2141612 0 0 0 0 0 0 0 1.5
148 0.8903639 0.8903639 1.01194 1 0.004466286 0 0.3221306 0 0 0.9798044 0 0 0 0 0.8903639 0.158078 0 0 0 0 0 0 0 1.5
149 0.8828248 0.8842741 1.04279 1 0.004188224 0 0.3358109 0 0 0.9862242 0 0.001449275 0 0 0.8842741 0.2345743 0 0 0 0 0 0 0 1.5
150 0.8818606 0.8867821 1.044851 1 0.004679314 0 0.342317 0 0.003472222 0.9794357 0 0.001449275 0 0 0.8867821 0.1647792 0 0 0 0 0 0 0 1.5
151 0.8914954 0.8914954 1.022255 1 0.004249438 0 0.3203916 0 0 0.979307 0 0 0 0 0.8914954 0.1829239 0 0 0 0 0 0 0 1.5
152 0.8901768 0.8901768 1.036548 1 0.004457885 0 0.3303453 0 0 0.9800825 0 0 0 0 0.8901768 0.1404977 0 0 0 0 0 0 0 1.5
153 0.886048 0.8895202 1.034275 1 0.006914358 0 0.3248878 0 0.003472222 0.9762697 0 0 0 0 0.8895202 0.2008499 0 0 0 0 0 0 0 1.5
154 0.8903335 0.8903335 1.049363 1 0.005527407 0 0.3334357 0 0 0.9797052 0 0 0 0 0.8903335 0.213713 0 0 0 0 0 0 0 1.5
155 0.8888373 0.8903025 1.035099 1 0.004718718 0 0.3385506 0 0 0.9798783 0 0.001465201 0 0 0.8903025 0.1841966 0 0 0 0 0 0 0 1.5
156 0.8828367 0.8828367 1.01713 1 0.004929776 0 0.320212 0 0 0.9859513 0 0 0 0 0.8828367 0.1771604 -0.25 0 0 0 2 0 0 1.5
157 0.8884506 0.8899158 1.059788 1 0.00434399 0 0.3239276 0 0 0.9824791 0 0.001465201 0 0 0.8899158 0.2041492 0 0 0 0 0 0 0 1.5
158 0.8851798 0.8851798 1.012259 1 0.00526987 0 0.3355471 0 0 0.9829302 0 0 0 0 0.8851798 0.1857513 0 0 0 0 0 0 0 1.5
159 0.8912462 0.8912462 1.039827 1 0.004493396 0 0.3010304 0 0 0.9830965 0 0 0 0 0.8912462 0.2467402 -0.1666667 0 0 0 1 0 0 1.5
160 0.8930152 0.8930152 1.006434 1 0.003312626 0 0.3328361 0 0 0.9767492 0 0 0 0 0.8930152 0.1965315 0 0 0 0 0 0 0 1.5
161 0.891032 0.891032 1.030402 1 0.003590012 0 0.3437591 0 0 0.9800825 0 0 0 0 0.891032 0.1807472 0 0 0 0 0 0 0 1.5
162 0.8928591 0.8928591 1.004345 1 0.004519399 0 0.3179103 0 0 0.9766158 0 0 0 0 0.8928591 0.2184955 0 0 0 0 0 0 0 1.5
163 0.8909919 0.8909919 1.02465 1 0.004567412 0 0.3314757 0 0 0.9832081 0 0 0 0 0.8909919 0.1776442 -0.1666667 0 0 0 1 0 0 1.5
164 0.8891762 0.8891762 1.048841 1 0.004918193 0 0.3200357 0 0 0.9867733 0 0 0 0 0.8891762 0.1379462 0 0 0 0 0 0 0 1.5
165 0.8864 0.8878652 1.021897 1 0.004308392 0 0.3223663 0 0 0.9865414 0 0.001465201 0 0 0.8878652 0.2317279 0 0 0 0 0 0 0 1.5
166 0.8882794 0.8897446 0.9965372 1 0.005093014 0 0.3120117 0 0 0.9897443 0 0.001465201 0 0 0.8897446 0.2119128 0 0 0 0 0 0 0 1.5
167 0.8899143 0.8899143 1.057119 1 0.005724183 0 0.3281494 0 0 0.9831501 0 0 0 0 0.8899143 0.1781847 0 0 0 0 0 0 0 1.5
168 0.8873237 0.8873237 1.066953 1 0.004874553 0 0.3288172 0 0 0.9762053 0 0 0 0 0.8873237 0.2100839 -0.05555556 0 0 0 1 0 0 1.5
169 0.8889841 0.8904493 1.01048 1 0.002589506 0 0.3235882 0 0 0.9830692 0 0.001465201 0 0 0.8904493 0.2019272 0 0 0 0 0 0 0 1.5
170 0.8856937 0.8871589 1.031844 1 0.004971657 0 0.3266862 0 0 0.9868966 0 0.001465201 0 0 0.8871589 0.1909444 0 0 0 0 0 0 0 1.5
171 0.8911768 0.8911768 1.041372 1 0.004590356 0 0.3110865 0 0 0.9864181 0 0 0 0 0.8911768 0.1584827 0 0 0 0 0 0 0 1.5
172 0.8867536 0.8867536 1.023334 1 0.00520169 0 0.3451225 0 0 0.9797273 0 0 0 0 0.8867536 0.1860555 0 0 0 0 0 0 0 1.5
173 0.8918776 0.8918776 1.020225 1 0.004083479 0 0.3179436 0 0 0.9798721 0 0 0 0 0.8918776 0.1802238 0 0 0 0 0 0 0 1.5
174 0.8893042 0.8893042 1.037379 1 0.003618512 0 0.307856 0 0 0.9829491 0 0 0 0 0.8893042 0.1579141 0 0 0 0 0 0 0 1.5
175 0.8935653 0.8935653 1.017934 1 0.003758761 0 0.3243392 0 0 0.979662 0 0 0 0 0.8935653 0.1605725 -0.1666667 0 0 0 1 0 0 1.5
176 0.8912298 0.8912298 1.013913 1 0.003521176 0 0.3069025 0 0 0.9863527 0 0 0 0 0.8912298 0.1587399 -0.1666667 0 0 0 1 0 0 1.5
177 0.89156 0.89156 1.024083 1 0.002874739 0 0.3129279 0 0 0.9864763 0 0 0 0 0.89156 0.157869 0 0 0 0 0 0 0 1.5
178 0.887701 0.887701 1.000416 1 0.004777787 0 0.3060536 0 0 0.986096 0 0 0 0 0.887701 0.1802281 -0.1666667 0 0 0 1 0 0 1.5
179 0.8910642 0.8910642 1.015361 1 0.004226198 0 0.340277 0 0 0.9803607 0 0 0 0 0.8910642 0.1377987 0 0 0 0 0 0 0 1.5
180 0.89095 0.8916373 1.026169 1 0.003434778 0 0.3346229 0 0 0.9801405 0 0.0006872852 0 0 0.8916373 0.2294935 0 0 0 0 0 0 0 1.5
181 0.8907905 0.8907905 1.031968 1 0.002089577 0 0.3175541 0 0 0.9795849 0 0 0 0 0.8907905 0.1809782 -0.1666667 0 0 0 1 0 0 1.5
182 0.8919474 0.8919474 1.007021 1 0.002527915 0 0.3239356 0 0 0.9832734 0 0 0 0 0.8919474 0.158078 0 0 0 0 0 0 0 1.5
183 0.8911345 0.8911345 1.028898 1 0.003432514 0 0.3195417 0 0 0.9796622 0 0 0 0 0.8911345 0.1606884 0 0 0 0 0 0 0 1.5
184 0.8928432 0.8928432 1.023277 1 0.00365388 0 0.3211082 0 0 0.9799518 0 0 0 0 0.8928432 0.1955834 -0.1666667 0 0 0 1 0 0 1.5
185 0.8900369 0.8900369 1.025042 1 0.002946793 0 0.3143147 0 0 0.9765505 0 0 0 0 0.8900369 0.2141879 -0.1666667 0 0 0 1 0 0 1.5
186 0.8935123 0.8935123 1.023255 1 0.004163575 0 0.3285232 0 0 0.9797273 0 0 0 0 0.8935123 0.1603153 0 0 0 0 0 0 0 1.5
187 0.8924796 0.8924796 1.000382 1 0.00399717 0 0.323371 0 0 0.9835633 0 0 0 0 0.8924796 0.1933326 0 0 0 0 0 0 0 1.5
188 0.8905863 0.8905863 1.051779 1 0.003378876 0 0.3207297 0 0 0.9797262 0 0 0 0 0.8905863 0.1866961 -0.1666667 0 0 0 1 0 0 1.5
189 0.8894674 0.8894674 1.030009 1 0.003652996 0 0.3198637 0 0 0.9734836 0 0 0 0 0.8894674 0.1872513 0 0 0 0 0 0 0 1.5
190 0.8930152 0.8930152 1.014847 1 0.003331866 0 0.3343441 0 0 0.9764594 0 0 0 0 0.8930152 0.1612769 0 0 0 0 0 0 0 1.5
191 0.8931158 0.8931158 1.011422 1 0.005737674 0 0.3191621 0 0 0.9766041 0 0 0 0 0.8931158 0.1812472 -0.1666667 0 0 0 1 0 0 1.5
192 0.8914173 0.8914173 1.039436 1 0.003766045 0 0.3040934 0 0 0.9794053 0 0 0 0 0.8914173 0.1836915 -0.1666667 0 0 0 1 0 0 1.5
193 0.8860465 0.8867711 1.017343 1 0.005268647 0 0.3112669 0 0 0.986247 0 0.0007246377 0 0 0.8867711 0.2513263 0 0 0 0 0 0 0 1.5
194 0.8887062 0.8894388 1.027449 1 0.006174814 0 0.3089557 0 0 0.9896861 0 0.0007326007 0 0 0.8894388 0.2212172 0 0 0 0 0 0 0 1.5
195 0.8878767 0.8878767 1.00978 1 0.007164432 0 0.3112061 0 0 0.9831124 0 0 0 0 0.8878767 0.2058851 -0.1666667 0 0 0 1 0 0 1.5
196 0.8898847 0.8898847 1.002614 1 0.003875625 0 0.3170032 0 0 0.9797391 0 0 0 0 0.8898847 0.1583352 -0.1666667 0 0 0 1 0 0 1.5
197 0.8880599 0.8880599 1.025351 1 0.005468838 0 0.3119631 0 0 0.9897872 0 0 0 0 0.8880599 0.1939055 -0.1666667 0 0 0 1 0 0 1.5
198 0.8902297 0.8902297 1.046833 1 0.004231598 0 0.3236228 0 0 0.979604 0 0 0 0 0.8902297 0.1610946 0 0 0 0 0 0 0 1.5
199 0.8932691 0.8932691 1.006829 1 0.003480239 0 0.3274973 0 0 0.9800172 0 0 0 0 0.8932691 0.1961385 0 0 0 0 0 0 0 1.5
200 0.8915278 0.8915278 1.001677 1 0.004481544 0 0.3146503 0 0 0.9798721 0 0 0 0 0.8915278 0.1804163 0 0 0 0 0 0 0 1.5
201 0.8920004 0.8920004 1.009291 1 0.00349704 0 0.3294409 0 0 0.9800055 0 0 0 0 0.8920004 0.1583352 0 0 0 0 0 0 0 1.5
202 0.89156 0.89156 1.035756 1 0.003109716 0 0.3129279 0 0 0.9864763 0 0 0 0 0.89156 0.157869 0 0 0 0 0 0 0 1.5
203 0.8929102 0.8929102 1.008941 1 0.002987485 0 0.3215878 0 0 0.976326 0 0 0 0 0.8929102 0.1824611 0 0 0 0 0 0 0 1.5
204 0.8892809 0.8907461 1.02818 1 0.00283813 0 0.325158 0 0 0.9795231 0 0.001465201 0 0 0.8907461 0.2039208 0 0 0 0 0 0 0 1.5
205 0.8880428 0.889508 1.020088 1 0.003389043 0 0.3221962 0 0 0.98614 0 0.001465201 0 0 0.889508 0.2347881 0 0 0 0 0 0 0 1.5
206 0.8920614 0.8920614 1.042888 1 0.004956598 0 0.3269686 0 0 0.9766158 0 0 0 0 0.8920614 0.2185415 0 0 0 0 0 0 0 1.5
207 0.8907639 0.8922291 0.9780984 1 0.00540778 0 0.3285504 0 0 0.9829953 0 0.001465201 0 0 0.8922291 0.2143591 0 0 0 0 0 0 0 1.5
208 0.8906216 0.8913623 1.033513 1 0.005104778 0 0.3267816 0 0 0.9795134 0 0.0007407407 0 0 0.8913623 0.226149 0 0 0 0 0 0 0 1.5
209 0.8886273 0.8886273 0.9920822 1 0.004444481 0 0.3041623 0 0 0.9830167 0 0 0 0 0.8886273 0.1765186 0 0 0 0 0 0 0 1.5
210 0.8911743 0.8911743 1.004808 1 0.004343144 0 0.3240103 0 0 0.9829302 0 0 0 0 0.8911743 0.1801307 0 0 0 0 0 0 0 1.5
211 0.889143 0.8906082 1.019097 1 0.003793184 0 0.3171889 0 0 0.982726 0 0.001465201 0 0 0.8906082 0.2050926 0 0 0 0 0 0 0 1.5
212 0.8912064 0.8912064 1.031521 1 0.003231335 0 0.3317622 0 0 0.9729903 0 0 0 0 0.8912064 0.161141 0 0 0 0 0 0 0 1.5
213 0.888403 0.888403 1.027809 1 0.002381294 0 0.3022725 0 0 0.9832412 0 0 0 0 0.888403 0.2123634 -0.1666667 0 0 0 1 0 0 1.5
214 0.8906733 0.8906733 1.006207 1 0.003443526 0 0.32095 0 0 0.9767492 0 0 0 0 0.8906733 0.1957338 0 0 0 0 0 0 0 1.5
215 0.8906976 0.8906976 1.047715 1 0.003699717 0 0.3156484 0 0 0.9831501 0 0 0 0 0.8906976 0.1587399 0 0 0 0 0 0 0 1.5
216 0.8915244 0.8915244 0.9962259 1 0.003906456 0 0.3255592 0 0 0.9835633 0 0 0 0 0.8915244 0.1927922 0 0 0 0 0 0 0 1.5
217 0.8894973 0.8894973 1.028018 1 0.003461258 0 0.3059955 0 0 0.9829419 0 0 0 0 0.8894973 0.1581262 -0.1666667 0 0 0 1 0 0 1.5
218 0.8924796 0.8924796 1.004365 1 0.002713431 0 0.323371 0 0 0.9835633 0 0 0 0 0.8924796 0.1933326 0 0 0 0 0 0 0 1.5
219 0.890882 0.890882 1.010224 1 0.003067382 0 0.3286845 0 0 0.9833968 0 0 0 0 0.890882 0.1916685 0 0 0 0 0 0 0 1.5
220 0.8914729 0.8914729 1.026552 1 0.00419036 0 0.3064204 0 0 0.9863527 0 0 0 0 0.8914729 0.1581713 -0.1666667 0 0 0 1 0 0 1.5
221 0.8899245 0.8899245 1.042532 1 0.004384214 0 0.2974686 0 0 0.9863527 0 0 0 0 0.8899245 0.2086797 -0.1666667 0 0 0 1 0 0 1.5
222 0.8900956 0.8900956 1.037827 1 0.003618 0 0.3076189 0 0 0.9796779 0 0 0 0 0.8900956 0.1808857 0 0 0 0 0 0 0 1.5
223 0.8909954 0.8909954 1.027497 1 0.004724107 0 0.3211613 0 0 0.976326 0 0 0 0 0.8909954 0.1830297 0 0 0 0 0 0 0 1.5
224 0.8897761 0.8897761 1.035196 1 0.003010357 0 0.3083686 0 0 0.983143 0 0 0 0 0.8897761 0.1795116 0 0 0 0 0 0 0 1.5
225 0.8919474 0.8919474 1.015473 1 0.004238027 0 0.3239356 0 0 0.9832734 0 0 0 0 0.8919474 0.158078 0 0 0 0 0 0 0 1.5
226 0.8888615 0.8888615 1.022741 1 0.003690999 0 0.3141465 0 0 0.9730074 0 0 0 0 0.8888615 0.2319849 -0.1666667 0 0 0 1 0 0 1.5
227 0.8922094 0.8922094 1.002831 1 0.004266852 0 0.3132227 0 0 0.9831618 0 0 0 0 0.8922094 0.1959746 0 0 0 0 0 0 0 1.5
228 0.8939711 0.8939711 0.9917849 1 0.00477643 0 0.3267615 0 0 0.9797273 0 0 0 0 0.8939711 0.1604879 0 0 0 0 0 0 0 1.5
229 0.8879448 0.8879448 1.000904 1 0.004368332 0 0.3118075 0 0 0.9826153 0 0 0 0 0.8879448 0.1819645 0 0 0 0 0 0 0 1.5
230 0.8923495 0.8923495 1.021414 1 0.003064214 0 0.3170542 0 0 0.9829302 0 0 0 0 0.8923495 0.1606749 0 0 0 0 0 0 0 1.5
231 0.8915974 0.8915974 1.004652 1 0.003501131 0 0.3265886 0 0 0.9800172 0 0 0 0 0.8915974 0.1961385 0 0 0 0 0 0 0 1.5
232 0.8929102 0.8929102 0.9948662 1 0.003893456 0 0.3215878 0 0 0.976326 0 0 0 0 0.8929102 0.1824611 0 0 0 0 0 0 0 1.5
233 0.8916886 0.8916886 1.026781 1 0.00315922 0 0.3051408 0 0 0.9863527 0 0 0 0 0.8916886 0.1589125 -0.1666667 0 0 0 1 0 0 1.5
234 0.8921906 0.8921906 0.9935295 1 0.003786812 0 0.3219454 0 0 0.9835633 0 0 0 0 0.8921906 0.1927641 0 0 0 0 0 0 0 1.5
235 0.8927201 0.8927201 1.016764 1 0.003695814 0 0.3163779 0 0 0.9765505 0 0 0 0 0.8927201 0.2185415 -0.1666667 0 0 0 1 0 0 1.5
236 0.8920193 0.8920193 1.033823 1 0.003052437 0 0.3110288 0 0 0.9828066 0 0 0 0 0.8920193 0.1615457 -0.1666667 0 0 0 1 0 0 1.5
237 0.8900499 0.8907906 1.007194 1 0.003853 0 0.3452521 0 0 0.9829953 0 0.0007407407 0 0 0.8907906 0.2237956 0 0 0 0 0 0 0 1.5
238 0.8951891 0.8951891 1.010474 1 0.004015611 0 0.3200385 0 0 0.9797273 0 0 0 0 0.8951891 0.2173854 0 0 0 0 0 0 0 1.5
239 0.8864764 0.8864764 0.9955326 1 0.00431528 0 0.3116662 0 0 0.9860284 0 0 0 0 0.8864764 0.1586508 -0.1666667 0 0 0 1 0 0 1.5
240 0.8901612 0.8901612 1.037618 1 0.003504974 0 0.3189622 0 0 0.9729871 0 0 0 0 0.8901612 0.1826839 0 0 0 0 0 0 0 1.5
241 0.8893068 0.8907883 1.010818 1 0.004028208 0 0.3152675 0 0 0.9861982 0 0.001481481 0 0 0.8907883 0.2247191 0 0 0 0 0 0 0 1.5
242 0.8920004 0.8920004 1.01 1 0.004931919 0 0.3197516 0 0 0.9832081 0 0 0 0 0.8920004 0.1583352 -0.1666667 0 0 0 1 0 0 1.5
243 0.8845252 0.8852659 0.9899872 1 0.004012661 0 0.3211279 0 0 0.9794733 0 0.0007407407 0 0 0.8852659 0.2130005 0 0 0 0 0 0 0 1.5
244 0.8888101 0.8895347 0.9960023 1 0.005142835 0 0.3036962 0 0 0.9862847 0 0.0007246377 0 0 0.8895347 0.2341037 0 0 0 0 0 0 0 1.5
245 0.8927201 0.8927201 1.027548 1 0.004132543 0 0.3196216 0 0 0.9867733 0 0 0 0 0.8927201 0.1942975 0 0 0 0 0 0 0 1.5
246 0.8879366 0.8886692 0.9994308 1 0.005792258 0 0.3157932 0 0 0.9795939 0 0.0007326007 0 0 0.8886692 0.2117514 0 0 0 0 0 0 0 1.5
247 0.8935123 0.8935123 0.9885527 1 0.004887143 0 0.3285232 0 0 0.9797273 0 0 0 0 0.8935123 0.1603153 0 0 0 0 0 0 0 1.5
248 0.8902648 0.8909894 0.9924425 1 0.004943289 0 0.3201622 0 0 0.9865414 0 0.0007246377 0 0 0.8909894 0.2116091 0 0 0 0 0 0 0 1.5
249 0.8935123 0.8935123 1.002109 1 0.004799704 0 0.3285232 0 0 0.9797273 0 0 0 0 0.8935123 0.1603153 0 0 0 0 0 0 0 1.5
250 0.89281 0.89281 1.012791 1 0.003688019 0 0.3256218 0 0 0.973058 0 0 0 0 0.89281 0.1843102 -0.1666667 0 0 0 1 0 0 1.5
251 0.8874049 0.8874049 0.9849979 1 0.004288057 0 0.3092117 0 0 0.9864512 0 0 0 0 0.8874049 0.2157941 0 0 0 0 0 0 0 1.5
252 0.8878962 0.8893614 1.003711 1 0.004357024 0 0.3101703 0 0 0.9896861 0 0.001465201 0 0 0.8893614 0.2125265 0 0 0 0 0 0 0 1.5
253 0.8916356 0.8916356 0.9913183 1 0.003609484 0 0.3093248 0 0 0.9864181 0 0 0 0 0.8916356 0.1586553 0 0 0 0 0 0 0 1.5
254 0.8899322 0.8899322 1.04344 1 0.003797943 0 0.3268904 0 0 0.9831501 0 0 0 0 0.8899322 0.1774803 0 0 0 0 0 0 0 1.5
255 0.8933221 0.8933221 1.004182 1 0.00443161 0 0.3248213 0 0 0.979662 0 0 0 0 0.8933221 0.161141 -0.1666667 0 0 0 1 0 0 1.5
256 0.8927201 0.8927201 1.022698 1 0.005781704 0 0.3178859 0 0 0.9762606 0 0 0 0 0.8927201 0.1832869 -0.1666667 0 0 0 1 0 0 1.5
257 0.8906446 0.8906446 1.031797 1 0.00268964 0 0.3101431 0 0 0.9864181 0 0 0 0 0.8906446 0.1584827 0 0 0 0 0 0 0 1.5
258 0.8929632 0.8929632 1.002197 1 0.00367157 0 0.3270932 0 0 0.973058 0 0 0 0 0.8929632 0.1827183 0 0 0 0 0 0 0 1.5
259 0.8895367 0.8902775 1.02045 1 0.005376293 0 0.3146415 0 0 0.9827968 0 0.0007407407 0 0 0.8902775 0.2264236 0 0 0 0 0 0 0 1.5
260 0.8914949 0.8914949 0.9979006 1 0.005224339 0 0.3143918 0 0 0.986411 0 0 0 0 0.8914949 0.1788447 -0.1666667 0 0 0 1 0 0 1.5
261 0.8933221 0.8933221 0.9949836 1 0.004264756 0 0.3248213 0 0 0.979662 0 0 0 0 0.8933221 0.161141 -0.1666667 0 0 0 1 0 0 1.5
262 0.8900646 0.8907518 1.02323 1 0.003589091 0 0.3208597 0 0 0.9830535 0 0.0006872852 0 0 0.8907518 0.1942654 0 0 0 0 0 0 0 1.5
263 0.8880647 0.8887894 1.002505 1 0.005915815 0 0.3171437 0 0 0.9761249 0 0.0007246377 0 0 0.8887894 0.2362612 0 0 0 0 0 0 0 1.5
264 0.8927758 0.8927758 1.001132 1 0.004460656 0 0.3299022 0 0 0.9800055 0 0 0 0 0.8927758 0.1577666 0 0 0 0 0 0 0 1.5
265 0.886304 0.8870366 1.0322 1 0.004201116 0 0.3278051 0 0 0.9829953 0 0.0007326007 0 0 0.8870366 0.2178926 -0.1666667 0 0 0 1 0 0 1.5
266 0.889666 0.889666 1.026854 1 0.003729785 0 0.3197451 0 0 0.9832201 0 0 0 0 0.889666 0.140152 -0.1666667 0 0 0 1 0 0 1.5
267 0.8928206 0.8928206 1.021582 1 0.004352392 0 0.3414203 0 0 0.9764594 0 0 0 0 0.8928206 0.1785678 0 0 0 0 0 0 0 1.5
268 0.888052 0.8895172 1.008638 1 0.004335571 0 0.3300622 0 0 0.9830692 0 0.001465201 0 0 0.8895172 0.2208144 0 0 0 0 0 0 0 1.5
269 0.8920004 0.8920004 1.01125 1 0.003846599 0 0.3197516 0 0 0.9832081 0 0 0 0 0.8920004 0.1583352 -0.1666667 0 0 0 1 0 0 1.5
270 0.8910016 0.8910016 1.029081 1 0.004061913 0 0.314202 0 0 0.9794706 0 0 0 0 0.8910016 0.183123 0 0 0 0 0 0 0 1.5
271 0.8878292 0.8892944 1.027112 1 0.004494353 0 0.3077497 0 0 0.9897443 0 0.001465201 0 0 0.8892944 0.2119687 0 0 0 0 0 0 0 1.5
272 0.8881393 0.8896045 1.026108 1 0.00363888 0 0.3096882 0 0 0.9896861 0 0.001465201 0 0 0.8896045 0.2119579 0 0 0 0 0 0 0 1.5
273 0.891086 0.891086 1.029308 1 0.002792996 0 0.314271 0 0 0.976326 0 0 0 0 0.891086 0.1833142 0 0 0 0 0 0 0 1.5
274 0.8914866 0.8914866 1.022812 1 0.005436043 0 0.3102227 0 0 0.9864763 0 0 0 0 0.8914866 0.1580416 0 0 0 0 0 0 0 1.5
275 0.8831477 0.8846292 1.021984 1 0.005503267 0 0.3116578 0 0 0.9861211 0 0.001481481 0 0 0.8846292 0.2216 0 0 0 0 0 0 0 1.5
276 0.8921063 0.8921063 1.036029 1 0.003457192 0 0.3175363 0 0 0.9829302 0 0 0 0 0.8921063 0.1612434 0 0 0 0 0 0 0 1.5
277 0.8932691 0.8932691 1.030041 1 0.005184582 0 0.3290053 0 0 0.9797273 0 0 0 0 0.8932691 0.1608838 0 0 0 0 0 0 0 1.5
278 0.8924454 0.8924454 1.020178 1 0.005085167 0 0.3266911 0 0 0.9835633 0 0 0 0 0.8924454 0.1930971 0 0 0 0 0 0 0 1.5
279 0.8925404 0.8925404 1.024433 1 0.003389672 0 0.3208393 0 0 0.979662 0 0 0 0 0.8925404 0.1597603 -0.1666667 0 0 0 1 0 0 1.5
280 0.8805187 0.8882707 1.027381 1 0.005351045 0 0.3327451 0 0.007751938 0.9745928 0 0 0 0 0.8882707 0.1952403 0 0 0 0 0 0 0 1.5
281 0.8907132 0.8907132 1.010602 1 0.003691913 0 0.3254186 0 0 0.9800172 0 0 0 0 0.8907132 0.215176 0 0 0 0 0 0 0 1.5
282 0.8906552 0.8906552 1.010221 1 0.004005923 0 0.317009 0 0 0.9864181 0 0 0 0 0.8906552 0.1582753 0 0 0 0 0 0 0 1.5
283 0.889143 0.8906082 1.022461 1 0.003839127 0 0.3171889 0 0 0.982726 0 0.001465201 0 0 0.8906082 0.2050926 0 0 0 0 0 0 0 1.5
284 0.8926494 0.8926494 1.007056 1 0.004699375 0 0.3216917 0 0 0.9832734 0 0 0 0 0.8926494 0.157682 0 0 0 0 0 0 0 1.5
285 0.8868838 0.888349 1.028365 1 0.003475393 0 0.3081149 0 0 0.9795231 0 0.001465201 0 0 0.888349 0.254011 0 0 0 0 0 0 0 1.5
286 0.891515 0.891515 1.01665 1 0.003563509 0 0.3238682 0 0 0.9798721 0 0 0 0 0.891515 0.1799125 0 0 0 0 0 0 0 1.5
287 0.8900956 0.8900956 1.030238 1 0.002892173 0 0.2990237 0 0 0.9829514 0 0 0 0 0.8900956 0.1808857 -0.1666667 0 0 0 1 0 0 1.5
288 0.8829885 0.8837292 1.022808 1 0.004154527 0 0.3280276 0 0 0.979671 0 0.0007407407 0 0 0.8837292 0.2041558 -0.1388889 0 0 0 2 0 0 1.5
289 0.8917604 0.8925011 1.011283 1 0.005776636 0 0.3312842 0 0 0.9829953 0 0.0007407407 0 0 0.8925011 0.2040907 0 0 0 0 0 0 0 1.5
290 0.8898956 0.8906364 1.024779 1 0.004572888 0 0.322059 0 0 0.9861982 0 0.0007407407 0 0 0.8906364 0.2048463 0 0 0 0 0 0 0 1.5
291 0.8939711 0.8939711 1.003822 1 0.004912529 0 0.3267615 0 0 0.9797273 0 0 0 0 0.8939711 0.1604879 0 0 0 0 0 0 0 1.5
292 0.8895259 0.8895259 0.9707589 1 0.003413595 0 0.3084915 0 0 0.9762668 0 0 0 0 0.8895259 0.1799125 -0.1666667 0 0 0 1 0 0 1.5
293 0.8910278 0.8910278 1.023888 1 0.004421764 0 0.3119844 0 0 0.9864763 0 0 0 0 0.8910278 0.157869 0 0 0 0 0 0 0 1.5
294 0.888925 0.8903902 0.999037 1 0.003843803 0 0.3196231 0 0 0.9795231 0 0.001465201 0 0 0.8903902 0.2043148 0 0 0 0 0 0 0 1.5
295 0.8912916 0.8912916 0.9929036 1 0.003981358 0 0.3246765 0 0 0.9733479 0 0 0 0 0.8912916 0.2179729 0 0 0 0 0 0 0 1.5
296 0.8893525 0.8900851 0.981832 1 0.005725446 0 0.324936 0 0 0.9795231 0 0.0007326007 0 0 0.8900851 0.211601 0 0 0 0 0 0 0 1.5
297 0.8884766 0.8899418 1.024177 1 0.002943777 0 0.3178701 0 0 0.9761217 0 0.001465201 0 0 0.8899418 0.2269523 0 0 0 0 0 0 0 1.5
298 0.8818087 0.8825495 1.01798 1 0.003948679 0 0.3190484 0 0 0.9864181 0 0.0007407407 0 0 0.8825495 0.1361061 0 0 0 0 0 0 0 1.5
299 0.8905337 0.8905337 0.9884982 1 0.004269754 0 0.3189433 0 0 0.9798044 0 0 0 0 0.8905337 0.157682 0 0 0 0 0 0 0 1.5
300 0.888048 0.888048 1.020715 1 0.003785359 0 0.3149427 0 0 0.9828066 0 0 0 0 0.888048 0.1579304 -0.25 0 0 0 2 0 0 1.5
301 0.8916037 0.8916037 1.017217 1 0.003907881 0 0.3211374 0 0 0.982872 0 0 0 0 0.8916037 0.1609772 0 0 0 0 0 0 0 1.5
302 0.8914729 0.8914729 1.022686 1 0.004032263 0 0.3161097 0 0 0.9831501 0 0 0 0 0.8914729 0.1581713 0 0 0 0 0 0 0 1.5
303 0.8885942 0.8900594 1.017838 1 0.003936131 0 0.329931 0 0 0.9829576 0 0.001465201 0 0 0.8900594 0.2593923 0 0 0 0 0 0 0 1.5
304 0.8894791 0.8909443 0.9956867 1 0.004714613 0 0.3260406 0 0 0.986247 0 0.001465201 0 0 0.8909443 0.2369756 0 0 0 0 0 0 0 1.5
305 0.8913575 0.8913575 0.9949128 1 0.004077663 0 0.3358325 0 0 0.9802953 0 0 0 0 0.8913575 0.2130456 0 0 0 0 0 0 0 1.5
306 0.8916982 0.8916982 1.003399 1 0.003864717 0 0.325958 0 0 0.9764594 0 0 0 0 0.8916982 0.1612913 0 0 0 0 0 0 0 1.5
307 0.8923371 0.8923371 1.001055 1 0.004532156 0 0.3354794 0 0 0.9797273 0 0 0 0 0.8923371 0.1797711 0 0 0 0 0 0 0 1.5
308 0.8918883 0.8918883 1.005274 1 0.002828647 0 0.3199705 0 0 0.9797273 0 0 0 0 0.8918883 0.1604656 0 0 0 0 0 0 0 1.5
309 0.8874049 0.8874049 0.990818 1 0.006010417 0 0.3107198 0 0 0.9861614 0 0 0 0 0.8874049 0.1805395 0 0 0 0 0 0 0 1.5
310 0.8912528 0.8912528 1.022989 1 0.005330077 0 0.3289195 0 0 0.9865414 0 0 0 0 0.8912528 0.2011123 0 0 0 0 0 0 0 1.5
311 0.8921297 0.8921297 1.008992 1 0.004056328 0 0.3193766 0 0 0.9796622 0 0 0 0 0.8921297 0.1608423 0 0 0 0 0 0 0 1.5
312 0.8927213 0.8927213 1.005616 1 0.002794454 0 0.308785 0 0 0.9828066 0 0 0 0 0.8927213 0.1611498 -0.1666667 0 0 0 1 0 0 1.5
313 0.8887088 0.8887088 0.9926662 1 0.004528964 0 0.3154113 0 0 0.9895627 0 0 0 0 0.8887088 0.1579977 0 0 0 0 0 0 0 1.5
314 0.8910108 0.8910108 1.044565 1 0.004434608 0 0.3283532 0 0 0.9829302 0 0 0 0 0.8910108 0.1936495 0 0 0 0 0 0 0 1.5
315 0.8932691 0.8932691 1.02389 1 0.003023255 0 0.3274973 0 0 0.9800172 0 0 0 0 0.8932691 0.1961385 0 0 0 0 0 0 0 1.5
316 0.8907945 0.8907945 0.9882253 1 0.005093904 0 0.3188394 0 0 0.972857 0 0 0 0 0.8907945 0.1824611 0 0 0 0 0 0 0 1.5
317 0.8922742 0.8922742 1.029322 1 0.004071116 0 0.3304768 0 0 0.9762583 0 0 0 0 0.8922742 0.1606141 0 0 0 0 0 0 0 1.5
318 0.8879443 0.8894095 1.008885 1 0.003929829 0 0.3125713 0 0 0.9827292 0 0.001465201 0 0 0.8894095 0.2148913 0 0 0 0 0 0 0 1.5
319 0.8928083 0.8928083 1.018444 1 0.003023795 0 0.3152925 0 0 0.9829302 0 0 0 0 0.8928083 0.1608475 0 0 0 0 0 0 0 1.5
320 0.8910281 0.8910281 1.022221 1 0.003002098 0 0.3338208 0 0 0.9829302 0 0 0 0 0.8910281 0.1798477 0 0 0 0 0 0 0 1.5
321 0.8908305 0.8908305 1.009911 1 0.003508993 0 0.320117 0 0 0.9864763 0 0 0 0 0.8908305 0.1909029 0 0 0 0 0 0 0 1.5
322 0.889246 0.8907112 1.022989 1 0.003520044 0 0.3143833 0 0 0.9826677 0 0.001465201 0 0 0.8907112 0.2045692 0 0 0 0 0 0 0 1.5
323 0.888807 0.888807 0.9997785 1 0.003826533 0 0.3286474 0 0 0.9860166 0 0 0 0 0.888807 0.1609921 0 0 0 0 0 0 0 1.5
324 0.8862942 0.890499 1.035677 1 0.004390088 0 0.3178029 0 0.003472222 0.9796271 0 0.0007326007 0 0 0.890499 0.2251145 0 0 0 0 0 0 0 1.5
325 0.8910154 0.8910154 1.046916 1 0.004309551 0 0.3289016 0 0 0.9835633 0 0 0 0 0.8910154 0.2122199 0 0 0 0 0 0 0 1.5
326 0.8932584 0.8932584 1.0047 1 0.00288844 0 0.333862 0 0 0.9764594 0 0 0 0 0.8932584 0.1607083 0 0 0 0 0 0 0 1.5
327 0.88825 0.88825 0.9879178 1 0.005528244 0 0.317173 0 0 0.9895627 0 0 0 0 0.88825 0.1578251 0 0 0 0 0 0 0 1.5
328 0.8892471 0.8892471 0.9944546 1 0.005092955 0 0.3213029 0 0 0.9860166 0 0 0 0 0.8892471 0.159635 0 0 0 0 0 0 0 1.5
329 0.8884598 0.8884598 1.003793 1 0.003795883 0 0.325999 0 0 0.9794612 0 0 0 0 0.8884598 0.1695759 0 0 0 0 0 0 0 1.5
330 0.895012 0.895012 1.013859 1 0.004315791 0 0.3140709 0 0 0.9766185 0 0 0 0 0.895012 0.2272545 -0.1666667 0 0 0 1 0 0 1.5
331 0.8908179 0.8908179 1.033902 1 0.003509477 0 0.303669 0 0 0.9830167 0 0 0 0 0.8908179 0.18006 0 0 0 0 0 0 0 1.5
332 0.8918626 0.8918626 0.984792 1 0.005197936 0 0.3146092 0 0 0.9836798 0 0 0 0 0.8918626 0.1927994 0 0 0 0 0 0 0 1.5
333 0.8924025 0.8924025 1.024131 1 0.004178037 0 0.3225595 0 0 0.9796622 0 0 0 0 0.8924025 0.1609321 0 0 0 0 0 0 0 1.5
334 0.8920284 0.8920284 1.018255 1 0.003939259 0 0.3191857 0 0 0.9829302 0 0 0 0 0.8920284 0.1612434 0 0 0 0 0 0 0 1.5
335 0.8919306 0.8919306 1.017054 1 0.004858437 0 0.3137596 0 0 0.9798067 0 0 0 0 0.8919306 0.180481 -0.1666667 0 0 0 1 0 0 1.5
336 0.8860823 0.8868231 0.9968991 1 0.005457231 0 0.3372654 0 0 0.9865414 0 0.0007407407 0 0 0.8868231 0.2026431 -0.05555556 0 0 0 1 0 0 1.5
337 0.8893709 0.8893709 0.996616 1 0.004757395 0 0.3074743 0 0 0.9830073 0 0 0 0 0.8893709 0.1580416 0 0 0 0 0 0 0 1.5
338 0.8883041 0.8897693 0.9966756 1 0.00389733 0 0.3198023 0 0 0.9796678 0 0.001465201 0 0 0.8897693 0.2250964 0 0 0 0 0 0 0 1.5
339 0.8912385 0.8912385 1.008048 1 0.004534093 0 0.3206792 0 0 0.976326 0 0 0 0 0.8912385 0.1824611 0 0 0 0 0 0 0 1.5
340 0.8895593 0.8895593 1.009375 1 0.003173181 0 0.3218771 0 0 0.9868315 0 0 0 0 0.8895593 0.1373326 0 0 0 0 0 0 0 1.5
341 0.8910787 0.8910787 1.036088 1 0.004035997 0 0.3033969 0 0 0.9796243 0 0 0 0 0.8910787 0.2096058 -0.1666667 0 0 0 1 0 0 1.5
342 0.8918788 0.8918788 0.9918413 1 0.004902615 0 0.3088427 0 0 0.9864181 0 0 0 0 0.8918788 0.1580867 0 0 0 0 0 0 0 1.5
343 0.8898143 0.8912795 0.9954922 1 0.003316473 0 0.3326563 0 0 0.983359 0 0.001465201 0 0 0.8912795 0.255285 0 0 0 0 0 0 0 1.5
344 0.8917409 0.8917409 1.052475 1 0.003775597 0 0.3195484 0 0 0.979604 0 0 0 0 0.8917409 0.2016562 0 0 0 0 0 0 0 1.5
345 0.8909207 0.8909207 1.004521 1 0.005512016 0 0.3273952 0 0 0.9789369 0 0 0 0 0.8909207 0.2210244 0 0 0 0 0 0 0 1.5
346 0.8923495 0.8923495 0.9976818 1 0.003915934 0 0.3170542 0 0 0.9829302 0 0 0 0 0.8923495 0.1606749 0 0 0 0 0 0 0 1.5
347 0.8853554 0.8868206 0.9925721 1 0.004201731 0 0.3094438 0 0 0.9859571 0 0.001465201 0 0 0.8868206 0.2248435 0 0 0 0 0 0 0 1.5
348 0.8883966 0.8883966 1.020827 1 0.003879159 0 0.3291989 0 0 0.9860166 0 0 0 0 0.8883966 0.1800867 0 0 0 0 0 0 0 1.5
349 0.8932356 0.8932356 0.9930372 1 0.002386943 0 0.314634 0 0 0.979604 0 0 0 0 0.8932356 0.1608926 -0.1666667 0 0 0 1 0 0 1.5
350 0.8892809 0.8907461 1.010742 1 0.004030261 0 0.325158 0 0 0.9795231 0 0.001465201 0 0 0.8907461 0.2039208 0 0 0 0 0 0 0 1.5
351 0.8838676 0.8853328 1.010646 1 0.005468012 0 0.309727 0 0 0.9861761 0 0.001465201 0 0 0.8853328 0.2440315 0 0 0 0 0 0 0 1.5
352 0.8932346 0.8932346 1.013784 1 0.003808701 0 0.3184512 0 0 0.9832081 0 0 0 0 0.8932346 0.1579392 -0.1666667 0 0 0 1 0 0 1.5
353 0.88825 0.88825 0.9833752 1 0.00539001 0 0.317173 0 0 0.9895627 0 0 0 0 0.88825 0.1578251 0 0 0 0 0 0 0 1.5
354 0.8908076 0.8908076 1.030217 1 0.005995627 0 0.3249111 0 0 0.9865414 0 0 0 0 0.8908076 0.1862534 0 0 0 0 0 0 0 1.5
355 0.8843886 0.8851293 1.038543 1 0.005558594 0 0.3166234 0 0 0.986217 0 0.0007407407 0 0 0.8851293 0.1836479 -0.05555556 0 0 0 1 0 0 1.5
356 0.8920004 0.8920004 0.988517 1 0.003911189 0 0.3279329 0 0 0.9802953 0 0 0 0 0.8920004 0.1935898 0 0 0 0 0 0 0 1.5
357 0.8875543 0.8875543 0.9801196 1 0.005343694 0 0.3307054 0 0 0.9797025 0 0 0 0 0.8875543 0.1624975 0 0 0 0 0 0 0 1.5
358 0.8895801 0.8910453 1.027677 1 0.005305682 0 0.3224948 0 0 0.9798838 0 0.001465201 0 0 0.8910453 0.2629877 0 0 0 0 0 0 0 1.5
359 0.8847621 0.8862114 0.9860897 1 0.005926034 0 0.3238007 0 0 0.9762697 0 0.001449275 0 0 0.8862114 0.2159059 0 0 0 0 0 0 0 1.5
360 0.8902587 0.8902587 1.025315 1 0.005384429 0 0.3286647 0 0 0.9764594 0 0 0 0 0.8902587 0.2005084 0 0 0 0 0 0 0 1.5
361 0.8858451 0.8873103 0.9950918 1 0.003426647 0 0.3179831 0 0 0.9728685 0 0.001465201 0 0 0.8873103 0.2755769 0 0 0 0 0 0 0 1.5
362 0.8925739 0.8925739 1.019858 1 0.007070361 0 0.326289 0 0 0.9792139 0 0 0 0 0.8925739 0.182912 0 0 0 0 0 0 0 1.5
363 0.892528 0.8939932 1.005306 1 0.00415026 0 0.3231741 0 0 0.9830692 0 0.001465201 0 0 0.8939932 0.2582785 0 0 0 0 0 0 0 1.5
364 0.8881411 0.8888657 0.9748983 1 0.003371244 0 0.3217832 0 0 0.9796002 0 0.0007246377 0 0 0.8888657 0.2019272 0 0 0 0 0 0 0 1.5
365 0.8865452 0.8880104 1.01296 1 0.005438567 0 0.3138077 0 0 0.9827292 0 0.001465201 0 0 0.8880104 0.2032005 0 0 0 0 0 0 0 1.5
366 0.8918409 0.8918409 0.9976199 1 0.004707339 0 0.3140192 0 0 0.982872 0 0 0 0 0.8918409 0.1598374 0 0 0 0 0 0 0 1.5
367 0.8905666 0.8905666 1.034995 1 0.004795316 0 0.3149007 0 0 0.9832734 0 0 0 0 0.8905666 0.1576597 0 0 0 0 0 0 0 1.5
368 0.8913036 0.8913036 1.002051 1 0.004060701 0 0.3189676 0 0 0.9766158 0 0 0 0 0.8913036 0.2081316 0 0 0 0 0 0 0 1.5
369 0.8900273 0.8914925 0.9810049 1 0.003803165 0 0.3428279 0 0 0.9798129 0 0.001465201 0 0 0.8914925 0.2403488 0 0 0 0 0 0 0 1.5
370 0.8919155 0.8919155 1.021265 1 0.004711349 0 0.3123615 0 0 0.9864181 0 0 0 0 0.8919155 0.1580404 0 0 0 0 0 0 0 1.5
371 0.8876609 0.8883855 0.9985024 1 0.007432059 0 0.3194416 0 0 0.982559 0 0.0007246377 0 0 0.8883855 0.23415 0 0 0 0 0 0 0 1.5
372 0.8879247 0.8879247 1.01359 1 0.004222211 0 0.3213007 0 0 0.9826781 0 0 0 0 0.8879247 0.1826549 0 0 0 0 0 0 0 1.5
373 0.8929632 0.8929632 1.009412 1 0.005170976 0 0.3270932 0 0 0.973058 0 0 0 0 0.8929632 0.1827183 0 0 0 0 0 0 0 1.5
374 0.8883288 0.8890695 0.9922828 1 0.00420529 0 0.3193294 0 0 0.9896861 0 0.0007407407 0 0 0.8890695 0.1850272 -0.05555556 0 0 0 1 0 0 1.5
375 0.8910227 0.8910227 0.9858527 1 0.004089729 0 0.3021585 0 0 0.9863527 0 0 0 0 0.8910227 0.1582272 -0.1666667 0 0 0 1 0 0 1.5
376 0.8879772 0.8887179 0.9910368 1 0.00537627 0 0.3284436 0 0 0.9795939 0 0.0007407407 0 0 0.8887179 0.208139 -0.05555556 0 0 0 1 0 0 1.5
377 0.8898449 0.8913101 1.009704 1 0.003684499 0 0.3149451 0 0 0.982726 0 0.001465201 0 0 0.8913101 0.2046967 0 0 0 0 0 0 0 1.5
378 0.8852881 0.8860289 1.01728 1 0.005890002 0 0.3229044 0 0 0.9864763 0 0.0007407407 0 0 0.8860289 0.1433821 0 0 0 0 0 0 0 1.5
379 0.8899987 0.8907394 1.010289 1 0.004498312 0 0.3192534 0 0 0.98614 0 0.0007407407 0 0 0.8907394 0.2043228 0 0 0 0 0 0 0 1.5
380 0.8893651 0.8908303 0.9856598 1 0.00383035 0 0.321026 0 0 0.9763407 0 0.001465201 0 0 0.8908303 0.2527931 0 0 0 0 0 0 0 1.5
381 0.8881802 0.8881802 1.002332 1 0.004106287 0 0.310087 0 0 0.9860905 0 0 0 0 0.8881802 0.1799709 0 0 0 0 0 0 0 1.5
382 0.889382 0.889382 1.016021 1 0.003815217 0 0.3142029 0 0 0.9793376 0 0 0 0 0.889382 0.1613383 -0.1666667 0 0 0 1 0 0 1.5
383 0.887648 0.887648 1.000322 1 0.004261167 0 0.3087296 0 0 0.9864512 0 0 0 0 0.887648 0.2152256 0 0 0 0 0 0 0 1.5
384 0.8909165 0.8909165 1.014763 1 0.0051754 0 0.3219759 0 0 0.9764594 0 0 0 0 0.8909165 0.1599106 0 0 0 0 0 0 0 1.5
385 0.883555 0.8842876 0.9831829 1 0.006094354 0 0.3079255 0 0 0.9859603 0 0.0007326007 0 0 0.8842876 0.243274 0 0 0 0 0 0 0 1.5
386 0.8880469 0.8895121 1.020836 1 0.003761883 0 0.3039837 0 0 0.9792664 0 0.001465201 0 0 0.8895121 0.2274947 0 0 0 0 0 0 0 1.5
387 0.8880073 0.8880073 1.019931 1 0.005093011 0 0.3133171 0 0 0.9829491 0 0 0 0 0.8880073 0.1582753 0 0 0 0 0 0 0 1.5
388 0.8908709 0.8908709 1.028739 1 0.003598701 0 0.3091743 0 0 0.9797487 0 0 0 0 0.8908709 0.1803172 0 0 0 0 0 0 0 1.5
389 0.8886609 0.8886609 0.9759811 1 0.003444607 0 0.3055247 0 0 0.9863859 0 0 0 0 0.8886609 0.2170747 -0.1666667 0 0 0 1 0 0 1.5
390 0.8881802 0.8881802 1.006049 1 0.006608543 0 0.3111811 0 0 0.9861614 0 0 0 0 0.8881802 0.1799709 0 0 0 0 0 0 0 1.5
391 0.8853883 0.8868535 1.004158 1 0.004944464 0 0.3171643 0 0 0.9761926 0 0.001465201 0 0 0.8868535 0.2140611 0 0 0 0 0 0 0 1.5
392 0.8917595 0.8917595 0.9745694 1 0.005446428 0 0.3122046 0 0 0.9832081 0 0 0 0 0.8917595 0.208275 -0.1666667 0 0 0 1 0 0 1.5
393 0.8926092 0.8926092 1.000047 1 0.006495426 0 0.3216387 0 0 0.9733479 0 0 0 0 0.8926092 0.2181841 0 0 0 0 0 0 0 1.5
394 0.8903058 0.891771 0.9966248 1 0.00350523 0 0.328658 0 0 0.9795231 0 0.001465201 0 0 0.891771 0.204733 0 0 0 0 0 0 0 1.5
395 0.8868504 0.8868504 1.002532 1 0.005818571 0 0.3183859 0 0 0.9860937 0 0 0 0 0.8868504 0.1579977 0 0 0 0 0 0 0 1.5
396 0.8918653 0.8918653 1.012998 1 0.002654841 0 0.3275811 0 0 0.9763888 0 0 0 0 0.8918653 0.1823393 0 0 0 0 0 0 0 1.5
397 0.8913564 0.8928216 1.010518 1 0.003504361 0 0.3346366 0 0 0.9798783 0 0.001465201 0 0 0.8928216 0.2397356 0 0 0 0 0 0 0 1.5
398 0.8897037 0.8911689 1.007722 1 0.004481341 0 0.3217226 0 0 0.9761217 0 0.001465201 0 0 0.8911689 0.2268789 0 0 0 0 0 0 0 1.5
399 0.8921522 0.8921522 1.035682 1 0.004152547 0 0.3251868 0 0 0.9829302 0 0 0 0 0.8921522 0.1937087 0 0 0 0 0 0 0 1.5
400 0.8935123 0.8935123 0.9854885 1 0.005410562 0 0.3285232 0 0 0.9797273 0 0 0 0 0.8935123 0.1603153 0 0 0 0 0 0 0 1.5
401 0.8939711 0.8939711 1.01271 1 0.005252959 0 0.3267615 0 0 0.9797273 0 0 0 0 0.8939711 0.1604879 0 0 0 0 0 0 0 1.5
402 0.8879211 0.8911262 1.000544 1 0.003952635 0 0.3157663 0 0.003205128 0.9733918 0 0 0 0 0.8911262 0.2071158 0 0 0 0 0 0 0 1.5
403 0.8904296 0.8904296 1.015341 1 0.004452931 0 0.3126161 0 0 0.9864763 0 0 0 0 0.8904296 0.1580512 0 0 0 0 0 0 0 1.5
404 0.8954585 0.8954585 0.9985123 1 0.005094531 0 0.3249982 0 0 0.9799518 0 0 0 0 0.8954585 0.229129 -0.1666667 0 0 0 1 0 0 1.5
405 0.8865246 0.8879898 0.9944701 1 0.003956239 0 0.3274525 0 0 0.983359 0 0.001465201 0 0 0.8879898 0.2398321 0 0 0 0 0 0 0 1.5
406 0.888466 0.888466 0.9808917 1 0.004748789 0 0.3247103 0 0 0.9895627 0 0 0 0 0.888466 0.1576665 0 0 0 0 0 0 0 1.5
407 0.8917475 0.8917475 0.9992044 1 0.00441484 0 0.3101188 0 0 0.9795289 0 0 0 0 0.8917475 0.1828207 0 0 0 0 0 0 0 1.5
408 0.8864137 0.8878789 0.9978927 1 0.003993203 0 0.3289716 0 0 0.9858124 0 0.001465201 0 0 0.8878789 0.2217711 0 0 0 0 0 0 0 1.5
409 0.8890581 0.8897827 0.9925113 1 0.004517348 0 0.319914 0 0 0.9830724 0 0.0007246377 0 0 0.8897827 0.2117258 0 0 0 0 0 0 0 1.5
410 0.8900176 0.8900176 0.9769931 1 0.004965307 0 0.3022733 0 0 0.9800966 0 0 0 0 0.8900176 0.2153174 -0.1666667 0 0 0 1 0 0 1.5
411 0.8898037 0.8912852 0.9982104 1 0.006132129 0 0.3237541 0 0 0.9829953 0 0.001481481 0 0 0.8912852 0.2236742 0 0 0 0 0 0 0 1.5
412 0.8922624 0.8922624 1.014732 1 0.004857741 0 0.320236 0 0 0.979604 0 0 0 0 0.8922624 0.1609772 0 0 0 0 0 0 0 1.5
413 0.8912828 0.8912828 1.017299 1 0.003327986 0 0.318862 0 0 0.9832734 0 0 0 0 0.8912828 0.1578323 0 0 0 0 0 0 0 1.5
414 0.8905776 0.8905776 1.010115 1 0.005380971 0 0.3077225 0 0 0.9864763 0 0 0 0 0.8905776 0.1579249 0 0 0 0 0 0 0 1.5
415 0.8927227 0.8927227 1.016512 1 0.005360513 0 0.3243969 0 0 0.9832734 0 0 0 0 0.8927227 0.1575094 0 0 0 0 0 0 0 1.5
416 0.8924862 0.8939514 1.007682 1 0.004551027 0 0.3251415 0 0 0.9798129 0 0.001465201 0 0 0.8939514 0.2861863 0 0 0 0 0 0 0 1.5
417 0.8916953 0.8916953 0.9816412 1 0.005222944 0 0.3117839 0 0 0.9764796 0 0 0 0 0.8916953 0.2177293 -0.1666667 0 0 0 1 0 0 1.5
418 0.8883037 0.8883037 1.004072 1 0.003744353 0 0.319225 0 0 0.9860166 0 0 0 0 0.8883037 0.1603873 0 0 0 0 0 0 0 1.5
419 0.8926571 0.8941223 1.036376 1 0.005581692 0 0.3307175 0 0 0.9829953 0 0.001465201 0 0 0.8941223 0.2476609 0 0 0 0 0 0 0 1.5
420 0.8875058 0.888971 1.00832 1 0.005684672 0 0.3104819 0 0 0.9781657 0 0.001465201 0 0 0.888971 0.2584598 0 0 0 0 0 0 0 1.5
421 0.8940672 0.8940672 0.9724192 1 0.003409082 0 0.3431031 0 0 0.9765505 0 0 0 0 0.8940672 0.2193288 0 0 0 0 0 0 0 1.5
422 0.8909403 0.8924055 1.001847 1 0.003673034 0 0.3091348 0 0 0.9795231 0 0.001465201 0 0 0.8924055 0.2284812 0 0 0 0 0 0 0 1.5
423 0.8912887 0.8912887 0.9922448 1 0.003197978 0 0.3330455 0 0 0.979662 0 0 0 0 0.8912887 0.1796378 -0.1666667 0 0 0 1 0 0 1.5
424 0.889461 0.8909262 1.03177 1 0.003695993 0 0.3147579 0 0 0.98614 0 0.001465201 0 0 0.8909262 0.2147637 0 0 0 0 0 0 0 1.5
425 0.8912009 0.8926661 1.013097 1 0.003771073 0 0.3146832 0 0 0.9798129 0 0.001465201 0 0 0.8926661 0.2956771 0 0 0 0 0 0 0 1.5
426 0.8892102 0.8892102 1.0418 1 0.003968162 0 0.3169477 0 0 0.9728013 0 0 0 0 0.8892102 0.1851484 0 0 0 0 0 0 0 1.5
427 0.8915543 0.8915543 1.019354 1 0.004172873 0 0.3183301 0 0 0.9801619 0 0 0 0 0.8915543 0.2146744 0 0 0 0 0 0 0 1.5
428 0.8876155 0.8890807 1.006487 1 0.005360725 0 0.3330108 0 0 0.9798129 0 0.001465201 0 0 0.8890807 0.2478011 0 0 0 0 0 0 0 1.5
429 0.8930568 0.8930568 1.007884 1 0.004686544 0 0.3133803 0 0 0.9834979 0 0 0 0 0.8930568 0.2178962 -0.1666667 0 0 0 1 0 0 1.5
430 0.888772 0.888772 0.9968343 1 0.004227801 0 0.3069125 0 0 0.9829491 0 0 0 0 0.888772 0.1579141 0 0 0 0 0 0 0 1.5
431 0.8918104 0.8918104 1.007459 1 0.004423125 0 0.3216199 0 0 0.9797273 0 0 0 0 0.8918104 0.1604656 0 0 0 0 0 0 0 1.5
432 0.8910962 0.8910962 0.9863439 1 0.004118333 0 0.3093333 0 0 0.9762606 0 0 0 0 0.8910962 0.1834372 -0.1666667 0 0 0 1 0 0 1.5
433 0.8904472 0.8904472 1.004315 1 0.002690462 0 0.3364109 0 0 0.9797262 0 0 0 0 0.8904472 0.2395946 -0.1666667 0 0 0 2 0 0 1.5
434 0.8907422 0.8907422 1.016522 1 0.004941839 0 0.3053868 0 0 0.9762606 0 0 0 0 0.8907422 0.1836483 -0.1666667 0 0 0 1 0 0 1.5
435 0.887967 0.8894322 1.014942 1 0.003603608 0 0.3209128 0 0 0.9764116 0 0.001465201 0 0 0.8894322 0.2566803 0 0 0 0 0 0 0 1.5
436 0.8913984 0.8913984 1.006238 1 0.003772748 0 0.3113081 0 0 0.9800966 0 0 0 0 0.8913984 0.2157357 -0.1666667 0 0 0 1 0 0 1.5
437 0.8929102 0.8929102 0.9588715 1 0.00374479 0 0.3215878 0 0 0.976326 0 0 0 0 0.8929102 0.1824611 0 0 0 0 0 0 0 1.5
438 0.8913566 0.8913566 1.011398 1 0.004128866 0 0.3147836 0 0 0.9765505 0 0 0 0 0.8913566 0.2083888 -0.1666667 0 0 0 1 0 0 1.5
439 0.8920448 0.8920448 0.994317 1 0.003184033 0 0.3351089 0 0 0.9800172 0 0 0 0 0.8920448 0.2276402 0 0 0 0 0 0 0 1.5
440 0.8863907 0.8878559 1.037341 1 0.004917302 0 0.330753 0 0 0.978566 0 0.001465201 0 0 0.8878559 0.2232719 0 0 0 0 0 0 0 1.5
441 0.8933658 0.8933658 0.9847981 1 0.00351719 0 0.3354508 0 0 0.979662 0 0 0 0 0.8933658 0.1928864 -0.1666667 0 0 0 1 0 0 1.5
442 0.8909301 0.8909301 1.00268 1 0.005656065 0 0.3239535 0 0 0.979711 0 0 0 0 0.8909301 0.2162341 0 0 0 0 0 0 0 1.5
443 0.8914422 0.8914422 0.9605475 1 0.005290018 0 0.3215456 0 0 0.9766041 0 0 0 0 0.8914422 0.1796501 0 0 0 0 0 0 0 1.5
444 0.8911046 0.8925698 1.024309 1 0.002139788 0 0.3031406 0 0 0.9865619 0 0.001465201 0 0 0.8925698 0.2619515 0 0 0 0 0 0 0 1.5
445 0.8886789 0.8901441 0.9955525 1 0.004036861 0 0.3167146 0 0 0.9764116 0 0.001465201 0 0 0.8901441 0.2613213 0 0 0 0 0 0 0 1.5
446 0.8955806 0.8955806 0.9937341 1 0.003710575 0 0.3123428 0 0 0.9799518 0 0 0 0 0.8955806 0.2199935 -0.1666667 0 0 0 1 0 0 1.5
447 0.8919384 0.8919384 1.001437 1 0.005622724 0 0.3139039 0 0 0.9762606 0 0 0 0 0.8919384 0.1819061 -0.1666667 0 0 0 1 0 0 1.5
448 0.8870452 0.8885104 0.9690931 1 0.002577654 0 0.3315217 0 0 0.9798129 0 0.001465201 0 0 0.8885104 0.2585578 0 0 0 0 0 0 0 1.5
449 0.8869793 0.8884285 1.009954 1 0.003506437 0 0.3194569 0 0 0.9761926 0 0.001449275 0 0 0.8884285 0.217595 0 0 0 0 0 0 0 1.5
450 0.8881769 0.8896261 1.013184 1 0.004697111 0 0.3191352 0 0 0.9761926 0 0.001449275 0 0 0.8896261 0.2129472 0 0 0 0 0 0 0 1.5
451 0.8913776 0.8913776 1.017653 1 0.004555366 0 0.3093703 0 0 0.9828649 0 0 0 0 0.8913776 0.1601199 -0.1666667 0 0 0 1 0 0 1.5
452 0.8916423 0.8916423 1.022812 1 0.00486134 0 0.31857 0 0 0.976326 0 0 0 0 0.8916423 0.1822174 0 0 0 0 0 0 0 1.5
453 0.8895387 0.8895387 0.9974085 1 0.004795764 0 0.3214217 0 0 0.98314 0 0 0 0 0.8895387 0.2082267 0 0 0 0 0 0 0 1.5
454 0.8919647 0.8919647 1.038572 1 0.003559044 0 0.3204285 0 0 0.9828649 0 0 0 0 0.8919647 0.1787916 -0.1666667 0 0 0 1 0 0 1.5
455 0.8890731 0.8905383 0.9874682 1 0.004082542 0 0.3460697 0 0 0.9798129 0 0.001465201 0 0 0.8905383 0.2402212 0 0 0 0 0 0 0 1.5
456 0.8885553 0.8900205 1.003558 1 0.005603458 0 0.3189949 0 0 0.9798838 0 0.001465201 0 0 0.8900205 0.2621754 0 0 0 0 0 0 0 1.5
457 0.8876455 0.8891107 1.017147 1 0.004410469 0 0.3311902 0 0 0.9798129 0 0.001465201 0 0 0.8891107 0.2867667 0 0 0 0 0 0 0 1.5
458 0.887338 0.8888032 1.01983 1 0.003318027 0 0.3116303 0 0 0.9793246 0 0.001465201 0 0 0.8888032 0.2321628 0 0 0 0 0 0 0 1.5
459 0.8933221 0.8933221 0.9839206 1 0.002771809 0 0.3345107 0 0 0.9764594 0 0 0 0 0.8933221 0.161141 0 0 0 0 0 0 0 1.5
460 0.8924421 0.8939073 0.9916305 1 0.00323679 0 0.3288348 0 0 0.9798129 0 0.001465201 0 0 0.8939073 0.272721 0 0 0 0 0 0 0 1.5
461 0.8894283 0.8901529 1.013637 1 0.004508827 0 0.3176053 0 0 0.9799577 0 0.0007246377 0 0 0.8901529 0.2443969 0 0 0 0 0 0 0 1.5
462 0.8879831 0.8879831 1.003786 1 0.003527205 0 0.3363764 0 0 0.9767492 0 0 0 0 0.8879831 0.2187073 0 0 0 0 0 0 0 1.5
463 0.8883924 0.8883924 1.012285 1 0.004463931 0 0.3063086 0 0 0.9763771 0 0 0 0 0.8883924 0.182625 -0.1666667 0 0 0 1 0 0 1.5
464 0.891661 0.891661 1.015741 1 0.003819303 0 0.315104 0 0 0.9764796 0 0 0 0 0.891661 0.2174937 -0.1666667 0 0 0 1 0 0 1.5
465 0.8867581 0.8882233 1.024141 1 0.004389551 0 0.307006 0 0 0.979597 0 0.001465201 0 0 0.8882233 0.2242233 0 0 0 0 0 0 0 1.5
466 0.8929632 0.8929632 0.9983926 1 0.005877656 0 0.3270932 0 0 0.973058 0 0 0 0 0.8929632 0.1827183 0 0 0 0 0 0 0 1.5
467 0.8907226 0.8907226 0.9873362 1 0.003604344 0 0.3066189 0 0 0.9795289 0 0 0 0 0.8907226 0.1820085 0 0 0 0 0 0 0 1.5
468 0.888405 0.8898702 0.9922878 1 0.003875533 0 0.3324644 0 0 0.9798129 0 0.001465201 0 0 0.8898702 0.2492517 0 0 0 0 0 0 0 1.5
469 0.8916953 0.8916953 1.013631 1 0.00503884 0 0.314386 0 0 0.9762606 0 0 0 0 0.8916953 0.1824746 -0.1666667 0 0 0 1 0 0 1.5
470 0.8890111 0.8904763 1.015468 1 0.00358899 0 0.3181737 0 0 0.9764116 0 0.001465201 0 0 0.8904763 0.2530042 0 0 0 0 0 0 0 1.5
471 0.8948643 0.8948643 1.002723 1 0.004567455 0 0.3183162 0 0 0.9800172 0 0 0 0 0.8948643 0.2295529 -0.1666667 0 0 0 1 0 0 1.5
472 0.890717 0.890717 0.984929 1 0.004222938 0 0.3330875 0 0 0.9764594 0 0 0 0 0.890717 0.1922245 0 0 0 0 0 0 0 1.5
473 0.8913566 0.8913566 1.015191 1 0.005100319 0 0.3147836 0 0 0.9765505 0 0 0 0 0.8913566 0.2083888 -0.1666667 0 0 0 1 0 0 1.5
474 0.8916953 0.8916953 1.002086 1 0.006413155 0 0.314386 0 0 0.9762606 0 0 0 0 0.8916953 0.1824746 -0.1666667 0 0 0 1 0 0 1.5
475 0.8908006 0.8922658 1.041705 1 0.003793662 0 0.3169479 0 0 0.9829576 0 0.001465201 0 0 0.8922658 0.2637853 0 0 0 0 0 0 0 1.5
476 0.8952962 0.8952962 1.003241 1 0.0035099 0 0.3189661 0 0 0.9800683 0 0 0 0 0.8952962 0.236092 -0.1666667 0 0 0 1 0 0 1.5
477 0.8893497 0.8908149 1.001035 1 0.003217389 0 0.3162681 0 0 0.9764116 0 0.001465201 0 0 0.8908149 0.2623447 0 0 0 0 0 0 0 1.5
478 0.8914903 0.8914903 1.000673 1 0.003716004 0 0.3257692 0 0 0.9828398 0 0 0 0 0.8914903 0.1867414 -0.1666667 0 0 0 1 0 0 1.5
479 0.8919384 0.8919384 0.9853316 1 0.004917948 0 0.3139039 0 0 0.9762606 0 0 0 0 0.8919384 0.1819061 -0.1666667 0 0 0 1 0 0 1.5
480 0.8877311 0.8891963 0.9900468 1 0.004279332 0 0.3056202 0 0 0.9830867 0 0.001465201 0 0 0.8891963 0.2718755 0 0 0 0 0 0 0 1.5
481 0.8919056 0.8919056 1.018639 1 0.004549826 0 0.325903 0 0 0.9800172 0 0 0 0 0.8919056 0.1859858 0 0 0 0 0 0 0 1.5
482 0.8918883 0.8918883 1.004663 1 0.004024795 0 0.3199705 0 0 0.9797273 0 0 0 0 0.8918883 0.1604656 0 0 0 0 0 0 0 1.5
483 0.8891596 0.8906248 1.003287 1 0.003784943 0 0.3200654 0 0 0.9795231 0 0.001465201 0 0 0.8906248 0.2440313 0 0 0 0 0 0 0 1.5
484 0.8923661 0.8923661 1.007874 1 0.003634012 0 0.3139395 0 0 0.9762606 0 0 0 0 0.8923661 0.183498 -0.1666667 0 0 0 1 0 0 1.5
485 0.8956859 0.8956859 1.014184 1 0.004737775 0 0.3307939 0 0 0.9799518 0 0 0 0 0.8956859 0.2132862 -0.1666667 0 0 0 1 0 0 1.5
486 0.8870549 0.8885201 1.005809 1 0.003582261 0 0.30967 0 0 0.9761217 0 0.001465201 0 0 0.8885201 0.226217 0 0 0 0 0 0 0 1.5
487 0.8920193 0.8920193 1.031517 1 0.00346188 0 0.3110288 0 0 0.9828066 0 0 0 0 0.8920193 0.1615457 -0.1666667 0 0 0 1 0 0 1.5
488 0.8908182 0.8922834 1.015485 1 0.003029596 0 0.3202821 0 0 0.9798129 0 0.001465201 0 0 0.8922834 0.2728713 0 0 0 0 0 0 0 1.5
489 0.888413 0.888413 1.010066 1 0.003314952 0 0.305762 0 0 0.9765505 0 0 0 0 0.888413 0.2143382 -0.1666667 0 0 0 1 0 0 1.5
490 0.8891021 0.8891021 1.007267 1 0.003256192 0 0.332086 0 0 0.9799518 0 0 0 0 0.8891021 0.1866269 -0.1666667 0 0 0 1 0 0 1.5
491 0.8935033 0.8941906 1.010438 1 0.005885678 0 0.3273887 0 0 0.9801405 0 0.0006872852 0 0 0.8941906 0.2852681 0 0 0 0 0 0 0 1.5
492 0.8860586 0.8875238 1.006881 1 0.003068697 0 0.3285143 0 0 0.982726 0 0.001465201 0 0 0.8875238 0.2208707 0 0 0 0 0 0 0 1.5
493 0.8938346 0.8938346 0.9861271 1 0.003351532 0 0.3164455 0 0 0.9799518 0 0 0 0 0.8938346 0.2292793 -0.1666667 0 0 0 1 0 0 1.5
494 0.8915179 0.8915179 1.00761 1 0.005872645 0 0.3187178 0 0 0.9862411 0 0 0 0 0.8915179 0.2294446 -0.1666667 0 0 0 1 0 0 1.5
495 0.8893635 0.8908287 1.01506 1 0.00387964 0 0.3157771 0 0 0.976528 0 0.001465201 0 0 0.8908287 0.2531157 0 0 0 0 0 0 0 1.5
```

</details>

<details><summary>Lipogram + · 496 states</summary>

```text
id F R H ok J repel N Npen rep3 D2 Dpen cross emptyPen Hpen noE meter rhyme E0 575 pairs bad short empty peak
0 0.8828925 0.8843497 1.063086 1 0.002357579 0 0.3088104 0 0 0.9758156 0 0.001457238 0 0 0.8843497 0.192484 0 0 0 0 0 0 0 1.258973
1 0.8834874 0.8841892 0.9849027 1 0.001255822 0 0.3340632 0 0 0.9865166 0 0.0007017544 0 0 0.8841892 0.1340837 0 0 0 0 0 0 0 1.5
2 0.876558 0.8780232 1.023018 1 0.001528861 0 0.3333133 0 0 0.9825561 0 0.001465201 0 0 0.8780232 0.1895474 0 0 0 0 0 0 0 1.5
3 0.8818969 0.8833621 1.021459 1 0.002223599 0 0.3321073 0 0 0.9858124 0 0.001465201 0 0 0.8833621 0.2098157 0 0 0 0 0 0 0 1.5
4 0.8807917 0.8815164 1.050576 1 0.0031919 0 0.3474576 0 0 0.9828428 0 0.0007246377 0 0 0.8815164 0.2222226 0 0 0 0 0 0 0 1.45384
5 0.886355 0.886355 0.9934099 1 0.003615067 0 0.3274169 0 0 0.9797393 0 0 0 0 0.886355 0.1979692 -0.08333333 0 0 0 1 0 0 1.5
6 0.8843226 0.8850473 0.9525783 1 0.004657855 0 0.3421732 0 0 0.9858605 0 0.0007246377 0 0 0.8850473 0.2033297 0 0 0 0 0 0 0 1.423797
7 0.8748553 0.8763126 1.022447 1 0.0009015608 0 0.3371709 0 0 0.9894356 0 0.001457238 0 0 0.8763126 0.2100785 0 0 0 0 0 0 0 1.5
8 0.8767757 0.8782409 1.076865 1 0.003019009 0 0.3631651 0 0 0.9861761 0 0.001465201 0 0 0.8782409 0.2618466 0 0 0 0 0 0 0 1.5
9 0.8808127 0.8815453 0.9469729 1 0.002677795 0 0.3302201 0 0 0.9858156 0 0.0007326007 0 0 0.8815453 0.263485 0 0 0 0 0 0 0 1.275708
10 0.8815166 0.882982 1.012972 1 0.001741532 0 0.3213042 0 0 0.9893585 0 0.001465378 0 0 0.882982 0.1871526 0 0 0 0 0 0 0 1.5
11 0.8824549 0.8839201 1.022295 1 0.002145331 0 0.3236258 0 0 0.9860342 0 0.001465201 0 0 0.8839201 0.1807804 0 0 0 0 0 0 0 1.5
12 0.8801563 0.8815834 0.9847113 1 0.00090835 0 0.3285749 0 0 0.9929046 0 0.001427045 0 0 0.8815834 0.1996114 0 0 0 0 0 0 0 1.456268
13 0.8820618 0.883527 1.01377 1 0.002183629 0 0.3222277 0 0 0.9826329 0 0.001465201 0 0 0.883527 0.2198166 0 0 0 0 0 0 0 1.264115
14 0.8824759 0.8839411 1.041159 1 0.001167281 0 0.3302934 0 0 0.9857319 0 0.001465201 0 0 0.8839411 0.2474999 0 0 0 0 0 0 0 1.5
15 0.8831782 0.8839108 1.083659 1 0.003034293 0 0.3342651 0 0 0.9863719 0 0.0007326007 0 0 0.8839108 0.1389261 0 0 0 0 0 0 0 1.5
16 0.8749359 0.8756605 0.9554123 1 0.004782973 0 0.328672 0 0 0.9861761 0 0.0007246377 0 0 0.8756605 0.2140405 0 0 0 0 0 0 0 1.5
17 0.8803352 0.8803352 0.9393533 1 0.007308216 0 0.3623064 0 0 0.9864457 0 0 0 0 0.8803352 0.1906494 0 0 0 0 0 0 0 1.5
18 0.8784339 0.8791747 1.020863 1 0.001255724 0 0.3309922 0 0 0.9862948 0 0.0007407407 0 0 0.8791747 0.1572684 0 0 0 0 0 0 0 1.5
19 0.8796639 0.8835332 0.9574511 1 0.002014062 0 0.3512316 0 0.003144654 0.9798644 0 0.0007246377 0 0 0.8835332 0.2605832 0 0 0 0 0 0 0 1.384036
20 0.8848673 0.8848673 1.012753 1 0.002528363 0 0.336558 0 0 0.9865846 0 0 0 0 0.8848673 0.1526724 0 0 0 0 0 0 0 1.5
21 0.8828375 0.8828375 1.011603 1 0.002249198 0 0.3175494 0 0 0.9862948 0 0 0 0 0.8828375 0.1352141 0 0 0 0 0 0 0 1.5
22 0.8834518 0.8834518 1.02533 1 0.004169001 0 0.3280823 0 0 0.9832968 0 0 0 0 0.8834518 0.1422517 0 0 0 0 0 0 0 1.5
23 0.8747164 0.8761428 1.013018 1 0.001282042 0 0.3449582 0 0 0.9891938 0 0.001426392 0 0 0.8761428 0.2046054 0 0 0 0 0 0 0 1.5
24 0.8853084 0.8853084 0.9492104 1 0.004651069 0 0.3170595 0 0 0.9830385 0 0 0 0 0.8853084 0.1540692 -0.08333333 0 0 0 1 0 0 1.5
25 0.8892614 0.8907266 1.015309 1 0.003840239 0 0.3098948 0 0 0.9861022 0 0.001465201 0 0 0.8907266 0.2732194 0 0 0 0 0 0 0 1.5
26 0.8802502 0.8817154 0.983524 1 0.002110657 0 0.3424762 0 0 0.9858895 0 0.001465201 0 0 0.8817154 0.1905957 0 0 0 0 0 0 0 1.5
27 0.8788017 0.8802669 1.037562 1 0.002812463 0 0.3318332 0 0 0.9859571 0 0.001465201 0 0 0.8802669 0.1922759 0 0 0 0 0 0 0 1.5
28 0.884822 0.884822 1.002125 1 0.001852543 0 0.341219 0 0 0.9832513 0 0 0 0 0.884822 0.2016581 0 0 0 0 0 0 0 1.483901
29 0.8751284 0.8799712 1.041959 1 0.001759125 0 0.3234181 0 0.003401361 0.9796483 0 0.001441484 0 0 0.8799712 0.2389294 0 0 0 0 0 0 0 1.5
30 0.8749627 0.876412 1.030987 1 0.002207918 0 0.3410459 0 0 0.9827582 0 0.001449275 0 0 0.876412 0.2123874 -0.1666667 0 0 0 1 0 0 1.5
31 0.8821149 0.8828396 0.9896456 1 0.006168458 0 0.3333884 0 0 0.9827689 0 0.0007246377 0 0 0.8828396 0.2509297 0 0 0 0 0 0 0 1.5
32 0.8846489 0.8853736 0.9867093 1 0.004404016 0 0.3184037 0 0 0.9863648 0 0.0007246377 0 0 0.8853736 0.2488904 0 0 0 0 0 0 0 1.5
33 0.8890796 0.8898042 0.9711417 1 0.006466717 0 0.3161413 0 0 0.9830315 0 0.0007246377 0 0 0.8898042 0.2673552 0 0 0 0 0 0 0 1.5
34 0.8907289 0.8907289 0.9641524 1 0.006425952 0 0.3100826 0 0 0.9763377 0 0 0 0 0.8907289 0.1809359 -0.1666667 0 0 0 1 0 0 1.5
35 0.8862462 0.8869708 1.009633 1 0.005434088 0 0.3277821 0 0 0.9866273 0 0.0007246377 0 0 0.8869708 0.2062771 0 0 0 0 0 0 0 1.5
36 0.8822124 0.8836776 1.006156 1 0.00499865 0 0.3199292 0 0 0.9866399 0 0.001465201 0 0 0.8836776 0.2201602 0 0 0 0 0 0 0 1.5
37 0.8842894 0.8857546 1.01416 1 0.003453219 0 0.3247088 0 0 0.9762668 0 0.001465201 0 0 0.8857546 0.236892 0 0 0 0 0 0 0 1.5
38 0.8863867 0.887074 1.02222 1 0.004498666 0 0.3297528 0 0 0.9864952 0 0.0006872852 0 0 0.887074 0.1747186 0 0 0 0 0 0 0 1.5
39 0.8903126 0.8903126 1.010738 1 0.005226447 0 0.3112035 0 0 0.98344 0 0 0 0 0.8903126 0.1940083 0 0 0 0 0 0 0 1.5
40 0.8857884 0.886513 0.9607588 1 0.002399012 0 0.3241108 0 0 0.9895095 0 0.0007246377 0 0 0.886513 0.2333499 0 0 0 0 0 0 0 1.5
41 0.8886875 0.8901527 1.019478 1 0.004801873 0 0.3118516 0 0 0.9861022 0 0.001465201 0 0 0.8901527 0.2576076 0 0 0 0 0 0 0 1.5
42 0.8842375 0.8857027 0.9856651 1 0.003023612 0 0.3134849 0 0 0.9858895 0 0.001465201 0 0 0.8857027 0.2208414 -0.08333333 0 0 0 1 0 0 1.5
43 0.8919066 0.8919066 1.028876 1 0.001752476 0 0.3150234 0 0 0.9831833 0 0 0 0 0.8919066 0.2166146 0 0 0 0 0 0 0 1.5
44 0.8876683 0.8883929 1.004445 1 0.002272665 0 0.3166922 0 0 0.9861761 0 0.0007246377 0 0 0.8883929 0.1267682 -0.1666667 0 0 0 1 0 0 1.5
45 0.8863047 0.8877699 1.004132 1 0.002637233 0 0.3088063 0 0 0.9900341 0 0.001465201 0 0 0.8877699 0.2877797 0 0 0 0 0 0 0 1.5
46 0.8904253 0.8904253 1.032053 1 0.004251556 0 0.309912 0 0 0.9800386 0 0 0 0 0.8904253 0.2170641 0 0 0 0 0 0 0 1.5
47 0.8856455 0.8871107 1.000293 1 0.003726292 0 0.3091717 0 0 0.9861022 0 0.001465201 0 0 0.8871107 0.2576585 0 0 0 0 0 0 0 1.5
48 0.8881983 0.8889391 1.002814 1 0.007643745 0 0.3435864 0 0 0.9795815 0 0.0007407407 0 0 0.8889391 0.284859 0 0 0 0 0 0 0 1.5
49 0.8791531 0.8840905 1.016705 1 0.004140963 0 0.3251444 0 0.003472222 0.9726088 0 0.001465201 0 0 0.8840905 0.2413315 -0.08333333 0 0 0 1 0 0 1.5
50 0.8833417 0.8848069 1.02944 1 0.002585447 0 0.3046826 0 0 0.9828187 0 0.001465201 0 0 0.8848069 0.2533454 0 0 0 0 0 0 0 1.5
51 0.8801495 0.8815834 1.00152 1 0.006640389 0 0.3246533 0 0 0.9860284 0 0.001433858 0 0 0.8815834 0.2245858 -0.05555556 0 0 0 1 0 0 1.5
52 0.8832462 0.8832462 1.020852 1 0.004097608 0 0.331976 0 0 0.9799677 0 0 0 0 0.8832462 0.1663892 0 0 0 0 0 0 0 1.5
53 0.8887139 0.8887139 0.9422894 1 0.005440804 0 0.32491 0 0 0.9897872 0 0 0 0 0.8887139 0.2256509 -0.1666667 0 0 0 1 0 0 1.5
54 0.8891263 0.8891263 1.032934 1 0.00411607 0 0.3252764 0 0 0.9866426 0 0 0 0 0.8891263 0.1848877 -0.1666667 0 0 0 1 0 0 1.5
55 0.8865666 0.8880318 1.002508 1 0.004631845 0 0.3256262 0 0 0.9868313 0 0.001465201 0 0 0.8880318 0.2668357 0 0 0 0 0 0 0 1.5
56 0.8823431 0.8823431 1.026263 1 0.003133344 0 0.3344524 0 0 0.9860284 0 0 0 0 0.8823431 0.2055328 -0.3333333 0 0 0 2 0 0 1.5
57 0.8897014 0.8897014 1.003307 1 0.004268148 0 0.3126273 0 0 0.986411 0 0 0 0 0.8897014 0.182653 -0.1666667 0 0 0 1 0 0 1.5
58 0.8857968 0.8857968 0.9929589 1 0.006983632 0 0.3283756 0 0 0.9829389 0 0 0 0 0.8857968 0.2024144 -0.1666667 0 0 0 1 0 0 1.5
59 0.8836847 0.8844093 0.9703 1 0.004961173 0 0.3250188 0 0 0.9799706 0 0.0007246377 0 0 0.8844093 0.1016415 0 0 0 0 0 0 0 1.5
60 0.8891313 0.8898559 1.033662 1 0.002816118 0 0.332293 0 0 0.9831278 0 0.0007246377 0 0 0.8898559 0.1618053 0 0 0 0 0 0 0 1.5
61 0.8892544 0.8892544 0.9656207 1 0.006488095 0 0.3155232 0 0 0.9794244 0 0 0 0 0.8892544 0.1862119 0 0 0 0 0 0 0 1.5
62 0.8806799 0.8814046 0.9901992 1 0.002406791 0 0.3338281 0 0 0.9865746 0 0.0007246377 0 0 0.8814046 0.2607545 0 0 0 0 0 0 0 1.5
63 0.8855718 0.8855718 1.065937 1 0.004039188 0 0.3189857 0 0 0.9897872 0 0 0 0 0.8855718 0.1525502 -0.1666667 0 0 0 1 0 0 1.5
64 0.8879631 0.8886878 0.9529047 1 0.004752438 0 0.3376546 0 0 0.9798129 0 0.0007246377 0 0 0.8886878 0.2730148 0 0 0 0 0 0 0 1.5
65 0.8906392 0.8913638 0.9763225 1 0.005929467 0 0.3195874 0 0 0.983359 0 0.0007246377 0 0 0.8913638 0.2271657 0 0 0 0 0 0 0 1.5
66 0.8878917 0.8899751 1.008396 1 0.006084216 0 0.315619 0 0 0.9865996 0 0.002083333 0 0 0.8899751 0.1912065 0 0 0 0 0 0 0 1.5
67 0.8862202 0.8869448 1.023795 1 0.002393981 0 0.3311612 0 0 0.9865846 0 0.0007246377 0 0 0.8869448 0.1524172 0 0 0 0 0 0 0 1.5
68 0.8846882 0.8846882 1.02278 1 0.003545997 0 0.3196566 0 0 0.9762202 0 0 0 0 0.8846882 0.1842285 0 0 0 0 0 0 0 1.5
69 0.8888318 0.8888318 1.015854 1 0.002503437 0 0.3204319 0 0 0.9791772 0 0 0 0 0.8888318 0.1808371 0 0 0 0 0 0 0 1.5
70 0.887523 0.887523 1.04444 1 0.005019287 0 0.3272175 0 0 0.9832486 0 0 0 0 0.887523 0.161651 0 0 0 0 0 0 0 1.5
71 0.88889 0.88889 1.012769 1 0.006372525 0 0.3251104 0 0 0.9762948 0 0 0 0 0.88889 0.2205886 0 0 0 0 0 0 0 1.5
72 0.8883475 0.8883475 0.9936562 1 0.002949277 0 0.3137317 0 0 0.9831124 0 0 0 0 0.8883475 0.206461 0 0 0 0 0 0 0 1.5
73 0.8842461 0.8849787 1.009617 1 0.006693595 0 0.3396864 0 0 0.9897192 0 0.0007326007 0 0 0.8849787 0.2752139 0 0 0 0 0 0 0 1.5
74 0.8854671 0.8869323 1.012377 1 0.003538219 0 0.3119127 0 0 0.9827689 0 0.001465201 0 0 0.8869323 0.2569919 0 0 0 0 0 0 0 1.5
75 0.8884685 0.8892092 1.026875 1 0.004028095 0 0.3090959 0 0 0.9865746 0 0.0007407407 0 0 0.8892092 0.2602738 0 0 0 0 0 0 0 1.5
76 0.8900569 0.8900569 0.9523654 1 0.006811352 0 0.316456 0 0 0.9800913 0 0 0 0 0.8900569 0.1594784 -0.1666667 0 0 0 1 0 0 1.5
77 0.8875455 0.8882781 0.9936986 1 0.006966424 0 0.3264911 0 0 0.9892846 0 0.0007326007 0 0 0.8882781 0.189845 0 0 0 0 0 0 0 1.5
78 0.8819863 0.8859161 1.029071 1 0.002009253 0 0.3374011 0 0.003205128 0.9800055 0 0.0007246377 0 0 0.8859161 0.1736194 0 0 0 0 0 0 0 1.5
79 0.887903 0.8886438 0.9780075 1 0.007512359 0 0.3580829 0 0 0.9767492 0 0.0007407407 0 0 0.8886438 0.2884629 -0.05555556 0 0 0 1 0 0 1.5
80 0.8880936 0.8880936 1.007424 1 0.003331007 0 0.3298299 0 0 0.9832272 0 0 0 0 0.8880936 0.1566086 0 0 0 0 0 0 0 1.5
81 0.8877056 0.8891708 0.9957801 1 0.005928084 0 0.3190423 0 0 0.9864952 0 0.001465201 0 0 0.8891708 0.1949092 0 0 0 0 0 0 0 1.5
82 0.8845158 0.885981 0.9735721 1 0.004395507 0 0.3317708 0 0 0.9828456 0 0.001465201 0 0 0.885981 0.255699 0 0 0 0 0 0 0 1.5
83 0.8852782 0.8860189 0.9867056 1 0.006334843 0 0.3272985 0 0 0.9834299 0 0.0007407407 0 0 0.8860189 0.2656742 0 0 0 0 0 0 0 1.5
84 0.8892505 0.8892505 0.9816005 1 0.004163651 0 0.3002079 0 0 0.9860284 0 0 0 0 0.8892505 0.1582566 -0.1666667 0 0 0 1 0 0 1.5
85 0.8813984 0.8813984 0.973464 1 0.001862924 0 0.3305447 0 0 0.980026 0 0 0 0 0.8813984 0.118418 -0.1666667 0 0 0 1 0 0 1.5
86 0.8876868 0.8876868 1.019971 1 0.005675524 0 0.330261 0 0 0.9828258 0 0 0 0 0.8876868 0.1975863 -0.08333333 0 0 0 1 0 0 1.5
87 0.8873272 0.8873272 0.9553681 1 0.007256453 0 0.3472983 0 0 0.9770248 0 0 0 0 0.8873272 0.193362 -0.08333333 0 0 0 1 0 0 1.5
88 0.8871117 0.8871117 0.9959261 1 0.002368399 0 0.3373909 0 0 0.9894169 0 0 0 0 0.8871117 0.1629123 -0.1666667 0 0 0 1 0 0 1.5
89 0.8859461 0.8866787 0.992989 1 0.002158743 0 0.3374215 0 0 0.9828258 0 0.0007326007 0 0 0.8866787 0.1915202 0 0 0 0 0 0 0 1.5
90 0.8867406 0.8874653 0.9962026 1 0.003235686 0 0.309487 0 0 0.9798036 0 0.0007246377 0 0 0.8874653 0.2021232 0 0 0 0 0 0 0 1.5
91 0.887412 0.887412 1.010376 1 0.004484645 0 0.3314763 0 0 0.9893585 0 0 0 0 0.887412 0.2077802 0 0 0 0 0 0 0 1.5
92 0.8850445 0.8850445 1.014718 1 0.004726329 0 0.3152864 0 0 0.9863178 0 0 0 0 0.8850445 0.101882 -0.1666667 0 0 0 1 0 0 1.5
93 0.8903256 0.8910503 1.007631 1 0.00504376 0 0.3156417 0 0 0.9799577 0 0.0007246377 0 0 0.8910503 0.2603511 0 0 0 0 0 0 0 1.5
94 0.8884708 0.889936 0.9621809 1 0.005213087 0 0.3056882 0 0 0.9830285 0 0.001465201 0 0 0.889936 0.2721399 0 0 0 0 0 0 0 1.5
95 0.88286 0.88286 0.9903105 1 0.005838847 0 0.2963199 0 0 0.9825561 0 0 0 0 0.88286 0.1582549 -0.1666667 0 0 0 1 0 0 1.5
96 0.8779202 0.8779202 0.9917678 1 0.001536049 0 0.3246795 0 0 0.9763719 0 0 0 0 0.8779202 0.1544622 -0.08333333 0 0 0 1 0 0 1.5
97 0.8788698 0.8795715 1.006097 1 0.005316406 0 0.3572512 0 0 0.9763068 0 0.0007017544 0 0 0.8795715 0.1753196 0 0 0 0 0 0 0 1.5
98 0.8869232 0.8876558 1.001936 1 0.007281791 0 0.3233694 0 0 0.9931206 0 0.0007326007 0 0 0.8876558 0.2723433 0 0 0 0 0 0 0 1.5
99 0.8793281 0.88074 1.039722 1 0.001894601 0 0.3159103 0 0 0.986179 0 0.001411923 0 0 0.88074 0.1831484 0 0 0 0 0 0 0 1.5
100 0.8801303 0.8815955 0.9874207 1 0.005959211 0 0.3543986 0 0 0.9865193 0 0.001465201 0 0 0.8815955 0.2519363 -0.05555556 0 0 0 1 0 0 1.5
101 0.8878479 0.8885647 1.020282 1 0.004788099 0 0.3236165 0 0 0.9863719 0 0.0007168459 0 0 0.8885647 0.1542735 -0.08333333 0 0 0 1 0 0 1.5
102 0.8847079 0.8861731 1.03378 1 0.002522031 0 0.3303542 0 0 0.982426 0 0.001465201 0 0 0.8861731 0.2174011 0 0 0 0 0 0 0 1.5
103 0.8861961 0.8861961 0.9756851 1 0.003474649 0 0.3290739 0 0 0.9832854 0 0 0 0 0.8861961 0.1865929 -0.08333333 0 0 0 1 0 0 1.5
104 0.8849745 0.8849745 1.026798 1 0.004883859 0 0.3453972 0 0 0.9828258 0 0 0 0 0.8849745 0.1693596 0 0 0 0 0 0 0 1.5
105 0.888199 0.888199 1.008792 1 0.002371709 0 0.3282695 0 0 0.9830776 0 0 0 0 0.888199 0.172962 -0.1666667 0 0 0 1 0 0 1.5
106 0.8887215 0.8887215 0.9973878 1 0.004516738 0 0.3412064 0 0 0.9835633 0 0 0 0 0.8887215 0.1621762 -0.1666667 0 0 0 1 0 0 1.5
107 0.8860962 0.8868208 1.018903 1 0.002470906 0 0.3127217 0 0 0.9828456 0 0.0007246377 0 0 0.8868208 0.2340574 0 0 0 0 0 0 0 1.5
108 0.8849568 0.8849568 0.9933178 1 0.001942266 0 0.31982 0 0 0.9863719 0 0 0 0 0.8849568 0.1954521 -0.08333333 0 0 0 1 0 0 1.5
109 0.8851336 0.8865988 1.011675 1 0.003148716 0 0.3127543 0 0 0.9831704 0 0.001465201 0 0 0.8865988 0.2778768 0 0 0 0 0 0 0 1.5
110 0.886424 0.886424 0.9776238 1 0.001929723 0 0.3093836 0 0 0.9896483 0 0 0 0 0.886424 0.1186665 -0.1666667 0 0 0 1 0 0 1.5
111 0.8827961 0.8842613 0.982258 1 0.003921079 0 0.3224501 0 0 0.9896483 0 0.001465201 0 0 0.8842613 0.2540119 0 0 0 0 0 0 0 1.5
112 0.8838868 0.885352 1.004844 1 0.004038515 0 0.3042213 0 0 0.9829634 0 0.001465201 0 0 0.885352 0.2245812 0 0 0 0 0 0 0 1.5
113 0.8865175 0.8865175 1.015163 1 0.002280926 0 0.313549 0 0 0.9828258 0 0 0 0 0.8865175 0.156645 -0.08333333 0 0 0 1 0 0 1.5
114 0.8847178 0.8847178 0.9931201 1 0.00274032 0 0.3126691 0 0 0.9828066 0 0 0 0 0.8847178 0.1505641 -0.1666667 0 0 0 1 0 0 1.5
115 0.8854592 0.8854592 1.009341 1 0.004013367 0 0.3281406 0 0 0.9761678 0 0 0 0 0.8854592 0.1319019 0 0 0 0 0 0 0 1.5
116 0.8799321 0.8806567 1.036136 1 0.002891172 0 0.316328 0 0 0.982565 0 0.0007246377 0 0 0.8806567 0.2380344 0 0 0 0 0 0 0 1.5
117 0.8911404 0.8911404 0.9811772 1 0.00663957 0 0.3216194 0 0 0.9764955 0 0 0 0 0.8911404 0.2135686 0 0 0 0 0 0 0 1.5
118 0.8857794 0.8899842 1.003527 1 0.002481885 0 0.3317258 0 0.003472222 0.9859475 0 0.0007326007 0 0 0.8899842 0.2255302 0 0 0 0 0 0 0 1.5
119 0.8852542 0.8852542 0.9383252 1 0.006123145 0 0.3238922 0 0 0.9863719 0 0 0 0 0.8852542 0.1638547 0 0 0 0 0 0 0 1.5
120 0.8868467 0.8868467 1.02081 1 0.005695651 0 0.3147218 0 0 0.9863719 0 0 0 0 0.8868467 0.1550626 -0.08333333 0 0 0 1 0 0 1.5
121 0.8833633 0.8840879 1.00391 1 0.005634627 0 0.3020292 0 0 0.9794882 0 0.0007246377 0 0 0.8840879 0.2208144 -0.08333333 0 0 0 1 0 0 1.5
122 0.8852128 0.8898226 0.9880989 1 0.004105901 0 0.326765 0 0.003144654 0.9838613 0 0.001465201 0 0 0.8898226 0.2802375 0 0 0 0 0 0 0 1.5
123 0.8876217 0.8890869 1.003333 1 0.005302514 0 0.3084438 0 0 0.9865619 0 0.001465201 0 0 0.8890869 0.2696463 0 0 0 0 0 0 0 1.5
124 0.8865965 0.8907934 1.036474 1 0.003572698 0 0.309369 0 0.003472222 0.979701 0 0.0007246377 0 0 0.8907934 0.2375865 0 0 0 0 0 0 0 1.5
125 0.8877006 0.8884252 1.000257 1 0.001459429 0 0.3243994 0 0 0.9862948 0 0.0007246377 0 0 0.8884252 0.1554118 -0.08333333 0 0 0 1 0 0 1.5
126 0.8863636 0.8863636 1.028487 1 0.007604068 0 0.3227397 0 0 0.9794357 0 0 0 0 0.8863636 0.127496 0 0 0 0 0 0 0 1.5
127 0.8805295 0.8812621 0.988363 1 0.003305755 0 0.3403535 0 0 0.9862753 0 0.0007326007 0 0 0.8812621 0.1994601 0 0 0 0 0 0 0 1.5
128 0.8870168 0.890489 1.00537 1 0.00349429 0 0.324543 0 0.003472222 0.979492 0 0 0 0 0.890489 0.1590182 0 0 0 0 0 0 0 1.5
129 0.8867501 0.8882074 0.9962696 1 0.005827416 0 0.3190878 0 0 0.9900413 0 0.001457238 0 0 0.8882074 0.2007366 0 0 0 0 0 0 0 1.5
130 0.8849447 0.8849447 1.011044 1 0.00366012 0 0.3344469 0 0 0.9832272 0 0 0 0 0.8849447 0.1545576 -0.08333333 0 0 0 1 0 0 1.5
131 0.8837959 0.8837959 0.9599935 1 0.002279539 0 0.3134328 0 0 0.9832854 0 0 0 0 0.8837959 0.1947026 -0.25 0 0 0 2 0 0 1.5
132 0.8911404 0.8911404 0.9610494 1 0.005965376 0 0.3216194 0 0 0.9764955 0 0 0 0 0.8911404 0.2135686 0 0 0 0 0 0 0 1.5
133 0.8845366 0.8852613 1.00255 1 0.004302631 0 0.3080576 0 0 0.9794115 0 0.0007246377 0 0 0.8852613 0.2369636 0 0 0 0 0 0 0 1.5
134 0.8871696 0.8903747 0.9570543 1 0.006748264 0 0.3400846 0 0.003205128 0.9736046 0 0 0 0 0.8903747 0.2296856 0 0 0 0 0 0 0 1.5
135 0.8844609 0.8851935 0.9658831 1 0.002968862 0 0.3230162 0 0 0.9929078 0 0.0007326007 0 0 0.8851935 0.2497405 -0.08333333 0 0 0 1 0 0 1.5
136 0.88985 0.8905747 0.9732847 1 0.004104387 0 0.3332207 0 0 0.9896483 0 0.0007246377 0 0 0.8905747 0.2280387 0 0 0 0 0 0 0 1.5
137 0.8913672 0.8913672 1.013685 1 0.002659832 0 0.3266144 0 0 0.976233 0 0 0 0 0.8913672 0.2192846 0 0 0 0 0 0 0 1.5
138 0.8892728 0.8892728 0.9636969 1 0.004253565 0 0.3183057 0 0 0.9798168 0 0 0 0 0.8892728 0.158117 0 0 0 0 0 0 0 1.5
139 0.8897666 0.8904992 1.032439 1 0.003961901 0 0.325657 0 0 0.9928307 0 0.0007326007 0 0 0.8904992 0.2537236 0 0 0 0 0 0 0 1.5
140 0.8884684 0.8884684 0.9675157 1 0.004795306 0 0.3247591 0 0 0.9831023 0 0 0 0 0.8884684 0.2510011 0 0 0 0 0 0 0 1.5
141 0.886363 0.8870877 0.9944153 1 0.005332258 0 0.3218767 0 0 0.9863752 0 0.0007246377 0 0 0.8870877 0.2046026 0 0 0 0 0 0 0 1.5
142 0.8888482 0.8888482 0.9752638 1 0.006210342 0 0.3345816 0 0 0.9898526 0 0 0 0 0.8888482 0.2251581 0 0 0 0 0 0 0 1.5
143 0.8920741 0.8920741 0.9976597 1 0.005372519 0 0.3273979 0 0 0.9796402 0 0 0 0 0.8920741 0.2136623 0 0 0 0 0 0 0 1.5
144 0.8817502 0.8824749 0.9672244 1 0.002904876 0 0.3198292 0 0 0.986315 0 0.0007246377 0 0 0.8824749 0.2278174 0 0 0 0 0 0 0 1.5
145 0.8824935 0.8832261 0.983003 1 0.002722299 0 0.3056478 0 0 0.9895064 0 0.0007326007 0 0 0.8832261 0.2407544 -0.08333333 0 0 0 1 0 0 1.5
146 0.8891308 0.8891308 0.9741568 1 0.005347114 0 0.3122084 0 0 0.9757962 0 0 0 0 0.8891308 0.1754051 -0.05555556 0 0 0 1 0 0 1.5
147 0.8921599 0.8921599 0.9754318 1 0.005058401 0 0.3267746 0 0 0.9834302 0 0 0 0 0.8921599 0.2253565 -0.1666667 0 0 0 1 0 0 1.5
148 0.8894846 0.8894846 0.9911436 1 0.005866148 0 0.3268329 0 0 0.9765609 0 0 0 0 0.8894846 0.158013 0 0 0 0 0 0 0 1.5
149 0.8850694 0.885802 1.010647 1 0.004791737 0 0.3409979 0 0 0.9893617 0 0.0007326007 0 0 0.885802 0.2385911 0 0 0 0 0 0 0 1.5
150 0.8879866 0.8887113 0.9915246 1 0.001792394 0 0.3300085 0 0 0.9830696 0 0.0007246377 0 0 0.8887113 0.1624836 0 0 0 0 0 0 0 1.5
151 0.8908289 0.8908289 1.006165 1 0.002811483 0 0.3272275 0 0 0.9753346 0 0 0 0 0.8908289 0.1821712 0 0 0 0 0 0 0 1.5
152 0.8851187 0.8858433 1.008491 1 0.002864678 0 0.305625 0 0 0.9831732 0 0.0007246377 0 0 0.8858433 0.2874657 0 0 0 0 0 0 0 1.5
153 0.8879673 0.8879673 1.033291 1 0.005756334 0 0.3392372 0 0 0.9789279 0 0 0 0 0.8879673 0.1968725 -0.05555556 0 0 0 1 0 0 1.5
154 0.8863824 0.887115 1.011293 1 0.002369396 0 0.3158767 0 0 0.9865037 0 0.0007326007 0 0 0.887115 0.2783595 -0.1666667 0 0 0 1 0 0 1.5
155 0.8886861 0.8886861 0.9851882 1 0.004951104 0 0.3129202 0 0 0.9831833 0 0 0 0 0.8886861 0.2158014 0 0 0 0 0 0 0 1.5
156 0.8829527 0.8829527 0.9926035 1 0.00607483 0 0.3194654 0 0 0.983359 0 0 0 0 0.8829527 0.2444981 -0.05555556 0 0 0 1 0 0 1.5
157 0.887461 0.8881857 1.01318 1 0.002598231 0 0.3142005 0 0 0.9859601 0 0.0007246377 0 0 0.8881857 0.2135086 0 0 0 0 0 0 0 1.5
158 0.8845874 0.885312 0.9669025 1 0.002443045 0 0.3215555 0 0 0.9859571 0 0.0007246377 0 0 0.885312 0.2661573 0 0 0 0 0 0 0 1.5
159 0.886997 0.8877216 0.9822955 1 0.004858729 0 0.310945 0 0 0.9831704 0 0.0007246377 0 0 0.8877216 0.2369636 0 0 0 0 0 0 0 1.5
160 0.8911069 0.8911069 0.9822576 1 0.003307519 0 0.3173361 0 0 0.9764275 0 0 0 0 0.8911069 0.2137229 0 0 0 0 0 0 0 1.5
161 0.8827877 0.8835124 0.9705697 1 0.002314255 0 0.3284955 0 0 0.9862721 0 0.0007246377 0 0 0.8835124 0.2300881 -0.08333333 0 0 0 1 0 0 1.5
162 0.8880632 0.8880632 0.9953813 1 0.005902793 0 0.3195821 0 0 0.9831833 0 0 0 0 0.8880632 0.193127 -0.1666667 0 0 0 1 0 0 1.5
163 0.8897357 0.8912009 1.012091 1 0.006143571 0 0.315544 0 0 0.9829576 0 0.001465201 0 0 0.8912009 0.2728741 0 0 0 0 0 0 0 1.5
164 0.8908742 0.8908742 0.9888897 1 0.002870481 0 0.3262446 0 0 0.9865166 0 0 0 0 0.8908742 0.2181012 0 0 0 0 0 0 0 1.5
165 0.8802739 0.8817391 0.9938233 1 0.002670075 0 0.3253266 0 0 0.9897872 0 0.001465201 0 0 0.8817391 0.2306431 0 0 0 0 0 0 0 1.5
166 0.8870597 0.8877843 0.9899163 1 0.001797714 0 0.34254 0 0 0.986247 0 0.0007246377 0 0 0.8877843 0.2277901 0 0 0 0 0 0 0 1.5
167 0.8916612 0.8916612 1.011303 1 0.004248084 0 0.3108271 0 0 0.9798939 0 0 0 0 0.8916612 0.1970339 0 0 0 0 0 0 0 1.5
168 0.8856377 0.8863623 1.011048 1 0.002787229 0 0.330566 0 0 0.9859446 0 0.0007246377 0 0 0.8863623 0.2380982 0 0 0 0 0 0 0 1.5
169 0.8905147 0.8912394 0.9513588 1 0.003857391 0 0.3628148 0 0 0.9829576 0 0.0007246377 0 0 0.8912394 0.2583532 0 0 0 0 0 0 0 1.5
170 0.8831636 0.8838882 1.014606 1 0.002239441 0 0.3186765 0 0 0.9825529 0 0.0007246377 0 0 0.8838882 0.2207363 -0.08333333 0 0 0 1 0 0 1.5
171 0.8859021 0.8866267 0.9823188 1 0.004685092 0 0.3219912 0 0 0.986247 0 0.0007246377 0 0 0.8866267 0.2367506 0 0 0 0 0 0 0 1.5
172 0.8915361 0.8930013 0.9720871 1 0.004573955 0 0.3270421 0 0 0.9864952 0 0.001465201 0 0 0.8930013 0.2205309 0 0 0 0 0 0 0 1.5
173 0.8889273 0.8896519 1.001233 1 0.002634679 0 0.3032727 0 0 0.9831023 0 0.0007246377 0 0 0.8896519 0.2508468 0 0 0 0 0 0 0 1.5
174 0.8864246 0.8871493 0.9934588 1 0.001531501 0 0.3080234 0 0 0.9896483 0 0.0007246377 0 0 0.8871493 0.1814666 0 0 0 0 0 0 0 1.5
175 0.8911864 0.8911864 1.000261 1 0.003235257 0 0.3255406 0 0 0.9730077 0 0 0 0 0.8911864 0.2170592 0 0 0 0 0 0 0 1.5
176 0.8872778 0.8880024 1.018039 1 0.002230014 0 0.3249474 0 0 0.9855743 0 0.0007246377 0 0 0.8880024 0.2306344 -0.1666667 0 0 0 1 0 0 1.5
177 0.8894032 0.8901278 0.9684178 1 0.00471359 0 0.3290457 0 0 0.9865619 0 0.0007246377 0 0 0.8901278 0.2690513 0 0 0 0 0 0 0 1.5
178 0.8881654 0.8912518 0.9725341 1 0.006275218 0 0.3284035 0 0.00308642 0.9704812 0 0 0 0 0.8912518 0.2137524 0 0 0 0 0 0 0 1.5
179 0.8863752 0.8870999 1.001594 1 0.00336182 0 0.3316672 0 0 0.9899154 0 0.0007246377 0 0 0.8870999 0.1920547 0 0 0 0 0 0 0 1.5
180 0.8822652 0.8829978 0.9859657 1 0.002754078 0 0.3062679 0 0 0.9929078 0 0.0007326007 0 0 0.8829978 0.2579359 -0.08333333 0 0 0 1 0 0 1.5
181 0.8899638 0.8899638 0.9713274 1 0.003824371 0 0.3343599 0 0 0.986829 0 0 0 0 0.8899638 0.1697592 -0.1666667 0 0 0 1 0 0 1.5
182 0.8855884 0.8855884 0.9903903 1 0.001825628 0 0.3066928 0 0 0.9830167 0 0 0 0 0.8855884 0.177371 -0.08333333 0 0 0 1 0 0 1.5
183 0.8885849 0.8893175 0.9876653 1 0.005232541 0 0.3199333 0 0 0.9899759 0 0.0007326007 0 0 0.8893175 0.2887858 0 0 0 0 0 0 0 1.5
184 0.8853626 0.8860872 1.005864 1 0.001827439 0 0.3171867 0 0 0.9860252 0 0.0007246377 0 0 0.8860872 0.2667766 0 0 0 0 0 0 0 1.5
185 0.8916956 0.8916956 0.986119 1 0.005530009 0 0.308424 0 0 0.9799706 0 0 0 0 0.8916956 0.216514 0 0 0 0 0 0 0 1.5
186 0.8866317 0.8873643 0.9780633 1 0.002995503 0 0.3135153 0 0 0.9861081 0 0.0007326007 0 0 0.8873643 0.2677646 0 0 0 0 0 0 0 1.5
187 0.886058 0.886058 1.0092 1 0.004543689 0 0.3257261 0 0 0.9899759 0 0 0 0 0.886058 0.2546226 0 0 0 0 0 0 0 1.5
188 0.8869408 0.8876654 0.9910052 1 0.003496296 0 0.3207181 0 0 0.9865037 0 0.0007246377 0 0 0.8876654 0.2690253 0 0 0 0 0 0 0 1.5
189 0.890302 0.890302 1.010504 1 0.002294789 0 0.3173463 0 0 0.9829705 0 0 0 0 0.890302 0.2163245 0 0 0 0 0 0 0 1.5
190 0.8893139 0.8900308 1.002381 1 0.003936787 0 0.3256333 0 0 0.9863832 0 0.0007168459 0 0 0.8900308 0.1974623 0 0 0 0 0 0 0 1.5
191 0.8886321 0.8893647 1.015909 1 0.002314783 0 0.3201129 0 0 0.9931206 0 0.0007326007 0 0 0.8893647 0.2574952 0 0 0 0 0 0 0 1.5
192 0.8912804 0.8912804 0.9820948 1 0.005115806 0 0.3239429 0 0 0.9765538 0 0 0 0 0.8912804 0.2135235 0 0 0 0 0 0 0 1.5
193 0.8908005 0.8908005 0.982281 1 0.005638324 0 0.3156455 0 0 0.98344 0 0 0 0 0.8908005 0.2498331 0 0 0 0 0 0 0 1.5
194 0.8880373 0.8887619 0.983284 1 0.005809519 0 0.3126542 0 0 0.9895803 0 0.0007246377 0 0 0.8887619 0.27759 0 0 0 0 0 0 0 1.5
195 0.8861029 0.8861029 0.9733483 1 0.006921193 0 0.3233663 0 0 0.9832513 0 0 0 0 0.8861029 0.1932826 0 0 0 0 0 0 0 1.5
196 0.8894198 0.8901445 0.9876537 1 0.004316344 0 0.2960029 0 0 0.9830343 0 0.0007246377 0 0 0.8901445 0.2618104 0 0 0 0 0 0 0 1.5
197 0.887623 0.887623 1.018043 1 0.001610232 0 0.3367781 0 0 0.979875 0 0 0 0 0.887623 0.1728709 0 0 0 0 0 0 0 1.5
198 0.8915417 0.8915417 0.9897248 1 0.005517174 0 0.3072198 0 0 0.9800386 0 0 0 0 0.8915417 0.2165952 0 0 0 0 0 0 0 1.5
199 0.8930669 0.8930669 0.9678327 1 0.001786968 0 0.3170367 0 0 0.9865166 0 0 0 0 0.8930669 0.2184493 0 0 0 0 0 0 0 1.5
200 0.8888646 0.8895892 0.976943 1 0.005800056 0 0.3157667 0 0 0.9795592 0 0.0007246377 0 0 0.8895892 0.2571606 0 0 0 0 0 0 0 1.5
201 0.8864411 0.8879063 0.9666571 1 0.007236499 0 0.3368412 0 0 0.9798838 0 0.001465201 0 0 0.8879063 0.2500416 0 0 0 0 0 0 0 1.5
202 0.8920406 0.8920406 1.010315 1 0.004869224 0 0.3231145 0 0 0.9795721 0 0 0 0 0.8920406 0.2138167 0 0 0 0 0 0 0 1.5
203 0.891093 0.891093 0.9877297 1 0.003900925 0 0.3184553 0 0 0.9765538 0 0 0 0 0.891093 0.213759 0 0 0 0 0 0 0 1.5
204 0.8910162 0.8910162 0.9740253 1 0.004171379 0 0.3442908 0 0 0.9830965 0 0 0 0 0.8910162 0.2411915 0 0 0 0 0 0 0 1.5
205 0.8868058 0.8875384 1.018272 1 0.002544856 0 0.3019719 0 0 0.9896483 0 0.0007326007 0 0 0.8875384 0.2232426 0 0 0 0 0 0 0 1.5
206 0.8863344 0.8870591 0.9825435 1 0.003369826 0 0.3177552 0 0 0.9864357 0 0.0007246377 0 0 0.8870591 0.2614636 -0.1666667 0 0 0 1 0 0 1.5
207 0.8855939 0.8855939 0.9881687 1 0.003324876 0 0.3053795 0 0 0.9795477 0 0 0 0 0.8855939 0.1790938 -0.08333333 0 0 0 1 0 0 1.5
208 0.8875041 0.8875041 1.005809 1 0.003017165 0 0.3248827 0 0 0.9931206 0 0 0 0 0.8875041 0.2191761 -0.05555556 0 0 0 1 0 0 1.5
209 0.8879717 0.8887043 0.9756411 1 0.002497451 0 0.3024659 0 0 0.9930525 0 0.0007326007 0 0 0.8887043 0.3053387 0 0 0 0 0 0 0 1.5
210 0.8905609 0.8905609 0.9738756 1 0.004746924 0 0.3175119 0 0 0.9765538 0 0 0 0 0.8905609 0.213759 0 0 0 0 0 0 0 1.5
211 0.8914178 0.8914178 0.9947444 1 0.003071439 0 0.3070104 0 0 0.9833066 0 0 0 0 0.8914178 0.2150056 0 0 0 0 0 0 0 1.5
212 0.8897648 0.8904894 0.9982409 1 0.004228504 0 0.3263945 0 0 0.9895803 0 0.0007246377 0 0 0.8904894 0.2694179 0 0 0 0 0 0 0 1.5
213 0.8881917 0.8881917 1.024863 1 0.005004676 0 0.3232302 0 0 0.9799833 0 0 0 0 0.8881917 0.1594282 0 0 0 0 0 0 0 1.5
214 0.8835266 0.8842592 0.9617433 1 0.002894299 0 0.3065342 0 0 0.9827039 0 0.0007326007 0 0 0.8842592 0.256891 0 0 0 0 0 0 0 1.479809
215 0.8894366 0.8908859 1.009003 1 0.006264724 0 0.3166407 0 0 0.9896483 0 0.001449275 0 0 0.8908859 0.2277334 0 0 0 0 0 0 0 1.5
216 0.8802981 0.8810228 0.9700564 1 0.001968016 0 0.3081838 0 0 0.9795464 0 0.0007246377 0 0 0.8810228 0.2374197 -0.08333333 0 0 0 1 0 0 1.5
217 0.8897648 0.8904894 0.9962096 1 0.004969604 0 0.3172618 0 0 0.9826359 0 0.0007246377 0 0 0.8904894 0.2574087 0 0 0 0 0 0 0 1.5
218 0.8832694 0.8832694 0.9813065 1 0.00207062 0 0.3170638 0 0 0.9863719 0 0 0 0 0.8832694 0.195026 -0.08333333 0 0 0 1 0 0 1.452426
219 0.8878885 0.8878885 0.9512096 1 0.003572074 0 0.3269259 0 0 0.9833115 0 0 0 0 0.8878885 0.1608244 0 0 0 0 0 0 0 1.5
220 0.891539 0.891539 0.9586883 1 0.004342107 0 0.3325749 0 0 0.98344 0 0 0 0 0.891539 0.2255044 0 0 0 0 0 0 0 1.5
221 0.8912321 0.8912321 0.9944084 1 0.003491662 0 0.3324083 0 0 0.98344 0 0 0 0 0.8912321 0.2256403 0 0 0 0 0 0 0 1.5
222 0.8924755 0.8924755 0.9973613 1 0.004140403 0 0.3129983 0 0 0.9831833 0 0 0 0 0.8924755 0.2166889 0 0 0 0 0 0 0 1.5
223 0.8885965 0.8885965 0.9807655 1 0.0053505 0 0.3477178 0 0 0.9868313 0 0 0 0 0.8885965 0.2505204 -0.05555556 0 0 0 1 0 0 1.5
224 0.88699 0.8877226 1.019833 1 0.005227216 0 0.3383267 0 0 0.9861022 0 0.0007326007 0 0 0.8877226 0.2463906 0 0 0 0 0 0 0 1.5
225 0.8864109 0.8871435 0.951257 1 0.00597129 0 0.3232635 0 0 0.9831597 0 0.0007326007 0 0 0.8871435 0.2209854 0 0 0 0 0 0 0 1.5
226 0.8866534 0.8866534 0.9613336 1 0.001508172 0 0.3167155 0 0 0.9800386 0 0 0 0 0.8866534 0.1847356 0 0 0 0 0 0 0 1.5
227 0.8910539 0.8910539 0.9682777 1 0.005465051 0 0.3118307 0 0 0.9796955 0 0 0 0 0.8910539 0.2134657 0 0 0 0 0 0 0 1.5
228 0.8854758 0.8886205 0.9509209 1 0.005235007 0 0.3148596 0 0.003144654 0.9767323 0 0 0 0 0.8886205 0.2173545 0 0 0 0 0 0 0 1.5
229 0.8859493 0.8866819 0.9499748 1 0.004449098 0 0.3054697 0 0 0.9830315 0 0.0007326007 0 0 0.8866819 0.2207139 0 0 0 0 0 0 0 1.5
230 0.8818922 0.8826168 1.011382 1 0.001584728 0 0.3105692 0 0 0.9894356 0 0.0007246377 0 0 0.8826168 0.2379663 -0.08333333 0 0 0 1 0 0 1.5
231 0.8911453 0.8911453 0.950282 1 0.005397023 0 0.3114721 0 0 0.9833648 0 0 0 0 0.8911453 0.2160574 0 0 0 0 0 0 0 1.5
232 0.8905614 0.8905614 0.9792892 1 0.004212864 0 0.3125321 0 0 0.9797635 0 0 0 0 0.8905614 0.2042065 0 0 0 0 0 0 0 1.5
233 0.8819843 0.8827169 0.9909452 1 0.002898584 0 0.3139872 0 0 0.9861051 0 0.0007326007 0 0 0.8827169 0.2364902 -0.08333333 0 0 0 1 0 0 1.5
234 0.8870748 0.8870748 0.9697156 1 0.002192 0 0.3161434 0 0 0.9832854 0 0 0 0 0.8870748 0.1545126 -0.08333333 0 0 0 1 0 0 1.5
235 0.8879375 0.8886622 0.960629 1 0.004149702 0 0.3143917 0 0 0.9832259 0 0.0007246377 0 0 0.8886622 0.204351 0 0 0 0 0 0 0 1.5
236 0.891626 0.891626 0.9667087 1 0.0032312 0 0.329393 0 0 0.9867662 0 0 0 0 0.891626 0.2252021 0 0 0 0 0 0 0 1.5
237 0.8909367 0.8916613 0.9710694 1 0.002221465 0 0.3063265 0 0 0.9900341 0 0.0007246377 0 0 0.8916613 0.2787887 0 0 0 0 0 0 0 1.5
238 0.8915481 0.8915481 1.003476 1 0.004571323 0 0.3238159 0 0 0.9796402 0 0 0 0 0.8915481 0.2045574 0 0 0 0 0 0 0 1.5
239 0.8866282 0.8873528 0.9640397 1 0.005846801 0 0.3088792 0 0 0.986247 0 0.0007246377 0 0 0.8873528 0.2600982 0 0 0 0 0 0 0 1.5
240 0.8845575 0.8860227 0.9904965 1 0.00493973 0 0.3130406 0 0 0.9793376 0 0.001465201 0 0 0.8860227 0.2505326 0 0 0 0 0 0 0 1.5
241 0.8881863 0.8889189 0.9930742 1 0.006054024 0 0.3089779 0 0 0.9830315 0 0.0007326007 0 0 0.8889189 0.27685 0 0 0 0 0 0 0 1.5
242 0.8888425 0.8895672 0.978129 1 0.004828067 0 0.3215352 0 0 0.9866273 0 0.0007246377 0 0 0.8895672 0.2145501 0 0 0 0 0 0 0 1.5
243 0.8897648 0.8904894 1.002252 1 0.005521945 0 0.3091692 0 0 0.9829137 0 0.0007246377 0 0 0.8904894 0.2584728 0 0 0 0 0 0 0 1.5
244 0.8911069 0.8911069 0.9723598 1 0.006161173 0 0.3173361 0 0 0.9764275 0 0 0 0 0.8911069 0.2137229 0 0 0 0 0 0 0 1.5
245 0.8851287 0.8882733 0.9835277 1 0.002760138 0 0.3366957 0 0.003144654 0.9770104 0 0 0 0 0.8882733 0.1839422 0 0 0 0 0 0 0 1.5
246 0.891898 0.891898 0.9906182 1 0.003565376 0 0.3316957 0 0 0.9798939 0 0 0 0 0.891898 0.2291143 0 0 0 0 0 0 0 1.5
247 0.8862268 0.8869515 0.9638176 1 0.006521489 0 0.3232788 0 0 0.9827039 0 0.0007246377 0 0 0.8869515 0.2570716 0 0 0 0 0 0 0 1.5
248 0.8849078 0.8849078 0.9822079 1 0.001053931 0 0.3247741 0 0 0.9863719 0 0 0 0 0.8849078 0.2025135 -0.08333333 0 0 0 1 0 0 1.5
249 0.890279 0.890279 0.961906 1 0.005311312 0 0.3200115 0 0 0.9798841 0 0 0 0 0.890279 0.1622843 0 0 0 0 0 0 0 1.5
250 0.8864026 0.8913402 0.9917545 1 0.002131603 0 0.315521 0 0.003472222 0.9794693 0 0.001465378 0 0 0.8913402 0.1823406 0 0 0 0 0 0 0 1.5
251 0.8914603 0.8914603 0.9990239 1 0.004264655 0 0.3090504 0 0 0.9764245 0 0 0 0 0.8914603 0.2185076 0 0 0 0 0 0 0 1.5
252 0.8846752 0.8846752 0.9754287 1 0.004576968 0 0.3137324 0 0 0.9829705 0 0 0 0 0.8846752 0.1774511 -0.08333333 0 0 0 1 0 0 1.5
253 0.8885531 0.8892777 0.9922767 1 0.002795939 0 0.3135522 0 0 0.9895803 0 0.0007246377 0 0 0.8892777 0.2770742 0 0 0 0 0 0 0 1.5
254 0.8865344 0.8865344 0.9757217 1 0.002642948 0 0.320152 0 0 0.9796402 0 0 0 0 0.8865344 0.2043998 0 0 0 0 0 0 0 1.5
255 0.8874624 0.8889276 0.9728622 1 0.00256229 0 0.3031937 0 0 0.9831606 0 0.001465201 0 0 0.8889276 0.2591187 0 0 0 0 0 0 0 1.5
256 0.8894653 0.8894653 0.984504 1 0.002956942 0 0.3310594 0 0 0.9895064 0 0 0 0 0.8894653 0.2427746 -0.05555556 0 0 0 1 0 0 1.5
257 0.8894926 0.8902172 1.003047 1 0.00395293 0 0.3251043 0 0 0.9897137 0 0.0007246377 0 0 0.8902172 0.2022399 0 0 0 0 0 0 0 1.5
258 0.8892722 0.8899969 1.012812 1 0.003868538 0 0.3179632 0 0 0.9827039 0 0.0007246377 0 0 0.8899969 0.2481494 0 0 0 0 0 0 0 1.5
259 0.8899096 0.8906422 1.013941 1 0.005793183 0 0.3017841 0 0 0.9899759 0 0.0007326007 0 0 0.8906422 0.2567054 0 0 0 0 0 0 0 1.5
260 0.891134 0.891134 0.9900025 1 0.004381019 0 0.3133342 0 0 0.983493 0 0 0 0 0.891134 0.1603573 0 0 0 0 0 0 0 1.5
261 0.8867266 0.8889327 0.97795 1 0.006180508 0 0.3243961 0 0 0.9865534 0 0.002206119 0 0 0.8889327 0.2034974 0 0 0 0 0 0 0 1.5
262 0.8859732 0.8866978 1.001551 1 0.002224638 0 0.3181821 0 0 0.9929817 0 0.0007246377 0 0 0.8866978 0.2518058 0 0 0 0 0 0 0 1.5
263 0.8825617 0.8832863 0.951743 1 0.002645201 0 0.3186321 0 0 0.9830343 0 0.0007246377 0 0 0.8832863 0.228674 0 0 0 0 0 0 0 1.5
264 0.8852875 0.8860201 0.9971568 1 0.002519147 0 0.3269229 0 0 0.9895803 0 0.0007326007 0 0 0.8860201 0.2781464 -0.1666667 0 0 0 1 0 0 1.5
265 0.885241 0.8867062 0.9808783 1 0.005078164 0 0.3276334 0 0 0.9895803 0 0.001465201 0 0 0.8867062 0.2691617 0 0 0 0 0 0 0 1.5
266 0.8846313 0.8846313 0.9541803 1 0.002282104 0 0.3186579 0 0 0.9830385 0 0 0 0 0.8846313 0.1544622 -0.08333333 0 0 0 1 0 0 1.5
267 0.8828529 0.8867222 0.9784095 1 0.002708054 0 0.330843 0 0.003144654 0.9800741 0 0.0007246377 0 0 0.8867222 0.2275342 0 0 0 0 0 0 0 1.5
268 0.886936 0.8876607 0.9563627 1 0.005938662 0 0.3361555 0 0 0.9861022 0 0.0007246377 0 0 0.8876607 0.271001 0 0 0 0 0 0 0 1.5
269 0.8935958 0.8935958 0.9909829 1 0.003788789 0 0.3247868 0 0 0.9864298 0 0 0 0 0.8935958 0.2186816 0 0 0 0 0 0 0 1.5
270 0.8907735 0.8907735 0.9835075 1 0.006911553 0 0.3120257 0 0 0.9765692 0 0 0 0 0.8907735 0.2158104 0 0 0 0 0 0 0 1.5
271 0.8874912 0.8889727 0.9878455 1 0.003946378 0 0.3244774 0 0 0.9899759 0 0.001481481 0 0 0.8889727 0.2885502 0 0 0 0 0 0 0 1.5
272 0.8862763 0.8877335 0.9949144 1 0.004246516 0 0.3213997 0 0 0.978945 0 0.001457238 0 0 0.8877335 0.2331532 0 0 0 0 0 0 0 1.5
273 0.8923793 0.8923793 0.9912265 1 0.002534861 0 0.3292439 0 0 0.9829576 0 0 0 0 0.8923793 0.2284038 0 0 0 0 0 0 0 1.5
274 0.8847728 0.8855136 1.010627 1 0.005730308 0 0.3150619 0 0 0.9830285 0 0.0007407407 0 0 0.8855136 0.2408255 -0.05555556 0 0 0 1 0 0 1.5
275 0.8912505 0.8912505 0.9941785 1 0.00421124 0 0.3042987 0 0 0.9832968 0 0 0 0 0.8912505 0.2162117 0 0 0 0 0 0 0 1.5
276 0.8832547 0.884712 0.9955979 1 0.002991541 0 0.3388821 0 0 0.9858895 0 0.001457238 0 0 0.884712 0.2132661 0 0 0 0 0 0 0 1.5
277 0.8889975 0.8897221 1.005283 1 0.006931657 0 0.3076758 0 0 0.9865746 0 0.0007246377 0 0 0.8897221 0.2691228 0 0 0 0 0 0 0 1.5
278 0.888904 0.888904 0.9759728 1 0.006782177 0 0.3050426 0 0 0.9863859 0 0 0 0 0.888904 0.2165062 -0.1666667 0 0 0 1 0 0 1.5
279 0.8886982 0.8886982 1.003354 1 0.003004264 0 0.3237921 0 0 0.9832486 0 0 0 0 0.8886982 0.1611552 0 0 0 0 0 0 0 1.5
280 0.884938 0.884938 0.9668261 1 0.002327945 0 0.3226775 0 0 0.9832854 0 0 0 0 0.884938 0.1788058 -0.08333333 0 0 0 1 0 0 1.5
281 0.8893203 0.8893203 0.9820669 1 0.001789342 0 0.3114693 0 0 0.9831833 0 0 0 0 0.8893203 0.2116478 0 0 0 0 0 0 0 1.5
282 0.8886982 0.8886982 1.019532 1 0.007144463 0 0.3201918 0 0 0.9899759 0 0 0 0 0.8886982 0.2377013 0 0 0 0 0 0 0 1.5
283 0.8843082 0.8857734 1.030185 1 0.004127934 0 0.3159861 0 0 0.9758654 0 0.001465201 0 0 0.8857734 0.2401025 0 0 0 0 0 0 0 1.5
284 0.8876814 0.8911536 0.9911116 1 0.003911808 0 0.3151796 0 0.003472222 0.9799052 0 0 0 0 0.8911536 0.1939945 0 0 0 0 0 0 0 1.5
285 0.8913344 0.8913344 1.015536 1 0.005369974 0 0.3230514 0 0 0.9764925 0 0 0 0 0.8913344 0.1972283 0 0 0 0 0 0 0 1.5
286 0.8902253 0.89095 1.013725 1 0.005554538 0 0.3047425 0 0 0.9899759 0 0.0007246377 0 0 0.89095 0.2720874 0 0 0 0 0 0 0 1.5
287 0.8859343 0.8859343 1.013742 1 0.003278947 0 0.319094 0 0 0.9863719 0 0 0 0 0.8859343 0.1944244 -0.08333333 0 0 0 1 0 0 1.5
288 0.8877932 0.8885178 1.022217 1 0.003826517 0 0.3173043 0 0 0.9859603 0 0.0007246377 0 0 0.8885178 0.2125783 0 0 0 0 0 0 0 1.5
289 0.8886414 0.889366 0.9838981 1 0.0042837 0 0.3370174 0 0 0.9896483 0 0.0007246377 0 0 0.889366 0.2279815 0 0 0 0 0 0 0 1.5
290 0.8890008 0.8904501 1.009187 1 0.002319522 0 0.3138457 0 0 0.986179 0 0.001449275 0 0 0.8904501 0.2521488 0 0 0 0 0 0 0 1.5
291 0.8830207 0.8844859 0.9923714 1 0.003241574 0 0.3075962 0 0 0.9794115 0 0.001465201 0 0 0.8844859 0.2375322 0 0 0 0 0 0 0 1.5
292 0.8856937 0.8864183 0.9920265 1 0.001965414 0 0.3132153 0 0 0.986315 0 0.0007246377 0 0 0.8864183 0.1809213 0 0 0 0 0 0 0 1.5
293 0.889804 0.889804 0.9849684 1 0.00408694 0 0.323902 0 0 0.9832486 0 0 0 0 0.889804 0.1598744 0 0 0 0 0 0 0 1.5
294 0.8898372 0.8898372 1.009672 1 0.003980146 0 0.3504038 0 0 0.9828837 0 0 0 0 0.8898372 0.2045523 0 0 0 0 0 0 0 1.5
295 0.888943 0.8896756 1.01568 1 0.002793194 0 0.3072201 0 0 0.9863859 0 0.0007326007 0 0 0.8896756 0.2781539 0 0 0 0 0 0 0 1.5
296 0.8918715 0.8933367 0.9615312 1 0.005223942 0 0.3088192 0 0 0.9795562 0 0.001465201 0 0 0.8933367 0.2719823 0 0 0 0 0 0 0 1.5
297 0.8864741 0.8879393 0.9909715 1 0.003365389 0 0.3242409 0 0 0.9865619 0 0.001465201 0 0 0.8879393 0.24751 0 0 0 0 0 0 0 1.5
298 0.8802316 0.8816655 1.016299 1 0.001443763 0 0.3303636 0 0 0.9896483 0 0.001433858 0 0 0.8816655 0.20492 0 0 0 0 0 0 0 1.405233
299 0.8835424 0.884275 0.9673867 1 0.002739589 0 0.3188979 0 0 0.9861761 0 0.0007326007 0 0 0.884275 0.2766372 0 0 0 0 0 0 0 1.5
300 0.8885049 0.8885049 1.035854 1 0.005085043 0 0.325064 0 0 0.9897192 0 0 0 0 0.8885049 0.2134899 0 0 0 0 0 0 0 1.5
301 0.8829721 0.8851317 1.00109 1 0.001888671 0 0.3179677 0 0 0.9728893 0 0.002159646 0 0 0.8851317 0.1890144 0 0 0 0 0 0 0 1.5
302 0.8906721 0.8906721 0.992985 1 0.004365525 0 0.3328399 0 0 0.9798939 0 0 0 0 0.8906721 0.2067689 0 0 0 0 0 0 0 1.5
303 0.885713 0.8878516 1.001126 1 0.002808891 0 0.3144546 0 0 0.9794882 0 0.002138602 0 0 0.8878516 0.1889896 0 0 0 0 0 0 0 1.5
304 0.8897133 0.8897133 0.9919508 1 0.004871728 0 0.3160001 0 0 0.9834348 0 0 0 0 0.8897133 0.1604734 0 0 0 0 0 0 0 1.5
305 0.880444 0.8811686 0.9676259 1 0.001644236 0 0.3240117 0 0 0.9829817 0 0.0007246377 0 0 0.8811686 0.1813856 0 0 0 0 0 0 0 1.5
306 0.8868883 0.8883537 0.9737182 1 0.004117669 0 0.3211522 0 0 0.9828125 0 0.001465378 0 0 0.8883537 0.1828136 0 0 0 0 0 0 0 1.5
307 0.8925984 0.8925984 0.9846437 1 0.002819 0 0.3123868 0 0 0.9765507 0 0 0 0 0.8925984 0.2196673 0 0 0 0 0 0 0 1.5
308 0.8935 0.8935 1.012109 1 0.002167113 0 0.3163031 0 0 0.9863065 0 0 0 0 0.8935 0.2202059 0 0 0 0 0 0 0 1.5
309 0.8876349 0.8876349 0.9732391 1 0.002913222 0 0.3240488 0 0 0.9830158 0 0 0 0 0.8876349 0.1602362 0 0 0 0 0 0 0 1.292183
310 0.8835935 0.8850587 0.9740576 1 0.003843296 0 0.3327714 0 0 0.9895803 0 0.001465201 0 0 0.8850587 0.2171639 0 0 0 0 0 0 0 1.5
311 0.8857194 0.8871393 1.01064 1 0.003593623 0 0.3177643 0 0 0.9796811 0 0.001419886 0 0 0.8871393 0.209133 0 0 0 0 0 0 0 1.5
312 0.8812005 0.8826578 0.9925226 1 0.002546467 0 0.3269359 0 0 0.9858895 0 0.001457238 0 0 0.8826578 0.2374977 -0.1666667 0 0 0 1 0 0 1.5
313 0.8821037 0.8828283 1.007674 1 0.001515382 0 0.3443951 0 0 0.9860372 0 0.0007246377 0 0 0.8828283 0.2224646 -0.1666667 0 0 0 1 0 0 1.366089
314 0.8819064 0.8833716 1.00756 1 0.002069519 0 0.3104042 0 0 0.9827039 0 0.001465201 0 0 0.8833716 0.2283885 0 0 0 0 0 0 0 1.5
315 0.8885277 0.8885277 0.9992388 1 0.003715294 0 0.3332131 0 0 0.9799425 0 0 0 0 0.8885277 0.1855681 0 0 0 0 0 0 0 1.5
316 0.8888817 0.8896063 0.9621573 1 0.001849896 0 0.3132354 0 0 0.9896483 0 0.0007246377 0 0 0.8896063 0.2522253 0 0 0 0 0 0 0 1.5
317 0.8861537 0.8868783 1.01768 1 0.001695499 0 0.3183393 0 0 0.986179 0 0.0007246377 0 0 0.8868783 0.2372518 0 0 0 0 0 0 0 1.5
318 0.8883183 0.8883183 1.005832 1 0.001911927 0 0.3174154 0 0 0.9832513 0 0 0 0 0.8883183 0.1375639 0 0 0 0 0 0 0 1.5
319 0.8916055 0.8916055 1.024959 1 0.004906778 0 0.3060272 0 0 0.9862411 0 0 0 0 0.8916055 0.2361127 -0.1666667 0 0 0 1 0 0 1.5
320 0.8882866 0.8890112 0.9838253 1 0.001033216 0 0.3092228 0 0 0.9895803 0 0.0007246377 0 0 0.8890112 0.2377125 0 0 0 0 0 0 0 1.5
321 0.8898141 0.8912793 0.9885795 1 0.002278645 0 0.3140144 0 0 0.9830158 0 0.001465201 0 0 0.8912793 0.2730806 0 0 0 0 0 0 0 1.5
322 0.8883061 0.8897713 1.009882 1 0.003643947 0 0.30688 0 0 0.9829576 0 0.001465201 0 0 0.8897713 0.2312855 0 0 0 0 0 0 0 1.5
323 0.8927063 0.8927063 1.012114 1 0.002411807 0 0.3128481 0 0 0.9832201 0 0 0 0 0.8927063 0.2200671 0 0 0 0 0 0 0 1.5
324 0.8831507 0.8845266 1.000255 1 0.003946088 0 0.3436881 0 0 0.9797631 0 0.001375887 0 0 0.8845266 0.1694036 0 0 0 0 0 0 0 1.5
325 0.8910278 0.8910278 0.9823347 1 0.004253578 0 0.3104764 0 0 0.9867662 0 0 0 0 0.8910278 0.1931237 0 0 0 0 0 0 0 1.5
326 0.8908219 0.8915465 0.9670474 1 0.001664233 0 0.3033916 0 0 0.9895803 0 0.0007246377 0 0 0.8915465 0.2528487 0 0 0 0 0 0 0 1.5
327 0.8869474 0.8900921 0.9829833 1 0.006744271 0 0.3226526 0 0.003144654 0.9768657 0 0 0 0 0.8900921 0.1969137 0 0 0 0 0 0 0 1.5
328 0.8867629 0.8867629 1.009216 1 0.003354841 0 0.3090315 0 0 0.9862385 0 0 0 0 0.8867629 0.1761705 -0.08333333 0 0 0 1 0 0 1.5
329 0.8861957 0.8876609 0.9960076 1 0.002198992 0 0.3079089 0 0 0.9800934 0 0.001465201 0 0 0.8876609 0.2374279 0 0 0 0 0 0 0 1.5
330 0.8871835 0.8886487 0.9957374 1 0.003383768 0 0.3383233 0 0 0.9895803 0 0.001465201 0 0 0.8886487 0.2461913 0 0 0 0 0 0 0 1.5
331 0.8907812 0.8907812 1.013962 1 0.004684686 0 0.3267795 0 0 0.9829514 0 0 0 0 0.8907812 0.2021281 0 0 0 0 0 0 0 1.5
332 0.8904648 0.8904648 0.9515715 1 0.003307289 0 0.3248588 0 0 0.9797025 0 0 0 0 0.8904648 0.1630273 0 0 0 0 0 0 0 1.5
333 0.8858662 0.8865908 0.9860409 1 0.001569725 0 0.3166092 0 0 0.986247 0 0.0007246377 0 0 0.8865908 0.2283842 0 0 0 0 0 0 0 1.5
334 0.8854679 0.8869331 0.9779251 1 0.003208316 0 0.3070356 0 0 0.9800934 0 0.001465201 0 0 0.8869331 0.2373779 0 0 0 0 0 0 0 1.5
335 0.8823045 0.8837697 0.9707911 1 0.002970882 0 0.3385777 0 0 0.9831124 0 0.001465201 0 0 0.8837697 0.2573536 0 0 0 0 0 0 0 1.5
336 0.8850437 0.8857683 0.970416 1 0.002118006 0 0.3075739 0 0 0.9797592 0 0.0007246377 0 0 0.8857683 0.2772261 0 0 0 0 0 0 0 1.5
337 0.8912535 0.8912535 1.007799 1 0.002990363 0 0.3067573 0 0 0.9833648 0 0 0 0 0.8912535 0.2070787 0 0 0 0 0 0 0 1.5
338 0.8870528 0.8901974 0.9775144 1 0.004649446 0 0.3323626 0 0.003144654 0.9769138 0 0 0 0 0.8901974 0.2066508 0 0 0 0 0 0 0 1.5
339 0.8860231 0.8867104 1.028937 1 0.003112224 0 0.3236537 0 0 0.9833434 0 0.0006872852 0 0 0.8867104 0.2532346 -0.1666667 0 0 0 1 0 0 1.5
340 0.886451 0.8879162 0.979653 1 0.00414929 0 0.314011 0 0 0.9765473 0 0.001465201 0 0 0.8879162 0.2308433 0 0 0 0 0 0 0 1.5
341 0.8903797 0.8918449 1.014209 1 0.002468323 0 0.312293 0 0 0.9861022 0 0.001465201 0 0 0.8918449 0.2732693 0 0 0 0 0 0 0 1.5
342 0.8887945 0.8887945 0.9995948 1 0.003751518 0 0.319092 0 0 0.9798939 0 0 0 0 0.8887945 0.1876325 0 0 0 0 0 0 0 1.5
343 0.8920624 0.8920624 0.9971243 1 0.004264803 0 0.3039136 0 0 0.9867008 0 0 0 0 0.8920624 0.2281134 -0.1666667 0 0 0 1 0 0 1.5
344 0.8910787 0.8910787 1.032338 1 0.005297722 0 0.3130862 0 0 0.9764216 0 0 0 0 0.8910787 0.2096058 0 0 0 0 0 0 0 1.5
345 0.8870556 0.8870556 0.9682363 1 0.003764143 0 0.3141823 0 0 0.9797361 0 0 0 0 0.8870556 0.1771282 -0.08333333 0 0 0 1 0 0 1.5
346 0.8866767 0.8874014 0.9927338 1 0.002745241 0 0.3235833 0 0 0.9858163 0 0.0007246377 0 0 0.8874014 0.2498046 0 0 0 0 0 0 0 1.5
347 0.8929814 0.8929814 1.00539 1 0.003292673 0 0.3277415 0 0 0.9798939 0 0 0 0 0.8929814 0.2519361 0 0 0 0 0 0 0 1.5
348 0.8894162 0.8901409 0.9884933 1 0.001848175 0 0.3114098 0 0 0.9895803 0 0.0007246377 0 0 0.8901409 0.2619054 0 0 0 0 0 0 0 1.246058
349 0.8902263 0.8909589 0.9834485 1 0.002488576 0 0.3131407 0 0 0.9896512 0 0.0007326007 0 0 0.8909589 0.2789558 0 0 0 0 0 0 0 1.5
350 0.8917151 0.8917151 1.006515 1 0.002997761 0 0.3170809 0 0 0.9830385 0 0 0 0 0.8917151 0.2357629 0 0 0 0 0 0 0 1.5
351 0.8922009 0.8928882 0.9885006 1 0.003330378 0 0.3210365 0 0 0.9833434 0 0.0006872852 0 0 0.8928882 0.2622534 0 0 0 0 0 0 0 1.5
352 0.8827358 0.8834231 1.01892 1 0.002480649 0 0.3215764 0 0 0.9830724 0 0.0006872852 0 0 0.8834231 0.2089709 -0.08333333 0 0 0 1 0 0 1.5
353 0.8961361 0.8961361 0.9696942 1 0.004630714 0 0.3174555 0 0 0.9832201 0 0 0 0 0.8961361 0.2216646 0 0 0 0 0 0 0 1.5
354 0.8880639 0.8887731 1.025833 1 0.002834088 0 0.3117177 0 0 0.9798499 0 0.0007092199 0 0 0.8887731 0.1941483 0 0 0 0 0 0 0 1.5
355 0.8888899 0.8888899 1.007324 1 0.002841722 0 0.3236471 0 0 0.9760941 0 0 0 0 0.8888899 0.2100966 0 0 0 0 0 0 0 1.5
356 0.8870173 0.8883931 1.001755 1 0.002680003 0 0.3139468 0 0 0.9731592 0 0.001375887 0 0 0.8883931 0.1937752 0 0 0 0 0 0 0 1.5
357 0.887257 0.8879816 0.9694423 1 0.002266804 0 0.3122478 0 0 0.9861081 0 0.0007246377 0 0 0.8879816 0.2595193 0 0 0 0 0 0 0 1.5
358 0.8904025 0.8918677 1.017022 1 0.002619004 0 0.3124761 0 0 0.9826329 0 0.001465201 0 0 0.8918677 0.2630056 0 0 0 0 0 0 0 1.5
359 0.8913064 0.8913064 0.9882704 1 0.004783158 0 0.3078462 0 0 0.9764925 0 0 0 0 0.8913064 0.2185888 0 0 0 0 0 0 0 1.5
360 0.8859461 0.8866128 0.9893839 1 0.003336478 0 0.3455417 0 0 0.9795504 0 0.0006666667 0 0 0.8866128 0.1908682 0 0 0 0 0 0 0 1.5
361 0.8944924 0.8944924 0.9503341 1 0.003420074 0 0.3236126 0 0 0.9863527 0 0 0 0 0.8944924 0.2185985 0 0 0 0 0 0 0 1.5
362 0.8902645 0.8909518 0.9733047 1 0.003112969 0 0.3129908 0 0 0.9833434 0 0.0006872852 0 0 0.8909518 0.2628718 0 0 0 0 0 0 0 1.5
363 0.8900956 0.8900956 0.9875225 1 0.006075671 0 0.307205 0 0 0.9800386 0 0 0 0 0.8900956 0.2161403 0 0 0 0 0 0 0 1.5
364 0.8905323 0.8905323 1.005739 1 0.002434271 0 0.3084778 0 0 0.9799677 0 0 0 0 0.8905323 0.2062314 0 0 0 0 0 0 0 1.5
365 0.8881992 0.8881992 0.9911258 1 0.002465723 0 0.3125931 0 0 0.9833719 0 0 0 0 0.8881992 0.1604734 0 0 0 0 0 0 0 1.5
366 0.8888696 0.8888696 1.01787 1 0.001853172 0 0.324362 0 0 0.9834982 0 0 0 0 0.8888696 0.1696946 0 0 0 0 0 0 0 1.5
367 0.8866464 0.8881116 1.000248 1 0.004747642 0 0.310683 0 0 0.9764793 0 0.001465201 0 0 0.8881116 0.2393404 0 0 0 0 0 0 0 1.5
368 0.883813 0.8852782 0.9742182 1 0.003069366 0 0.3218056 0 0 0.9831704 0 0.001465201 0 0 0.8852782 0.2582843 0 0 0 0 0 0 0 1.5
369 0.8882534 0.8931908 0.982814 1 0.003706697 0 0.3279874 0 0.003472222 0.9730102 0 0.001465201 0 0 0.8931908 0.2399065 0 0 0 0 0 0 0 1.5
370 0.8882205 0.8916927 0.9879911 1 0.003806363 0 0.3333634 0 0.003472222 0.9795277 0 0 0 0 0.8916927 0.1952019 -0.1666667 0 0 0 1 0 0 1.5
371 0.8904292 0.8904292 0.9762021 1 0.004414411 0 0.3123775 0 0 0.9800968 0 0 0 0 0.8904292 0.2067548 0 0 0 0 0 0 0 1.5
372 0.8859588 0.887424 0.9937653 1 0.002709829 0 0.3354358 0 0 0.9764216 0 0.001465201 0 0 0.887424 0.2603296 0 0 0 0 0 0 0 1.5
373 0.8839209 0.8860528 0.9789386 1 0.003385771 0 0.3160905 0 0 0.9796243 0 0.002131868 0 0 0.8860528 0.2156922 0 0 0 0 0 0 0 1.5
374 0.8850173 0.8871628 0.9949359 1 0.004326399 0 0.3093757 0 0 0.9828926 0 0.002145474 0 0 0.8871628 0.2197158 0 0 0 0 0 0 0 1.5
375 0.8916046 0.8916046 0.9978195 1 0.002744928 0 0.3139604 0 0 0.9831833 0 0 0 0 0.8916046 0.2073485 0 0 0 0 0 0 0 1.5
376 0.8882572 0.8889818 0.9691619 1 0.003004933 0 0.3027537 0 0 0.9865037 0 0.0007246377 0 0 0.8889818 0.2284797 0 0 0 0 0 0 0 1.5
377 0.8884468 0.889912 1.000761 1 0.001513614 0 0.3241295 0 0 0.9861022 0 0.001465201 0 0 0.889912 0.2717817 0 0 0 0 0 0 0 1.5
378 0.885211 0.8859356 1.018844 1 0.001783418 0 0.3082376 0 0 0.9860342 0 0.0007246377 0 0 0.8859356 0.2210431 -0.08333333 0 0 0 1 0 0 1.5
379 0.8883669 0.8898321 0.9847663 1 0.004109331 0 0.3097048 0 0 0.9829576 0 0.001465201 0 0 0.8898321 0.2311653 0 0 0 0 0 0 0 1.5
380 0.886101 0.8868178 0.9685705 1 0.003460386 0 0.3106512 0 0 0.9796301 0 0.0007168459 0 0 0.8868178 0.2669605 0 0 0 0 0 0 0 1.5
381 0.891188 0.891188 0.9841691 1 0.004270503 0 0.3058104 0 0 0.9761549 0 0 0 0 0.891188 0.2190821 0 0 0 0 0 0 0 1.5
382 0.8863357 0.8878009 1.001715 1 0.002816249 0 0.3102324 0 0 0.9801517 0 0.001465201 0 0 0.8878009 0.2373828 0 0 0 0 0 0 0 1.5
383 0.8848107 0.886276 0.977522 1 0.003773541 0 0.3348985 0 0 0.9800257 0 0.001465201 0 0 0.886276 0.2579608 0 0 0 0 0 0 0 1.5
384 0.8871933 0.8879179 0.9832266 1 0.002447115 0 0.3168691 0 0 0.9865619 0 0.0007246377 0 0 0.8879179 0.2468055 0 0 0 0 0 0 0 1.5
385 0.8880931 0.8880931 0.9637279 1 0.006905527 0 0.310239 0 0 0.9864512 0 0 0 0 0.8880931 0.2153637 0 0 0 0 0 0 0 1.5
386 0.8858692 0.8865938 0.9864118 1 0.004117811 0 0.3114365 0 0 0.9865619 0 0.0007246377 0 0 0.8865938 0.2283736 0 0 0 0 0 0 0 1.5
387 0.8877063 0.8877063 0.9878879 1 0.004263503 0 0.336357 0 0 0.9802302 0 0 0 0 0.8877063 0.2133939 0 0 0 0 0 0 0 1.5
388 0.8837607 0.8858612 0.9895885 1 0.002757391 0 0.3056538 0 0 0.9831704 0 0.002100524 0 0 0.8858612 0.2130065 0 0 0 0 0 0 0 1.5
389 0.8910235 0.8924887 0.9922716 1 0.005643781 0 0.3241923 0 0 0.9798129 0 0.001465201 0 0 0.8924887 0.2549536 0 0 0 0 0 0 0 1.5
390 0.8887371 0.8922094 1.012427 1 0.006050358 0 0.3150004 0 0.003472222 0.9765692 0 0 0 0 0.8922094 0.1933448 0 0 0 0 0 0 0 1.5
391 0.8945767 0.8945767 1.009676 1 0.002591743 0 0.3180121 0 0 0.980199 0 0 0 0 0.8945767 0.1861803 0 0 0 0 0 0 0 1.5
392 0.890331 0.890331 0.9779105 1 0.00256846 0 0.303999 0 0 0.9867662 0 0 0 0 0.890331 0.1840168 0 0 0 0 0 0 0 1.5
393 0.887429 0.8888942 0.9662257 1 0.004992664 0 0.3061456 0 0 0.9799577 0 0.001465201 0 0 0.8888942 0.2605014 0 0 0 0 0 0 0 1.5
394 0.88687 0.8883352 0.9310764 1 0.003519041 0 0.321483 0 0 0.9728685 0 0.001465201 0 0 0.8883352 0.2763892 0 0 0 0 0 0 0 1.5
395 0.8821283 0.8835935 0.9622031 1 0.003924691 0 0.337555 0 0 0.9831124 0 0.001465201 0 0 0.8835935 0.257626 0 0 0 0 0 0 0 1.5
396 0.8898677 0.8913329 0.9846483 1 0.002830264 0 0.3095995 0 0 0.9829576 0 0.001465201 0 0 0.8913329 0.2312855 0 0 0 0 0 0 0 1.5
397 0.8836251 0.8850903 0.972147 1 0.004154844 0 0.3392723 0 0 0.9762229 0 0.001465201 0 0 0.8850903 0.2518309 0 0 0 0 0 0 0 1.5
398 0.8913924 0.8913924 0.9816183 1 0.005326243 0 0.3156616 0 0 0.9831618 0 0 0 0 0.8913924 0.1809314 0 0 0 0 0 0 0 1.5
399 0.8866585 0.8881237 1.030236 1 0.002144403 0 0.308389 0 0 0.9827009 0 0.001465201 0 0 0.8881237 0.2531915 0 0 0 0 0 0 0 1.5
400 0.888617 0.8920892 0.9724145 1 0.003857181 0 0.3446105 0 0.003472222 0.9729363 0 0 0 0 0.8920892 0.1874825 0 0 0 0 0 0 0 1.5
401 0.8813557 0.8834943 1.002834 1 0.005099723 0 0.3308935 0 0 0.9761549 0 0.002138602 0 0 0.8834943 0.2096552 0 0 0 0 0 0 0 1.5
402 0.8815848 0.8837234 0.9801429 1 0.002714527 0 0.3351267 0 0 0.9798997 0 0.002138602 0 0 0.8837234 0.2178812 0 0 0 0 0 0 0 1.5
403 0.8900001 0.8900001 1.005995 1 0.005635122 0 0.3086285 0 0 0.9800386 0 0 0 0 0.8900001 0.2062314 0 0 0 0 0 0 0 1.5
404 0.8921414 0.8927824 0.9805508 1 0.002214134 0 0.310628 0 0 0.9806005 0 0.0006410256 0 0 0.8927824 0.1847974 0 0 0 0 0 0 0 1.5
405 0.8848836 0.8863488 0.9618025 1 0.004781779 0 0.3250565 0 0 0.9766998 0 0.001465201 0 0 0.8863488 0.2592914 0 0 0 0 0 0 0 1.5
406 0.888405 0.8898702 0.9598575 1 0.003190832 0 0.3324644 0 0 0.9798129 0 0.001465201 0 0 0.8898702 0.2492517 0 0 0 0 0 0 0 1.5
407 0.8867132 0.8873604 0.9799262 1 0.002736202 0 0.3309471 0 0 0.9802172 0 0.0006472492 0 0 0.8873604 0.1583671 0 0 0 0 0 0 0 1.5
408 0.8860988 0.887564 0.9636445 1 0.002638429 0 0.3377593 0 0 0.9764799 0 0.001465201 0 0 0.887564 0.2602845 0 0 0 0 0 0 0 1.5
409 0.8910323 0.891699 0.9915364 1 0.004903008 0 0.3161905 0 0 0.9765605 0 0.0006666667 0 0 0.891699 0.1961396 -0.1666667 0 0 0 1 0 0 1.5
410 0.893568 0.8942926 0.9703553 1 0.002235307 0 0.3036961 0 0 0.9864939 0 0.0007246377 0 0 0.8942926 0.2702601 0 0 0 0 0 0 0 1.5
411 0.8840435 0.8861821 0.966349 1 0.003274235 0 0.3176964 0 0 0.9730779 0 0.002138602 0 0 0.8861821 0.1887176 0 0 0 0 0 0 0 1.5
412 0.8901338 0.8908506 0.9871779 1 0.003503161 0 0.322805 0 0 0.9795406 0 0.0007168459 0 0 0.8908506 0.2729729 0 0 0 0 0 0 0 1.5
413 0.8922373 0.8929619 0.9852317 1 0.003062161 0 0.3017605 0 0 0.9865037 0 0.0007246377 0 0 0.8929619 0.2619966 0 0 0 0 0 0 0 1.5
414 0.8865049 0.8872295 1.012083 1 0.00353301 0 0.3389936 0 0 0.9831124 0 0.0007246377 0 0 0.8872295 0.248277 0 0 0 0 0 0 0 1.5
415 0.8885337 0.8920059 1.003109 1 0.00515633 0 0.3171274 0 0.003472222 0.9766372 0 0 0 0 0.8920059 0.1846541 0 0 0 0 0 0 0 1.5
416 0.8880623 0.8895275 0.9751579 1 0.004165819 0 0.3083277 0 0 0.9795562 0 0.001465201 0 0 0.8895275 0.2531978 0 0 0 0 0 0 0 1.5
417 0.8901284 0.8915936 0.9739428 1 0.005191446 0 0.3124515 0 0 0.9798129 0 0.001465201 0 0 0.8915936 0.239803 0 0 0 0 0 0 0 1.5
418 0.8882983 0.8917706 1.013887 1 0.004756004 0 0.3177537 0 0.003472222 0.9730911 0 0 0 0 0.8917706 0.1866477 0 0 0 0 0 0 0 1.5
419 0.8906935 0.8906935 0.9745379 1 0.004813926 0 0.3312032 0 0 0.9794115 0 0 0 0 0.8906935 0.2098827 0 0 0 0 0 0 0 1.5
420 0.8923455 0.8930328 0.9900629 1 0.003227187 0 0.3149448 0 0 0.9868895 0 0.0006872852 0 0 0.8930328 0.2530178 0 0 0 0 0 0 0 1.5
421 0.8913711 0.8920584 0.972946 1 0.004588266 0 0.3361322 0 0 0.9791248 0 0.0006872852 0 0 0.8920584 0.1972479 0 0 0 0 0 0 0 1.5
422 0.8914196 0.8928848 0.9654068 1 0.003171928 0 0.3006391 0 0 0.9865037 0 0.001465201 0 0 0.8928848 0.2616144 0 0 0 0 0 0 0 1.5
423 0.8867896 0.8882548 0.9968764 1 0.002778511 0 0.3121053 0 0 0.9765473 0 0.001465201 0 0 0.8882548 0.2401837 0 0 0 0 0 0 0 1.5
424 0.8907625 0.8907625 0.9972035 1 0.002894833 0 0.3188434 0 0 0.9898526 0 0 0 0 0.8907625 0.2049584 0 0 0 0 0 0 0 1.5
425 0.8890029 0.8904681 0.974017 1 0.003571474 0 0.3133574 0 0 0.9829576 0 0.001465201 0 0 0.8904681 0.2403924 0 0 0 0 0 0 0 1.5
426 0.8872182 0.8886231 1.018627 1 0.002436578 0 0.3296204 0 0 0.9757136 0 0.00140491 0 0 0.8886231 0.1808915 0 0 0 0 0 0 0 1.5
427 0.8880635 0.8895128 0.9929198 1 0.004273065 0 0.3125581 0 0 0.9865619 0 0.001449275 0 0 0.8895128 0.2282569 0 0 0 0 0 0 0 1.5
428 0.8868387 0.8868387 0.98075 1 0.003770819 0 0.3186792 0 0 0.9768215 0 0 0 0 0.8868387 0.226633 0 0 0 0 0 0 0 1.5
429 0.8860804 0.8882123 0.9816126 1 0.003222178 0 0.3124996 0 0 0.9796243 0 0.002131868 0 0 0.8882123 0.2158123 0 0 0 0 0 0 0 1.5
430 0.8825638 0.8832884 1.005871 1 0.003940462 0 0.3233055 0 0 0.9830444 0 0.0007246377 0 0 0.8832884 0.1980377 0 0 0 0 0 0 0 1.5
431 0.892741 0.8934656 0.9803015 1 0.003655502 0 0.3083349 0 0 0.9865037 0 0.0007246377 0 0 0.8934656 0.2933693 0 0 0 0 0 0 0 1.5
432 0.8830077 0.8830077 0.9694 1 0.00192263 0 0.3186314 0 0 0.9797052 0 0 0 0 0.8830077 0.1545166 -0.08333333 0 0 0 1 0 0 1.5
433 0.8796297 0.8817752 0.9916028 1 0.002880395 0 0.318323 0 0 0.9758743 0 0.002145474 0 0 0.8817752 0.2208094 0 0 0 0 0 0 0 1.5
434 0.8879947 0.8886819 0.975859 1 0.003771623 0 0.3093389 0 0 0.9834881 0 0.0006872852 0 0 0.8886819 0.2348402 0 0 0 0 0 0 0 1.5
435 0.8876812 0.8891464 0.9748801 1 0.001791741 0 0.3082877 0 0 0.9865037 0 0.001465201 0 0 0.8891464 0.2375865 0 0 0 0 0 0 0 1.5
436 0.8864469 0.8913843 1.001531 1 0.003266831 0 0.3177245 0 0.003472222 0.9762131 0 0.001465201 0 0 0.8913843 0.2310068 0 0 0 0 0 0 0 1.5
437 0.8851603 0.8851603 0.975145 1 0.004683835 0 0.3153662 0 0 0.9767733 0 0 0 0 0.8851603 0.2022395 0 0 0 0 0 0 0 1.5
438 0.8874022 0.8895027 1.00405 1 0.003001361 0 0.3065663 0 0 0.9831704 0 0.002100524 0 0 0.8895027 0.237183 0 0 0 0 0 0 0 1.5
439 0.8941963 0.8941963 0.9992718 1 0.003356467 0 0.3074295 0 0 0.9798939 0 0 0 0 0.8941963 0.2113733 0 0 0 0 0 0 0 1.5
440 0.8860979 0.8875631 0.9795477 1 0.00351991 0 0.3460394 0 0 0.9768231 0 0.001465201 0 0 0.8875631 0.2582479 0 0 0 0 0 0 0 1.5
441 0.8829606 0.8836775 1.003115 1 0.00214742 0 0.3324327 0 0 0.9795123 0 0.0007168459 0 0 0.8836775 0.1510616 0 0 0 0 0 0 0 1.5
442 0.888538 0.8900032 0.9853122 1 0.005336519 0 0.3115543 0 0 0.9798838 0 0.001465201 0 0 0.8900032 0.2719098 0 0 0 0 0 0 0 1.5
443 0.8880434 0.8895086 0.9826989 1 0.00610567 0 0.3170504 0 0 0.9799577 0 0.001465201 0 0 0.8895086 0.2499872 0 0 0 0 0 0 0 1.5
444 0.8843541 0.885774 1.0109 1 0.002681297 0 0.3237654 0 0 0.966135 0 0.001419886 0 0 0.885774 0.1714914 0 0 0 0 0 0 0 1.5
445 0.8886755 0.8894002 0.976309 1 0.004430914 0 0.3080614 0 0 0.9865037 0 0.0007246377 0 0 0.8894002 0.277697 0 0 0 0 0 0 0 1.5
446 0.8844051 0.88652 0.9836378 1 0.00406626 0 0.3055658 0 0 0.9830343 0 0.002114884 0 0 0.88652 0.186304 0 0 0 0 0 0 0 1.5
447 0.8916452 0.8916452 0.9685677 1 0.005064333 0 0.3189446 0 0 0.9800172 0 0 0 0 0.8916452 0.1962888 0 0 0 0 0 0 0 1.5
448 0.8890029 0.8904681 0.9632428 1 0.003607885 0 0.3133574 0 0 0.9829576 0 0.001465201 0 0 0.8904681 0.2403924 0 0 0 0 0 0 0 1.5
449 0.8839126 0.8853778 0.9681441 1 0.002883268 0 0.3170733 0 0 0.9763492 0 0.001465201 0 0 0.8853778 0.2484564 0 0 0 0 0 0 0 1.5
450 0.8877405 0.8877405 1.003277 1 0.003917206 0 0.3330369 0 0 0.9802302 0 0 0 0 0.8877405 0.2136295 0 0 0 0 0 0 0 1.5
451 0.8872192 0.8886845 0.9653773 1 0.00301975 0 0.3036758 0 0 0.9831606 0 0.001465201 0 0 0.8886845 0.2596873 0 0 0 0 0 0 0 1.5
452 0.8880623 0.8895275 0.9989516 1 0.003250946 0 0.3072335 0 0 0.9794854 0 0.001465201 0 0 0.8895275 0.2531978 0 0 0 0 0 0 0 1.5
453 0.8883044 0.8917767 1.01664 1 0.003802984 0 0.331878 0 0.003472222 0.9798399 0 0 0 0 0.8917767 0.2074524 0 0 0 0 0 0 0 1.5
454 0.8827774 0.8849752 1.01693 1 0.002506849 0 0.3393251 0 0 0.9789292 0 0.002197802 0 0 0.8849752 0.2101357 0 0 0 0 0 0 0 1.5
455 0.8897228 0.891188 0.9525544 1 0.002929723 0 0.3092754 0 0 0.9896483 0 0.001465201 0 0 0.891188 0.2662362 0 0 0 0 0 0 0 1.5
456 0.8948683 0.8948683 0.992265 1 0.003696377 0 0.3132815 0 0 0.9799521 0 0 0 0 0.8948683 0.2104441 0 0 0 0 0 0 0 1.5
457 0.8873426 0.8888078 0.9747083 1 0.003267152 0 0.3101933 0 0 0.9865037 0 0.001465201 0 0 0.8888078 0.2282461 0 0 0 0 0 0 0 1.5
458 0.886854 0.8883032 0.9931153 1 0.004579336 0 0.3242158 0 0 0.9766764 0 0.001449275 0 0 0.8883032 0.2315167 0 0 0 0 0 0 0 1.5
459 0.8939869 0.8939869 0.9801807 1 0.003415259 0 0.332711 0 0 0.9827261 0 0 0 0 0.8939869 0.2252546 -0.1666667 0 0 0 1 0 0 1.5
460 0.8916826 0.8931478 0.9583965 1 0.002883444 0 0.3112885 0 0 0.9829576 0 0.001465201 0 0 0.8931478 0.2765416 0 0 0 0 0 0 0 1.5
461 0.8818771 0.8839919 0.9740159 1 0.004228301 0 0.3119251 0 0 0.9830343 0 0.002114884 0 0 0.8839919 0.186243 0 0 0 0 0 0 0 1.5
462 0.8926436 0.8933309 0.9949034 1 0.004073687 0 0.3152795 0 0 0.9801405 0 0.0006872852 0 0 0.8933309 0.2542894 0 0 0 0 0 0 0 1.5
463 0.887543 0.887543 0.9688483 1 0.00325965 0 0.3069831 0 0 0.976904 0 0 0 0 0.887543 0.1935787 -0.1666667 0 0 0 1 0 0 1.5
464 0.8890627 0.8897873 0.9890201 1 0.004152321 0 0.3106269 0 0 0.9865037 0 0.0007246377 0 0 0.8897873 0.2776302 0 0 0 0 0 0 0 1.5
465 0.8917276 0.8924523 0.9818213 1 0.002137325 0 0.3029209 0 0 0.9896483 0 0.0007246377 0 0 0.8924523 0.2149125 0 0 0 0 0 0 0 1.5
466 0.8851407 0.8857879 0.9960727 1 0.004003326 0 0.3191652 0 0 0.970484 0 0.0006472492 0 0 0.8857879 0.1574291 0 0 0 0 0 0 0 1.5
467 0.8879186 0.8893838 1.004625 1 0.002199334 0 0.3232926 0 0 0.9830158 0 0.001465201 0 0 0.8893838 0.271849 0 0 0 0 0 0 0 1.5
468 0.8882733 0.888998 0.9810093 1 0.00308345 0 0.3082609 0 0 0.9864357 0 0.0007246377 0 0 0.888998 0.2589563 0 0 0 0 0 0 0 1.5
469 0.8865421 0.8872667 0.9788196 1 0.003756495 0 0.3122081 0 0 0.9801517 0 0.0007246377 0 0 0.8872667 0.2279923 0 0 0 0 0 0 0 1.5
470 0.8937908 0.8937908 1.015659 1 0.003461227 0 0.3160935 0 0 0.9898526 0 0 0 0 0.8937908 0.2399744 0 0 0 0 0 0 0 1.5
471 0.8958695 0.8958695 0.9923593 1 0.002478286 0 0.3182876 0 0 0.9863065 0 0 0 0 0.8958695 0.242267 0 0 0 0 0 0 0 1.5
472 0.884316 0.8857812 0.9805508 1 0.004620256 0 0.3356058 0 0 0.9768231 0 0.001465201 0 0 0.8857812 0.2572694 0 0 0 0 0 0 0 1.5
473 0.8912793 0.8927445 0.9860113 1 0.003327992 0 0.3067978 0 0 0.9830158 0 0.001465201 0 0 0.8927445 0.2730806 0 0 0 0 0 0 0 1.5
474 0.8894896 0.8908731 0.9967426 1 0.004422436 0 0.3201739 0 0 0.9797507 0 0.001383513 0 0 0.8908731 0.214798 0 0 0 0 0 0 0 1.5
475 0.8876557 0.8891209 0.9985933 1 0.003107388 0 0.3269872 0 0 0.9829576 0 0.001465201 0 0 0.8891209 0.2503609 0 0 0 0 0 0 0 1.5
476 0.8883229 0.8897881 0.9868603 1 0.005134681 0 0.3111797 0 0 0.9764116 0 0.001465201 0 0 0.8897881 0.2617153 0 0 0 0 0 0 0 1.5
477 0.8882427 0.8903794 0.9589053 1 0.002960699 0 0.3151004 0 0 0.9828157 0 0.002136732 0 0 0.8903794 0.2344896 0 0 0 0 0 0 0 1.5
478 0.8809009 0.8830678 1.009589 1 0.0023248 0 0.3113859 0 0 0.9861761 0 0.002166956 0 0 0.8830678 0.2316707 0 0 0 0 0 0 0 1.5
479 0.8900217 0.8914119 0.9759056 1 0.002723086 0 0.3313534 0 0 0.9828833 0 0.001390247 0 0 0.8914119 0.176528 0 0 0 0 0 0 0 1.5
480 0.8821968 0.8821968 0.9842741 1 0.003596378 0 0.3229422 0 0 0.976836 0 0 0 0 0.8821968 0.1840312 0 0 0 0 0 0 0 1.5
481 0.8903188 0.8917023 1.000402 1 0.003828736 0 0.3193437 0 0 0.9797507 0 0.001383513 0 0 0.8917023 0.214798 0 0 0 0 0 0 0 1.5
482 0.8928313 0.8928313 0.9923015 1 0.00268933 0 0.3117828 0 0 0.9898526 0 0 0 0 0.8928313 0.1934777 0 0 0 0 0 0 0 1.5
483 0.8861439 0.8868685 0.9796001 1 0.003098397 0 0.3211345 0 0 0.9828343 0 0.0007246377 0 0 0.8868685 0.2632753 0 0 0 0 0 0 0 1.5
484 0.8868346 0.8882475 0.9744575 1 0.004505279 0 0.3341459 0 0 0.9797393 0 0.001412873 0 0 0.8882475 0.2015912 0 0 0 0 0 0 0 1.5
485 0.8870903 0.8885555 0.981734 1 0.00550233 0 0.3080512 0 0 0.9799577 0 0.001465201 0 0 0.8885555 0.2511609 0 0 0 0 0 0 0 1.5
486 0.8895232 0.8895232 1.019881 1 0.002556616 0 0.3144445 0 0 0.9829732 0 0 0 0 0.8895232 0.2262239 0 0 0 0 0 0 0 1.5
487 0.8794602 0.8809254 1.016293 1 0.002950614 0 0.308013 0 0 0.9761022 0 0.001465201 0 0 0.8809254 0.1918499 0 0 0 0 0 0 0 1.5
488 0.8852232 0.8852232 1.000963 1 0.002105865 0 0.3197318 0 0 0.9730965 0 0 0 0 0.8852232 0.2202778 0 0 0 0 0 0 0 1.5
489 0.8856053 0.8870705 0.9817616 1 0.003760815 0 0.3217193 0 0 0.979692 0 0.001465201 0 0 0.8870705 0.2400919 0 0 0 0 0 0 0 1.5
490 0.8949149 0.8949149 1.002289 1 0.002480918 0 0.312397 0 0 0.9798939 0 0 0 0 0.8949149 0.2111937 0 0 0 0 0 0 0 1.5
491 0.8860454 0.8860454 1.014304 1 0.004871943 0 0.3101614 0 0 0.9767662 0 0 0 0 0.8860454 0.1369876 0 0 0 0 0 0 0 1.5
492 0.8914935 0.8914935 0.9955251 1 0.002367111 0 0.3232772 0 0 0.9870131 0 0 0 0 0.8914935 0.1985709 0 0 0 0 0 0 0 1.5
493 0.8951512 0.8951512 0.9801806 1 0.004223282 0 0.3141698 0 0 0.9867079 0 0 0 0 0.8951512 0.2492845 0 0 0 0 0 0 0 1.5
494 0.8884961 0.8891371 1.004045 1 0.006313385 0 0.3202852 0 0 0.9805422 0 0.0006410256 0 0 0.8891371 0.1734277 0 0 0 0 0 0 0 1.5
495 0.8856363 0.8862712 0.9980017 1 0.003530073 0 0.3120541 0 0 0.9703099 0 0.0006349206 0 0 0.8862712 0.1530102 0 0 0 0 0 0 0 1.5
```

</details>

<details><summary>Haiku · 496 states</summary>

```text
id F R H ok J repel N Npen rep3 D2 Dpen cross emptyPen Hpen noE meter rhyme E0 575 pairs bad short empty peak
0 0.1874817 0.1874817 0.9770494 1 0.001295889 0 0.3392119 0 0 0.9863719 0 0 0 0 0.8801415 0.1874817 0 0 0 0 0 0 0 1.5
1 0.2079534 0.2094186 1.054756 1 0.002235644 0 0.3357371 0 0 0.979643 0 0.001465201 0 0 0.8743399 0.2094186 0 0 0 0 0 0 0 1.052481
2 0.2157497 0.2164743 1.055495 1 0.001724042 0 0.3267112 0 0 0.9825271 0 0.0007246377 0 0 0.8843742 0.2164743 0 0 0 0 0 0 0 1.5
3 0.1859113 0.1866359 0.9722312 1 0.001253296 0 0.3413661 0 0 0.979627 0 0.0007246377 0 0 0.8808919 0.1866359 0 0 0 0 0 0 0 1.5
4 0.2047727 0.2062379 0.972757 1 0.0009676109 0 0.3355218 0 0 0.9792882 0 0.001465201 0 0 0.8799378 0.2062379 0 0 0 0 0 0 0 1.369086
5 0.1906677 0.1938728 1.05366 1 0.001580065 0 0.3353913 0 0.003205128 0.9834979 0 0 0 0 0.8802408 0.1938728 -0.1666667 0 0 0 1 0 0 1.5
6 0.2192868 0.2200114 1.046005 1 0.001373001 0 0.3376093 0 0 0.9852297 0 0.0007246377 0 0 0.8804613 0.2200114 -0.1666667 0 0 0 1 0 0 1.177404
7 0.2326505 0.2341077 0.9726053 1 0.001156785 0 0.3163657 0 0 0.9861022 0 0.001457238 0 0 0.8828436 0.2341077 0 0 0 0 0 0 0 1.5
8 0.2139018 0.215367 0.9984795 1 0.001520879 0 0.3198647 0 0 0.986247 0 0.001465201 0 0 0.8842137 0.215367 0 0 0 0 0 0 0 1.5
9 0.2042336 0.2056988 1.070367 1 0.002624365 0 0.3368659 0 0 0.9856477 0 0.001465201 0 0 0.8762811 0.2056988 0 0 0 0 0 0 0 1.5
10 0.1817945 0.1832359 0.9302569 1 0.004592523 0 0.3092463 0 0 0.9861081 0 0.001441484 0 0 0.8750931 0.1832359 0 0 0 0 0 0 0 1.495575
11 0.2399728 0.2406974 0.9502572 1 0.002802125 0 0.3558585 0 0 0.9929817 0 0.0007246377 0 0 0.876653 0.2406974 0 0 0 0 0 0 0 1.428744
12 0.198605 0.1993297 1.004543 1 0.0009845417 0 0.3493056 0 0 0.9891938 0 0.0007246377 0 0 0.8773246 0.1993297 0 0 0 0 0 0 0 1.255415
13 0.1889091 0.1903663 0.998719 1 0.001192495 0 0.3172071 0 0 0.9854059 0 0.001457238 0 0 0.882772 0.1903663 0 0 0 0 0 0 0 1.487953
14 0.1965456 0.1972702 1.0272 1 0.001415529 0 0.3548742 0 0 0.9809562 0 0.0007246377 0 0 0.8824654 0.1972702 0 0 0 0 0 0 0 1.5
15 0.2149861 0.2149861 0.9741177 1 0.007989673 0 0.3089627 0 0 0.9831833 0 0 0 0 0.8874655 0.2149861 0 0 0 0 0 0 0 1.5
16 0.2407786 0.2407786 1.022746 1 0.001231604 0 0.3587089 0 0 0.9896483 0 0 0 0 0.8826922 0.2407786 0 0 0 0 0 0 0 1.046686
17 0.1944741 0.1959393 1.10209 1 0.00458527 0 0.3280105 0 0 0.9852297 0 0.001465201 0 0 0.8871668 0.1959393 0 0 0 0 0 0 0 1.262728
18 0.1858516 0.1858516 1.005929 1 0.000532297 0 0.3525758 0 0 0.982166 0 0 0 0 0.8802873 0.1858516 0 0 0 0 0 0 0 1.211218
19 0.2169786 0.2177033 1.044061 1 0.001598083 0 0.3215607 0 0 0.9816438 0 0.0007246377 0 0 0.8805536 0.2177033 0 0 0 0 0 0 0 1.5
20 0.2246496 0.2287076 1.000428 1 0.002277499 0 0.3231115 0 0.003333333 0.9728346 0 0.0007246377 0 0 0.8781871 0.2287076 0 0 0 0 0 0 0 1.5
21 0.2327796 0.2342448 1.02056 1 0.001477828 0 0.3275646 0 0 0.9891938 0 0.001465201 0 0 0.8825698 0.2342448 0 0 0 0 0 0 0 1.5
22 0.2451809 0.2459055 1.047138 1 0.002080812 0 0.3383233 0 0 0.986315 0 0.0007246377 0 0 0.8841483 0.2459055 0 0 0 0 0 0 0 1.5
23 0.2508245 0.2515491 0.988472 1 0.0008979604 0 0.3205486 0 0 0.9753605 0 0.0007246377 0 0 0.8825298 0.2515491 0 0 0 0 0 0 0 1.081594
24 0.1917579 0.1931843 1.054353 1 0.001419574 0 0.3307634 0 0 0.9864457 0 0.001426392 0 0 0.877586 0.1931843 0 0 0 0 0 0 0 1.5
25 0.1606572 0.1613818 0.9866489 1 0.001238409 0 0.3218685 0 0 0.9828225 0 0.0007246377 0 0 0.8850195 0.1613818 0 0 0 0 0 0 0 1.306081
26 0.1925174 0.1939746 0.9465092 1 0.002675708 0 0.3165647 0 0 0.9894356 0 0.001457238 0 0 0.8822192 0.1939746 0 0 0 0 0 0 0 1.5
27 0.2138877 0.2179456 0.9867109 1 0.001183932 0 0.3091612 0 0.003333333 0.976168 0 0.0007246377 0 0 0.8825377 0.2179456 0 0 0 0 0 0 0 1.5
28 0.2238445 0.2245691 0.9527297 1 0.003741412 0 0.3591741 0 0 0.9929817 0 0.0007246377 0 0 0.8826381 0.2245691 0 0 0 0 0 0 0 1.5
29 0.2601817 0.2609064 1.004756 1 0.001849313 0 0.3415118 0 0 0.9860372 0 0.0007246377 0 0 0.878689 0.2609064 0 0 0 0 0 0 0 1.5
30 0.2085401 0.2099894 0.9983434 1 0.0009802941 0 0.3285008 0 0 0.9895095 0 0.001449275 0 0 0.8755679 0.2099894 0 0 0 0 0 0 0 1.5
31 0.2132031 0.2139277 0.9569727 1 0.003811505 0 0.3407008 0 0 0.9894356 0 0.0007246377 0 0 0.8766863 0.2139277 -0.08333333 0 0 0 1 0 0 1.328613
32 0.1976017 0.1990136 1.04157 1 0.00155528 0 0.3279432 0 0 0.989837 0 0.001411923 0 0 0.8767735 0.1990136 0 0 0 0 0 0 0 1.5
33 0.2240095 0.2247341 1.034318 1 0.001565163 0 0.3527329 0 0 0.9929817 0 0.0007246377 0 0 0.8752118 0.2247341 0 0 0 0 0 0 0 1.451076
34 0.1944636 0.1951883 1.033993 1 0.00167329 0 0.3471071 0 0 0.9818964 0 0.0007246377 0 0 0.8766495 0.1951883 0 0 0 0 0 0 0 1.5
35 0.2489806 0.2497053 0.9570114 1 0.001071327 0 0.3560182 0 0 0.9929817 0 0.0007246377 0 0 0.8815483 0.2497053 0 0 0 0 0 0 0 1.5
36 0.2484568 0.2491814 1.057064 1 0.001763941 0 0.3446404 0 0 0.9792995 0 0.0007246377 0 0 0.8739609 0.2491814 0 0 0 0 0 0 0 1.5
37 0.2464431 0.2471677 1.088199 1 0.002691709 0 0.3281314 0 0 0.986315 0 0.0007246377 0 0 0.8852643 0.2471677 0 0 0 0 0 0 0 1.5
38 0.2277371 0.2284617 1.026988 1 0.001257254 0 0.3100272 0 0 0.9896483 0 0.0007246377 0 0 0.8858365 0.2284617 0 0 0 0 0 0 0 1.5
39 0.1811307 0.1811307 1.000987 1 0.0006871383 0 0.3612932 0 0 0.989918 0 0 0 0 0.8774011 0.1811307 0 0 0 0 0 0 0 1.189622
40 0.2455193 0.2462439 1.02319 1 0.0009459928 0 0.3297247 0 0 0.9829817 0 0.0007246377 0 0 0.8831443 0.2462439 0 0 0 0 0 0 0 1.054539
41 0.2149584 0.215683 1.043576 1 0.00257387 0 0.3274119 0 0 0.9825271 0 0.0007246377 0 0 0.8843891 0.215683 0 0 0 0 0 0 0 1.5
42 0.1439328 0.1439328 1.013135 1 0.001231309 0 0.3313458 0 0 0.9830385 0 0 0 0 0.886883 0.1439328 0 0 0 0 0 0 0 1.302325
43 0.1911348 0.1918595 1.014118 1 0.001253737 0 0.3408249 0 0 0.9829735 0 0.0007246377 0 0 0.8830054 0.1918595 0 0 0 0 0 0 0 1.362498
44 0.194777 0.1955016 0.9946538 1 0.0009044359 0 0.3169771 0 0 0.9818964 0 0.0007246377 0 0 0.8850004 0.1955016 0 0 0 0 0 0 0 1.209477
45 0.1970716 0.1970716 1.018565 1 0.0005722934 0 0.3587454 0 0 0.9865846 0 0 0 0 0.8826742 0.1970716 0 0 0 0 0 0 0 1.300067
46 0.2135593 0.2142839 1.058333 1 0.003978296 0 0.3463156 0 0 0.9852297 0 0.0007246377 0 0 0.884098 0.2142839 0 0 0 0 0 0 0 1.370635
47 0.1973325 0.1987897 0.9940345 1 0.001449559 0 0.326295 0 0 0.9894356 0 0.001457238 0 0 0.8861699 0.1987897 0 0 0 0 0 0 0 1.5
48 0.2330547 0.2337793 1.011829 1 0.0009071714 0 0.3546864 0 0 0.9929817 0 0.0007246377 0 0 0.8752642 0.2337793 0 0 0 0 0 0 0 0.8862101
49 0.2240998 0.2248244 1.000714 1 0.000919496 0 0.3535501 0 0 0.9929817 0 0.0007246377 0 0 0.8774469 0.2248244 0 0 0 0 0 0 0 1.401978
50 0.2025432 0.2040084 0.9906155 1 0.0007482001 0 0.3570671 0 0 0.9859634 0 0.001465201 0 0 0.8808534 0.2040084 0 0 0 0 0 0 0 1.5
51 0.176116 0.1768486 1.033918 1 0.0005939231 0 0.3270933 0 0 0.9829705 0 0.0007326007 0 0 0.8828729 0.1768486 0 0 0 0 0 0 0 1.223069
52 0.2165161 0.2172407 1.029621 1 0.001555847 0 0.3537376 0 0 0.9827067 0 0.0007246377 0 0 0.8748773 0.2172407 0 0 0 0 0 0 0 1.450549
53 0.2568809 0.2576056 1.018434 1 0.001118776 0 0.3448584 0 0 0.9852297 0 0.0007246377 0 0 0.8759726 0.2576056 0 0 0 0 0 0 0 1.5
54 0.2019286 0.2026532 1.017226 1 0.001512774 0 0.3442264 0 0 0.9852297 0 0.0007246377 0 0 0.8812868 0.2026532 0 0 0 0 0 0 0 1.5
55 0.1864991 0.1872237 0.9686692 1 0.001903602 0 0.3292453 0 0 0.9858895 0 0.0007246377 0 0 0.8828469 0.1872237 0 0 0 0 0 0 0 1.5
56 0.2083949 0.2098686 1.013751 1 0.001564512 0 0.3260965 0 0 0.989278 0 0.001473701 0 0 0.874239 0.2098686 0 0 0 0 0 0 0 1.5
57 0.2315278 0.2322525 1.011451 1 0.00149773 0 0.3421489 0 0 0.9828343 0 0.0007246377 0 0 0.8797333 0.2322525 -0.1666667 0 0 0 2 0 0 1.5
58 0.2149236 0.2156482 0.9866534 1 0.0009418616 0 0.3245072 0 0 0.9817575 0 0.0007246377 0 0 0.8793746 0.2156482 0 0 0 0 0 0 0 1.442526
59 0.270439 0.2711636 0.9881095 1 0.00300297 0 0.3315817 0 0 0.9861761 0 0.0007246377 0 0 0.8816278 0.2711636 0 0 0 0 0 0 0 1.456816
60 0.240538 0.2412626 1.019077 1 0.001378241 0 0.3469229 0 0 0.9790868 0 0.0007246377 0 0 0.8755349 0.2412626 0 0 0 0 0 0 0 1.246774
61 0.2455346 0.2462593 0.9786462 1 0.001220627 0 0.3600579 0 0 0.986179 0 0.0007246377 0 0 0.8834185 0.2462593 0 0 0 0 0 0 0 1.122887
62 0.2599395 0.2606642 1.00227 1 0.001372058 0 0.3300752 0 0 0.9827039 0 0.0007246377 0 0 0.8804918 0.2606642 0 0 0 0 0 0 0 1.5
63 0.2012547 0.2019793 0.9827416 1 0.001906624 0 0.3500044 0 0 0.9861761 0 0.0007246377 0 0 0.8802485 0.2019793 0 0 0 0 0 0 0 1.5
64 0.1861308 0.1875801 0.9639717 1 0.002267576 0 0.3207805 0 0 0.9860372 0 0.001449275 0 0 0.8848512 0.1875801 0 0 0 0 0 0 0 1.5
65 0.2427008 0.2434255 0.986283 1 0.001993709 0 0.335318 0 0 0.9852297 0 0.0007246377 0 0 0.8795631 0.2434255 0 0 0 0 0 0 0 1.5
66 0.2568097 0.2575343 1.004004 1 0.001865823 0 0.3412859 0 0 0.9896483 0 0.0007246377 0 0 0.8807547 0.2575343 -0.1666667 0 0 0 1 0 0 1.5
67 0.2103306 0.2110553 0.9903373 1 0.000586042 0 0.3283704 0 0 0.9858605 0 0.0007246377 0 0 0.8827808 0.2110553 0 0 0 0 0 0 0 1.416166
68 0.2387515 0.2402167 1.025273 1 0.001070453 0 0.3685543 0 0 0.986179 0 0.001465201 0 0 0.8743928 0.2402167 0 0 0 0 0 0 0 1.5
69 0.190083 0.1908076 0.9874976 1 0.003089552 0 0.3102399 0 0 0.9931206 0 0.0007246377 0 0 0.886817 0.1908076 0 0 0 0 0 0 0 1.5
70 0.2037806 0.2052378 0.9812163 1 0.001411162 0 0.3138997 0 0 0.9894356 0 0.001457238 0 0 0.8744287 0.2052378 0 0 0 0 0 0 0 1.247051
71 0.2373707 0.2380954 1.021751 1 0.0007648162 0 0.33793 0 0 0.9891938 0 0.0007246377 0 0 0.880104 0.2380954 0 0 0 0 0 0 0 1.337331
72 0.2604785 0.2612032 1.003871 1 0.001035856 0 0.3306202 0 0 0.9827039 0 0.0007246377 0 0 0.8802284 0.2612032 0 0 0 0 0 0 0 1.323927
73 0.2239563 0.2246809 1.011898 1 0.0006722398 0 0.3313158 0 0 0.9896483 0 0.0007246377 0 0 0.8845512 0.2246809 0 0 0 0 0 0 0 1.5
74 0.1878175 0.1878175 1.039902 1 0.00176998 0 0.3585617 0 0 0.9786199 0 0 0 0 0.8776624 0.1878175 0 0 0 0 0 0 0 1.5
75 0.2304534 0.231178 1.016975 1 0.001340202 0 0.3252959 0 0 0.9782853 0 0.0007246377 0 0 0.881362 0.231178 0 0 0 0 0 0 0 1.5
76 0.2245469 0.2252715 0.9893209 1 0.003131262 0 0.3109445 0 0 0.9896483 0 0.0007246377 0 0 0.8801553 0.2252715 0 0 0 0 0 0 0 1.5
77 0.2445516 0.2452762 0.9994274 1 0.001762695 0 0.3339438 0 0 0.986315 0 0.0007246377 0 0 0.8824363 0.2452762 0 0 0 0 0 0 0 1.5
78 0.2023135 0.2023135 0.9745037 1 0.002016207 0 0.3314695 0 0 0.9864539 0 0 0 0 0.8859592 0.2023135 -0.1666667 0 0 0 1 0 0 1.5
79 0.2081864 0.2089111 1.007379 1 0.001124374 0 0.353562 0 0 0.9790868 0 0.0007246377 0 0 0.8728388 0.2089111 0 0 0 0 0 0 0 1.5
80 0.2526875 0.2534121 1.017406 1 0.002092847 0 0.3217115 0 0 0.986315 0 0.0007246377 0 0 0.8855262 0.2534121 0 0 0 0 0 0 0 1.179755
81 0.2140205 0.2147451 1.007024 1 0.001737768 0 0.3129984 0 0 0.9896483 0 0.0007246377 0 0 0.8874163 0.2147451 0 0 0 0 0 0 0 1.3517
82 0.2230653 0.2237899 0.9973413 1 0.001944886 0 0.323338 0 0 0.9824911 0 0.0007246377 0 0 0.8794692 0.2237899 0 0 0 0 0 0 0 1.427725
83 0.2293747 0.2300994 0.9853275 1 0.001701889 0 0.321241 0 0 0.9896483 0 0.0007246377 0 0 0.8796171 0.2300994 0 0 0 0 0 0 0 1.5
84 0.2594134 0.2601381 1.026225 1 0.001367573 0 0.3293037 0 0 0.9827039 0 0.0007246377 0 0 0.8809243 0.2601381 0 0 0 0 0 0 0 1.420949
85 0.2069168 0.2076414 0.9633179 1 0.004709787 0 0.2971454 0 0 0.986247 0 0.0007246377 0 0 0.885538 0.2076414 0 0 0 0 0 0 0 1.5
86 0.2641549 0.2648796 1.040335 1 0.001716704 0 0.3048961 0 0 0.9793706 0 0.0007246377 0 0 0.8819013 0.2648796 0 0 0 0 0 0 0 1.5
87 0.2727791 0.2735037 0.9852513 1 0.00254769 0 0.2990737 0 0 0.9863859 0 0.0007246377 0 0 0.8885648 0.2735037 0 0 0 0 0 0 0 1.38328
88 0.2245091 0.226645 1.053082 1 0.002163569 0 0.3114537 0 0 0.9828456 0 0.002135928 0 0 0.8829117 0.226645 0 0 0 0 0 0 0 1.5
89 0.2802897 0.2810144 0.9674278 1 0.002203249 0 0.3207689 0 0 0.9895803 0 0.0007246377 0 0 0.8796096 0.2810144 0 0 0 0 0 0 0 1.5
90 0.2301222 0.2308469 1.00526 1 0.001783701 0 0.318052 0 0 0.974952 0 0.0007246377 0 0 0.8815812 0.2308469 0 0 0 0 0 0 0 1.5
91 0.2027089 0.2034335 1.012665 1 0.001208812 0 0.347686 0 0 0.9858895 0 0.0007246377 0 0 0.8747905 0.2034335 0 0 0 0 0 0 0 1.5
92 0.2541216 0.2548462 1.020388 1 0.001079551 0 0.2986965 0 0 0.9829137 0 0.0007246377 0 0 0.888278 0.2548462 0 0 0 0 0 0 0 1.396396
93 0.1650594 0.1657763 1.018558 1 0.002155627 0 0.3055643 0 0 0.9795151 0 0.0007168459 0 0 0.8844515 0.1657763 -0.1666667 0 0 0 1 0 0 1.397048
94 0.2461354 0.2468601 1.00018 1 0.002929762 0 0.3225146 0 0 0.9897192 0 0.0007246377 0 0 0.8875597 0.2468601 0 0 0 0 0 0 0 1.5
95 0.2222079 0.2236572 0.9822635 1 0.001977677 0 0.3177955 0 0 0.982565 0 0.001449275 0 0 0.8790129 0.2236572 0 0 0 0 0 0 0 1.5
96 0.2522065 0.2529311 0.9960092 1 0.002232695 0 0.3285635 0 0 0.9895803 0 0.0007246377 0 0 0.8826535 0.2529311 0 0 0 0 0 0 0 1.5
97 0.1595975 0.1595975 1.019497 1 0.002103876 0 0.2955952 0 0 0.9797872 0 0 0 0 0.8874224 0.1595975 -0.1666667 0 0 0 1 0 0 1.5
98 0.2281082 0.2288329 1.023436 1 0.001314915 0 0.2908125 0 0 0.9828456 0 0.0007246377 0 0 0.8818857 0.2288329 0 0 0 0 0 0 0 1.5
99 0.2554797 0.2562044 1.010277 1 0.00212016 0 0.3306861 0 0 0.9864539 0 0.0007246377 0 0 0.8845436 0.2562044 0 0 0 0 0 0 0 1.316665
100 0.2570535 0.2584949 1.029895 1 0.001737723 0 0.3103499 0 0 0.9789697 0 0.001441484 0 0 0.8860307 0.2584949 0 0 0 0 0 0 0 1.5
101 0.202699 0.2034236 1.047044 1 0.001858721 0 0.2988449 0 0 0.9796483 0 0.0007246377 0 0 0.8846869 0.2034236 0 0 0 0 0 0 0 1.36209
102 0.2602444 0.260969 1.012193 1 0.000888608 0 0.3312071 0 0 0.9827039 0 0.0007246377 0 0 0.8814128 0.260969 0 0 0 0 0 0 0 1.294191
103 0.2369093 0.237634 1.005503 1 0.00225858 0 0.3167625 0 0 0.9863859 0 0.0007246377 0 0 0.8858836 0.237634 0 0 0 0 0 0 0 1.5
104 0.2550917 0.2558243 1.01663 1 0.004304606 0 0.314991 0 0 0.9868313 0 0.0007326007 0 0 0.888969 0.2558243 0 0 0 0 0 0 0 1.5
105 0.2859185 0.2866431 1.01933 1 0.001769967 0 0.312227 0 0 0.986315 0 0.0007246377 0 0 0.8829288 0.2866431 0 0 0 0 0 0 0 1.483037
106 0.2287906 0.2295153 0.9682236 1 0.00348754 0 0.3145131 0 0 0.9896483 0 0.0007246377 0 0 0.8808372 0.2295153 0 0 0 0 0 0 0 1.409212
107 0.1805698 0.1805698 0.9342793 1 0.006620434 0 0.3146786 0 0 0.986247 0 0 0 0 0.8858469 0.1805698 0 0 0 0 0 0 0 1.253833
108 0.1813111 0.1820358 0.9880231 1 0.002279199 0 0.3081089 0 0 0.9893585 0 0.0007246377 0 0 0.8878849 0.1820358 0 0 0 0 0 0 0 1.5
109 0.180717 0.1814416 1.019392 1 0.001963829 0 0.3123987 0 0 0.9861761 0 0.0007246377 0 0 0.8818721 0.1814416 0 0 0 0 0 0 0 1.5
110 0.2036342 0.2043589 1.028061 1 0.002202874 0 0.3049987 0 0 0.9793585 0 0.0007246377 0 0 0.8858534 0.2043589 0 0 0 0 0 0 0 1.5
111 0.2167774 0.217502 0.9778759 1 0.004196205 0 0.3039041 0 0 0.9827039 0 0.0007246377 0 0 0.8814518 0.217502 0 0 0 0 0 0 0 1.5
112 0.2471408 0.2478654 0.9982283 1 0.001394416 0 0.3234668 0 0 0.9828456 0 0.0007246377 0 0 0.8825825 0.2478654 0 0 0 0 0 0 0 1.425318
113 0.1379903 0.1379903 0.9425828 1 0.005101642 0 0.3133555 0 0 0.9863859 0 0 0 0 0.8852874 0.1379903 -0.1666667 0 0 0 1 0 0 1.397228
114 0.2477436 0.2484683 1.035039 1 0.002396125 0 0.3281631 0 0 0.986315 0 0.0007246377 0 0 0.8854091 0.2484683 0 0 0 0 0 0 0 1.392296
115 0.245566 0.2462906 1.000209 1 0.002962604 0 0.3146546 0 0 0.9931206 0 0.0007246377 0 0 0.888705 0.2462906 0 0 0 0 0 0 0 1.325552
116 0.273995 0.2747196 1.007888 1 0.001027588 0 0.3333382 0 0 0.9860372 0 0.0007246377 0 0 0.8780457 0.2747196 0 0 0 0 0 0 0 1.27657
117 0.2522314 0.2522314 0.9757086 1 0.003139337 0 0.3135146 0 0 0.9826359 0 0 0 0 0.8806534 0.2522314 0 0 0 0 0 0 0 1.5
118 0.2636691 0.2643938 1.024537 1 0.003482949 0 0.2989683 0 0 0.9863859 0 0.0007246377 0 0 0.8882562 0.2643938 0 0 0 0 0 0 0 1.5
119 0.222934 0.2236587 1.043283 1 0.001730466 0 0.3615222 0 0 0.9929817 0 0.0007246377 0 0 0.8805315 0.2236587 0 0 0 0 0 0 0 1.314138
120 0.2509186 0.2516432 1.024047 1 0.00204807 0 0.2990134 0 0 0.9863859 0 0.0007246377 0 0 0.8873271 0.2516432 0 0 0 0 0 0 0 1.5
121 0.2610167 0.2617414 1.006999 1 0.00348907 0 0.306058 0 0 0.9828428 0 0.0007246377 0 0 0.8839029 0.2617414 0 0 0 0 0 0 0 1.5
122 0.1980394 0.1987641 1 1 0.002433206 0 0.3272262 0 0 0.9785372 0 0.0007246377 0 0 0.8784683 0.1987641 -0.05555556 0 0 0 1 0 0 1.5
123 0.2283675 0.2290921 1.017559 1 0.001535549 0 0.3193713 0 0 0.9827039 0 0.0007246377 0 0 0.8770219 0.2290921 0 0 0 0 0 0 0 1.354269
124 0.1927386 0.1934712 0.9472713 1 0.004464285 0 0.3167309 0 0 0.9894356 0 0.0007326007 0 0 0.885718 0.1934712 0 0 0 0 0 0 0 1.493926
125 0.2684865 0.2692111 1.02217 1 0.002192499 0 0.3057049 0 0 0.9831206 0 0.0007246377 0 0 0.8878133 0.2692111 0 0 0 0 0 0 0 1.5
126 0.1802954 0.1810201 0.9707433 1 0.004891452 0 0.3064034 0 0 0.9896483 0 0.0007246377 0 0 0.8871915 0.1810201 0 0 0 0 0 0 0 1.5
127 0.2319598 0.233417 0.9884604 1 0.0007813736 0 0.3259131 0 0 0.9894356 0 0.001457238 0 0 0.8804159 0.233417 0 0 0 0 0 0 0 1.5
128 0.1619919 0.1627165 0.9847602 1 0.002796962 0 0.3291258 0 0 0.9861081 0 0.0007246377 0 0 0.8817568 0.1627165 0 0 0 0 0 0 0 1.5
129 0.1936231 0.1936231 0.9956487 1 0.003226013 0 0.3048263 0 0 0.9864539 0 0 0 0 0.8891461 0.1936231 -0.1666667 0 0 0 1 0 0 1.5
130 0.2610718 0.2618044 0.9880995 1 0.001301918 0 0.3322169 0 0 0.9826268 0 0.0007326007 0 0 0.8799931 0.2618044 0 0 0 0 0 0 0 1.43642
131 0.1814725 0.1814725 1.034054 1 0.001928951 0 0.3542416 0 0 0.9865846 0 0 0 0 0.8786118 0.1814725 0 0 0 0 0 0 0 1.221249
132 0.2563143 0.2570469 0.9697717 1 0.005319597 0 0.3216087 0 0 0.9896512 0 0.0007326007 0 0 0.8829632 0.2570469 0 0 0 0 0 0 0 1.5
133 0.2353431 0.2353431 0.9434879 1 0.007616713 0 0.3141381 0 0 0.9931206 0 0 0 0 0.8827389 0.2353431 0 0 0 0 0 0 0 1.5
134 0.207435 0.207435 1.040435 1 0.002330974 0 0.3088602 0 0 0.9763068 0 0 0 0 0.8848164 0.207435 0 0 0 0 0 0 0 1.5
135 0.2302578 0.2309824 0.983742 1 0.00129275 0 0.330536 0 0 0.9822494 0 0.0007246377 0 0 0.8801622 0.2309824 0 0 0 0 0 0 0 1.5
136 0.2394323 0.2401649 0.9797077 1 0.003401272 0 0.3104879 0 0 0.9931206 0 0.0007326007 0 0 0.8839095 0.2401649 0 0 0 0 0 0 0 1.201565
137 0.2236595 0.2243842 0.9957544 1 0.001735618 0 0.3422073 0 0 0.9929817 0 0.0007246377 0 0 0.8830118 0.2243842 0 0 0 0 0 0 0 1.140275
138 0.1905652 0.1912899 1.021557 1 0.003564236 0 0.3189283 0 0 0.9836586 0 0.0007246377 0 0 0.8838602 0.1912899 0 0 0 0 0 0 0 1.429061
139 0.2771275 0.2778521 1.027447 1 0.001855514 0 0.3091264 0 0 0.986315 0 0.0007246377 0 0 0.8852022 0.2778521 0 0 0 0 0 0 0 1.5
140 0.1847153 0.1854399 0.9821014 1 0.002249775 0 0.3222188 0 0 0.986179 0 0.0007246377 0 0 0.8782966 0.1854399 0 0 0 0 0 0 0 1.475268
141 0.2273982 0.2281228 1.00769 1 0.00106948 0 0.3038635 0 0 0.9861081 0 0.0007246377 0 0 0.8827322 0.2281228 0 0 0 0 0 0 0 1.182147
142 0.2318705 0.2325951 1.019026 1 0.001879995 0 0.3265206 0 0 0.9861761 0 0.0007246377 0 0 0.8861569 0.2325951 0 0 0 0 0 0 0 1.219581
143 0.2342538 0.2342538 1.007768 1 0.002161497 0 0.3041858 0 0 0.9864539 0 0 0 0 0.8887529 0.2342538 -0.1666667 0 0 0 1 0 0 1.5
144 0.2420769 0.2435341 1.029675 1 0.002303952 0 0.3220674 0 0 0.9894356 0 0.001457238 0 0 0.8801578 0.2435341 0 0 0 0 0 0 0 1.326953
145 0.2595108 0.2602355 0.9652678 1 0.001985648 0 0.3354715 0 0 0.9860372 0 0.0007246377 0 0 0.8796767 0.2602355 0 0 0 0 0 0 0 1.5
146 0.2397645 0.2404892 0.966935 1 0.002378566 0 0.305811 0 0 0.986315 0 0.0007246377 0 0 0.880573 0.2404892 0 0 0 0 0 0 0 1.5
147 0.2277684 0.228493 1.01356 1 0.001413244 0 0.3237761 0 0 0.9826359 0 0.0007246377 0 0 0.8792186 0.228493 0 0 0 0 0 0 0 1.5
148 0.2046897 0.2068257 1.0411 1 0.002810483 0 0.3306466 0 0 0.9828456 0 0.002135928 0 0 0.8835311 0.2068257 0 0 0 0 0 0 0 1.483566
149 0.2288795 0.2288795 0.9935282 1 0.001972002 0 0.3510789 0 0 0.989918 0 0 0 0 0.8805389 0.2288795 0 0 0 0 0 0 0 1.5
150 0.1687554 0.1694801 0.9862809 1 0.001691196 0 0.3213571 0 0 0.986179 0 0.0007246377 0 0 0.8772879 0.1694801 0 0 0 0 0 0 0 1.5
151 0.2668097 0.2682512 1.027172 1 0.001570424 0 0.3244462 0 0 0.9787599 0 0.001441484 0 0 0.8813959 0.2682512 0 0 0 0 0 0 0 1.5
152 0.2371624 0.237887 0.9783659 1 0.002462544 0 0.3492331 0 0 0.9830992 0 0.0007246377 0 0 0.878908 0.237887 0 0 0 0 0 0 0 1.260932
153 0.2677959 0.2685205 1.035114 1 0.001149696 0 0.33706 0 0 0.9896483 0 0.0007246377 0 0 0.879584 0.2685205 0 0 0 0 0 0 0 1.437941
154 0.1860198 0.187469 0.9809064 1 0.001847317 0 0.3269889 0 0 0.9861081 0 0.001449275 0 0 0.8830777 0.187469 0 0 0 0 0 0 0 1.5
155 0.1948808 0.1956054 0.9890365 1 0.002283274 0 0.3180034 0 0 0.9897766 0 0.0007246377 0 0 0.8809187 0.1956054 0 0 0 0 0 0 0 1.457012
156 0.2278182 0.2285429 1.008162 1 0.002398653 0 0.3014888 0 0 0.986247 0 0.0007246377 0 0 0.8883895 0.2285429 0 0 0 0 0 0 0 1.5
157 0.1786547 0.1793793 0.973863 1 0.002757667 0 0.3143432 0 0 0.9860372 0 0.0007246377 0 0 0.8847704 0.1793793 0 0 0 0 0 0 0 1.135026
158 0.2203154 0.2203154 1.012463 1 0.003500077 0 0.3119292 0 0 0.9795721 0 0 0 0 0.8832963 0.2203154 0 0 0 0 0 0 0 1.5
159 0.2001469 0.2008715 0.9994507 1 0.001776299 0 0.3192387 0 0 0.9790928 0 0.0007246377 0 0 0.8797464 0.2008715 0 0 0 0 0 0 0 1.445046
160 0.1892323 0.1906662 1.028903 1 0.001104783 0 0.3235197 0 0 0.986247 0 0.001433858 0 0 0.8815382 0.1906662 0 0 0 0 0 0 0 1.482866
161 0.188986 0.188986 1.002553 1 0.0008240261 0 0.3272276 0 0 0.9718111 0 0 0 0 0.8821579 0.188986 0 0 0 0 0 0 0 1.5
162 0.2399278 0.2406524 1.01725 1 0.001772192 0 0.3349753 0 0 0.9895095 0 0.0007246377 0 0 0.8810086 0.2406524 0 0 0 0 0 0 0 1.493661
163 0.208807 0.2102485 1.006804 1 0.003205679 0 0.3402832 0 0 0.9863859 0 0.001441484 0 0 0.8863382 0.2102485 0 0 0 0 0 0 0 1.5
164 0.2201596 0.2208843 1.008891 1 0.0008817597 0 0.3234914 0 0 0.9857924 0 0.0007246377 0 0 0.8835864 0.2208843 0 0 0 0 0 0 0 1.5
165 0.2414396 0.2421642 1.03494 1 0.001036888 0 0.3184653 0 0 0.9861761 0 0.0007246377 0 0 0.8821693 0.2421642 0 0 0 0 0 0 0 1.422837
166 0.1855638 0.1870131 0.9914675 1 0.001414367 0 0.3374723 0 0 0.9895095 0 0.001449275 0 0 0.8756778 0.1870131 0 0 0 0 0 0 0 1.354618
167 0.2166819 0.2166819 1.043637 1 0.001224396 0 0.3349899 0 0 0.9796402 0 0 0 0 0.8821686 0.2166819 0 0 0 0 0 0 0 1.5
168 0.2008569 0.2015816 0.9717631 1 0.001826628 0 0.312484 0 0 0.9861761 0 0.0007246377 0 0 0.885995 0.2015816 0 0 0 0 0 0 0 1.5
169 0.1376327 0.1376327 1.005449 1 0.002702036 0 0.2921539 0 0 0.9797791 0 0 0 0 0.8841714 0.1376327 0 0 0 0 0 0 0 1.5
170 0.2293589 0.2300835 1.032015 1 0.002203285 0 0.3053473 0 0 0.986315 0 0.0007246377 0 0 0.8842054 0.2300835 0 0 0 0 0 0 0 1.5
171 0.2502205 0.2509452 0.9983386 1 0.001824616 0 0.3124851 0 0 0.9827039 0 0.0007246377 0 0 0.881865 0.2509452 0 0 0 0 0 0 0 1.5
172 0.2279179 0.2279179 1.026365 1 0.002799202 0 0.3252297 0 0 0.9865846 0 0 0 0 0.8820319 0.2279179 0 0 0 0 0 0 0 1.414206
173 0.263486 0.2642106 0.9898115 1 0.004013859 0 0.3096176 0 0 0.9826359 0 0.0007246377 0 0 0.8820795 0.2642106 0 0 0 0 0 0 0 1.5
174 0.236621 0.2373456 0.934991 1 0.003281293 0 0.3277077 0 0 0.9827067 0 0.0007246377 0 0 0.8742095 0.2373456 0 0 0 0 0 0 0 1.5
175 0.1952666 0.1959912 1.021209 1 0.001147539 0 0.308308 0 0 0.9864432 0 0.0007246377 0 0 0.8815013 0.1959912 0 0 0 0 0 0 0 1.2906
176 0.2462022 0.2469268 0.9972705 1 0.004278045 0 0.3291477 0 0 0.9834299 0 0.0007246377 0 0 0.8902447 0.2469268 0 0 0 0 0 0 0 1.5
177 0.2270054 0.2277301 1.03017 1 0.002070418 0 0.2968697 0 0 0.9830444 0 0.0007246377 0 0 0.8790354 0.2277301 0 0 0 0 0 0 0 1.5
178 0.2233266 0.224768 1.079443 1 0.003255487 0 0.3284889 0 0 0.986179 0 0.001441484 0 0 0.8808485 0.224768 0 0 0 0 0 0 0 1.31519
179 0.2600498 0.2607745 1.005706 1 0.001453339 0 0.3353845 0 0 0.9860372 0 0.0007246377 0 0 0.8792571 0.2607745 0 0 0 0 0 0 0 1.5
180 0.181319 0.1820436 0.9772834 1 0.003203122 0 0.3241077 0 0 0.986315 0 0.0007246377 0 0 0.8847447 0.1820436 0 0 0 0 0 0 0 1.5
181 0.2471489 0.2478735 1.010541 1 0.001059585 0 0.3354903 0 0 0.986179 0 0.0007246377 0 0 0.8819641 0.2478735 0 0 0 0 0 0 0 1.367909
182 0.243262 0.243262 0.9938177 1 0.002083774 0 0.3041277 0 0 0.9897872 0 0 0 0 0.8874797 0.243262 -0.1666667 0 0 0 1 0 0 1.390966
183 0.2804608 0.2811854 0.9682009 1 0.002835331 0 0.3201007 0 0 0.9895803 0 0.0007246377 0 0 0.8791256 0.2811854 0 0 0 0 0 0 0 1.5
184 0.1923492 0.1930738 0.9993414 1 0.001517998 0 0.3395377 0 0 0.9896483 0 0.0007246377 0 0 0.8738122 0.1930738 0 0 0 0 0 0 0 1.324355
185 0.2126594 0.213384 1.028642 1 0.002811278 0 0.2998064 0 0 0.9831206 0 0.0007246377 0 0 0.8860863 0.213384 0 0 0 0 0 0 0 1.5
186 0.1940105 0.1940105 0.9898054 1 0.002763708 0 0.3173982 0 0 0.9865166 0 0 0 0 0.8862809 0.1940105 0 0 0 0 0 0 0 1.34612
187 0.2012 0.2019247 1.003168 1 0.001210396 0 0.3448436 0 0 0.9861761 0 0.0007246377 0 0 0.8757979 0.2019247 0 0 0 0 0 0 0 1.5
188 0.2028159 0.2035405 1.038672 1 0.002903953 0 0.3224831 0 0 0.9789076 0 0.0007246377 0 0 0.8782927 0.2035405 0 0 0 0 0 0 0 1.5
189 0.1958678 0.1965925 1.019327 1 0.001404896 0 0.3161746 0 0 0.986315 0 0.0007246377 0 0 0.8774354 0.1965925 0 0 0 0 0 0 0 1.447294
190 0.2341172 0.2348418 1.001405 1 0.001119557 0 0.3104371 0 0 0.9860252 0 0.0007246377 0 0 0.8863549 0.2348418 -0.08333333 0 0 0 1 0 0 1.5
191 0.1814725 0.1814725 1.049716 1 0.002212885 0 0.3540758 0 0 0.9865846 0 0 0 0 0.8778027 0.1814725 0 0 0 0 0 0 0 1.41721
192 0.2419473 0.2433811 1.006057 1 0.001722558 0 0.3162666 0 0 0.986315 0 0.001433858 0 0 0.8790657 0.2433811 0 0 0 0 0 0 0 1.293336
193 0.2361161 0.2368408 0.9656512 1 0.001855469 0 0.3112225 0 0 0.9895803 0 0.0007246377 0 0 0.8849112 0.2368408 0 0 0 0 0 0 0 1.5
194 0.2389745 0.2389745 0.9925476 1 0.001285203 0 0.3283233 0 0 0.9818964 0 0 0 0 0.8806583 0.2389745 0 0 0 0 0 0 0 1.379106
195 0.2372501 0.2379747 1.013694 1 0.001846306 0 0.2931427 0 0 0.9827748 0 0.0007246377 0 0 0.8841248 0.2379747 0 0 0 0 0 0 0 1.5
196 0.211183 0.2119076 0.975492 1 0.002685562 0 0.3279028 0 0 0.9857216 0 0.0007246377 0 0 0.8780426 0.2119076 0 0 0 0 0 0 0 1.5
197 0.2363164 0.237041 0.9842477 1 0.003200362 0 0.3066086 0 0 0.9791637 0 0.0007246377 0 0 0.880071 0.237041 0 0 0 0 0 0 0 1.5
198 0.2362295 0.2369542 0.9913566 1 0.00161153 0 0.3132801 0 0 0.9895803 0 0.0007246377 0 0 0.882783 0.2369542 0 0 0 0 0 0 0 1.5
199 0.2489557 0.2496803 1.045514 1 0.002781228 0 0.3104067 0 0 0.9821613 0 0.0007246377 0 0 0.8825403 0.2496803 0 0 0 0 0 0 0 1.5
200 0.1810141 0.1817387 1.002152 1 0.00242749 0 0.3194174 0 0 0.986315 0 0.0007246377 0 0 0.878436 0.1817387 0 0 0 0 0 0 0 1.5
201 0.1600844 0.1600844 1.041268 1 0.002748284 0 0.3281692 0 0 0.9758439 0 0 0 0 0.879537 0.1600844 0 0 0 0 0 0 0 1.5
202 0.2231962 0.2239208 0.9845482 1 0.001426281 0 0.332835 0 0 0.9929817 0 0.0007246377 0 0 0.8851757 0.2239208 0 0 0 0 0 0 0 1.5
203 0.2016748 0.2023994 1.016776 1 0.002353062 0 0.3064334 0 0 0.9828321 0 0.0007246377 0 0 0.8741114 0.2023994 0 0 0 0 0 0 0 1.33037
204 0.1691875 0.1706368 1.003797 1 0.002421669 0 0.3078136 0 0 0.9827039 0 0.001449275 0 0 0.8848693 0.1706368 0 0 0 0 0 0 0 1.5
205 0.2682681 0.2689927 0.9976098 1 0.0007417718 0 0.3375469 0 0 0.9896483 0 0.0007246377 0 0 0.8795676 0.2689927 0 0 0 0 0 0 0 1.5
206 0.249882 0.2506066 1.003996 1 0.003421927 0 0.3112827 0 0 0.9821613 0 0.0007246377 0 0 0.8820893 0.2506066 0 0 0 0 0 0 0 1.447326
207 0.2304929 0.2319422 0.9861297 1 0.002031755 0 0.3200161 0 0 0.9861761 0 0.001449275 0 0 0.8790765 0.2319422 0 0 0 0 0 0 0 1.5
208 0.2372033 0.237928 1.000202 1 0.002247854 0 0.3044571 0 0 0.9896483 0 0.0007246377 0 0 0.889327 0.237928 0 0 0 0 0 0 0 1.5
209 0.2370295 0.2377541 1.021906 1 0.002404201 0 0.3251533 0 0 0.9895803 0 0.0007246377 0 0 0.8783604 0.2377541 0 0 0 0 0 0 0 1.4291
210 0.2367369 0.2374616 0.9485359 1 0.003369711 0 0.3336238 0 0 0.9895803 0 0.0007246377 0 0 0.8770969 0.2374616 0 0 0 0 0 0 0 1.5
211 0.2678502 0.2685748 1.044857 1 0.001280327 0 0.3473798 0 0 0.9929817 0 0.0007246377 0 0 0.8792133 0.2685748 0 0 0 0 0 0 0 1.5
212 0.1740019 0.1740019 1.001479 1 0.003098945 0 0.314577 0 0 0.9796402 0 0 0 0 0.8826961 0.1740019 0 0 0 0 0 0 0 1.5
213 0.2455545 0.2462792 1.014714 1 0.00242798 0 0.3345019 0 0 0.9861761 0 0.0007246377 0 0 0.8789266 0.2462792 0 0 0 0 0 0 0 1.456357
214 0.1887521 0.1887521 1.027937 1 0.002427251 0 0.3277734 0 0 0.9865846 0 0 0 0 0.8804028 0.1887521 0 0 0 0 0 0 0 1.5
215 0.2248713 0.2255959 0.955416 1 0.00301758 0 0.3111749 0 0 0.9896483 0 0.0007246377 0 0 0.881206 0.2255959 0 0 0 0 0 0 0 1.5
216 0.2769875 0.2777121 1.054896 1 0.002646388 0 0.3117413 0 0 0.986315 0 0.0007246377 0 0 0.8846611 0.2777121 0 0 0 0 0 0 0 1.5
217 0.2642621 0.2657035 1.018097 1 0.00383872 0 0.3231906 0 0 0.9863859 0 0.001441484 0 0 0.8882677 0.2657035 0 0 0 0 0 0 0 1.5
218 0.1856857 0.187135 0.9600684 1 0.002856903 0 0.318491 0 0 0.9895095 0 0.001449275 0 0 0.8833357 0.187135 0 0 0 0 0 0 0 1.5
219 0.2107058 0.2107058 1.007929 1 0.001670502 0 0.3205118 0 0 0.986042 0 0 0 0 0.884649 0.2107058 0 0 0 0 0 0 0 1.5
220 0.2596716 0.2603962 1.031797 1 0.002119028 0 0.3097802 0 0 0.9827748 0 0.0007246377 0 0 0.8814475 0.2603962 0 0 0 0 0 0 0 1.5
221 0.2602969 0.2610215 1.000397 1 0.00193903 0 0.2970373 0 0 0.9795123 0 0.0007246377 0 0 0.886177 0.2610215 0 0 0 0 0 0 0 1.5
222 0.1853543 0.1868035 0.9755708 1 0.002191194 0 0.3152459 0 0 0.9895095 0 0.001449275 0 0 0.8849315 0.1868035 0 0 0 0 0 0 0 1.5
223 0.1372009 0.1372009 1.004058 1 0.003193034 0 0.3037551 0 0 0.9897872 0 0 0 0 0.8894337 0.1372009 -0.1666667 0 0 0 1 0 0 1.5
224 0.1861248 0.1868494 0.9602005 1 0.002600791 0 0.3208441 0 0 0.9894356 0 0.0007246377 0 0 0.8849991 0.1868494 0 0 0 0 0 0 0 1.5
225 0.2446737 0.2453983 0.9340698 1 0.004293118 0 0.3386656 0 0 0.9895095 0 0.0007246377 0 0 0.8786074 0.2453983 0 0 0 0 0 0 0 1.5
226 0.1808598 0.1815844 0.9778345 1 0.002718959 0 0.328456 0 0 0.9896483 0 0.0007246377 0 0 0.8772672 0.1815844 0 0 0 0 0 0 0 1.5
227 0.2870582 0.2884921 1.001708 1 0.002726374 0 0.3415905 0 0 0.9828428 0 0.001433858 0 0 0.8769278 0.2884921 0 0 0 0 0 0 0 1.5
228 0.1651744 0.1651744 1.006205 1 0.001700945 0 0.350251 0 0 0.9865166 0 0 0 0 0.8765447 0.1651744 0 0 0 0 0 0 0 1.5
229 0.2594134 0.2601381 1.035093 1 0.001782853 0 0.3293037 0 0 0.9827039 0 0.0007246377 0 0 0.8809243 0.2601381 0 0 0 0 0 0 0 1.405858
230 0.2363164 0.237041 0.998086 1 0.003613617 0 0.3132246 0 0 0.9895803 0 0.0007246377 0 0 0.8831718 0.237041 0 0 0 0 0 0 0 1.5
231 0.1372027 0.1372027 1.041439 1 0.002524782 0 0.2894862 0 0 0.9767153 0 0 0 0 0.8818365 0.1372027 0 0 0 0 0 0 0 1.5
232 0.2383646 0.2390893 0.9923412 1 0.001184846 0 0.3247653 0 0 0.9858605 0 0.0007246377 0 0 0.8802379 0.2390893 0 0 0 0 0 0 0 1.5
233 0.267316 0.2680406 0.9568975 1 0.005939414 0 0.3262582 0 0 0.986179 0 0.0007246377 0 0 0.8794779 0.2680406 0 0 0 0 0 0 0 1.5
234 0.268096 0.2688207 0.9946689 1 0.001488633 0 0.3086416 0 0 0.986315 0 0.0007246377 0 0 0.8853735 0.2688207 0 0 0 0 0 0 0 1.5
235 0.261172 0.2618966 1.020478 1 0.002035194 0 0.3158665 0 0 0.9857724 0 0.0007246377 0 0 0.8827532 0.2618966 0 0 0 0 0 0 0 1.5
236 0.1864666 0.1871913 0.9861135 1 0.002025248 0 0.3163604 0 0 0.9825561 0 0.0007246377 0 0 0.8846365 0.1871913 0 0 0 0 0 0 0 1.5
237 0.1749267 0.1749267 1.01115 1 0.002529387 0 0.3054266 0 0 0.9763068 0 0 0 0 0.8830153 0.1749267 0 0 0 0 0 0 0 1.5
238 0.2284543 0.2291789 1.040949 1 0.002774675 0 0.3193158 0 0 0.9827039 0 0.0007246377 0 0 0.8774106 0.2291789 0 0 0 0 0 0 0 1.5
239 0.1814505 0.1821751 1.016791 1 0.002086101 0 0.2983299 0 0 0.986315 0 0.0007246377 0 0 0.886033 0.1821751 0 0 0 0 0 0 0 1.5
240 0.2342101 0.2349347 1.050427 1 0.002623132 0 0.3196254 0 0 0.9896483 0 0.0007246377 0 0 0.882088 0.2349347 0 0 0 0 0 0 0 1.5
241 0.1926266 0.1926266 0.966515 1 0.004529557 0 0.3202904 0 0 0.9800966 0 0 0 0 0.8893775 0.1926266 -0.1666667 0 0 0 1 0 0 1.5
242 0.1581699 0.1588945 0.9827639 1 0.002392015 0 0.3207197 0 0 0.9929817 0 0.0007246377 0 0 0.8824035 0.1588945 0 0 0 0 0 0 0 1.5
243 0.2005151 0.2012397 0.967373 1 0.002812708 0 0.3171927 0 0 0.9895095 0 0.0007246377 0 0 0.8854125 0.2012397 0 0 0 0 0 0 0 1.5
244 0.2369529 0.2376776 1.011667 1 0.001317985 0 0.3122005 0 0 0.9896483 0 0.0007246377 0 0 0.8857575 0.2376776 0 0 0 0 0 0 0 1.386298
245 0.171159 0.1718916 1.002313 1 0.002202548 0 0.3211465 0 0 0.9858124 0 0.0007326007 0 0 0.8858866 0.1718916 0 0 0 0 0 0 0 1.5
246 0.2369767 0.2377013 1.015605 1 0.003766302 0 0.328145 0 0 0.9792317 0 0.0007246377 0 0 0.8810074 0.2377013 0 0 0 0 0 0 0 1.5
247 0.2462397 0.2469644 0.9857001 1 0.003093457 0 0.3208333 0 0 0.9863178 0 0.0007246377 0 0 0.8843349 0.2469644 0 0 0 0 0 0 0 1.5
248 0.268096 0.2688207 1.051991 1 0.002783675 0 0.3086416 0 0 0.986315 0 0.0007246377 0 0 0.8853735 0.2688207 0 0 0 0 0 0 0 1.5
249 0.2319082 0.2326328 1.019683 1 0.002986323 0 0.2988262 0 0 0.9793706 0 0.0007246377 0 0 0.8814807 0.2326328 0 0 0 0 0 0 0 1.5
250 0.2549112 0.2556358 1.015115 1 0.002152766 0 0.330204 0 0 0.9864539 0 0.0007246377 0 0 0.8847868 0.2556358 0 0 0 0 0 0 0 1.499137
251 0.1899471 0.1906718 0.9976758 1 0.00552728 0 0.3165151 0 0 0.9869477 0 0.0007246377 0 0 0.8896833 0.1906718 0 0 0 0 0 0 0 1.5
252 0.2683349 0.2690595 1.007634 1 0.00116202 0 0.3376051 0 0 0.9896483 0 0.0007246377 0 0 0.8793207 0.2690595 0 0 0 0 0 0 0 1.5
253 0.1924991 0.1939563 0.9409148 1 0.003784013 0 0.3150513 0 0 0.9894356 0 0.001457238 0 0 0.884639 0.1939563 0 0 0 0 0 0 0 1.5
254 0.2272947 0.2280193 0.9761782 1 0.005060051 0 0.313459 0 0 0.9895803 0 0.0007246377 0 0 0.88331 0.2280193 0 0 0 0 0 0 0 1.5
255 0.2673672 0.2680918 0.9988123 1 0.0009318894 0 0.3418242 0 0 0.9929817 0 0.0007246377 0 0 0.8786127 0.2680918 0 0 0 0 0 0 0 1.5
256 0.2074645 0.2074645 0.9826137 1 0.003015358 0 0.3236097 0 0 0.983021 0 0 0 0 0.8843006 0.2074645 0 0 0 0 0 0 0 1.5
257 0.2514958 0.2529373 1.005788 1 0.002553864 0 0.3655957 0 0 0.9897192 0 0.001441484 0 0 0.8821674 0.2529373 0 0 0 0 0 0 0 1.5
258 0.2375452 0.2382699 1.014513 1 0.002289521 0 0.3286271 0 0 0.9792317 0 0.0007246377 0 0 0.8807643 0.2382699 0 0 0 0 0 0 0 1.5
259 0.1946287 0.1946287 1.015973 1 0.002027118 0 0.3288046 0 0 0.9832513 0 0 0 0 0.8815145 0.1946287 0 0 0 0 0 0 0 1.5
260 0.232212 0.2329367 1.008664 1 0.003001044 0 0.327624 0 0 0.9829817 0 0.0007246377 0 0 0.8841383 0.2329367 0 0 0 0 0 0 0 1.5
261 0.2951727 0.2958974 0.9758082 1 0.002375022 0 0.3141594 0 0 0.9895803 0 0.0007246377 0 0 0.8797786 0.2958974 0 0 0 0 0 0 0 1.5
262 0.2810304 0.2817551 1.021082 1 0.002338121 0 0.3109519 0 0 0.986247 0 0.0007246377 0 0 0.8818359 0.2817551 0 0 0 0 0 0 0 1.5
263 0.2598525 0.2605771 0.9845937 1 0.001624801 0 0.3326782 0 0 0.9827039 0 0.0007246377 0 0 0.8809519 0.2605771 0 0 0 0 0 0 0 1.5
264 0.2170149 0.2177396 0.9310644 1 0.005180881 0 0.30419 0 0 0.9827039 0 0.0007246377 0 0 0.8821137 0.2177396 0 0 0 0 0 0 0 1.5
265 0.2308348 0.2315594 1.00842 1 0.001344742 0 0.3303784 0 0 0.9894356 0 0.0007246377 0 0 0.8781728 0.2315594 0 0 0 0 0 0 0 1.5
266 0.1983147 0.1990393 0.975411 1 0.001684742 0 0.3170162 0 0 0.9826238 0 0.0007246377 0 0 0.88331 0.1990393 -0.08333333 0 0 0 1 0 0 1.5
267 0.2233126 0.2240373 0.9575498 1 0.002936632 0 0.3371091 0 0 0.9929817 0 0.0007246377 0 0 0.8835689 0.2240373 0 0 0 0 0 0 0 1.5
268 0.2737341 0.2744433 0.979106 1 0.002841392 0 0.3097315 0 0 0.9793706 0 0.0007092199 0 0 0.8780815 0.2744433 0 0 0 0 0 0 0 1.5
269 0.2363164 0.237041 0.969663 1 0.004039066 0 0.3132246 0 0 0.9895803 0 0.0007246377 0 0 0.8831718 0.237041 0 0 0 0 0 0 0 1.5
270 0.2036357 0.205085 0.9477647 1 0.003112627 0 0.3227519 0 0 0.9860372 0 0.001449275 0 0 0.8777756 0.205085 0 0 0 0 0 0 0 1.5
271 0.1914507 0.1921754 1.000546 1 0.003229982 0 0.2965022 0 0 0.9897872 0 0.0007246377 0 0 0.8887668 0.1921754 0 0 0 0 0 0 0 1.5
272 0.2246076 0.2253322 0.9927442 1 0.004558743 0 0.3118247 0 0 0.9896483 0 0.0007246377 0 0 0.8823702 0.2253322 0 0 0 0 0 0 0 1.5
273 0.2595716 0.2602962 0.9747216 1 0.003039408 0 0.3357196 0 0 0.9860372 0 0.0007246377 0 0 0.8817353 0.2602962 0 0 0 0 0 0 0 1.5
274 0.1968805 0.1975974 1.020736 1 0.001093082 0 0.3341286 0 0 0.976247 0 0.0007168459 0 0 0.8839816 0.1975974 -0.1666667 0 0 0 1 0 0 1.5
275 0.2243261 0.2250507 0.9811773 1 0.003409071 0 0.3165255 0 0 0.9896483 0 0.0007246377 0 0 0.8817082 0.2250507 0 0 0 0 0 0 0 1.5
276 0.2355999 0.2363325 1.014806 1 0.003595059 0 0.312298 0 0 0.9798868 0 0.0007326007 0 0 0.8836014 0.2363325 0 0 0 0 0 0 0 1.5
277 0.2791443 0.2798689 1.020371 1 0.0009177588 0 0.3555398 0 0 0.9929817 0 0.0007246377 0 0 0.8829955 0.2798689 0 0 0 0 0 0 0 1.5
278 0.2127334 0.213458 0.9950806 1 0.003014435 0 0.293761 0 0 0.9863859 0 0.0007246377 0 0 0.8842226 0.213458 0 0 0 0 0 0 0 1.5
279 0.2171192 0.2178438 0.9972629 1 0.002424768 0 0.2991954 0 0 0.9793706 0 0.0007246377 0 0 0.8820344 0.2178438 0 0 0 0 0 0 0 1.5
280 0.2602444 0.260969 1.001867 1 0.003526847 0 0.3312071 0 0 0.9827039 0 0.0007246377 0 0 0.8814128 0.260969 0 0 0 0 0 0 0 1.5
281 0.2250644 0.2250644 1.012013 1 0.003736307 0 0.3427462 0 0 0.9865846 0 0 0 0 0.8808283 0.2250644 0 0 0 0 0 0 0 1.5
282 0.2608884 0.2616131 0.9996443 1 0.003231365 0 0.3063561 0 0 0.9825561 0 0.0007246377 0 0 0.8844864 0.2616131 0 0 0 0 0 0 0 1.5
283 0.2878588 0.2885835 1.017953 1 0.003636219 0 0.3085924 0 0 0.9826359 0 0.0007246377 0 0 0.8822693 0.2885835 0 0 0 0 0 0 0 1.5
284 0.2452851 0.2460098 1.03518 1 0.00108095 0 0.3303115 0 0 0.9829817 0 0.0007246377 0 0 0.8843286 0.2460098 0 0 0 0 0 0 0 1.5
285 0.2241368 0.2241368 1.001716 1 0.002975598 0 0.3452895 0 0 0.9865846 0 0 0 0 0.8815814 0.2241368 0 0 0 0 0 0 0 1.5
286 0.281505 0.2822296 0.9844992 1 0.002003026 0 0.3446652 0 0 0.9929817 0 0.0007246377 0 0 0.8787633 0.2822296 0 0 0 0 0 0 0 1.5
287 0.2682849 0.2690175 0.9878846 1 0.003036586 0 0.3436513 0 0 0.9929046 0 0.0007326007 0 0 0.879428 0.2690175 0 0 0 0 0 0 0 1.5
288 0.2605098 0.2612344 1.015599 1 0.002133386 0 0.3099717 0 0 0.9828428 0 0.0007246377 0 0 0.8808592 0.2612344 0 0 0 0 0 0 0 1.5
289 0.2433031 0.2440278 0.9980138 1 0.002547613 0 0.3235879 0 0 0.9896483 0 0.0007246377 0 0 0.8832481 0.2440278 0 0 0 0 0 0 0 1.5
290 0.2165053 0.2165053 0.9934165 1 0.003814668 0 0.3064942 0 0 0.9829817 0 0 0 0 0.8829432 0.2165053 -0.1666667 0 0 0 1 0 0 1.5
291 0.2168114 0.2168114 1.019407 1 0.002290135 0 0.3495058 0 0 0.9766842 0 0 0 0 0.8833387 0.2168114 0 0 0 0 0 0 0 1.5
292 0.2173912 0.2173912 1.007786 1 0.004101222 0 0.31499 0 0 0.9794924 0 0 0 0 0.8865468 0.2173912 -0.1666667 0 0 0 1 0 0 1.5
293 0.2269172 0.2276418 1.003889 1 0.003334215 0 0.3133145 0 0 0.9798868 0 0.0007246377 0 0 0.883852 0.2276418 0 0 0 0 0 0 0 1.453431
294 0.2364021 0.2371268 0.9998842 1 0.00306088 0 0.330384 0 0 0.9896483 0 0.0007246377 0 0 0.8803333 0.2371268 0 0 0 0 0 0 0 1.5
295 0.2418092 0.2465764 0.9997322 1 0.00402314 0 0.3109708 0 0.003333333 0.9762333 0 0.001433858 0 0 0.8806254 0.2465764 0 0 0 0 0 0 0 1.5
296 0.1935827 0.1935827 1.002699 1 0.001335716 0 0.3023302 0 0 0.9832513 0 0 0 0 0.89035 0.1935827 -0.1666667 0 0 0 1 0 0 1.5
297 0.247026 0.2477506 1.07108 1 0.002611693 0 0.3155255 0 0 0.9829137 0 0.0007246377 0 0 0.8853371 0.2477506 0 0 0 0 0 0 0 1.5
298 0.2379829 0.2379829 1.028757 1 0.003172475 0 0.3185363 0 0 0.9831833 0 0 0 0 0.8826948 0.2379829 -0.1666667 0 0 0 1 0 0 1.5
299 0.2369875 0.2369875 1.001622 1 0.003711176 0 0.3162303 0 0 0.9832513 0 0 0 0 0.8838534 0.2369875 0 0 0 0 0 0 0 1.5
300 0.2449924 0.2457171 0.953036 1 0.004527103 0 0.3394746 0 0 0.9895095 0 0.0007246377 0 0 0.8790149 0.2457171 0 0 0 0 0 0 0 1.5
301 0.1972319 0.1972319 1.043494 1 0.001728645 0 0.3322234 0 0 0.9831124 0 0 0 0 0.8840455 0.1972319 -0.1666667 0 0 0 1 0 0 1.5
302 0.2125798 0.2133044 1.017918 1 0.002016582 0 0.3135212 0 0 0.9795803 0 0.0007246377 0 0 0.8832284 0.2133044 0 0 0 0 0 0 0 1.5
303 0.2345601 0.2345601 0.9939215 1 0.004004891 0 0.323347 0 0 0.9931206 0 0 0 0 0.8783269 0.2345601 0 0 0 0 0 0 0 1.5
304 0.2597693 0.2604939 1.00327 1 0.002531569 0 0.3288104 0 0 0.9829817 0 0.0007246377 0 0 0.8828539 0.2604939 0 0 0 0 0 0 0 1.378938
305 0.1609208 0.1609208 1.019839 1 0.00336024 0 0.3189443 0 0 0.986315 0 0 0 0 0.8849947 0.1609208 0 0 0 0 0 0 0 1.5
306 0.2601401 0.2608647 0.9856343 1 0.003567982 0 0.3362017 0 0 0.9860372 0 0.0007246377 0 0 0.8814922 0.2608647 0 0 0 0 0 0 0 1.5
307 0.2242414 0.224966 0.9764617 1 0.003546019 0 0.3125676 0 0 0.9835877 0 0.0007246377 0 0 0.8799867 0.224966 0 0 0 0 0 0 0 1.5
308 0.240077 0.2408017 1.02105 1 0.001281598 0 0.3508639 0 0 0.9896483 0 0.0007246377 0 0 0.8765736 0.2408017 0 0 0 0 0 0 0 1.5
309 0.2024648 0.2031895 1.048087 1 0.001666296 0 0.2994318 0 0 0.9796483 0 0.0007246377 0 0 0.8858713 0.2031895 0 0 0 0 0 0 0 1.5
310 0.2284543 0.2291789 0.9982261 1 0.00307149 0 0.3195327 0 0 0.9793706 0 0.0007246377 0 0 0.8773201 0.2291789 0 0 0 0 0 0 0 1.5
311 0.2369707 0.2376953 0.9983488 1 0.003178153 0 0.3308662 0 0 0.9896483 0 0.0007246377 0 0 0.8800902 0.2376953 0 0 0 0 0 0 0 1.5
312 0.1593336 0.1593336 1.053662 1 0.002895512 0 0.3036893 0 0 0.9754735 0 0 0 0 0.8897923 0.1593336 0 0 0 0 0 0 0 1.5
313 0.2809262 0.2816508 0.9951034 1 0.003519117 0 0.3159465 0 0 0.9895803 0 0.0007246377 0 0 0.8819152 0.2816508 0 0 0 0 0 0 0 1.479449
314 0.2681007 0.2688254 1.019733 1 0.002799044 0 0.3466823 0 0 0.9929817 0 0.0007246377 0 0 0.8791882 0.2688254 0 0 0 0 0 0 0 1.5
315 0.2507625 0.2514871 0.9668024 1 0.003350985 0 0.2967046 0 0 0.9861761 0 0.0007246377 0 0 0.8829171 0.2514871 0 0 0 0 0 0 0 1.5
316 0.2210175 0.2217501 1.031538 1 0.003632224 0 0.3379754 0 0 0.986247 0 0.0007326007 0 0 0.8832364 0.2217501 0 0 0 0 0 0 0 1.5
317 0.2444542 0.2451788 1.018414 1 0.001422588 0 0.3284082 0 0 0.9829817 0 0.0007246377 0 0 0.8838402 0.2451788 0 0 0 0 0 0 0 1.5
318 0.2806625 0.2813871 0.9784976 1 0.003188109 0 0.3165963 0 0 0.9895803 0 0.0007246377 0 0 0.8830794 0.2813871 0 0 0 0 0 0 0 1.5
319 0.2613833 0.2621079 0.9967443 1 0.004060624 0 0.3129091 0 0 0.9824881 0 0.0007246377 0 0 0.8842936 0.2621079 0 0 0 0 0 0 0 1.5
320 0.1758509 0.1758509 0.9952528 1 0.001112502 0 0.3271686 0 0 0.9827967 0 0 0 0 0.8843951 0.1758509 0 0 0 0 0 0 0 1.5
321 0.281231 0.2819557 0.9997858 1 0.003081078 0 0.3170784 0 0 0.9895803 0 0.0007246377 0 0 0.8828363 0.2819557 0 0 0 0 0 0 0 1.5
322 0.1943267 0.1957759 0.9999481 1 0.004097398 0 0.3120475 0 0 0.9896483 0 0.001449275 0 0 0.884439 0.1957759 0 0 0 0 0 0 0 1.5
323 0.2378016 0.2378016 1.006877 1 0.00382711 0 0.3179588 0 0 0.9865166 0 0 0 0 0.8839808 0.2378016 -0.1666667 0 0 0 1 0 0 1.5
324 0.2212666 0.2212666 1.034492 1 0.001953044 0 0.3061155 0 0 0.9831859 0 0 0 0 0.8902681 0.2212666 -0.1666667 0 0 0 1 0 0 1.5
325 0.213495 0.2142197 0.9888046 1 0.002939493 0 0.3184202 0 0 0.9829817 0 0.0007246377 0 0 0.8803264 0.2142197 0 0 0 0 0 0 0 1.5
326 0.2347596 0.2395268 1.013955 1 0.002022002 0 0.3115981 0 0.003333333 0.9798444 0 0.001433858 0 0 0.8809856 0.2395268 0 0 0 0 0 0 0 1.5
327 0.1746926 0.1746926 1.025304 1 0.002102178 0 0.3060135 0 0 0.9763068 0 0 0 0 0.8841997 0.1746926 0 0 0 0 0 0 0 1.5
328 0.2705112 0.2712358 0.9909751 1 0.003012681 0 0.3073206 0 0 0.9863804 0 0.0007246377 0 0 0.8895697 0.2712358 0 0 0 0 0 0 0 1.5
329 0.2164276 0.2171522 0.9936576 1 0.004386026 0 0.3030776 0 0 0.9829817 0 0.0007246377 0 0 0.8847039 0.2171522 0 0 0 0 0 0 0 1.5
330 0.1812561 0.1819808 1.013002 1 0.002782451 0 0.2961276 0 0 0.986315 0 0.0007246377 0 0 0.8885518 0.1819808 0 0 0 0 0 0 0 1.5
331 0.2365296 0.2372542 0.9953954 1 0.003403861 0 0.3074828 0 0 0.986315 0 0.0007246377 0 0 0.8870263 0.2372542 0 0 0 0 0 0 0 1.5
332 0.2597693 0.2604939 1.00436 1 0.002121143 0 0.3288104 0 0 0.9829817 0 0.0007246377 0 0 0.8828539 0.2604939 0 0 0 0 0 0 0 1.5
333 0.2001949 0.2009275 1.010766 1 0.004136516 0 0.3222883 0 0 0.9834299 0 0.0007326007 0 0 0.8861091 0.2009275 0 0 0 0 0 0 0 1.5
334 0.1959394 0.196664 1.020651 1 0.002294186 0 0.3178939 0 0 0.986315 0 0.0007246377 0 0 0.8780239 0.196664 0 0 0 0 0 0 0 1.5
335 0.1959346 0.1966593 1.022549 1 0.002387965 0 0.3083343 0 0 0.9829137 0 0.0007246377 0 0 0.8842315 0.1966593 0 0 0 0 0 0 0 1.5
336 0.2474456 0.2481703 1.009672 1 0.001470286 0 0.3245987 0 0 0.9828456 0 0.0007246377 0 0 0.8835035 0.2481703 0 0 0 0 0 0 0 1.5
337 0.2554797 0.2562044 1.055531 1 0.002688578 0 0.3306861 0 0 0.9864539 0 0.0007246377 0 0 0.8845436 0.2562044 0 0 0 0 0 0 0 1.5
338 0.2693367 0.2707706 0.9948416 1 0.005513594 0 0.3082046 0 0 0.986247 0 0.001433858 0 0 0.8851665 0.2707706 0 0 0 0 0 0 0 1.5
339 0.294952 0.2956766 0.9877058 1 0.00266044 0 0.3106511 0 0 0.986315 0 0.0007246377 0 0 0.8814698 0.2956766 0 0 0 0 0 0 0 1.5
340 0.2952509 0.2959755 0.9917926 1 0.002667724 0 0.3101005 0 0 0.986247 0 0.0007246377 0 0 0.8815253 0.2959755 0 0 0 0 0 0 0 1.5
341 0.1940838 0.1940838 1.023552 1 0.003218536 0 0.2898567 0 0 0.9829817 0 0 0 0 0.8856205 0.1940838 -0.1666667 0 0 0 1 0 0 1.5
342 0.2153534 0.2153534 1.021593 1 0.001679163 0 0.3009174 0 0 0.9797872 0 0 0 0 0.8880762 0.2153534 -0.1666667 0 0 0 1 0 0 1.5
343 0.2381065 0.2381065 1.00787 1 0.004816837 0 0.3190908 0 0 0.9865166 0 0 0 0 0.8849018 0.2381065 -0.1666667 0 0 0 1 0 0 1.5
344 0.222586 0.2233106 1.004628 1 0.001383014 0 0.3277316 0 0 0.9795095 0 0.0007246377 0 0 0.8836801 0.2233106 0 0 0 0 0 0 0 1.5
345 0.1825545 0.1825545 1.051411 1 0.002127342 0 0.319072 0 0 0.9796483 0 0 0 0 0.8856932 0.1825545 0 0 0 0 0 0 0 1.5
346 0.1810226 0.1817472 1.018423 1 0.003636522 0 0.2983785 0 0 0.986315 0 0.0007246377 0 0 0.888222 0.1817472 0 0 0 0 0 0 0 1.5
347 0.193694 0.193694 0.9629609 1 0.003397971 0 0.3282677 0 0 0.9831152 0 0 0 0 0.8873927 0.193694 0 0 0 0 0 0 0 1.5
348 0.1797186 0.1797186 1.032257 1 0.001892044 0 0.3238949 0 0 0.9796483 0 0 0 0 0.8852313 0.1797186 -0.1666667 0 0 0 1 0 0 1.5
349 0.2482276 0.2489079 1.007968 1 0.00293077 0 0.3233203 0 0 0.9764857 0 0.0006802721 0 0 0.8835601 0.2489079 0 0 0 0 0 0 0 1.5
350 0.2439799 0.2447046 0.9805278 1 0.003300556 0 0.3385163 0 0 0.9895095 0 0.0007246377 0 0 0.8798436 0.2447046 0 0 0 0 0 0 0 1.5
351 0.236892 0.2376166 1.036964 1 0.002659047 0 0.2957946 0 0 0.9795123 0 0.0007246377 0 0 0.8825864 0.2376166 0 0 0 0 0 0 0 1.5
352 0.1776283 0.1776283 1.0125 1 0.002874395 0 0.2957324 0 0 0.9790686 0 0 0 0 0.8837241 0.1776283 -0.1666667 0 0 0 1 0 0 1.5
353 0.2029578 0.2029578 1.025891 1 0.001940864 0 0.343049 0 0 0.9864432 0 0 0 0 0.8839116 0.2029578 0 0 0 0 0 0 0 1.5
354 0.2418092 0.2465764 0.9714907 1 0.003455776 0 0.3099923 0 0.003333333 0.9762333 0 0.001433858 0 0 0.8799051 0.2465764 0 0 0 0 0 0 0 1.5
355 0.2290695 0.2297942 0.9986057 1 0.002506464 0 0.3123335 0 0 0.986315 0 0.0007246377 0 0 0.8857062 0.2297942 0 0 0 0 0 0 0 1.5
356 0.27318 0.2739047 1.00008 1 0.002885737 0 0.3056496 0 0 0.9793706 0 0.0007246377 0 0 0.8836092 0.2739047 0 0 0 0 0 0 0 1.5
357 0.2014401 0.2021648 1.008934 1 0.002955447 0 0.3488491 0 0 0.9861761 0 0.0007246377 0 0 0.8771659 0.2021648 0 0 0 0 0 0 0 1.5
358 0.2135452 0.2135452 1.013897 1 0.003265901 0 0.3112393 0 0 0.9797791 0 0 0 0 0.8825166 0.2135452 0 0 0 0 0 0 0 1.5
359 0.2375124 0.2382371 0.9929964 1 0.002633175 0 0.3069638 0 0 0.9792317 0 0.0007246377 0 0 0.8755249 0.2382371 0 0 0 0 0 0 0 1.496677
360 0.2154893 0.2154893 0.9971881 1 0.003257861 0 0.3104402 0 0 0.9765846 0 0 0 0 0.8877693 0.2154893 0 0 0 0 0 0 0 1.5
361 0.2856323 0.2870372 0.9993212 1 0.004403774 0 0.3547906 0 0 0.9898953 0 0.00140491 0 0 0.8788344 0.2870372 0 0 0 0 0 0 0 1.5
362 0.2811643 0.2818889 1.039066 1 0.002378558 0 0.312752 0 0 0.986247 0 0.0007246377 0 0 0.8832409 0.2818889 0 0 0 0 0 0 0 1.353719
363 0.2807315 0.2814562 1.02335 1 0.001963737 0 0.3115025 0 0 0.986315 0 0.0007246377 0 0 0.8817804 0.2814562 0 0 0 0 0 0 0 1.5
364 0.2538127 0.2544929 0.9929222 1 0.004394357 0 0.3395546 0 0 0.9772089 0 0.0006802721 0 0 0.8819869 0.2544929 -0.1666667 0 0 0 1 0 0 1.5
365 0.2319082 0.2326328 1.008667 1 0.002616609 0 0.2988262 0 0 0.9793706 0 0.0007246377 0 0 0.8814807 0.2326328 0 0 0 0 0 0 0 1.5
366 0.2582208 0.2589454 0.9737242 1 0.00252494 0 0.304754 0 0 0.9796483 0 0.0007246377 0 0 0.886525 0.2589454 0 0 0 0 0 0 0 1.411149
367 0.2601401 0.2608647 0.979846 1 0.003359876 0 0.3362017 0 0 0.9860372 0 0.0007246377 0 0 0.8814922 0.2608647 0 0 0 0 0 0 0 1.410424
368 0.2271268 0.2311848 0.9920939 1 0.001798889 0 0.3171222 0 0.003333333 0.9763097 0 0.0007246377 0 0 0.879531 0.2311848 0 0 0 0 0 0 0 1.5
369 0.2725437 0.2732684 0.9890265 1 0.003509366 0 0.3081902 0 0 0.9826359 0 0.0007246377 0 0 0.8832555 0.2732684 0 0 0 0 0 0 0 1.491034
370 0.2957152 0.2964398 0.9855189 1 0.003008623 0 0.3155772 0 0 0.9895803 0 0.0007246377 0 0 0.8813615 0.2964398 0 0 0 0 0 0 0 1.5
371 0.2494926 0.2508975 1.003664 1 0.003176858 0 0.3063668 0 0 0.9762841 0 0.00140491 0 0 0.8800524 0.2508975 0 0 0 0 0 0 0 1.5
372 0.1932224 0.1932224 0.9764184 1 0.00302828 0 0.3160486 0 0 0.9763097 0 0 0 0 0.8862671 0.1932224 0 0 0 0 0 0 0 1.5
373 0.2699426 0.2740005 0.9793631 1 0.003912904 0 0.3139328 0 0.003333333 0.9760999 0 0.0007246377 0 0 0.8832469 0.2740005 0 0 0 0 0 0 0 1.5
374 0.2299101 0.2299101 0.9945159 1 0.00402052 0 0.3138749 0 0 0.9764855 0 0 0 0 0.8858974 0.2299101 -0.1666667 0 0 0 1 0 0 1.5
375 0.2391178 0.2398425 1.003732 1 0.003007127 0 0.3093878 0 0 0.9896483 0 0.0007246377 0 0 0.8790693 0.2398425 0 0 0 0 0 0 0 1.190644
376 0.2367973 0.237522 0.9697561 1 0.004087799 0 0.3232718 0 0 0.986247 0 0.0007246377 0 0 0.8844716 0.237522 0 0 0 0 0 0 0 1.201157
377 0.1939671 0.1939671 1.012057 1 0.003741919 0 0.2886805 0 0 0.9830525 0 0 0 0 0.8851074 0.1939671 -0.1666667 0 0 0 1 0 0 1.5
378 0.2804398 0.2811644 0.9889856 1 0.00322412 0 0.3184618 0 0 0.9895803 0 0.0007246377 0 0 0.8824232 0.2811644 0 0 0 0 0 0 0 1.5
379 0.2806272 0.2813519 1.019926 1 0.002252061 0 0.3164971 0 0 0.9896483 0 0.0007246377 0 0 0.8818598 0.2813519 0 0 0 0 0 0 0 1.5
380 0.2303236 0.2303236 1.002382 1 0.003303957 0 0.3081957 0 0 0.9827748 0 0 0 0 0.8854489 0.2303236 -0.1666667 0 0 0 1 0 0 1.5
381 0.2674279 0.2681525 1.001698 1 0.003591833 0 0.3427044 0 0 0.9929817 0 0.0007246377 0 0 0.8808276 0.2681525 0 0 0 0 0 0 0 1.5
382 0.2809262 0.2816508 0.9987118 1 0.00577681 0 0.3159465 0 0 0.9895803 0 0.0007246377 0 0 0.8819152 0.2816508 0 0 0 0 0 0 0 1.5
383 0.2368053 0.23753 1.013097 1 0.003278205 0 0.3248388 0 0 0.986247 0 0.0007246377 0 0 0.8803094 0.23753 0 0 0 0 0 0 0 1.228734
384 0.2315241 0.2322333 0.9751345 1 0.003576969 0 0.3216157 0 0 0.9831206 0 0.0007092199 0 0 0.8760799 0.2322333 0 0 0 0 0 0 0 1.5
385 0.2871321 0.2878568 0.971739 1 0.003432886 0 0.3016944 0 0 0.9793025 0 0.0007246377 0 0 0.8817014 0.2878568 0 0 0 0 0 0 0 1.5
386 0.1594517 0.1594517 0.9770159 1 0.003886338 0 0.3025315 0 0 0.9769239 0 0 0 0 0.8786041 0.1594517 -0.1666667 0 0 0 1 0 0 1.5
387 0.1935152 0.1935152 1.013475 1 0.002288206 0 0.2893746 0 0 0.9829817 0 0 0 0 0.8858636 0.1935152 -0.1666667 0 0 0 1 0 0 1.348987
388 0.1946029 0.1946029 0.9838969 1 0.004152265 0 0.3341205 0 0 0.9865166 0 0 0 0 0.8802512 0.1946029 0 0 0 0 0 0 0 1.5
389 0.2585942 0.2593188 0.9691469 1 0.004625388 0 0.3105779 0 0 0.9895803 0 0.0007246377 0 0 0.8895296 0.2593188 0 0 0 0 0 0 0 1.5
390 0.1940838 0.1940838 0.9873109 1 0.002758186 0 0.2898567 0 0 0.9829817 0 0 0 0 0.8856205 0.1940838 -0.1666667 0 0 0 1 0 0 1.5
391 0.2394597 0.2401843 0.9689889 1 0.002442126 0 0.3056138 0 0 0.986315 0 0.0007246377 0 0 0.8796519 0.2401843 0 0 0 0 0 0 0 1.5
392 0.1807504 0.1814751 1.019206 1 0.003254789 0 0.3200672 0 0 0.986315 0 0.0007246377 0 0 0.8796002 0.1814751 0 0 0 0 0 0 0 1.5
393 0.2447144 0.2454391 0.9853513 1 0.003007668 0 0.3240167 0 0 0.986315 0 0.0007246377 0 0 0.878859 0.2454391 0 0 0 0 0 0 0 1.369424
394 0.1811952 0.1819198 0.9919625 1 0.002595532 0 0.2883711 0 0 0.9828428 0 0.0007246377 0 0 0.8834156 0.1819198 0 0 0 0 0 0 0 1.5
395 0.2147849 0.2147849 0.9959399 1 0.001327039 0 0.302258 0 0 0.9797872 0 0 0 0 0.8883193 0.2147849 -0.1666667 0 0 0 1 0 0 1.5
396 0.2173198 0.2180444 0.9928952 1 0.00386974 0 0.305322 0 0 0.9827039 0 0.0007246377 0 0 0.8830348 0.2180444 0 0 0 0 0 0 0 1.5
397 0.2579206 0.2586452 0.967546 1 0.003760278 0 0.3210113 0 0 0.9801155 0 0.0007246377 0 0 0.8814257 0.2586452 0 0 0 0 0 0 0 1.5
398 0.2865929 0.2873175 0.9524855 1 0.00524932 0 0.3105655 0 0 0.9826359 0 0.0007246377 0 0 0.8818551 0.2873175 0 0 0 0 0 0 0 1.5
399 0.1856385 0.1856385 1.018519 1 0.001983524 0 0.3220062 0 0 0.9762388 0 0 0 0 0.8820453 0.1856385 0 0 0 0 0 0 0 1.5
400 0.1939504 0.1939504 1.012872 1 0.00221918 0 0.3278839 0 0 0.9832513 0 0 0 0 0.8820763 0.1939504 -0.1666667 0 0 0 1 0 0 1.323703
401 0.1945186 0.1945186 0.9924842 1 0.001877382 0 0.2988288 0 0 0.979711 0 0 0 0 0.8853691 0.1945186 0 0 0 0 0 0 0 1.5
402 0.1589036 0.1589036 0.9879865 1 0.002386016 0 0.3345357 0 0 0.9765414 0 0 0 0 0.8884036 0.1589036 0 0 0 0 0 0 0 1.5
403 0.2866931 0.2874177 0.976087 1 0.003604265 0 0.3157282 0 0 0.9763466 0 0.0007246377 0 0 0.8831146 0.2874177 0 0 0 0 0 0 0 1.478448
404 0.1714168 0.1714168 1.029761 1 0.002946781 0 0.3237319 0 0 0.9864539 0 0 0 0 0.8819597 0.1714168 -0.1666667 0 0 0 1 0 0 1.5
405 0.2738061 0.2738061 0.9660269 1 0.002995517 0 0.3073717 0 0 0.9827776 0 0 0 0 0.8788246 0.2738061 0 0 0 0 0 0 0 1.312306
406 0.2163804 0.217105 0.9874716 1 0.00368569 0 0.2974485 0 0 0.9796483 0 0.0007246377 0 0 0.8846396 0.217105 0 0 0 0 0 0 0 1.5
407 0.2238588 0.2245834 0.9831891 1 0.003306036 0 0.3102165 0 0 0.9896483 0 0.0007246377 0 0 0.8820347 0.2245834 0 0 0 0 0 0 0 1.5
408 0.2166277 0.2173524 0.9958307 1 0.003912871 0 0.319412 0 0 0.9828456 0 0.0007246377 0 0 0.8762546 0.2173524 0 0 0 0 0 0 0 1.490067
409 0.2897917 0.2905243 1.025378 1 0.005025238 0 0.3011334 0 0 0.9864512 0 0.0007326007 0 0 0.8895102 0.2905243 0 0 0 0 0 0 0 1.5
410 0.1944857 0.1952104 0.9698024 1 0.003176895 0 0.2987543 0 0 0.986315 0 0.0007246377 0 0 0.8803655 0.1952104 0 0 0 0 0 0 0 1.5
411 0.255609 0.2563336 0.9891755 1 0.005341244 0 0.3176454 0 0 0.9893585 0 0.0007246377 0 0 0.8788257 0.2563336 -0.08333333 0 0 0 1 0 0 1.5
412 0.2915582 0.2922828 0.9811083 1 0.004223291 0 0.3220705 0 0 0.9896483 0 0.0007246377 0 0 0.8845373 0.2922828 0 0 0 0 0 0 0 1.343515
413 0.2242691 0.2249938 1.001647 1 0.003349443 0 0.3558368 0 0 0.9929817 0 0.0007246377 0 0 0.8767094 0.2249938 0 0 0 0 0 0 0 1.5
414 0.2128673 0.2176345 1.015296 1 0.002194825 0 0.3361318 0 0.003333333 0.9767675 0 0.001433858 0 0 0.88247 0.2176345 0 0 0 0 0 0 0 1.5
415 0.2203372 0.2210618 1.017287 1 0.002089727 0 0.3056323 0 0 0.975065 0 0.0007246377 0 0 0.8800556 0.2210618 -0.05555556 0 0 0 1 0 0 1.5
416 0.2150495 0.2157741 0.9754 1 0.004481214 0 0.3520262 0 0 0.9798644 0 0.0007246377 0 0 0.8801174 0.2157741 0 0 0 0 0 0 0 1.5
417 0.2954103 0.2961349 1.005356 1 0.002983428 0 0.3144453 0 0 0.9895803 0 0.0007246377 0 0 0.8804405 0.2961349 0 0 0 0 0 0 0 1.5
418 0.2301829 0.2301829 0.97552 1 0.004942832 0 0.3199292 0 0 0.9764855 0 0 0 0 0.8850174 0.2301829 -0.1666667 0 0 0 1 0 0 1.5
419 0.2305908 0.2313155 1.01681 1 0.003906967 0 0.2967359 0 0 0.9793706 0 0.0007246377 0 0 0.8813883 0.2313155 0 0 0 0 0 0 0 1.5
420 0.1929793 0.1978222 0.993876 1 0.003092157 0 0.3386023 0 0.003401361 0.9766924 0 0.001441484 0 0 0.8780486 0.1978222 0 0 0 0 0 0 0 1.5
421 0.3011706 0.3026045 0.9848979 1 0.00326889 0 0.3430774 0 0 0.9861761 0 0.001433858 0 0 0.874829 0.3026045 0 0 0 0 0 0 0 1.5
422 0.2879102 0.2886349 0.9820892 1 0.002469414 0 0.3126558 0 0 0.9826359 0 0.0007246377 0 0 0.8819475 0.2886349 0 0 0 0 0 0 0 1.5
423 0.2324965 0.2332211 0.9997871 1 0.002462377 0 0.339356 0 0 0.986315 0 0.0007246377 0 0 0.875063 0.2332211 0 0 0 0 0 0 0 1.5
424 0.272734 0.2734587 0.9671224 1 0.00405812 0 0.328247 0 0 0.9827776 0 0.0007246377 0 0 0.8766421 0.2734587 0 0 0 0 0 0 0 1.5
425 0.2280069 0.2287315 1.020116 1 0.002447183 0 0.3277815 0 0 0.9895803 0 0.0007246377 0 0 0.8777577 0.2287315 0 0 0 0 0 0 0 1.5
426 0.2174241 0.2181487 1.011721 1 0.002869708 0 0.3003273 0 0 0.9793706 0 0.0007246377 0 0 0.8829554 0.2181487 0 0 0 0 0 0 0 1.496989
427 0.2802268 0.2802268 0.9615355 1 0.00397971 0 0.3180239 0 0 0.9896483 0 0 0 0 0.8826828 0.2802268 0 0 0 0 0 0 0 1.5
428 0.2371907 0.2379154 0.982957 1 0.002644096 0 0.3231171 0 0 0.9789326 0 0.0007246377 0 0 0.8800745 0.2379154 0 0 0 0 0 0 0 1.5
429 0.1381066 0.1381066 0.9749599 1 0.00429315 0 0.3228567 0 0 0.9831833 0 0 0 0 0.8862892 0.1381066 0 0 0 0 0 0 0 1.306081
430 0.2720573 0.272782 1.001648 1 0.002505877 0 0.3080033 0 0 0.9826359 0 0.0007246377 0 0 0.8836516 0.272782 0 0 0 0 0 0 0 1.5
431 0.1824446 0.1824446 0.9840194 1 0.003756342 0 0.317993 0 0 0.9865846 0 0 0 0 0.8833714 0.1824446 0 0 0 0 0 0 0 1.5
432 0.2209567 0.2209567 1.026702 1 0.003859194 0 0.3329689 0 0 0.9825529 0 0 0 0 0.8850158 0.2209567 0 0 0 0 0 0 0 1.5
433 0.2806625 0.2813871 0.9926436 1 0.00430487 0 0.3165963 0 0 0.9895803 0 0.0007246377 0 0 0.8830794 0.2813871 0 0 0 0 0 0 0 1.5
434 0.2365773 0.2373019 0.9897901 1 0.002986599 0 0.2976552 0 0 0.9861081 0 0.0007246377 0 0 0.8844473 0.2373019 0 0 0 0 0 0 0 1.5
435 0.2529025 0.2536271 0.9893997 1 0.002348774 0 0.3286185 0 0 0.9895803 0 0.0007246377 0 0 0.8779838 0.2536271 0 0 0 0 0 0 0 1.5
436 0.2857956 0.2865203 0.9805542 1 0.003354985 0 0.3174207 0 0 0.976168 0 0.0007246377 0 0 0.8844422 0.2865203 0 0 0 0 0 0 0 1.5
437 0.2799137 0.2806383 1.000441 1 0.002772534 0 0.3149881 0 0 0.9895803 0 0.0007246377 0 0 0.8827439 0.2806383 0 0 0 0 0 0 0 1.5
438 0.2374386 0.2381633 1.015388 1 0.002903589 0 0.3222815 0 0 0.986247 0 0.0007246377 0 0 0.8788103 0.2381633 0 0 0 0 0 0 0 1.5
439 0.2538884 0.254613 1.004335 1 0.001861155 0 0.3538752 0 0 0.9929817 0 0.0007246377 0 0 0.8754214 0.254613 0 0 0 0 0 0 0 1.5
440 0.2154052 0.2161299 0.9914554 1 0.004168375 0 0.3158302 0 0 0.9765311 0 0.0007246377 0 0 0.8838029 0.2161299 0 0 0 0 0 0 0 1.5
441 0.2873934 0.2881181 0.9765229 1 0.004037605 0 0.3094035 0 0 0.9827039 0 0.0007246377 0 0 0.8813925 0.2881181 0 0 0 0 0 0 0 1.5
442 0.2725783 0.273303 0.981245 1 0.004962486 0 0.3107085 0 0 0.9827039 0 0.0007246377 0 0 0.8837723 0.273303 0 0 0 0 0 0 0 1.5
443 0.2594766 0.2602012 0.9697735 1 0.002512326 0 0.3379735 0 0 0.9895095 0 0.0007246377 0 0 0.8775401 0.2602012 0 0 0 0 0 0 0 1.5
444 0.2506105 0.2513351 1.018496 1 0.002725309 0 0.3193193 0 0 0.986315 0 0.0007246377 0 0 0.8760433 0.2513351 0 0 0 0 0 0 0 1.5
445 0.2717584 0.272483 0.9743808 1 0.004729092 0 0.3085539 0 0 0.9827039 0 0.0007246377 0 0 0.8835962 0.272483 0 0 0 0 0 0 0 1.5
446 0.2510941 0.2518188 0.9961144 1 0.002480334 0 0.3302172 0 0 0.982565 0 0.0007246377 0 0 0.8788804 0.2518188 0 0 0 0 0 0 0 1.5
447 0.2825849 0.2833095 0.9993748 1 0.002032609 0 0.3366908 0 0 0.9896483 0 0.0007246377 0 0 0.8790303 0.2833095 0 0 0 0 0 0 0 1.5
448 0.2812034 0.2812034 0.9923609 1 0.003921628 0 0.3185351 0 0 0.9895803 0 0 0 0 0.8832331 0.2812034 0 0 0 0 0 0 0 1.5
449 0.2505062 0.2512309 1.012126 1 0.002178607 0 0.3231997 0 0 0.9896483 0 0.0007246377 0 0 0.8762829 0.2512309 0 0 0 0 0 0 0 1.5
450 0.2512499 0.2519746 0.9987005 1 0.003641817 0 0.3254587 0 0 0.9895803 0 0.0007246377 0 0 0.8784671 0.2519746 0 0 0 0 0 0 0 1.5
451 0.2954103 0.2961349 0.9859444 1 0.003913882 0 0.3144453 0 0 0.9895803 0 0.0007246377 0 0 0.8804405 0.2961349 0 0 0 0 0 0 0 1.5
452 0.2396603 0.2403849 0.9656079 1 0.004136652 0 0.3108056 0 0 0.9896483 0 0.0007246377 0 0 0.8806523 0.2403849 0 0 0 0 0 0 0 1.5
453 0.2681007 0.2688254 1.009272 1 0.00310114 0 0.3381919 0 0 0.9896483 0 0.0007246377 0 0 0.8805051 0.2688254 0 0 0 0 0 0 0 1.5
454 0.215989 0.2167136 1.002193 1 0.002677305 0 0.3435146 0 0 0.9828428 0 0.0007246377 0 0 0.8813803 0.2167136 0 0 0 0 0 0 0 1.5
455 0.1971634 0.1978881 1.009788 1 0.002656731 0 0.3323837 0 0 0.9893585 0 0.0007246377 0 0 0.8776097 0.1978881 -0.08333333 0 0 0 1 0 0 1.5
456 0.2165433 0.2165433 0.9684805 1 0.004729206 0 0.3051704 0 0 0.9827039 0 0 0 0 0.8830961 0.2165433 0 0 0 0 0 0 0 1.5
457 0.1855385 0.1855385 1.011557 1 0.00183657 0 0.3195218 0 0 0.9763068 0 0 0 0 0.87967 0.1855385 0 0 0 0 0 0 0 1.5
458 0.2248713 0.2255959 0.9830599 1 0.003010808 0 0.3111749 0 0 0.9896483 0 0.0007246377 0 0 0.881206 0.2255959 0 0 0 0 0 0 0 1.5
459 0.2493061 0.2493061 0.9730709 1 0.003188674 0 0.3135577 0 0 0.982414 0 0 0 0 0.8790584 0.2493061 -0.08333333 0 0 0 1 0 0 1.5
460 0.239196 0.2399206 0.9826723 1 0.003330612 0 0.3053289 0 0 0.986315 0 0.0007246377 0 0 0.8808161 0.2399206 0 0 0 0 0 0 0 1.5
461 0.2514548 0.2521794 1.031439 1 0.002551619 0 0.3282083 0 0 0.9896483 0 0.0007246377 0 0 0.8781981 0.2521794 0 0 0 0 0 0 0 1.5
462 0.1805528 0.1812774 1.012282 1 0.002548939 0 0.3167071 0 0 0.986315 0 0.0007246377 0 0 0.8784217 0.1812774 0 0 0 0 0 0 0 1.5
463 0.2373343 0.238059 0.9948026 1 0.002523339 0 0.3284344 0 0 0.9895803 0 0.0007246377 0 0 0.8790069 0.238059 0 0 0 0 0 0 0 1.5
464 0.2843624 0.285087 0.9980382 1 0.002752606 0 0.3108249 0 0 0.986247 0 0.0007246377 0 0 0.8855394 0.285087 0 0 0 0 0 0 0 1.5
465 0.2858874 0.286612 0.9879947 1 0.003285246 0 0.3134339 0 0 0.9895803 0 0.0007246377 0 0 0.881063 0.286612 0 0 0 0 0 0 0 1.5
466 0.2169489 0.2176736 0.9924142 1 0.001749947 0 0.2979306 0 0 0.9796483 0 0.0007246377 0 0 0.8843965 0.2176736 0 0 0 0 0 0 0 1.5
467 0.2951466 0.2958712 1.010415 1 0.004495034 0 0.3150951 0 0 0.9895803 0 0.0007246377 0 0 0.8816047 0.2958712 0 0 0 0 0 0 0 1.5
468 0.3226203 0.3240541 0.983307 1 0.003907911 0 0.3210504 0 0 0.986247 0 0.001433858 0 0 0.8792041 0.3240541 0 0 0 0 0 0 0 1.5
469 0.2370014 0.2370014 1.038491 1 0.003559846 0 0.3188734 0 0 0.9865846 0 0 0 0 0.8844275 0.2370014 -0.1666667 0 0 0 1 0 0 1.5
470 0.2530127 0.2537373 1.004975 1 0.00299607 0 0.3253064 0 0 0.986315 0 0.0007246377 0 0 0.87877 0.2537373 0 0 0 0 0 0 0 1.5
471 0.2415651 0.2463323 1.009845 1 0.003309197 0 0.3133889 0 0.003333333 0.9762333 0 0.001433858 0 0 0.8806505 0.2463323 0 0 0 0 0 0 0 1.5
472 0.2809262 0.2816508 0.9965092 1 0.002534933 0 0.3159465 0 0 0.9895803 0 0.0007246377 0 0 0.8819152 0.2816508 0 0 0 0 0 0 0 1.5
473 0.2755752 0.2762999 0.9664344 1 0.005229192 0 0.3110286 0 0 0.9895803 0 0.0007246377 0 0 0.8801149 0.2762999 0 0 0 0 0 0 0 1.5
474 0.2856498 0.2863744 0.9913272 1 0.003318328 0 0.313148 0 0 0.9895803 0 0.0007246377 0 0 0.8804011 0.2863744 0 0 0 0 0 0 0 1.5
475 0.2447377 0.2454623 1.019642 1 0.002289917 0 0.3220471 0 0 0.9824911 0 0.0007246377 0 0 0.879161 0.2454623 0 0 0 0 0 0 0 1.5
476 0.2806625 0.2813871 0.9960239 1 0.00407499 0 0.3165963 0 0 0.9895803 0 0.0007246377 0 0 0.8830794 0.2813871 0 0 0 0 0 0 0 1.5
477 0.2803636 0.2810882 0.9778935 1 0.00536927 0 0.3171469 0 0 0.9896483 0 0.0007246377 0 0 0.883024 0.2810882 0 0 0 0 0 0 0 1.5
478 0.2674909 0.2682155 1.026176 1 0.002355844 0 0.3221227 0 0 0.986247 0 0.0007246377 0 0 0.8764297 0.2682155 0 0 0 0 0 0 0 1.5
479 0.2241368 0.2241368 0.9957017 1 0.002864323 0 0.3452895 0 0 0.9865846 0 0 0 0 0.8815814 0.2241368 0 0 0 0 0 0 0 1.5
480 0.258781 0.2595056 0.9463647 1 0.005871173 0 0.3069341 0 0 0.9827776 0 0.0007246377 0 0 0.8801456 0.2595056 0 0 0 0 0 0 0 1.5
481 0.2254122 0.2254122 0.9777062 1 0.003828332 0 0.3131137 0 0 0.9896483 0 0 0 0 0.8813597 0.2254122 0 0 0 0 0 0 0 1.5
482 0.2605653 0.2612899 0.9745546 1 0.004039347 0 0.3360477 0 0 0.986315 0 0.0007246377 0 0 0.8832537 0.2612899 0 0 0 0 0 0 0 1.5
483 0.2240104 0.224735 0.9804824 1 0.00361133 0 0.3194427 0 0 0.983359 0 0.0007246377 0 0 0.8829724 0.224735 0 0 0 0 0 0 0 1.5
484 0.2167512 0.2174759 0.9934695 1 0.003526671 0 0.3048398 0 0 0.9827039 0 0.0007246377 0 0 0.8832779 0.2174759 0 0 0 0 0 0 0 1.5
485 0.2246337 0.2253583 0.9983938 1 0.003011568 0 0.310889 0 0 0.9896483 0 0.0007246377 0 0 0.8805441 0.2253583 0 0 0 0 0 0 0 1.5
486 0.2676916 0.2684162 0.9751855 1 0.002952792 0 0.3420546 0 0 0.9929817 0 0.0007246377 0 0 0.8796634 0.2684162 0 0 0 0 0 0 0 1.5
487 0.2628125 0.2635371 0.9813825 1 0.004959974 0 0.3109024 0 0 0.976463 0 0.0007246377 0 0 0.8849325 0.2635371 0 0 0 0 0 0 0 1.5
488 0.2272155 0.2319827 1.002965 1 0.003126321 0 0.3068329 0 0.003333333 0.976375 0 0.001433858 0 0 0.8763067 0.2319827 0 0 0 0 0 0 0 1.5
489 0.2582208 0.2589454 1.004928 1 0.002922654 0 0.3065767 0 0 0.9796483 0 0.0007246377 0 0 0.886525 0.2589454 0 0 0 0 0 0 0 1.5
490 0.2273138 0.2280384 0.9856064 1 0.003508687 0 0.29957 0 0 0.9828428 0 0.0007246377 0 0 0.8822494 0.2280384 0 0 0 0 0 0 0 1.5
491 0.2232616 0.2239862 0.9996925 1 0.003305134 0 0.3228151 0 0 0.9834755 0 0.0007246377 0 0 0.8828952 0.2239862 0 0 0 0 0 0 0 1.5
492 0.2141417 0.2148664 1.004418 1 0.002184745 0 0.3150604 0 0 0.976315 0 0.0007246377 0 0 0.8817395 0.2148664 0 0 0 0 0 0 0 1.5
493 0.2719718 0.2726964 0.9992595 1 0.004257679 0 0.3154172 0 0 0.9895803 0 0.0007246377 0 0 0.8822946 0.2726964 0 0 0 0 0 0 0 1.5
494 0.215481 0.215481 0.976751 1 0.004915237 0 0.3121381 0 0 0.9797139 0 0 0 0 0.881633 0.215481 0 0 0 0 0 0 0 1.5
495 0.2861039 0.2861039 0.9490347 1 0.004826493 0 0.3157744 0 0 0.9895803 0 0 0 0 0.8803223 0.2861039 0 0 0 0 0 0 0 1.5
```

</details>

<details><summary>Couplets · 496 states</summary>

```text
id F R H ok J repel N Npen rep3 D2 Dpen cross emptyPen Hpen noE meter rhyme E0 575 pairs bad short empty peak
0 -0.0007246377 0 1.005302 1 0.001291414 0 0.3447577 0 0 0.9861761 0 0.0007246377 0 0 0.884299 0.2469847 0 0 0 0 0 0 0 1.5
1 -0.001441484 0 0.9806412 1 0.001988861 0 0.3249037 0 0 0.9895803 0 0.001441484 0 0 0.8738492 0.1610073 0 0 0 0 0 0 0 1.5
2 -0.0007246377 0 0.9826462 1 0.0005890739 0 0.3298294 0 0 0.9829817 0 0.0007246377 0 0 0.8845718 0.2454412 0 0 0 0 0 0 0 1.5
3 -0.004609856 0 1.014271 1 0.001788621 0 0.3534861 0 0.003144654 0.9802024 0 0.001465201 0 0 0.8813941 0.1817873 0 0 0 0 0 0 0 1.5
4 -0.0007407407 0 1.034539 1 0.002822186 0 0.3532742 0 0 0.9854196 0 0.0007407407 0 0 0.8757838 0.2194428 0 0 0 0 0 0 0 1.5
5 -0.001465201 0 1.020898 1 0.00125869 0 0.3429393 0 0 0.9894356 0 0.001465201 0 0 0.87903 0.2107455 0 0 0 0 0 0 0 1.5
6 -0.001457238 0 1.015253 1 0.001304673 0 0.3214786 0 0 0.9825561 0 0.001457238 0 0 0.8852535 0.2447254 0 0 0 0 0 0 0 1.337335
7 -0.001465201 0 0.9857595 1 0.001974665 0 0.3003495 0 0 0.9825529 0 0.001465201 0 0 0.8840495 0.2183826 0 0 0 0 0 0 0 1.287591
8 -0.001465201 0 1.044609 1 0.005233312 0 0.3292429 0 0 0.9892846 0 0.001465201 0 0 0.8902375 0.2320948 0 0 0 0 0 0 0 1.5
9 0 0 0.9745538 1 0.0008364655 0 0.3177701 0 0 0.979918 0 0 0 0 0.8897534 0.2152863 0 0 0 0 0 0 0 1.5
10 -0.0007246377 0 1.051794 1 0.002469885 0 0.3052041 0 0 0.9822409 0 0.0007246377 0 0 0.8858232 0.2034203 0 0 0 0 0 0 0 1.5
11 -0.08333333 -0.08333333 1.037254 1 0.00228828 0 0.3208683 0 0 0.9899154 0 0 0 0 0.8896956 0.2278143 -0.08333333 0 0 0 1 0 0 1.5
12 -0.0007246377 0 0.9802461 1 0.001240773 0 0.3277751 0 0 0.9827776 0 0.0007246377 0 0 0.8785309 0.2602405 0 0 0 0 0 0 0 1.5
13 0 0 0.9723254 1 0.002043328 0 0.3302666 0 0 0.9864457 0 0 0 0 0.8805061 0.2065868 0 0 0 0 0 0 0 1.428527
14 -0.001465201 0 1.03402 1 0.002925809 0 0.3163798 0 0 0.9823434 0 0.001465201 0 0 0.8851712 0.2052511 0 0 0 0 0 0 0 1.5
15 -0.001449275 0 1.049582 1 0.002665911 0 0.322406 0 0 0.9860372 0 0.001449275 0 0 0.8840943 0.1705829 0 0 0 0 0 0 0 1.420607
16 -0.0007168459 0 0.9610766 1 0.002595824 0 0.3382369 0 0 0.9892647 0 0.0007168459 0 0 0.8824108 0.2277667 0 0 0 0 0 0 0 1.5
17 0 0 0.9954337 1 0.001286709 0 0.3470658 0 0 0.9867733 0 0 0 0 0.8857983 0.181111 0 0 0 0 0 0 0 1.5
18 0 0 1.020067 1 0.001272358 0 0.3299344 0 0 0.9765846 0 0 0 0 0.881692 0.1711597 0 0 0 0 0 0 0 1.5
19 -0.003205128 0 0.9701621 1 0.001220025 0 0.3141952 0 0.003205128 0.9771507 0 0 0 0 0.8895693 0.1373926 0 0 0 0 0 0 0 1.5
20 0 0 0.9546519 1 0.001659444 0 0.3411862 0 0 0.9830444 0 0 0 0 0.8848518 0.1812847 0 0 0 0 0 0 0 1.5
21 -0.0007246377 0 1.043129 1 0.001344237 0 0.3432824 0 0 0.9929817 0 0.0007246377 0 0 0.8824555 0.2643144 0 0 0 0 0 0 0 1.5
22 -0.1673913 -0.1666667 1.012074 1 0.0004307838 0 0.3320769 0 0 0.986315 0 0.0007246377 0 0 0.8774646 0.232263 -0.1666667 0 0 0 1 0 0 1.5
23 -0.001457238 0 0.9357222 1 0.001632552 0 0.3271041 0 0 0.9894356 0 0.001457238 0 0 0.8786444 0.237936 0 0 0 0 0 0 0 1.5
24 -0.0007326007 0 1.033389 1 0.002684324 0 0.3457061 0 0 0.9893617 0 0.0007326007 0 0 0.885731 0.1906884 0 0 0 0 0 0 0 1.400975
25 0 0 1.005406 1 0.00120963 0 0.3658276 0 0 0.9929078 0 0 0 0 0.8853085 0.1991231 0 0 0 0 0 0 0 1.5
26 0 0 0.994115 1 0.0008774152 0 0.3239832 0 0 0.9764457 0 0 0 0 0.8873604 0.1922855 0 0 0 0 0 0 0 1.5
27 0 0 0.9828891 1 0.0005595271 0 0.3494265 0 0 0.9865846 0 0 0 0 0.8830194 0.2049937 0 0 0 0 0 0 0 1.5
28 -0.001465201 0 0.9957668 1 0.0009402244 0 0.3070202 0 0 0.9757534 0 0.001465201 0 0 0.8842124 0.2203572 0 0 0 0 0 0 0 1.5
29 0 0 0.99812 1 0.001569757 0 0.359633 0 0 0.9865166 0 0 0 0 0.8823175 0.2049247 0 0 0 0 0 0 0 1.5
30 -0.1673469 -0.1666667 0.9833777 1 0.003452638 0 0.3339844 0 0 0.9767448 0 0.0006802721 0 0 0.8771611 0.1964593 -0.1666667 0 0 0 1 0 0 1.5
31 -0.0007246377 0 0.9870306 1 0.0006641101 0 0.3180168 0 0 0.9791938 0 0.0007246377 0 0 0.8849825 0.2165786 0 0 0 0 0 0 0 1.5
32 -0.0007246377 0 0.999681 1 0.0007444015 0 0.3262637 0 0 0.9896483 0 0.0007246377 0 0 0.8782487 0.1818116 0 0 0 0 0 0 0 1.5
33 0 0 1.040631 1 0.001372978 0 0.3414294 0 0 0.9797791 0 0 0 0 0.884744 0.1797502 0 0 0 0 0 0 0 1.5
34 0 0 0.9942385 1 0.002014538 0 0.3114138 0 0 0.9762057 0 0 0 0 0.8866598 0.1747625 0 0 0 0 0 0 0 1.5
35 0 0 1.017856 1 0.001122358 0 0.3453253 0 0 0.979918 0 0 0 0 0.8764696 0.1503959 0 0 0 0 0 0 0 1.5
36 -0.003144654 0 0.9991158 1 0.0008977965 0 0.3411075 0 0.003144654 0.9705198 0 0 0 0 0.8826245 0.1579531 0 0 0 0 0 0 0 1.5
37 -0.0007246377 0 0.9917837 1 0.002445984 0 0.3111301 0 0 0.9829137 0 0.0007246377 0 0 0.8853775 0.2496883 0 0 0 0 0 0 0 1.5
38 0 0 0.9679301 1 0.001115552 0 0.3485389 0 0 0.9864457 0 0 0 0 0.8795136 0.2022843 0 0 0 0 0 0 0 1.301574
39 0 0 0.9940883 1 0.001283988 0 0.3547621 0 0 0.9799677 0 0 0 0 0.8817468 0.1584766 0 0 0 0 0 0 0 1.5
40 -0.0007246377 0 1.002566 1 0.001310439 0 0.3405586 0 0 0.9897766 0 0.0007246377 0 0 0.873611 0.1979418 0 0 0 0 0 0 0 1.238308
41 0 0 0.9937807 1 0.001182305 0 0.3527721 0 0 0.989918 0 0 0 0 0.883323 0.1806072 0 0 0 0 0 0 0 1.5
42 -0.1666667 -0.1666667 1.010297 1 0.001430104 0 0.3083785 0 0 0.9830525 0 0 0 0 0.8879513 0.2155481 -0.1666667 0 0 0 1 0 0 1.5
43 -0.0007246377 0 0.9729314 1 0.001064762 0 0.3254247 0 0 0.9896483 0 0.0007246377 0 0 0.8782762 0.2298299 0 0 0 0 0 0 0 1.5
44 -0.0007246377 0 0.9532999 1 0.001453227 0 0.3376105 0 0 0.9893585 0 0.0007246377 0 0 0.8768367 0.2173339 0 0 0 0 0 0 0 1.5
45 0 0 0.9961404 1 0.00138631 0 0.3344405 0 0 0.9832513 0 0 0 0 0.8802777 0.1744189 0 0 0 0 0 0 0 1.5
46 -0.1666667 -0.1666667 0.9604295 1 0.001645934 0 0.3519595 0 0 0.989918 0 0 0 0 0.8842755 0.2056124 -0.1666667 0 0 0 1 0 0 1.5
47 0 0 0.9556633 1 0.00185131 0 0.3449492 0 0 0.976894 0 0 0 0 0.8823895 0.1380175 0 0 0 0 0 0 0 1.5
48 0 0 0.963447 1 0.00149374 0 0.3458942 0 0 0.989918 0 0 0 0 0.8863453 0.220952 0 0 0 0 0 0 0 1.5
49 -0.1666667 -0.1666667 1.012181 1 0.001121781 0 0.3182647 0 0 0.9829817 0 0 0 0 0.8852075 0.1787987 -0.1666667 0 0 0 1 0 0 1.5
50 0 0 0.9740667 1 0.002805458 0 0.3603832 0 0 0.9821924 0 0 0 0 0.8841477 0.1807031 0 0 0 0 0 0 0 1.5
51 -0.0007246377 0 0.9703916 1 0.002899235 0 0.3374063 0 0 0.986315 0 0.0007246377 0 0 0.8780231 0.1934511 0 0 0 0 0 0 0 1.227518
52 0 0 1.018212 1 0.001594428 0 0.302063 0 0 0.9800487 0 0 0 0 0.8878544 0.1379294 0 0 0 0 0 0 0 1.5
53 -0.0007246377 0 0.9580852 1 0.002833879 0 0.3349359 0 0 0.9896483 0 0.0007246377 0 0 0.8776383 0.2415421 0 0 0 0 0 0 0 1.276671
54 0 0 0.9690329 1 0.001527155 0 0.3152284 0 0 0.9833795 0 0 0 0 0.8861648 0.1819136 0 0 0 0 0 0 0 1.5
55 0 0 1.053267 1 0.002325832 0 0.3509165 0 0 0.9865846 0 0 0 0 0.8745259 0.1499873 0 0 0 0 0 0 0 1.5
56 -0.0007326007 0 0.9632797 1 0.003376896 0 0.3257456 0 0 0.9931206 0 0.0007326007 0 0 0.8789954 0.2519673 0 0 0 0 0 0 0 1.5
57 0 0 0.9704467 1 0.001627331 0 0.3429544 0 0 0.9865846 0 0 0 0 0.8843081 0.1816082 0 0 0 0 0 0 0 1.5
58 -0.1666667 -0.1666667 0.983386 1 0.0008268401 0 0.351296 0 0 0.9865846 0 0 0 0 0.882571 0.2057167 -0.1666667 0 0 0 1 0 0 1.37227
59 0 0 1.027864 1 0.001481058 0 0.3523514 0 0 0.9833011 0 0 0 0 0.8792207 0.2076035 0 0 0 0 0 0 0 1.5
60 0 0 1.068603 1 0.003305667 0 0.3183349 0 0 0.9772092 0 0 0 0 0.8860348 0.1509945 0 0 0 0 0 0 0 1.5
61 0 0 0.9399449 1 0.001838656 0 0.3444858 0 0 0.9833011 0 0 0 0 0.8851498 0.1584119 0 0 0 0 0 0 0 1.5
62 -0.08333333 -0.08333333 0.9964591 1 0.002267355 0 0.3626348 0 0 0.9866319 0 0 0 0 0.8843836 0.2145036 -0.08333333 0 0 0 1 0 0 1.5
63 0 0 1.010269 1 0.001024368 0 0.3345638 0 0 0.983382 0 0 0 0 0.8848091 0.1806035 0 0 0 0 0 0 0 1.5
64 0 0 1.006041 1 0.001732662 0 0.3583225 0 0 0.9865846 0 0 0 0 0.8844502 0.20375 0 0 0 0 0 0 0 1.5
65 0 0 0.9859566 1 0.001572361 0 0.3457596 0 0 0.9864457 0 0 0 0 0.8838426 0.2018994 0 0 0 0 0 0 0 1.5
66 -0.08333333 -0.08333333 1.016758 1 0.0009803469 0 0.3360021 0 0 0.9796372 0 0 0 0 0.8789563 0.1556173 -0.08333333 0 0 0 1 0 0 1.5
67 0 0 0.9846719 1 0.001874166 0 0.3494802 0 0 0.989918 0 0 0 0 0.8831368 0.2299861 0 0 0 0 0 0 0 1.5
68 0 0 1.017012 1 0.000911441 0 0.312526 0 0 0.9798499 0 0 0 0 0.8882906 0.2156339 0 0 0 0 0 0 0 1.5
69 -0.0007246377 0 1.00423 1 0.001616254 0 0.3384594 0 0 0.986315 0 0.0007246377 0 0 0.8836673 0.2456462 0 0 0 0 0 0 0 1.5
70 -0.1666667 -0.1666667 1.036215 1 0.002012877 0 0.3452327 0 0 0.9832513 0 0 0 0 0.8786901 0.1743227 -0.1666667 0 0 0 1 0 0 1.336766
71 0 0 0.9932069 1 0.001639467 0 0.3551379 0 0 0.9865166 0 0 0 0 0.8844823 0.1814539 0 0 0 0 0 0 0 1.333475
72 0 0 0.9736866 1 0.0007104307 0 0.3622085 0 0 0.9833719 0 0 0 0 0.8816196 0.1811758 0 0 0 0 0 0 0 1.462652
73 -0.1666667 -0.1666667 1.041057 1 0.001918154 0 0.3596911 0 0 0.989918 0 0 0 0 0.881516 0.1810776 -0.1666667 0 0 0 1 0 0 1.5
74 -0.003869292 0 0.9410657 1 0.001251178 0 0.3125076 0 0.003144654 0.9738531 0 0.0007246377 0 0 0.8874693 0.2373119 0 0 0 0 0 0 0 1.5
75 -0.0007246377 0 0.9994772 1 0.001542125 0 0.3040369 0 0 0.9831124 0 0.0007246377 0 0 0.8823098 0.1810566 0 0 0 0 0 0 0 1.5
76 0 0 0.9918345 1 0.0009876401 0 0.3093366 0 0 0.979918 0 0 0 0 0.8868731 0.1597877 0 0 0 0 0 0 0 1.5
77 -0.1666667 -0.1666667 0.9968893 1 0.001807681 0 0.3020881 0 0 0.9796981 0 0 0 0 0.8860514 0.230087 -0.1666667 0 0 0 1 0 0 1.5
78 0 0 0.9893143 1 0.001904653 0 0.3506742 0 0 0.9864457 0 0 0 0 0.8824314 0.1584766 0 0 0 0 0 0 0 1.5
79 -0.0007246377 0 0.9605633 1 0.001417609 0 0.3385566 0 0 0.9929817 0 0.0007246377 0 0 0.8829639 0.2242951 0 0 0 0 0 0 0 1.248757
80 -0.1666667 -0.1666667 1.005686 1 0.001277639 0 0.3042991 0 0 0.9828428 0 0 0 0 0.8868648 0.2302084 -0.1666667 0 0 0 1 0 0 1.5
81 0 0 0.9626133 1 0.001009649 0 0.3143416 0 0 0.9865846 0 0 0 0 0.8845577 0.2159784 0 0 0 0 0 0 0 1.247304
82 0 0 1.01684 1 0.001675479 0 0.3297174 0 0 0.979918 0 0 0 0 0.8817825 0.1711597 0 0 0 0 0 0 0 1.5
83 0 0 0.9462372 1 0.00158698 0 0.3423631 0 0 0.9865846 0 0 0 0 0.8786633 0.2009177 0 0 0 0 0 0 0 1.343222
84 0 0 0.9954702 1 0.0005212641 0 0.3542416 0 0 0.9865846 0 0 0 0 0.8786118 0.1814725 0 0 0 0 0 0 0 1.5
85 -0.1666667 -0.1666667 1.017147 1 0.001738845 0 0.3071294 0 0 0.9864539 0 0 0 0 0.8868645 0.2339549 -0.1666667 0 0 0 1 0 0 1.5
86 0 0 1.015299 1 0.001403618 0 0.3395962 0 0 0.9797791 0 0 0 0 0.8845999 0.1809322 0 0 0 0 0 0 0 1.438877
87 -0.1666667 -0.1666667 1.014609 1 0.001489203 0 0.3493826 0 0 0.9897872 0 0 0 0 0.884493 0.203518 -0.1666667 0 0 0 1 0 0 1.5
88 -0.1666667 -0.1666667 1.021878 1 0.001225065 0 0.3398828 0 0 0.9832513 0 0 0 0 0.879644 0.174469 -0.1666667 0 0 0 1 0 0 1.5
89 0 0 0.9908252 1 0.001390953 0 0.3353775 0 0 0.9764457 0 0 0 0 0.8848423 0.1808779 0 0 0 0 0 0 0 1.5
90 -0.1666667 -0.1666667 1.01218 1 0.001594033 0 0.329752 0 0 0.9864539 0 0 0 0 0.8871424 0.2022635 -0.1666667 0 0 0 1 0 0 1.5
91 0 0 0.9862965 1 0.001877049 0 0.3331464 0 0 0.9766344 0 0 0 0 0.8859748 0.1795577 0 0 0 0 0 0 0 1.5
92 -0.0007246377 0 0.9614772 1 0.001638082 0 0.3316728 0 0 0.9895095 0 0.0007246377 0 0 0.8861102 0.2017641 0 0 0 0 0 0 0 1.5
93 -0.08333333 -0.08333333 1.026804 1 0.001955601 0 0.3097181 0 0 0.9763719 0 0 0 0 0.8843639 0.1766316 -0.08333333 0 0 0 1 0 0 1.5
94 -0.1673913 -0.1666667 1.013301 1 0.001398398 0 0.3208916 0 0 0.9861761 0 0.0007246377 0 0 0.8861476 0.1262879 -0.1666667 0 0 0 1 0 0 1.5
95 0 0 1.029366 1 0.002074003 0 0.3447667 0 0 0.9865166 0 0 0 0 0.8875847 0.1812826 0 0 0 0 0 0 0 1.5
96 0 0 1.041125 1 0.001861204 0 0.3237489 0 0 0.979918 0 0 0 0 0.8832761 0.1711597 0 0 0 0 0 0 0 1.5
97 0 0 1.033472 1 0.001273596 0 0.3693841 0 0 0.989918 0 0 0 0 0.8849202 0.181111 0 0 0 0 0 0 0 1.5
98 -0.004118206 0 1.016444 1 0.001374653 0 0.3110655 0 0.003401361 0.9732513 0 0.0007168459 0 0 0.8846816 0.195581 0 0 0 0 0 0 0 1.333535
99 -0.1666667 -0.1666667 1.029121 1 0.001469781 0 0.3600538 0 0 0.989918 0 0 0 0 0.8811338 0.2144109 -0.1666667 0 0 0 1 0 0 1.5
100 0 0 0.9876877 1 0.001030584 0 0.315728 0 0 0.9865846 0 0 0 0 0.8884089 0.211618 0 0 0 0 0 0 0 1.263431
101 -0.0007246377 0 0.9968229 1 0.001474724 0 0.320487 0 0 0.979643 0 0.0007246377 0 0 0.8881902 0.2085201 0 0 0 0 0 0 0 1.5
102 0 0 0.9437598 1 0.001068225 0 0.3510469 0 0 0.9833011 0 0 0 0 0.8797566 0.1895265 0 0 0 0 0 0 0 1.5
103 -0.0007246377 0 0.9990376 1 0.0003947947 0 0.3269141 0 0 0.9860372 0 0.0007246377 0 0 0.8796628 0.2424606 0 0 0 0 0 0 0 1.5
104 -0.0007246377 0 0.981233 1 0.001803979 0 0.3546608 0 0 0.9861761 0 0.0007246377 0 0 0.8805043 0.2242755 0 0 0 0 0 0 0 1.321784
105 -0.0007168459 0 1.011943 1 0.001822265 0 0.3399323 0 0 0.9764486 0 0.0007168459 0 0 0.88305 0.1882612 0 0 0 0 0 0 0 1.5
106 0 0 1.032482 1 0.001689489 0 0.3354936 0 0 0.979918 0 0 0 0 0.8789726 0.1664089 0 0 0 0 0 0 0 1.5
107 -0.1666667 -0.1666667 1.048334 1 0.002444421 0 0.3340002 0 0 0.9931206 0 0 0 0 0.8868449 0.180549 -0.1666667 0 0 0 1 0 0 1.5
108 -0.0007246377 0 0.9262819 1 0.001955782 0 0.3406066 0 0 0.9895095 0 0.0007246377 0 0 0.8799359 0.2460219 0 0 0 0 0 0 0 1.435872
109 0 0 1.0507 1 0.0018552 0 0.331869 0 0 0.9832513 0 0 0 0 0.8822492 0.1502644 0 0 0 0 0 0 0 1.5
110 0 0 1.041948 1 0.00144639 0 0.3243675 0 0 0.979918 0 0 0 0 0.8827364 0.171306 0 0 0 0 0 0 0 1.5
111 0 0 0.9830459 1 0.001200539 0 0.3344051 0 0 0.9831124 0 0 0 0 0.8869333 0.1584681 0 0 0 0 0 0 0 1.5
112 0 0 0.9835493 1 0.002408259 0 0.3358356 0 0 0.9864457 0 0 0 0 0.8895534 0.1911948 0 0 0 0 0 0 0 1.5
113 -0.0007246377 0 1.001501 1 0.001507225 0 0.3277316 0 0 0.9795095 0 0.0007246377 0 0 0.8836801 0.2233106 0 0 0 0 0 0 0 1.5
114 -0.1666667 -0.1666667 0.9952242 1 0.001447669 0 0.3236237 0 0 0.979837 0 0 0 0 0.8862817 0.1794218 -0.1666667 0 0 0 1 0 0 1.5
115 0 0 0.9689817 1 0.002108472 0 0.336622 0 0 0.9798289 0 0 0 0 0.8837075 0.2172161 0 0 0 0 0 0 0 1.5
116 0 0 0.988652 1 0.001424171 0 0.3512494 0 0 0.989918 0 0 0 0 0.8849115 0.1810482 0 0 0 0 0 0 0 1.201753
117 -0.1666667 -0.1666667 1.000072 1 0.001239711 0 0.323149 0 0 0.9754354 0 0 0 0 0.8841219 0.2299018 -0.1666667 0 0 0 1 0 0 1.5
118 -0.0007246377 0 1.002684 1 0.002474553 0 0.3378161 0 0 0.986315 0 0.0007246377 0 0 0.8840547 0.2455811 0 0 0 0 0 0 0 1.447872
119 -0.1666667 -0.1666667 1.055882 1 0.002636694 0 0.3501144 0 0 0.9863859 0 0 0 0 0.8837005 0.2009128 -0.1666667 0 0 0 1 0 0 1.5
120 0 0 0.9760506 1 0.001482961 0 0.3446662 0 0 0.9865846 0 0 0 0 0.8837412 0.1814725 0 0 0 0 0 0 0 1.5
121 0 0 1.008682 1 0.002061683 0 0.3458807 0 0 0.989918 0 0 0 0 0.8857747 0.1810945 0 0 0 0 0 0 0 1.5
122 -0.08406593 -0.08333333 0.9652771 1 0.002589403 0 0.3088668 0 0 0.9862411 0 0.0007326007 0 0 0.8829202 0.2394373 -0.08333333 0 0 0 1 0 0 1.5
123 0 0 0.9671163 1 0.003248225 0 0.3583994 0 0 0.9832513 0 0 0 0 0.8813485 0.1996933 0 0 0 0 0 0 0 1.5
124 0 0 1.036606 1 0.001411549 0 0.364615 0 0 0.9865846 0 0 0 0 0.8862544 0.2002942 0 0 0 0 0 0 0 1.5
125 -0.001449275 0 0.9675279 1 0.001699106 0 0.3361957 0 0 0.9860372 0 0.001449275 0 0 0.8757058 0.2182038 0 0 0 0 0 0 0 1.18775
126 0 0 1.025881 1 0.001237252 0 0.3534377 0 0 0.9832513 0 0 0 0 0.8806723 0.1500324 0 0 0 0 0 0 0 1.5
127 0 0 0.9752222 1 0.002287227 0 0.3217924 0 0 0.9764486 0 0 0 0 0.8808145 0.1726164 0 0 0 0 0 0 0 1.5
128 0 0 0.9956009 1 0.001201787 0 0.340387 0 0 0.9865846 0 0 0 0 0.8843612 0.2211551 0 0 0 0 0 0 0 1.5
129 -0.1666667 -0.1666667 0.9976081 1 0.0008379186 0 0.351296 0 0 0.9865846 0 0 0 0 0.882571 0.2057167 -0.1666667 0 0 0 1 0 0 1.361111
130 0 0 1.012015 1 0.001108749 0 0.330187 0 0 0.9867128 0 0 0 0 0.8806211 0.1386127 0 0 0 0 0 0 0 1.5
131 -0.3333333 -0.3333333 0.9874015 1 0.001904953 0 0.3583715 0 0 0.9931859 0 0 0 0 0.8834635 0.2057076 -0.3333333 0 0 0 2 0 0 1.372796
132 -0.1715095 -0.1666667 0.9876149 1 0.0006049404 0 0.3121337 0 0.003401361 0.976315 0 0.001441484 0 0 0.8798922 0.2234443 -0.1666667 0 0 0 1 0 0 1.425641
133 -0.0007168459 0 0.9526369 1 0.001591733 0 0.3731375 0 0 0.979643 0 0.0007168459 0 0 0.8793129 0.2006266 0 0 0 0 0 0 0 1.5
134 -0.1666667 -0.1666667 1.04071 1 0.002629127 0 0.3604839 0 0 0.989918 0 0 0 0 0.8812792 0.2054661 -0.1666667 0 0 0 1 0 0 1.5
135 -0.1666667 -0.1666667 1.006756 1 0.002453586 0 0.3007507 0 0 0.9797872 0 0 0 0 0.8875527 0.2060942 -0.1666667 0 0 0 1 0 0 1.5
136 -0.0007246377 0 1.001466 1 0.001144113 0 0.3245987 0 0 0.9828456 0 0.0007246377 0 0 0.8835035 0.2481703 0 0 0 0 0 0 0 1.316677
137 -0.25 -0.25 1.009244 1 0.001079756 0 0.3510669 0 0 0.9899154 0 0 0 0 0.8805812 0.2618712 -0.25 0 0 0 2 0 0 1.5
138 0 0 1.030962 1 0.001352049 0 0.3495684 0 0 0.989918 0 0 0 0 0.8830694 0.2209046 0 0 0 0 0 0 0 1.5
139 -0.001457238 0 0.9776478 1 0.001699675 0 0.3349461 0 0 0.9929078 0 0.001457238 0 0 0.8813734 0.2046011 0 0 0 0 0 0 0 1.037201
140 0 0 0.9930955 1 0.001426216 0 0.3066769 0 0 0.9796402 0 0 0 0 0.8859041 0.1745883 0 0 0 0 0 0 0 1.5
141 0 0 0.9871889 1 0.001443564 0 0.3767155 0 0 0.9800355 0 0 0 0 0.8855552 0.1580806 0 0 0 0 0 0 0 1.5
142 0 0 0.963883 1 0.003010974 0 0.3527498 0 0 0.989918 0 0 0 0 0.8770131 0.1808982 0 0 0 0 0 0 0 1.5
143 0 0 0.9773953 1 0.001294992 0 0.3207111 0 0 0.976773 0 0 0 0 0.8871598 0.1564143 0 0 0 0 0 0 0 1.5
144 -0.17 -0.1666667 1.019921 1 0.002284696 0 0.2959192 0 0.003333333 0.976582 0 0 0 0 0.8881078 0.1567522 -0.1666667 0 0 0 1 0 0 1.5
145 0 0 0.9822054 1 0.002072572 0 0.3250421 0 0 0.979918 0 0 0 0 0.8833968 0.1707374 0 0 0 0 0 0 0 1.5
146 0 0 0.9898652 1 0.0009202129 0 0.3426122 0 0 0.979918 0 0 0 0 0.8843564 0.1687084 0 0 0 0 0 0 0 1.5
147 0 0 0.9880884 1 0.001110258 0 0.3144922 0 0 0.979918 0 0 0 0 0.8870034 0.2062844 0 0 0 0 0 0 0 1.5
148 0 0 0.9638175 1 0.001130261 0 0.3233619 0 0 0.9832513 0 0 0 0 0.8801544 0.1386522 0 0 0 0 0 0 0 1.5
149 0 0 0.9890489 1 0.0008766496 0 0.3458878 0 0 0.989918 0 0 0 0 0.8863453 0.220952 0 0 0 0 0 0 0 1.5
150 -0.1673913 -0.1666667 1.017277 1 0.001270971 0 0.3324786 0 0 0.9896483 0 0.0007246377 0 0 0.8770155 0.2324092 -0.1666667 0 0 0 1 0 0 1.5
151 -0.001433858 0 0.9735698 1 0.001785709 0 0.3649599 0 0 0.9896483 0 0.001433858 0 0 0.8785459 0.2923012 0 0 0 0 0 0 0 1.5
152 -0.001449275 0 0.9239508 1 0.003084088 0 0.3208592 0 0 0.9860372 0 0.001449275 0 0 0.8824604 0.2094491 0 0 0 0 0 0 0 1.325476
153 0 0 1.086843 1 0.003430037 0 0.3298761 0 0 0.9865166 0 0 0 0 0.8820081 0.1984973 0 0 0 0 0 0 0 1.5
154 0 0 0.9641969 1 0.002566079 0 0.3678977 0 0 0.9860372 0 0 0 0 0.8776876 0.144929 0 0 0 0 0 0 0 1.468269
155 0 0 0.9696355 1 0.002265317 0 0.3355864 0 0 0.9896483 0 0 0 0 0.8789037 0.1807389 0 0 0 0 0 0 0 1.5
156 0 0 0.9977455 1 0.00178189 0 0.353345 0 0 0.9864457 0 0 0 0 0.883438 0.1584119 0 0 0 0 0 0 0 1.5
157 0 0 1.058822 1 0.002259113 0 0.3302985 0 0 0.9798499 0 0 0 0 0.8836693 0.1704287 0 0 0 0 0 0 0 1.5
158 0 0 0.9598884 1 0.002130165 0 0.3535053 0 0 0.9865166 0 0 0 0 0.8857888 0.1809354 0 0 0 0 0 0 0 1.5
159 -0.0007246377 0 0.9983098 1 0.00081833 0 0.3527897 0 0 0.9895095 0 0.0007246377 0 0 0.8760851 0.2499511 0 0 0 0 0 0 0 1.5
160 0 0 0.9755944 1 0.001071438 0 0.3429785 0 0 0.9833011 0 0 0 0 0.8866035 0.1582881 0 0 0 0 0 0 0 1.5
161 -0.0007246377 0 1.026193 1 0.001036594 0 0.3082304 0 0 0.9759012 0 0.0007246377 0 0 0.8807108 0.2263164 0 0 0 0 0 0 0 1.483422
162 -0.1666667 -0.1666667 1.009274 1 0.00148018 0 0.3450158 0 0 0.9865846 0 0 0 0 0.8787806 0.1743227 -0.1666667 0 0 0 1 0 0 1.5
163 -0.1673835 -0.1666667 0.9537834 1 0.002240092 0 0.320911 0 0 0.9829 0 0.0007168459 0 0 0.8803053 0.2550562 -0.1666667 0 0 0 2 0 0 1.5
164 0 0 1.033359 1 0.001410634 0 0.3451855 0 0 0.9832513 0 0 0 0 0.8842811 0.2023031 0 0 0 0 0 0 0 1.5
165 -0.0007326007 0 1.015791 1 0.003000297 0 0.3137621 0 0 0.9861761 0 0.0007326007 0 0 0.8835864 0.2213547 0 0 0 0 0 0 0 1.5
166 -0.0007326007 0 0.9701832 1 0.001929255 0 0.3251444 0 0 0.9899759 0 0.0007326007 0 0 0.8858877 0.2006321 0 0 0 0 0 0 0 1.5
167 -0.0007246377 0 1.00969 1 0.001053081 0 0.3240313 0 0 0.9829817 0 0.0007246377 0 0 0.8805382 0.2146159 0 0 0 0 0 0 0 1.276923
168 0 0 0.9544833 1 0.002657128 0 0.3631846 0 0 0.989918 0 0 0 0 0.8780101 0.2127052 0 0 0 0 0 0 0 1.5
169 -0.1666667 -0.1666667 1.033406 1 0.001988574 0 0.3092741 0 0 0.9827748 0 0 0 0 0.8850355 0.2305073 -0.1666667 0 0 0 1 0 0 1.5
170 -0.1666667 -0.1666667 1.031409 1 0.001689269 0 0.3430354 0 0 0.9792808 0 0 0 0 0.886435 0.2049311 -0.1666667 0 0 0 1 0 0 1.5
171 0 0 1.033633 1 0.001829353 0 0.3398985 0 0 0.9865846 0 0 0 0 0.8846043 0.2205865 0 0 0 0 0 0 0 1.5
172 -0.001441484 0 0.9293555 1 0.002504601 0 0.3570722 0 0 0.9824881 0 0.001441484 0 0 0.872982 0.2617597 0 0 0 0 0 0 0 1.227654
173 0 0 0.975353 1 0.0009728681 0 0.3594675 0 0 0.9836286 0 0 0 0 0.8856725 0.1801378 0 0 0 0 0 0 0 1.5
174 0 0 0.9724845 1 0.00174374 0 0.3030233 0 0 0.9832513 0 0 0 0 0.8914221 0.1717465 0 0 0 0 0 0 0 1.5
175 0 0 0.9927978 1 0.001813966 0 0.3546601 0 0 0.9864457 0 0 0 0 0.8846144 0.2019536 0 0 0 0 0 0 0 1.5
176 0 0 0.9886094 1 0.001203591 0 0.35788 0 0 0.9864457 0 0 0 0 0.8823884 0.1908809 0 0 0 0 0 0 0 1.5
177 0 0 0.9598612 1 0.0008738582 0 0.3282436 0 0 0.9865846 0 0 0 0 0.881685 0.186275 0 0 0 0 0 0 0 1.5
178 0 0 0.975154 1 0.001097651 0 0.3416664 0 0 0.9825105 0 0 0 0 0.8875032 0.2334768 0 0 0 0 0 0 0 1.5
179 0 0 0.9847444 1 0.002005686 0 0.3634265 0 0 0.9863719 0 0 0 0 0.8750566 0.2080025 0 0 0 0 0 0 0 1.5
180 -0.0007246377 0 0.982819 1 0.002030964 0 0.3509249 0 0 0.9895095 0 0.0007246377 0 0 0.8723599 0.201596 0 0 0 0 0 0 0 1.5
181 0 0 1.021468 1 0.001912232 0 0.339217 0 0 0.9832513 0 0 0 0 0.8857747 0.2023031 0 0 0 0 0 0 0 1.5
182 -0.1666667 -0.1666667 1.026492 1 0.001812385 0 0.2918767 0 0 0.979918 0 0 0 0 0.8864568 0.1378978 -0.1666667 0 0 0 1 0 0 1.5
183 -0.1666667 -0.1666667 1.022967 1 0.0009606096 0 0.351296 0 0 0.9865846 0 0 0 0 0.882571 0.2057167 -0.1666667 0 0 0 1 0 0 1.080263
184 -0.0007326007 0 0.9626974 1 0.001314415 0 0.3468093 0 0 0.9863719 0 0.0007326007 0 0 0.8768832 0.1665453 0 0 0 0 0 0 0 1.329655
185 -0.0007246377 0 0.9784736 1 0.0009720111 0 0.3153239 0 0 0.9896483 0 0.0007246377 0 0 0.8818673 0.2259008 0 0 0 0 0 0 0 1.5
186 -0.0007246377 0 0.9851613 1 0.001121063 0 0.3036504 0 0 0.9829817 0 0.0007246377 0 0 0.8856288 0.2032438 0 0 0 0 0 0 0 1.5
187 0 0 0.9721133 1 0.001058502 0 0.3539701 0 0 0.9831124 0 0 0 0 0.8771694 0.1746464 0 0 0 0 0 0 0 1.5
188 0 0 0.9713927 1 0.001983955 0 0.3291176 0 0 0.979918 0 0 0 0 0.882413 0.1711135 0 0 0 0 0 0 0 1.5
189 -0.001457238 0 1.010163 1 0.001353904 0 0.3288084 0 0 0.9894356 0 0.001457238 0 0 0.8824914 0.2180577 0 0 0 0 0 0 0 0.9615463
190 0 0 0.9680778 1 0.003248782 0 0.343286 0 0 0.9865846 0 0 0 0 0.8764357 0.1496563 0 0 0 0 0 0 0 1.5
191 -0.0007168459 0 0.9542681 1 0.00242819 0 0.3390083 0 0 0.9831833 0 0.0007168459 0 0 0.8804599 0.1675744 0 0 0 0 0 0 0 1.291069
192 -0.0007246377 0 0.9756992 1 0.001362666 0 0.35606 0 0 0.9929817 0 0.0007246377 0 0 0.8770935 0.2245 0 0 0 0 0 0 0 1.5
193 -0.0007246377 0 0.9539235 1 0.001830817 0 0.3513416 0 0 0.9895803 0 0.0007246377 0 0 0.8822467 0.2246536 0 0 0 0 0 0 0 1.215925
194 -0.1666667 -0.1666667 1.006868 1 0.001827244 0 0.3248784 0 0 0.9829137 0 0 0 0 0.8847262 0.1770277 -0.1666667 0 0 0 1 0 0 1.5
195 0 0 0.9915219 1 0.002680507 0 0.3291176 0 0 0.979918 0 0 0 0 0.882413 0.1711135 0 0 0 0 0 0 0 1.5
196 -0.0006944444 0 1.011339 1 0.000797103 0 0.3579772 0 0 0.9831833 0 0.0006944444 0 0 0.8826014 0.2051752 0 0 0 0 0 0 0 1.166684
197 -0.0007246377 0 1.008119 1 0.001199734 0 0.3355489 0 0 0.9831124 0 0.0007246377 0 0 0.8780026 0.1595444 0 0 0 0 0 0 0 1.5
198 -0.3333333 -0.3333333 1.087548 1 0.003701669 0 0.3398699 0 0 0.9897872 0 0 0 0 0.8823895 0.2047498 -0.3333333 0 0 0 2 0 0 1.5
199 -0.0007246377 0 1.007456 1 0.0009989207 0 0.3290083 0 0 0.9798444 0 0.0007246377 0 0 0.8793244 0.1599946 0 0 0 0 0 0 0 1.5
200 0 0 1.005811 1 0.001532187 0 0.3532542 0 0 0.989918 0 0 0 0 0.8830799 0.1811758 0 0 0 0 0 0 0 1.5
201 0 0 0.9638936 1 0.003710921 0 0.3233246 0 0 0.9865166 0 0 0 0 0.8854338 0.2406489 0 0 0 0 0 0 0 1.470118
202 -0.0007246377 0 1.015494 1 0.001513252 0 0.3365646 0 0 0.9861022 0 0.0007246377 0 0 0.8771909 0.1878573 0 0 0 0 0 0 0 1.228209
203 -0.1666667 -0.1666667 0.9959436 1 0.001942855 0 0.3255144 0 0 0.9864539 0 0 0 0 0.8844291 0.180094 -0.1666667 0 0 0 1 0 0 1.5
204 -0.0007246377 0 1.044856 1 0.001918516 0 0.3179421 0 0 0.9829817 0 0.0007246377 0 0 0.8790531 0.2479519 0 0 0 0 0 0 0 1.5
205 -0.25 -0.25 1.001055 1 0.001002339 0 0.3283599 0 0 0.9863719 0 0 0 0 0.8791888 0.178775 -0.25 0 0 0 2 0 0 1.107318
206 0 0 1.037147 1 0.001941702 0 0.3239659 0 0 0.9765846 0 0 0 0 0.8831856 0.1711597 0 0 0 0 0 0 0 1.5
207 0 0 0.971055 1 0.00209526 0 0.3564445 0 0 0.9825105 0 0 0 0 0.8771969 0.1929154 0 0 0 0 0 0 0 1.5
208 -0.1666667 -0.1666667 1.026132 1 0.001227416 0 0.3568032 0 0 0.989918 0 0 0 0 0.8845552 0.2055136 -0.1666667 0 0 0 1 0 0 1.362885
209 0 0 1.005916 1 0.001607167 0 0.3180209 0 0 0.9832513 0 0 0 0 0.8870888 0.194615 0 0 0 0 0 0 0 1.485899
210 -0.1666667 -0.1666667 1.040356 1 0.002384283 0 0.3398828 0 0 0.9832513 0 0 0 0 0.879644 0.174469 -0.1666667 0 0 0 1 0 0 1.5
211 0 0 0.9558001 1 0.0008250519 0 0.3531006 0 0 0.9864457 0 0 0 0 0.8779756 0.2064449 0 0 0 0 0 0 0 1.5
212 -0.0007092199 0 0.9701961 1 0.001929601 0 0.3371749 0 0 0.9765166 0 0.0007092199 0 0 0.8844416 0.2106531 0 0 0 0 0 0 0 1.5
213 0 0 0.9745043 1 0.002534432 0 0.3076341 0 0 0.9798499 0 0 0 0 0.8845508 0.1846776 0 0 0 0 0 0 0 1.5
214 -0.0007246377 0 0.9965298 1 0.0003311214 0 0.3439441 0 0 0.986315 0 0.0007246377 0 0 0.8760597 0.2093367 0 0 0 0 0 0 0 1.5
215 -0.0007246377 0 0.974779 1 0.001100549 0 0.328719 0 0 0.9861761 0 0.0007246377 0 0 0.885689 0.2019243 0 0 0 0 0 0 0 1.358766
216 0 0 0.949226 1 0.001475345 0 0.3511474 0 0 0.9865846 0 0 0 0 0.8770699 0.1741221 0 0 0 0 0 0 0 1.5
217 0 0 0.9737667 1 0.002892243 0 0.3154691 0 0 0.9798499 0 0 0 0 0.8856958 0.2061432 0 0 0 0 0 0 0 1.453752
218 0 0 0.9425701 1 0.001405999 0 0.3011282 0 0 0.9800487 0 0 0 0 0.8878544 0.1379294 0 0 0 0 0 0 0 1.5
219 0 0 0.9889446 1 0.001014035 0 0.3095682 0 0 0.9765846 0 0 0 0 0.8891674 0.2157098 0 0 0 0 0 0 0 1.5
220 -0.1666667 -0.1666667 1.019499 1 0.002002087 0 0.3058809 0 0 0.9831206 0 0 0 0 0.8893922 0.215174 -0.1666667 0 0 0 1 0 0 1.5
221 -0.1666667 -0.1666667 1.033622 1 0.001847814 0 0.355134 0 0 0.989918 0 0 0 0 0.8822331 0.2056124 -0.1666667 0 0 0 1 0 0 1.5
222 -0.08333333 -0.08333333 1.056531 1 0.002551663 0 0.318906 0 0 0.9797052 0 0 0 0 0.8830721 0.1763811 -0.08333333 0 0 0 1 0 0 1.5
223 0 0 0.9745947 1 0.00265521 0 0.360823 0 0 0.9830444 0 0 0 0 0.8832633 0.1586691 0 0 0 0 0 0 0 1.5
224 0 0 1.014697 1 0.002145061 0 0.3368932 0 0 0.9796402 0 0 0 0 0.8826571 0.2175129 0 0 0 0 0 0 0 1.5
225 0 0 1.017439 1 0.001319859 0 0.3084765 0 0 0.9800487 0 0 0 0 0.8859696 0.1379294 0 0 0 0 0 0 0 1.5
226 0 0 0.988179 1 0.001013692 0 0.3129099 0 0 0.979918 0 0 0 0 0.8877116 0.2060757 0 0 0 0 0 0 0 1.5
227 0 0 0.9735521 1 0.001661855 0 0.3496608 0 0 0.989918 0 0 0 0 0.8838206 0.1813683 0 0 0 0 0 0 0 1.5
228 0 0 0.9744805 1 0.001199742 0 0.3244639 0 0 0.9865166 0 0 0 0 0.8867326 0.2186926 0 0 0 0 0 0 0 1.425689
229 -0.25 -0.25 1.013464 1 0.001376777 0 0.308001 0 0 0.986164 0 0 0 0 0.8868336 0.1551492 -0.25 0 0 0 2 0 0 1.5
230 0 0 1.018244 1 0.0009800512 0 0.3207465 0 0 0.9732513 0 0 0 0 0.8829838 0.1714103 0 0 0 0 0 0 0 1.5
231 -0.2507246 -0.25 1.024948 1 0.001393122 0 0.3231683 0 0 0.9894356 0 0.0007246377 0 0 0.8797798 0.2231465 -0.25 0 0 0 2 0 0 0.9490465
232 0 0 0.9781768 1 0.0008331087 0 0.3254436 0 0 0.9765846 0 0 0 0 0.8833466 0.1716146 0 0 0 0 0 0 0 1.5
233 -0.1666667 -0.1666667 1.020733 1 0.002250278 0 0.3484448 0 0 0.9833011 0 0 0 0 0.8829729 0.1827207 -0.1666667 0 0 0 1 0 0 1.5
234 0 0 0.9840883 1 0.001564542 0 0.3205391 0 0 0.9728844 0 0 0 0 0.8841766 0.1572836 0 0 0 0 0 0 0 1.5
235 -0.1666667 -0.1666667 1.000934 1 0.00138003 0 0.3099076 0 0 0.9829817 0 0 0 0 0.8851689 0.1380835 -0.1666667 0 0 0 1 0 0 1.5
236 -0.1666667 -0.1666667 1.079842 1 0.003011417 0 0.3620474 0 0 0.989918 0 0 0 0 0.881765 0.2054661 -0.1666667 0 0 0 1 0 0 1.5
237 -0.1666667 -0.1666667 0.9895267 1 0.001828871 0 0.2954414 0 0 0.9830525 0 0 0 0 0.8870244 0.193801 -0.1666667 0 0 0 1 0 0 1.5
238 0 0 0.953291 1 0.001529834 0 0.3371557 0 0 0.9864457 0 0 0 0 0.8775478 0.2064481 0 0 0 0 0 0 0 1.5
239 -0.1666667 -0.1666667 1.015561 1 0.0009548787 0 0.335828 0 0 0.9832513 0 0 0 0 0.8800724 0.1745733 -0.1666667 0 0 0 1 0 0 1.5
240 0 0 0.9666819 1 0.001221057 0 0.3422858 0 0 0.9736205 0 0 0 0 0.8863121 0.1574534 0 0 0 0 0 0 0 1.5
241 0 0 0.9943451 1 0.001930728 0 0.352926 0 0 0.9833011 0 0 0 0 0.8862372 0.1783398 0 0 0 0 0 0 0 1.5
242 -0.0007246377 0 0.9744132 1 0.001289276 0 0.3369668 0 0 0.9929817 0 0.0007246377 0 0 0.8861811 0.2244132 0 0 0 0 0 0 0 1.238402
243 0 0 0.9863477 1 0.001467834 0 0.329428 0 0 0.9799098 0 0 0 0 0.8856632 0.1580506 0 0 0 0 0 0 0 1.5
244 -0.0007246377 0 0.9798578 1 0.0009862941 0 0.3318464 0 0 0.982565 0 0.0007246377 0 0 0.8809661 0.2380193 0 0 0 0 0 0 0 1.5
245 -0.0007246377 0 1.00028 1 0.000805848 0 0.3177252 0 0 0.986315 0 0.0007246377 0 0 0.8791436 0.2479519 0 0 0 0 0 0 0 1.5
246 0 0 0.9853786 1 0.000664526 0 0.3179035 0 0 0.9761708 0 0 0 0 0.8851755 0.1450997 0 0 0 0 0 0 0 1.5
247 -0.1666667 -0.1666667 1.01258 1 0.001384936 0 0.3464785 0 0 0.9896483 0 0 0 0 0.874837 0.158093 -0.1666667 0 0 0 1 0 0 1.5
248 0 0 0.9891071 1 0.001406079 0 0.3415783 0 0 0.9864457 0 0 0 0 0.8848376 0.1582579 0 0 0 0 0 0 0 1.5
249 0 0 1.004546 1 0.001946234 0 0.3160936 0 0 0.9795721 0 0 0 0 0.8871411 0.2306432 0 0 0 0 0 0 0 1.5
250 0 0 0.9891071 1 0.001571451 0 0.3167789 0 0 0.9796281 0 0 0 0 0.8902662 0.1604656 0 0 0 0 0 0 0 1.5
251 0 0 0.9845543 1 0.001765021 0 0.3553195 0 0 0.9832406 0 0 0 0 0.8818633 0.1807891 0 0 0 0 0 0 0 1.5
252 -0.1666667 -0.1666667 1.017183 1 0.0010868 0 0.3360449 0 0 0.979918 0 0 0 0 0.8799819 0.1745733 -0.1666667 0 0 0 1 0 0 1.5
253 0 0 0.995525 1 0.001738831 0 0.3501688 0 0 0.989918 0 0 0 0 0.8851739 0.2252562 0 0 0 0 0 0 0 1.5
254 -0.1666667 -0.1666667 1.015153 1 0.002203468 0 0.3091425 0 0 0.9768313 0 0 0 0 0.888104 0.158896 -0.1666667 0 0 0 1 0 0 1.5
255 -0.1666667 -0.1666667 1.039383 1 0.001651579 0 0.3360449 0 0 0.979918 0 0 0 0 0.8799819 0.1745733 -0.1666667 0 0 0 1 0 0 1.5
256 0 0 1.002461 1 0.0009830276 0 0.3418186 0 0 0.9865846 0 0 0 0 0.879121 0.1593731 0 0 0 0 0 0 0 1.5
257 -0.25 -0.25 1.0092 1 0.001410871 0 0.3288544 0 0 0.9863719 0 0 0 0 0.8810241 0.1796904 -0.25 0 0 0 2 0 0 1.5
258 -0.0007168459 0 0.940699 1 0.002973733 0 0.3597031 0 0 0.9861081 0 0.0007168459 0 0 0.8719413 0.244265 0 0 0 0 0 0 0 1.287702
259 0 0 0.9737805 1 0.001148174 0 0.3420056 0 0 0.9797791 0 0 0 0 0.884263 0.1795577 0 0 0 0 0 0 0 1.5
260 -0.0007246377 0 1.048824 1 0.001576355 0 0.3242482 0 0 0.9796483 0 0.0007246377 0 0 0.8804477 0.2146159 0 0 0 0 0 0 0 1.5
261 0 0 0.9842341 1 0.001437283 0 0.365138 0 0 0.989918 0 0 0 0 0.8771565 0.1970488 0 0 0 0 0 0 0 1.5
262 0 0 0.9148975 1 0.004524127 0 0.3337131 0 0 0.9865166 0 0 0 0 0.8787347 0.1850621 0 0 0 0 0 0 0 1.5
263 -0.1673913 -0.1666667 1.017613 1 0.001471467 0 0.3326831 0 0 0.986315 0 0.0007246377 0 0 0.8748465 0.2320624 -0.1666667 0 0 0 1 0 0 1.5
264 -0.0007246377 0 0.9958247 1 0.001119793 0 0.3045874 0 0 0.9796483 0 0.0007246377 0 0 0.8860015 0.2496862 0 0 0 0 0 0 0 1.5
265 -0.0007246377 0 0.986407 1 0.00114243 0 0.3344296 0 0 0.989837 0 0.0007246377 0 0 0.8841673 0.2643144 0 0 0 0 0 0 0 1.5
266 0 0 0.9767578 1 0.001664709 0 0.3125128 0 0 0.9798499 0 0 0 0 0.8894471 0.2167074 0 0 0 0 0 0 0 1.5
267 0 0 0.96395 1 0.002570876 0 0.342607 0 0 0.9865846 0 0 0 0 0.882188 0.1798488 0 0 0 0 0 0 0 1.5
268 -0.003205128 0 0.975121 1 0.001232789 0 0.3439379 0 0.003205128 0.9700673 0 0 0 0 0.8843102 0.1946107 0 0 0 0 0 0 0 1.5
269 -0.1666667 -0.1666667 1.013288 1 0.002087719 0 0.2965787 0 0 0.9830525 0 0 0 0 0.8869173 0.1569065 -0.1666667 0 0 0 1 0 0 1.5
270 -0.0007246377 0 1.026902 1 0.002361581 0 0.3299807 0 0 0.9895095 0 0.0007246377 0 0 0.8773527 0.2065698 0 0 0 0 0 0 0 1.327045
271 0 0 0.9766295 1 0.001991524 0 0.3432385 0 0 0.9832513 0 0 0 0 0.8839856 0.2021678 0 0 0 0 0 0 0 1.5
272 0 0 1.001823 1 0.001913912 0 0.3344012 0 0 0.979711 0 0 0 0 0.8844193 0.1771635 0 0 0 0 0 0 0 1.399002
273 -0.1666667 -0.1666667 1.033288 1 0.001888417 0 0.3189985 0 0 0.9797872 0 0 0 0 0.8881608 0.2021319 -0.1666667 0 0 0 1 0 0 1.5
274 0 0 1.022405 1 0.001222168 0 0.3471453 0 0 0.9832513 0 0 0 0 0.884199 0.2033265 0 0 0 0 0 0 0 1.5
275 0 0 1.029184 1 0.001565392 0 0.3075408 0 0 0.979918 0 0 0 0 0.8841235 0.137882 0 0 0 0 0 0 0 1.5
276 0 0 1.013298 1 0.001411462 0 0.3191524 0 0 0.9831124 0 0 0 0 0.8869863 0.1380965 0 0 0 0 0 0 0 1.5
277 -0.1666667 -0.1666667 1.07309 1 0.003232125 0 0.3396659 0 0 0.9865846 0 0 0 0 0.8797345 0.174469 -0.1666667 0 0 0 1 0 0 1.5
278 0 0 0.9672785 1 0.0005623822 0 0.3356207 0 0 0.9864457 0 0 0 0 0.8895891 0.1584428 0 0 0 0 0 0 0 1.105947
279 -0.3347462 -0.3333333 1.049094 1 0.002948166 0 0.3229851 0 0 0.9865619 0 0.001412873 0 0 0.8834557 0.2056852 -0.3333333 0 0 0 2 0 0 1.5
280 -0.0007246377 0 0.9374542 1 0.001363912 0 0.3466485 0 0 0.9929817 0 0.0007246377 0 0 0.8799949 0.2683141 0 0 0 0 0 0 0 1.136501
281 -0.1666667 -0.1666667 0.9978109 1 0.001322965 0 0.3027882 0 0 0.9828428 0 0 0 0 0.8870799 0.1743536 -0.1666667 0 0 0 1 0 0 1.5
282 -0.3333333 -0.3333333 1.03514 1 0.001625706 0 0.3301431 0 0 0.9897872 0 0 0 0 0.8800414 0.1743331 -0.3333333 0 0 0 2 0 0 1.5
283 -0.1666667 -0.1666667 1.025432 1 0.001139279 0 0.317759 0 0 0.982971 0 0 0 0 0.8791331 0.1738024 -0.1666667 0 0 0 1 0 0 1.5
284 0 0 1.007791 1 0.001920446 0 0.3122629 0 0 0.9765846 0 0 0 0 0.8877693 0.2154893 0 0 0 0 0 0 0 1.5
285 -0.0007168459 0 1.004559 1 0.002333347 0 0.3326142 0 0 0.9763125 0 0.0007168459 0 0 0.8865675 0.2232082 0 0 0 0 0 0 0 1.5
286 -0.1666667 -0.1666667 1.009994 1 0.001467679 0 0.3238949 0 0 0.9796483 0 0 0 0 0.8852313 0.1797186 -0.1666667 0 0 0 1 0 0 1.5
287 -0.0007246377 0 1.014458 1 0.001088038 0 0.3240313 0 0 0.9829817 0 0.0007246377 0 0 0.8805382 0.2146159 0 0 0 0 0 0 0 1.5
288 -0.0007246377 0 1.031333 1 0.001850184 0 0.3242134 0 0 0.9829817 0 0.0007246377 0 0 0.8799966 0.2146159 0 0 0 0 0 0 0 1.5
289 -0.0007168459 0 0.9596834 1 0.003658199 0 0.3515204 0 0 0.979643 0 0.0007168459 0 0 0.8820065 0.1331739 0 0 0 0 0 0 0 1.5
290 -0.0007246377 0 1.036852 1 0.001283019 0 0.3303115 0 0 0.9829817 0 0.0007246377 0 0 0.8843286 0.2460098 0 0 0 0 0 0 0 1.5
291 -0.0007246377 0 1.001052 1 0.001748315 0 0.3140407 0 0 0.9796402 0 0.0007246377 0 0 0.8897987 0.1605066 0 0 0 0 0 0 0 1.5
292 -0.0007246377 0 1.011665 1 0.001260901 0 0.3294122 0 0 0.9829735 0 0.0007246377 0 0 0.8841194 0.1267631 0 0 0 0 0 0 0 1.5
293 -0.003144654 0 0.9623246 1 0.001891673 0 0.3599055 0 0.003144654 0.9806587 0 0 0 0 0.8827469 0.2251662 0 0 0 0 0 0 0 1.5
294 0 0 0.9809981 1 0.001821622 0 0.3403806 0 0 0.9865846 0 0 0 0 0.8843612 0.2211551 0 0 0 0 0 0 0 1.5
295 -0.1666667 -0.1666667 1.00972 1 0.001545649 0 0.3290411 0 0 0.9896483 0 0 0 0 0.8879505 0.1913459 -0.1666667 0 0 0 1 0 0 1.5
296 -0.1666667 -0.1666667 1.015798 1 0.001413646 0 0.3378143 0 0 0.9897872 0 0 0 0 0.8850547 0.1812719 -0.1666667 0 0 0 1 0 0 1.5
297 -0.0007246377 0 0.9971228 1 0.00171001 0 0.3025422 0 0 0.9795803 0 0.0007246377 0 0 0.8860388 0.2499851 0 0 0 0 0 0 0 1.5
298 -0.1666667 -0.1666667 0.9901378 1 0.001568284 0 0.3394458 0 0 0.9931206 0 0 0 0 0.8840067 0.2207224 -0.1666667 0 0 0 1 0 0 1.5
299 -0.08333333 -0.08333333 0.9856267 1 0.0008299084 0 0.3359694 0 0 0.9830385 0 0 0 0 0.8796667 0.1711183 -0.08333333 0 0 0 1 0 0 1.5
300 0 0 0.9520076 1 0.00322723 0 0.3579354 0 0 0.989918 0 0 0 0 0.8763323 0.1811797 0 0 0 0 0 0 0 1.5
301 0 0 0.9552719 1 0.001958073 0 0.3554489 0 0 0.9864457 0 0 0 0 0.8808863 0.2063465 0 0 0 0 0 0 0 1.5
302 0 0 0.9662309 1 0.001056581 0 0.3654838 0 0 0.9865166 0 0 0 0 0.8812112 0.205447 0 0 0 0 0 0 0 1.5
303 -0.1666667 -0.1666667 1.078518 1 0.003409927 0 0.3360449 0 0 0.979918 0 0 0 0 0.8799819 0.1745733 -0.1666667 0 0 0 1 0 0 1.5
304 0 0 0.9893679 1 0.002606624 0 0.3277704 0 0 0.979918 0 0 0 0 0.881487 0.1710245 0 0 0 0 0 0 0 1.477417
305 0 0 1.062259 1 0.002615078 0 0.3318868 0 0 0.9829735 0 0 0 0 0.8819026 0.1992855 0 0 0 0 0 0 0 1.5
306 0 0 0.9700615 1 0.0007558417 0 0.3379575 0 0 0.979918 0 0 0 0 0.8854908 0.203577 0 0 0 0 0 0 0 1.5
307 0 0 0.9847492 1 0.0008850472 0 0.3083373 0 0 0.979918 0 0 0 0 0.8873173 0.1594828 0 0 0 0 0 0 0 1.5
308 0 0 0.9571381 1 0.002664715 0 0.3554123 0 0 0.989918 0 0 0 0 0.8814631 0.2096459 0 0 0 0 0 0 0 1.5
309 0 0 1.005911 1 0.0008742492 0 0.3075408 0 0 0.979918 0 0 0 0 0.8841235 0.137882 0 0 0 0 0 0 0 1.5
310 0 0 0.974936 1 0.001303151 0 0.3389249 0 0 0.9797791 0 0 0 0 0.8869085 0.1796514 0 0 0 0 0 0 0 1.5
311 -0.0007246377 0 1.005075 1 0.001455619 0 0.3341297 0 0 0.9896483 0 0.0007246377 0 0 0.8785069 0.1814911 0 0 0 0 0 0 0 1.5
312 0 0 0.9846716 1 0.001515124 0 0.3271759 0 0 0.9831833 0 0 0 0 0.8846063 0.138446 0 0 0 0 0 0 0 1.5
313 0 0 0.9666401 1 0.001611427 0 0.3549879 0 0 0.989918 0 0 0 0 0.8759194 0.1811205 0 0 0 0 0 0 0 1.426016
314 0 0 0.9605681 1 0.001103014 0 0.3073375 0 0 0.979918 0 0 0 0 0.8866621 0.1936379 0 0 0 0 0 0 0 1.5
315 0 0 0.9583524 1 0.001198887 0 0.3275576 0 0 0.9766344 0 0 0 0 0.8831632 0.1578106 0 0 0 0 0 0 0 1.5
316 -0.1666667 -0.1666667 0.9812565 1 0.002318131 0 0.3023539 0 0 0.9831206 0 0 0 0 0.8860783 0.1586431 -0.1666667 0 0 0 1 0 0 1.5
317 0 0 0.9911335 1 0.002066488 0 0.3420056 0 0 0.9797791 0 0 0 0 0.884263 0.1795577 0 0 0 0 0 0 0 1.5
318 -0.0007246377 0 0.9609957 1 0.001898894 0 0.3070409 0 0 0.9865037 0 0.0007246377 0 0 0.8830981 0.2257083 0 0 0 0 0 0 0 1.5
319 -0.1666667 -0.1666667 0.9880814 1 0.001280688 0 0.3513714 0 0 0.9896483 0 0 0 0 0.8858551 0.2215147 -0.1666667 0 0 0 1 0 0 1.5
320 -0.0007246377 0 1.022556 1 0.001697369 0 0.2986145 0 0 0.9795803 0 0.0007246377 0 0 0.8837688 0.2374973 0 0 0 0 0 0 0 1.5
321 0 0 1.034109 1 0.001135539 0 0.3442185 0 0 0.989918 0 0 0 0 0.8840233 0.2210508 0 0 0 0 0 0 0 1.5
322 0 0 1.026658 1 0.001029828 0 0.3517473 0 0 0.9865846 0 0 0 0 0.8764395 0.1741684 0 0 0 0 0 0 0 1.5
323 0 0 0.947649 1 0.002237257 0 0.3411198 0 0 0.9829735 0 0 0 0 0.8823176 0.2166025 0 0 0 0 0 0 0 1.5
324 -0.3333333 -0.3333333 1.067725 1 0.002495963 0 0.3417733 0 0 0.9897872 0 0 0 0 0.8828779 0.2055808 -0.3333333 0 0 0 2 0 0 1.5
325 -0.0007246377 0 0.9689016 1 0.001068198 0 0.2993501 0 0 0.9829817 0 0.0007246377 0 0 0.8850437 0.1812393 0 0 0 0 0 0 0 1.5
326 0 0 1.045513 1 0.002131745 0 0.3378551 0 0 0.9796402 0 0 0 0 0.8805832 0.159435 0 0 0 0 0 0 0 1.5
327 0 0 1.030936 1 0.001575807 0 0.339217 0 0 0.9832513 0 0 0 0 0.8857747 0.2023031 0 0 0 0 0 0 0 1.5
328 0 0 1.019831 1 0.001244925 0 0.339217 0 0 0.9832513 0 0 0 0 0.8857747 0.2023031 0 0 0 0 0 0 0 1.5
329 0 0 1.00561 1 0.002084002 0 0.3511276 0 0 0.9864457 0 0 0 0 0.8792142 0.206495 0 0 0 0 0 0 0 1.5
330 -0.1666667 -0.1666667 0.9785874 1 0.001317754 0 0.3128517 0 0 0.9897872 0 0 0 0 0.8849294 0.1382196 -0.1666667 0 0 0 1 0 0 1.5
331 0 0 1.03282 1 0.001684965 0 0.3634171 0 0 0.9865846 0 0 0 0 0.8849808 0.2002942 0 0 0 0 0 0 0 1.5
332 0 0 1.017222 1 0.001503343 0 0.3379575 0 0 0.979918 0 0 0 0 0.8854908 0.203577 0 0 0 0 0 0 0 1.5
333 -0.1666667 -0.1666667 1.015697 1 0.001737763 0 0.3398828 0 0 0.9832513 0 0 0 0 0.879644 0.174469 -0.1666667 0 0 0 1 0 0 1.5
334 0 0 0.9750474 1 0.001395273 0 0.3613383 0 0 0.9830444 0 0 0 0 0.8811932 0.1820474 0 0 0 0 0 0 0 1.5
335 0 0 0.9198122 1 0.001982612 0 0.3186958 0 0 0.9896483 0 0 0 0 0.8843326 0.2816935 0 0 0 0 0 0 0 1.5
336 -0.003831939 0 1.035788 1 0.001934718 0 0.3199642 0 0.003144654 0.9709056 0 0.0006872852 0 0 0.8848967 0.1580506 0 0 0 0 0 0 0 1.5
337 -0.0007246377 0 1.005322 1 0.0007772494 0 0.3331779 0 0 0.9896483 0 0.0007246377 0 0 0.8788512 0.2154103 0 0 0 0 0 0 0 1.5
338 0 0 0.9943637 1 0.002445849 0 0.3457492 0 0 0.9832513 0 0 0 0 0.8746785 0.1493748 0 0 0 0 0 0 0 1.5
339 -0.1666667 -0.1666667 0.9842862 1 0.001330081 0 0.3527149 0 0 0.9931206 0 0 0 0 0.8781912 0.2287338 -0.1666667 0 0 0 1 0 0 1.5
340 -0.08333333 -0.08333333 0.9825512 1 0.002274156 0 0.3183061 0 0 0.9797052 0 0 0 0 0.8837025 0.1763349 -0.08333333 0 0 0 1 0 0 1.5
341 -0.1666667 -0.1666667 1.009617 1 0.001224305 0 0.3484448 0 0 0.9833011 0 0 0 0 0.8829729 0.1827207 -0.1666667 0 0 0 1 0 0 1.5
342 0 0 0.9847289 1 0.001158146 0 0.311322 0 0 0.9796402 0 0 0 0 0.8864319 0.1745883 0 0 0 0 0 0 0 1.5
343 -0.1666667 -0.1666667 1.033786 1 0.001293591 0 0.3027897 0 0 0.9830525 0 0 0 0 0.8851396 0.193801 -0.1666667 0 0 0 1 0 0 1.5
344 -0.0007246377 0 0.9703009 1 0.00051758 0 0.3558105 0 0 0.9896483 0 0.0007246377 0 0 0.8788791 0.233072 0 0 0 0 0 0 0 1.127247
345 -0.0007246377 0 1.031452 1 0.001415561 0 0.3357433 0 0 0.9828428 0 0.0007246377 0 0 0.8834997 0.2232064 0 0 0 0 0 0 0 1.5
346 0 0 0.9673788 1 0.001107454 0 0.3214431 0 0 0.9731152 0 0 0 0 0.8847811 0.1836036 0 0 0 0 0 0 0 1.5
347 -0.0007246377 0 0.9658305 1 0.0009539312 0 0.3343264 0 0 0.9896483 0 0.0007246377 0 0 0.8806759 0.1975218 0 0 0 0 0 0 0 1.5
348 -0.0007326007 0 0.9810012 1 0.002598394 0 0.3259396 0 0 0.9868313 0 0.0007326007 0 0 0.8851799 0.2561193 0 0 0 0 0 0 0 1.5
349 0 0 0.9320441 1 0.001899045 0 0.3692164 0 0 0.9864457 0 0 0 0 0.878523 0.2059539 0 0 0 0 0 0 0 1.5
350 0 0 0.9777357 1 0.001355045 0 0.3569793 0 0 0.989918 0 0 0 0 0.8852462 0.2053592 0 0 0 0 0 0 0 1.5
351 -0.1673913 -0.1666667 1.055986 1 0.002069159 0 0.3324786 0 0 0.9896483 0 0.0007246377 0 0 0.8770155 0.2324092 -0.1666667 0 0 0 1 0 0 1.5
352 0 0 0.9583845 1 0.001094297 0 0.3057814 0 0 0.979918 0 0 0 0 0.88882 0.1596291 0 0 0 0 0 0 0 1.5
353 0 0 1.007234 1 0.001628014 0 0.3151072 0 0 0.979711 0 0 0 0 0.8821589 0.2180772 0 0 0 0 0 0 0 1.5
354 -0.1666667 -0.1666667 0.9991402 1 0.001570715 0 0.2964907 0 0 0.9795095 0 0 0 0 0.8845066 0.1745567 -0.1666667 0 0 0 1 0 0 1.5
355 -0.1673913 -0.1666667 1.030858 1 0.001024997 0 0.3303588 0 0 0.9829817 0 0.0007246377 0 0 0.8787376 0.2180294 -0.1666667 0 0 0 1 0 0 1.057264
356 -0.1666667 -0.1666667 0.9741935 1 0.00074963 0 0.3591622 0 0 0.989918 0 0 0 0 0.8839648 0.2054199 -0.1666667 0 0 0 1 0 0 1.5
357 -0.0007326007 0 0.9973517 1 0.002999335 0 0.3444447 0 0 0.9964539 0 0.0007326007 0 0 0.8835921 0.2875744 0 0 0 0 0 0 0 1.5
358 -0.0007246377 0 1.039706 1 0.001321775 0 0.3288104 0 0 0.9829817 0 0.0007246377 0 0 0.8828539 0.2604939 0 0 0 0 0 0 0 1.5
359 0 0 1.00267 1 0.001724501 0 0.3384328 0 0 0.9831152 0 0 0 0 0.8840865 0.2043506 0 0 0 0 0 0 0 1.5
360 0 0 1.029031 1 0.001672199 0 0.3302985 0 0 0.9798499 0 0 0 0 0.8836693 0.1704287 0 0 0 0 0 0 0 1.5
361 0 0 0.9721349 1 0.002269812 0 0.360708 0 0 0.989918 0 0 0 0 0.8757959 0.1808924 0 0 0 0 0 0 0 1.5
362 0 0 1.00972 1 0.001661311 0 0.3369812 0 0 0.9831833 0 0 0 0 0.8850678 0.1998627 0 0 0 0 0 0 0 1.5
363 -0.1666667 -0.1666667 1.009234 1 0.001861601 0 0.3308578 0 0 0.9897872 0 0 0 0 0.8846681 0.2210192 -0.1666667 0 0 0 1 0 0 1.5
364 0 0 1.022612 1 0.001397487 0 0.3286514 0 0 0.9797791 0 0 0 0 0.8835896 0.1398185 0 0 0 0 0 0 0 1.5
365 0 0 0.9708467 1 0.001130574 0 0.3420056 0 0 0.9797791 0 0 0 0 0.884263 0.1795577 0 0 0 0 0 0 0 1.5
366 0 0 1.002875 1 0.001356054 0 0.3382409 0 0 0.9865166 0 0 0 0 0.8823663 0.1734374 0 0 0 0 0 0 0 1.5
367 -0.1666667 -0.1666667 1.035439 1 0.001530324 0 0.351296 0 0 0.9865846 0 0 0 0 0.882571 0.2057167 -0.1666667 0 0 0 1 0 0 1.5
368 0 0 0.9670646 1 0.001781128 0 0.3702555 0 0 0.989918 0 0 0 0 0.8782085 0.1807886 0 0 0 0 0 0 0 1.5
369 0 0 0.9827451 1 0.0009390136 0 0.3376363 0 0 0.9797791 0 0 0 0 0.884682 0.1799088 0 0 0 0 0 0 0 1.5
370 -0.1673913 -0.1666667 1.023938 1 0.001537634 0 0.3547977 0 0 0.9929817 0 0.0007246377 0 0 0.8800349 0.2489223 -0.1666667 0 0 0 1 0 0 1.5
371 -0.0007246377 0 1.006771 1 0.001315854 0 0.3394499 0 0 0.9895095 0 0.0007246377 0 0 0.8795187 0.2460219 0 0 0 0 0 0 0 1.458605
372 0 0 0.960393 1 0.002420778 0 0.3356668 0 0 0.9864457 0 0 0 0 0.878597 0.1631136 0 0 0 0 0 0 0 1.5
373 -0.25 -0.25 0.9947406 1 0.0009576043 0 0.3250165 0 0 0.9830385 0 0 0 0 0.881362 0.1797947 -0.25 0 0 0 2 0 0 1.5
374 0 0 0.9541325 1 0.001996931 0 0.3384123 0 0 0.9797791 0 0 0 0 0.8850038 0.1797502 0 0 0 0 0 0 0 1.5
375 -0.2507246 -0.25 1.052561 1 0.001484313 0 0.3231683 0 0 0.9894356 0 0.0007246377 0 0 0.8797798 0.2231465 -0.25 0 0 0 2 0 0 1.5
376 -0.001457238 0 0.9865063 1 0.001024337 0 0.3163872 0 0 0.9894356 0 0.001457238 0 0 0.8862376 0.1941433 0 0 0 0 0 0 0 1.258819
377 0 0 0.9792473 1 0.001506444 0 0.3123587 0 0 0.979918 0 0 0 0 0.8855282 0.1593475 0 0 0 0 0 0 0 1.5
378 -0.0007246377 0 0.9511057 1 0.003023463 0 0.3393617 0 0 0.9895095 0 0.0007246377 0 0 0.8808811 0.2415263 0 0 0 0 0 0 0 1.482599
379 0 0 1.022693 1 0.002011137 0 0.3531661 0 0 0.9832513 0 0 0 0 0.8834662 0.1995756 0 0 0 0 0 0 0 1.5
380 -0.1673913 -0.1666667 1.028598 1 0.001421715 0 0.3324786 0 0 0.9896483 0 0.0007246377 0 0 0.8770155 0.2324092 -0.1666667 0 0 0 1 0 0 1.5
381 0 0 0.9767267 1 0.001933365 0 0.3597416 0 0 0.989918 0 0 0 0 0.8746657 0.1808314 0 0 0 0 0 0 0 1.426069
382 -0.0007246377 0 0.946579 1 0.001795595 0 0.3232763 0 0 0.9760291 0 0.0007246377 0 0 0.8804441 0.1629622 0 0 0 0 0 0 0 1.5
383 -0.1666667 -0.1666667 1.008656 1 0.001913774 0 0.3192418 0 0 0.9797791 0 0 0 0 0.8842657 0.158019 -0.1666667 0 0 0 1 0 0 1.5
384 -0.0007168459 0 0.996818 1 0.001757812 0 0.35016 0 0 0.9797819 0 0.0007168459 0 0 0.8821578 0.2362614 0 0 0 0 0 0 0 1.5
385 0 0 0.954382 1 0.001452567 0 0.325954 0 0 0.9758439 0 0 0 0 0.8851168 0.1932271 0 0 0 0 0 0 0 1.5
386 0 0 1.030215 1 0.001092706 0 0.3251469 0 0 0.9764486 0 0 0 0 0.8822854 0.1733202 0 0 0 0 0 0 0 1.5
387 0 0 0.9656333 1 0.001629858 0 0.3011282 0 0 0.9800487 0 0 0 0 0.8878544 0.1379294 0 0 0 0 0 0 0 1.5
388 -0.0007246377 0 0.9650697 1 0.001267786 0 0.3477168 0 0 0.9855743 0 0.0007246377 0 0 0.8771164 0.2371457 0 0 0 0 0 0 0 1.5
389 -0.1666667 -0.1666667 0.9870661 1 0.001300403 0 0.3307675 0 0 0.9865166 0 0 0 0 0.8826939 0.2093062 -0.1666667 0 0 0 1 0 0 1.5
390 0 0 0.9331797 1 0.002444196 0 0.3676503 0 0 0.989918 0 0 0 0 0.8755532 0.1902145 0 0 0 0 0 0 0 1.5
391 -0.1666667 -0.1666667 1.02065 1 0.001264507 0 0.3207404 0 0 0.9830525 0 0 0 0 0.8852158 0.1947069 -0.1666667 0 0 0 1 0 0 1.5
392 0 0 0.9615082 1 0.002140321 0 0.3400433 0 0 0.9865846 0 0 0 0 0.8776635 0.1901417 0 0 0 0 0 0 0 1.499498
393 0 0 0.9884759 1 0.001333697 0 0.3343132 0 0 0.976168 0 0 0 0 0.8820086 0.1948137 0 0 0 0 0 0 0 1.5
394 0 0 1.033193 1 0.001461245 0 0.3243675 0 0 0.979918 0 0 0 0 0.8827364 0.171306 0 0 0 0 0 0 0 1.5
395 -0.0007246377 0 0.9726586 1 0.001497462 0 0.33764 0 0 0.9895803 0 0.0007246377 0 0 0.884256 0.2473732 0 0 0 0 0 0 0 1.5
396 0 0 1.046715 1 0.001818217 0 0.3333083 0 0 0.979918 0 0 0 0 0.8813031 0.1816423 0 0 0 0 0 0 0 1.387951
397 -0.3333333 -0.3333333 1.049865 1 0.002717655 0 0.3258231 0 0 0.9864539 0 0 0 0 0.8806224 0.1738688 -0.3333333 0 0 0 2 0 0 1.5
398 -0.1666667 -0.1666667 0.9877622 1 0.001772366 0 0.3368658 0 0 0.9896483 0 0 0 0 0.8833582 0.1980233 -0.1666667 0 0 0 1 0 0 1.5
399 0 0 0.9681868 1 0.002304288 0 0.3298307 0 0 0.9831833 0 0 0 0 0.8846741 0.1845603 0 0 0 0 0 0 0 1.5
400 0 0 0.9987042 1 0.001963785 0 0.3638279 0 0 0.9864457 0 0 0 0 0.8819827 0.1906219 0 0 0 0 0 0 0 1.5
401 -0.1666667 -0.1666667 0.9794707 1 0.002512695 0 0.3410395 0 0 0.9832513 0 0 0 0 0.8800613 0.174469 -0.1666667 0 0 0 1 0 0 1.5
402 0 0 0.9546021 1 0.0006254256 0 0.3100057 0 0 0.9800487 0 0 0 0 0.8865613 0.193844 0 0 0 0 0 0 0 1.5
403 -0.0007168459 0 0.9983012 1 0.001900216 0 0.3522393 0 0 0.9763777 0 0.0007168459 0 0 0.8830133 0.1974365 0 0 0 0 0 0 0 1.5
404 0 0 0.9902829 1 0.00108798 0 0.3306367 0 0 0.9832513 0 0 0 0 0.8837562 0.1898086 0 0 0 0 0 0 0 1.5
405 -0.1666667 -0.1666667 1.031001 1 0.002337439 0 0.3315739 0 0 0.9896483 0 0 0 0 0.888612 0.2141754 -0.1666667 0 0 0 1 0 0 1.5
406 -0.1666667 -0.1666667 0.989616 1 0.001871715 0 0.3367668 0 0 0.9931206 0 0 0 0 0.8855596 0.2250752 -0.1666667 0 0 0 1 0 0 1.5
407 -0.1666667 -0.1666667 1.009591 1 0.001349507 0 0.2965299 0 0 0.9797872 0 0 0 0 0.8874224 0.1595975 -0.1666667 0 0 0 1 0 0 1.5
408 -0.0007326007 0 0.9698364 1 0.002827712 0 0.3118846 0 0 0.9801646 0 0.0007326007 0 0 0.8862741 0.2219418 0 0 0 0 0 0 0 1.5
409 -0.1666667 -0.1666667 1.002979 1 0.0009590425 0 0.335828 0 0 0.9832513 0 0 0 0 0.8800724 0.1745733 -0.1666667 0 0 0 1 0 0 1.5
410 0 0 1.026001 1 0.001791194 0 0.3445856 0 0 0.9832513 0 0 0 0 0.8849115 0.2022569 0 0 0 0 0 0 0 1.5
411 0 0 1.014714 1 0.001139567 0 0.32433 0 0 0.9798499 0 0 0 0 0.8851629 0.1704287 0 0 0 0 0 0 0 1.5
412 0 0 1.014957 1 0.002011997 0 0.3403806 0 0 0.9865846 0 0 0 0 0.8843612 0.2211551 0 0 0 0 0 0 0 1.5
413 -0.2507246 -0.25 1.061928 1 0.002352053 0 0.3216671 0 0 0.9894356 0 0.0007246377 0 0 0.878305 0.2376306 -0.25 0 0 0 2 0 0 1.5
414 0 0 0.9674863 1 0.002592752 0 0.3315191 0 0 0.9865846 0 0 0 0 0.8810729 0.1900988 0 0 0 0 0 0 0 1.5
415 -0.0007246377 0 1.036336 1 0.00117821 0 0.3300021 0 0 0.9796483 0 0.0007246377 0 0 0.8792429 0.233748 0 0 0 0 0 0 0 1.5
416 -0.0007168459 0 1.044132 1 0.001779985 0 0.3417815 0 0 0.9897192 0 0.0007168459 0 0 0.8836919 0.2575837 0 0 0 0 0 0 0 1.5
417 0 0 0.9944855 1 0.0009732107 0 0.3441322 0 0 0.989918 0 0 0 0 0.8866318 0.1808609 0 0 0 0 0 0 0 1.5
418 0 0 0.9686051 1 0.001051186 0 0.3444858 0 0 0.9833011 0 0 0 0 0.8851498 0.1584119 0 0 0 0 0 0 0 1.5
419 0 0 0.9685915 1 0.002596579 0 0.334961 0 0 0.9829735 0 0 0 0 0.8826868 0.1611017 0 0 0 0 0 0 0 1.5
420 0 0 1.034939 1 0.001527764 0 0.3247073 0 0 0.9864457 0 0 0 0 0.8814128 0.1425262 0 0 0 0 0 0 0 1.5
421 -0.004842844 0 0.9811106 1 0.0008977963 0 0.3237353 0 0.003401361 0.976315 0 0.001441484 0 0 0.8856949 0.2183024 0 0 0 0 0 0 0 1.5
422 0 0 1.029833 1 0.002743241 0 0.3429544 0 0 0.9865846 0 0 0 0 0.8843081 0.1816082 0 0 0 0 0 0 0 1.5
423 0 0 0.9552917 1 0.001176426 0 0.3080114 0 0 0.98344 0 0 0 0 0.8890683 0.1381077 0 0 0 0 0 0 0 1.5
424 0 0 0.9545364 1 0.001616332 0 0.3351847 0 0 0.9864457 0 0 0 0 0.8788401 0.1625451 0 0 0 0 0 0 0 1.5
425 -0.08478278 -0.08333333 0.9824349 1 0.003209114 0 0.3288389 0 0 0.9895064 0 0.001449447 0 0 0.8811333 0.2795979 -0.08333333 0 0 0 1 0 0 1.440899
426 0 0 0.9559717 1 0.0009717379 0 0.3310732 0 0 0.9802374 0 0 0 0 0.8856577 0.1805572 0 0 0 0 0 0 0 1.5
427 0 0 0.9533808 1 0.002082236 0 0.3543029 0 0 0.989918 0 0 0 0 0.8804552 0.2290736 0 0 0 0 0 0 0 1.5
428 0 0 0.9794936 1 0.001580587 0 0.352926 0 0 0.9833011 0 0 0 0 0.8862372 0.1783398 0 0 0 0 0 0 0 1.5
429 0 0 0.981622 1 0.0008340836 0 0.3334177 0 0 0.9764457 0 0 0 0 0.8849244 0.1798545 0 0 0 0 0 0 0 1.5
430 -0.1666667 -0.1666667 1.007667 1 0.001315639 0 0.3418426 0 0 0.9897872 0 0 0 0 0.8790875 0.1822045 -0.1666667 0 0 0 1 0 0 1.5
431 -0.1666667 -0.1666667 1.00837 1 0.001848342 0 0.3337915 0 0 0.9896483 0 0 0 0 0.8860037 0.198117 -0.1666667 0 0 0 1 0 0 1.5
432 0 0 1.000968 1 0.00117975 0 0.336637 0 0 0.9797791 0 0 0 0 0.8851262 0.179604 0 0 0 0 0 0 0 1.5
433 -0.1673913 -0.1666667 1.068332 1 0.002397314 0 0.3494478 0 0 0.9929817 0 0.0007246377 0 0 0.8809888 0.2490685 -0.1666667 0 0 0 1 0 0 1.5
434 -0.1666667 -0.1666667 1.032266 1 0.001651275 0 0.3604839 0 0 0.989918 0 0 0 0 0.8812792 0.2054661 -0.1666667 0 0 0 1 0 0 1.5
435 0 0 0.9739467 1 0.000677508 0 0.3102713 0 0 0.979918 0 0 0 0 0.8868731 0.1597877 0 0 0 0 0 0 0 1.5
436 -0.1666667 -0.1666667 0.9781632 1 0.001302902 0 0.3566046 0 0 0.989918 0 0 0 0 0.8848032 0.2056124 -0.1666667 0 0 0 1 0 0 1.5
437 -0.0007246377 0 0.9904998 1 0.0009282326 0 0.3185354 0 0 0.9795123 0 0.0007246377 0 0 0.8796226 0.2167764 0 0 0 0 0 0 0 1.5
438 0 0 0.9648424 1 0.002227713 0 0.3685676 0 0 0.989918 0 0 0 0 0.8795316 0.1960192 0 0 0 0 0 0 0 1.5
439 -0.1666667 -0.1666667 1.067993 1 0.002936681 0 0.3296221 0 0 0.9831206 0 0 0 0 0.8805592 0.1501933 -0.1666667 0 0 0 1 0 0 1.5
440 0 0 1.038876 1 0.002148017 0 0.339217 0 0 0.9832513 0 0 0 0 0.8857747 0.2023031 0 0 0 0 0 0 0 1.5
441 -0.0007246377 0 0.9481419 1 0.00306779 0 0.3187102 0 0 0.9895095 0 0.0007246377 0 0 0.8806354 0.2461675 0 0 0 0 0 0 0 1.5
442 -0.08333333 -0.08333333 0.9750547 1 0.001414932 0 0.354441 0 0 0.9898474 0 0 0 0 0.8814035 0.2373769 -0.08333333 0 0 0 1 0 0 1.5
443 0 0 0.9960389 1 0.001329636 0 0.3386341 0 0 0.9832513 0 0 0 0 0.8860388 0.2023993 0 0 0 0 0 0 0 1.5
444 -0.0007326007 0 0.9896434 1 0.002393038 0 0.3658754 0 0 0.9866924 0 0.0007326007 0 0 0.8830846 0.2209172 0 0 0 0 0 0 0 1.5
445 0 0 1.032793 1 0.002331481 0 0.3471453 0 0 0.9832513 0 0 0 0 0.884199 0.2033265 0 0 0 0 0 0 0 1.5
446 0 0 0.9699491 1 0.001073277 0 0.3335599 0 0 0.9763566 0 0 0 0 0.8833021 0.1939484 0 0 0 0 0 0 0 1.5
447 -0.25 -0.25 1.051869 1 0.002037751 0 0.3131662 0 0 0.9895745 0 0 0 0 0.8827977 0.1948004 -0.25 0 0 0 2 0 0 1.5
448 0 0 1.038133 1 0.001662667 0 0.305299 0 0 0.9766473 0 0 0 0 0.8848459 0.1940411 0 0 0 0 0 0 0 1.5
449 0 0 1.035788 1 0.001519533 0 0.3211107 0 0 0.9765166 0 0 0 0 0.8849611 0.1706793 0 0 0 0 0 0 0 1.5
450 -0.0007246377 0 1.025126 1 0.001432815 0 0.3042034 0 0 0.9795803 0 0.0007246377 0 0 0.8865805 0.2592444 0 0 0 0 0 0 0 1.5
451 0 0 1.004243 1 0.001159732 0 0.3263274 0 0 0.979918 0 0 0 0 0.8826543 0.1723294 0 0 0 0 0 0 0 1.5
452 0 0 1.017136 1 0.001920334 0 0.3061014 0 0 0.9798499 0 0 0 0 0.8866104 0.1570424 0 0 0 0 0 0 0 1.5
453 0 0 0.9909386 1 0.001204384 0 0.3334177 0 0 0.9764457 0 0 0 0 0.8849244 0.1798545 0 0 0 0 0 0 0 1.5
454 0 0 1.001027 1 0.001394508 0 0.3159474 0 0 0.979918 0 0 0 0 0.8897534 0.2152863 0 0 0 0 0 0 0 1.5
455 -0.1673913 -0.1666667 1.050539 1 0.00137861 0 0.348861 0 0 0.9929817 0 0.0007246377 0 0 0.8798044 0.2493027 -0.1666667 0 0 0 1 0 0 1.5
456 0 0 0.9603517 1 0.002546526 0 0.3636545 0 0 0.9865166 0 0 0 0 0.8805284 0.2047894 0 0 0 0 0 0 0 1.5
457 -0.0007168459 0 0.9936325 1 0.00134329 0 0.3522393 0 0 0.9763777 0 0.0007168459 0 0 0.8830133 0.1974365 0 0 0 0 0 0 0 1.5
458 -0.0007246377 0 0.9880583 1 0.0008204646 0 0.3394262 0 0 0.9897766 0 0.0007246377 0 0 0.8732935 0.1819226 0 0 0 0 0 0 0 1.5
459 0 0 0.9921817 1 0.001717613 0 0.3445856 0 0 0.9832513 0 0 0 0 0.8849115 0.2022569 0 0 0 0 0 0 0 1.435435
460 -0.1666667 -0.1666667 1.010659 1 0.002140202 0 0.3280066 0 0 0.9865037 0 0 0 0 0.88507 0.1980233 -0.1666667 0 0 0 1 0 0 1.5
461 0 0 0.9438668 1 0.001828483 0 0.3674506 0 0 0.9864457 0 0 0 0 0.8786478 0.1587569 0 0 0 0 0 0 0 1.5
462 0 0 1.039657 1 0.00139472 0 0.3114476 0 0 0.9800487 0 0 0 0 0.8864658 0.1936854 0 0 0 0 0 0 0 1.5
463 -0.001465201 0 0.9984202 1 0.001600833 0 0.3632287 0 0 0.9859634 0 0.001465201 0 0 0.8778319 0.2046288 0 0 0 0 0 0 0 1.099467
464 -0.1666667 -0.1666667 1.040244 1 0.002611567 0 0.32143 0 0 0.9864539 0 0 0 0 0.8846931 0.1941033 -0.1666667 0 0 0 1 0 0 1.5
465 0 0 0.9885422 1 0.002092442 0 0.3575566 0 0 0.989918 0 0 0 0 0.8784808 0.2286256 0 0 0 0 0 0 0 1.5
466 0 0 1.006022 1 0.001795992 0 0.3465755 0 0 0.989918 0 0 0 0 0.8859146 0.2254487 0 0 0 0 0 0 0 1.5
467 -0.1666667 -0.1666667 0.9726619 1 0.001494944 0 0.3355536 0 0 0.9899759 0 0 0 0 0.887802 0.1802828 -0.1666667 0 0 0 1 0 0 1.452237
468 0 0 0.9506875 1 0.001524726 0 0.3581558 0 0 0.9865846 0 0 0 0 0.8789751 0.1907318 0 0 0 0 0 0 0 1.5
469 -0.0007168459 0 0.9785224 1 0.002870592 0 0.352809 0 0 0.9865166 0 0.0007168459 0 0 0.8862949 0.1985488 0 0 0 0 0 0 0 1.5
470 0 0 0.9994131 1 0.001126045 0 0.3600292 0 0 0.9865846 0 0 0 0 0.8830163 0.1812888 0 0 0 0 0 0 0 1.5
471 0 0 1.008882 1 0.001803927 0 0.3445805 0 0 0.989918 0 0 0 0 0.8853128 0.2210008 0 0 0 0 0 0 0 1.5
472 0 0 0.9569431 1 0.001481769 0 0.3506455 0 0 0.9864457 0 0 0 0 0.8794573 0.2059264 0 0 0 0 0 0 0 1.5
473 0 0 1.01933 1 0.002162822 0 0.3082283 0 0 0.9765166 0 0 0 0 0.8872831 0.206529 0 0 0 0 0 0 0 1.5
474 0 0 0.9672224 1 0.001486873 0 0.3389249 0 0 0.9797791 0 0 0 0 0.8869085 0.1796514 0 0 0 0 0 0 0 1.5
475 0 0 0.9901004 1 0.00176299 0 0.3530525 0 0 0.979918 0 0 0 0 0.8817716 0.168536 0 0 0 0 0 0 0 1.5
476 -0.1666667 -0.1666667 0.9705545 1 0.001435878 0 0.328013 0 0 0.9865037 0 0 0 0 0.88507 0.1980233 -0.1666667 0 0 0 1 0 0 1.5
477 0 0 0.9744074 1 0.002572207 0 0.3319306 0 0 0.9865166 0 0 0 0 0.8804895 0.2424287 0 0 0 0 0 0 0 1.5
478 0 0 1.04285 1 0.001478127 0 0.346015 0 0 0.9831152 0 0 0 0 0.8828517 0.2133621 0 0 0 0 0 0 0 1.5
479 0 0 1.031729 1 0.002066773 0 0.3360541 0 0 0.9797791 0 0 0 0 0.8853903 0.1797002 0 0 0 0 0 0 0 1.5
480 0 0 1.012805 1 0.00176292 0 0.3299344 0 0 0.9765846 0 0 0 0 0.881692 0.1711597 0 0 0 0 0 0 0 1.5
481 0 0 0.9646763 1 0.002492945 0 0.3589647 0 0 0.9864457 0 0 0 0 0.8772488 0.1745421 0 0 0 0 0 0 0 1.5
482 0 0 1.009525 1 0.001080188 0 0.3574653 0 0 0.9865166 0 0 0 0 0.8767158 0.1473013 0 0 0 0 0 0 0 1.5
483 0 0 0.9883726 1 0.001000071 0 0.3389249 0 0 0.9797791 0 0 0 0 0.8869085 0.1796514 0 0 0 0 0 0 0 1.5
484 0 0 1.043462 1 0.001802208 0 0.3249125 0 0 0.9832513 0 0 0 0 0.8818626 0.1900117 0 0 0 0 0 0 0 1.5
485 -0.1666667 -0.1666667 1.044516 1 0.001392949 0 0.3481878 0 0 0.9832513 0 0 0 0 0.8783946 0.1742314 -0.1666667 0 0 0 1 0 0 1.5
486 -0.1698718 -0.1666667 0.9910137 1 0.001818338 0 0.315695 0 0.003205128 0.9803533 0 0 0 0 0.8870663 0.2335691 -0.1666667 0 0 0 1 0 0 1.5
487 0 0 1.015605 1 0.001206288 0 0.3104402 0 0 0.9765846 0 0 0 0 0.8877693 0.2154893 0 0 0 0 0 0 0 1.5
488 0 0 1.004573 1 0.001600516 0 0.3284923 0 0 0.9797791 0 0 0 0 0.8838172 0.1580031 0 0 0 0 0 0 0 1.5
489 -0.003333333 0 0.9694793 1 0.001999023 0 0.3327583 0 0.003333333 0.9699751 0 0 0 0 0.8861149 0.1797002 0 0 0 0 0 0 0 1.5
490 -0.1666667 -0.1666667 1.015905 1 0.001380635 0 0.3450158 0 0 0.9865846 0 0 0 0 0.8787806 0.1743227 -0.1666667 0 0 0 1 0 0 1.5
491 -0.0007326007 0 0.9693413 1 0.001932533 0 0.3498437 0 0 0.9964539 0 0.0007326007 0 0 0.88004 0.2440407 0 0 0 0 0 0 0 1.5
492 -0.0007246377 0 0.9658222 1 0.001377972 0 0.3240948 0 0 0.9860372 0 0.0007246377 0 0 0.8834222 0.205143 0 0 0 0 0 0 0 1.440431
493 0 0 0.9918128 1 0.0007756801 0 0.3355156 0 0 0.979918 0 0 0 0 0.885816 0.2019851 0 0 0 0 0 0 0 1.5
494 0 0 0.9703362 1 0.001030539 0 0.3650017 0 0 0.9865166 0 0 0 0 0.8814543 0.2048785 0 0 0 0 0 0 0 1.493925
495 0 0 0.9711752 1 0.001607126 0 0.3305911 0 0 0.9802374 0 0 0 0 0.8859009 0.1799887 0 0 0 0 0 0 0 1.5
```

</details>

<details><summary>Mode 1 · 416 states</summary>

```text
id F R H ok J repel N Npen rep3 D2 Dpen cross emptyPen Hpen noE meter rhyme E0 575 pairs bad short empty peak
0 0.0006183909 0.002083592 0.994864 1 0.002083592 0 0.3197945 0 0 0.9823305 0 0.001465201 0 0 0.8792793 0.2413464 0 0 0 0 0 0 0 1.5
1 0.001093194 0.002558395 1.036601 1 0.002558395 0 0.3261115 0 0 0.9895803 0 0.001465201 0 0 0.8833874 0.1600202 0 0 0 0 0 0 0 1.5
2 0.0001371 0.0008617377 0.9918116 1 0.0008617377 0 0.3211034 0 0 0.9827067 0 0.0007246377 0 0 0.8823748 0.1830352 0 0 0 0 0 0 0 1.446746
3 0.001598475 0.001598475 1.02406 1 0.001598475 0 0.3281105 0 0 0.9762223 0 0 0 0 0.8808931 0.1774589 0 0 0 0 0 0 0 1.5
4 -0.001466218 0.003104828 0.9784696 1 0.003104828 0 0.3584123 0 0.003144654 0.9832627 0 0.001426392 0 0 0.8844768 0.1904498 0 0 0 0 0 0 0 1.5
5 0.001622293 0.00234693 1.037369 1 0.00234693 0 0.3400846 0 0 0.9821433 0 0.0007246377 0 0 0.8818639 0.2119235 0 0 0 0 0 0 0 1.5
6 -0.003142522 0.001054338 1.002398 1 0.001054338 0 0.3289545 0 0.003472222 0.9730261 0 0.0007246377 0 0 0.8863505 0.1439315 0 0 0 0 0 0 0 1.5
7 0.001576714 0.001576714 1.005102 1 0.001576714 0 0.319455 0 0 0.9797784 0 0 0 0 0.8842665 0.176911 -0.25 0 0 0 2 0 0 1.5
8 0.00369777 0.004422408 0.9944892 1 0.004422408 0 0.3283866 0 0 0.9896483 0 0.0007246377 0 0 0.8785698 0.2374066 0 0 0 0 0 0 0 1.5
9 0.00151586 0.002240498 0.9923109 1 0.002240498 0 0.3266026 0 0 0.9895095 0 0.0007246377 0 0 0.8780983 0.2065464 0 0 0 0 0 0 0 1.5
10 -0.002566658 0.001302634 0.9434002 1 0.001302634 0 0.3339566 0 0.003144654 0.9833366 0 0.0007246377 0 0 0.8762651 0.2304285 0 0 0 0 0 0 0 1.5
11 0.0008260166 0.002291218 1.025662 1 0.002291218 0 0.3100489 0 0 0.9788524 0 0.001465201 0 0 0.8778122 0.19549 0 0 0 0 0 0 0 1.373595
12 0.0008952255 0.003040699 1.001174 1 0.003040699 0 0.3174088 0 0 0.9827292 0 0.002145474 0 0 0.8852761 0.2111236 -0.08333333 0 0 0 1 0 0 1.5
13 0.00324793 0.003972568 1.066495 1 0.003972568 0 0.3429583 0 0 0.9826215 0 0.0007246377 0 0 0.8740172 0.242294 0 0 0 0 0 0 0 1.422135
14 0.0002227259 0.0009473636 1.0007 1 0.0009473636 0 0.3288124 0 0 0.9864457 0 0.0007246377 0 0 0.8844536 0.1654134 0 0 0 0 0 0 0 1.325828
15 0.0004970668 0.001962268 1.005257 1 0.001962268 0 0.3258396 0 0 0.9822663 0 0.001465201 0 0 0.8813334 0.2284576 0 0 0 0 0 0 0 1.5
16 0.002259815 0.002984452 1.030518 1 0.002984452 0 0.3386197 0 0 0.9852297 0 0.0007246377 0 0 0.8889067 0.1973326 0 0 0 0 0 0 0 1.235984
17 0.002408667 0.003133304 1.060058 1 0.003133304 0 0.329964 0 0 0.9829817 0 0.0007246377 0 0 0.8743563 0.2104182 0 0 0 0 0 0 0 1.5
18 0.002935005 0.002935005 1.059173 1 0.002935005 0 0.3366041 0 0 0.9827287 0 0 0 0 0.8854498 0.151868 -0.1666667 0 0 0 1 0 0 1.5
19 0.001836948 0.001836948 0.9981267 1 0.001836948 0 0.355012 0 0 0.9856801 0 0 0 0 0.8823764 0.2326225 0 0 0 0 0 0 0 1.5
20 0.002191411 0.002916049 1.044749 1 0.002916049 0 0.3381607 0 0 0.9794356 0 0.0007246377 0 0 0.876487 0.2046429 0 0 0 0 0 0 0 1.5
21 0.003028985 0.003753622 1.065543 1 0.003753622 0 0.3491669 0 0 0.9897137 0 0.0007246377 0 0 0.8689288 0.1907908 0 0 0 0 0 0 0 1.36666
22 0.001466069 0.002190706 1.017864 1 0.002190706 0 0.3347101 0 0 0.9818284 0 0.0007246377 0 0 0.8841507 0.1958275 0 0 0 0 0 0 0 1.5
23 0.00307742 0.004542799 1.082923 1 0.004542799 0 0.3428274 0 0 0.9826918 0 0.001465378 0 0 0.8692984 0.2244527 0 0 0 0 0 0 0 1.5
24 0.001800149 0.003226541 1.058455 1 0.003226541 0 0.336683 0 0 0.9929817 0 0.001426392 0 0 0.8692055 0.1750653 0 0 0 0 0 0 0 1.5
25 0.003269719 0.003994357 1.067134 1 0.003994357 0 0.3583935 0 0 0.9819618 0 0.0007246377 0 0 0.881058 0.2126781 0 0 0 0 0 0 0 1.5
26 0.003448277 0.004172915 1.085293 1 0.004172915 0 0.3041799 0 0 0.9863693 0 0.0007246377 0 0 0.8818621 0.2268726 0 0 0 0 0 0 0 1.5
27 0.001515802 0.002248402 1.060212 1 0.002248402 0 0.3320534 0 0 0.9863693 0 0.0007326007 0 0 0.8883298 0.178894 0 0 0 0 0 0 0 1.5
28 0.004320686 0.005045324 1.087616 1 0.005045324 0 0.3195597 0 0 0.9929078 0 0.0007246377 0 0 0.8812757 0.234629 0 0 0 0 0 0 0 1.5
29 0.001927895 0.001927895 0.9902057 1 0.001927895 0 0.3364547 0 0 0.9891938 0 0 0 0 0.8816852 0.2432631 0 0 0 0 0 0 0 1.5
30 0.004126504 0.004126504 1.06407 1 0.004126504 0 0.3669666 0 0 0.9791489 0 0 0 0 0.8782392 0.1696376 0 0 0 0 0 0 0 1.5
31 0.002922294 0.003646931 1.080733 1 0.003646931 0 0.3035499 0 0 0.9794356 0 0.0007246377 0 0 0.8833627 0.2195192 -0.08333333 0 0 0 1 0 0 1.5
32 0.004646956 0.006112157 1.084417 1 0.006112157 0 0.3358213 0 0 0.9794882 0 0.001465201 0 0 0.8744229 0.1783268 0 0 0 0 0 0 0 1.5
33 0.004392769 0.005109615 1.103112 1 0.005109615 0 0.3369871 0 0 0.9895803 0 0.0007168459 0 0 0.8755121 0.2228834 0 0 0 0 0 0 0 1.5
34 0.003772837 0.005222112 1.070266 1 0.005222112 0 0.3247765 0 0 0.9863618 0 0.001449275 0 0 0.8793516 0.1597164 0 0 0 0 0 0 0 1.5
35 0.002368733 0.002368733 0.9904401 1 0.002368733 0 0.3364041 0 0 0.9895803 0 0 0 0 0.8786231 0.2402053 0 0 0 0 0 0 0 1.5
36 0.002181183 0.004363407 1.086241 1 0.004363407 0 0.313924 0 0 0.982251 0 0.002182224 0 0 0.887152 0.2274841 0 0 0 0 0 0 0 1.5
37 0.003728139 0.003728139 1.099719 1 0.003728139 0 0.325043 0 0 0.9830385 0 0 0 0 0.8809999 0.181101 -0.3333333 0 0 0 2 0 0 1.5
38 0.007602199 0.009075901 1.133987 1 0.009075901 0 0.3264766 0 0 0.98601 0 0.001473701 0 0 0.877899 0.2105621 0 0 0 0 0 0 0 1.5
39 0.005239198 0.005963836 1.117478 1 0.005963836 0 0.3247482 0 0 0.9895095 0 0.0007246377 0 0 0.8885483 0.1945323 0 0 0 0 0 0 0 1.5
40 0.0037024 0.00441162 1.037745 1 0.00441162 0 0.3244809 0 0 0.9863859 0 0.0007092199 0 0 0.8800797 0.1180253 -0.1666667 0 0 0 1 0 0 1.5
41 0.01348891 0.0141762 1.173055 1 0.0141762 0 0.3189642 0 0 0.9864298 0 0.0006872852 0 0 0.8814206 0.1297404 -0.1666667 0 0 0 1 0 0 1.5
42 0.006988222 0.00771286 1.10882 1 0.00771286 0 0.3158256 0 0 0.9894356 0 0.0007246377 0 0 0.8855763 0.2335238 0 0 0 0 0 0 0 1.5
43 0.00324357 0.00324357 1.023152 1 0.00324357 0 0.327359 0 0 0.9895745 0 0 0 0 0.881959 0.1880577 -0.1666667 0 0 0 1 0 0 1.5
44 0.003434823 0.004900201 1.097038 1 0.004900201 0 0.3153403 0 0 0.9928307 0 0.001465378 0 0 0.8854509 0.1882499 0 0 0 0 0 0 0 1.5
45 0.0009995652 0.001724203 1.007742 1 0.001724203 0 0.3275523 0 0 0.982414 0 0.0007246377 0 0 0.8816729 0.2536376 0 0 0 0 0 0 0 1.5
46 0.005968927 0.005968927 1.122459 1 0.005968927 0 0.313267 0 0 0.9861022 0 0 0 0 0.8876816 0.1781955 -0.1666667 0 0 0 1 0 0 1.5
47 0.004928352 0.004928352 1.102135 1 0.004928352 0 0.3200653 0 0 0.9853686 0 0 0 0 0.8864213 0.1516934 -0.1666667 0 0 0 1 0 0 1.5
48 0.01149011 0.01149011 1.165335 1 0.01149011 0 0.35067 0 0 0.9824823 0 0 0 0 0.8767969 0.1922025 -0.25 0 0 0 2 0 0 1.5
49 0.01198303 0.01198303 1.161644 1 0.01198303 0 0.3209068 0 0 0.9862411 0 0 0 0 0.8878229 0.1605435 -0.25 0 0 0 2 0 0 1.5
50 0.00617145 0.006896088 1.10993 1 0.006896088 0 0.3122047 0 0 0.9893617 0 0.0007246377 0 0 0.885021 0.232572 0 0 0 0 0 0 0 1.5
51 0.005780498 0.006505136 1.105284 1 0.006505136 0 0.3174629 0 0 0.9894356 0 0.0007246377 0 0 0.8858317 0.2320309 0 0 0 0 0 0 0 1.5
52 0.006888186 0.006888186 1.122559 1 0.006888186 0 0.3297366 0 0 0.9818964 0 0 0 0 0.8856508 0.1745415 -0.1666667 0 0 0 1 0 0 1.5
53 0.01105189 0.01105189 1.156563 1 0.01105189 0 0.3253101 0 0 0.9862411 0 0 0 0 0.8851468 0.1606125 -0.25 0 0 0 2 0 0 1.5
54 0.008059608 0.008784246 1.113555 1 0.008784246 0 0.3493088 0 0 0.9819618 0 0.0007246377 0 0 0.8743028 0.2118619 0 0 0 0 0 0 0 1.5
55 0.007953509 0.007953509 1.130544 1 0.007953509 0 0.3224713 0 0 0.9858708 0 0 0 0 0.8897216 0.1848783 -0.1666667 0 0 0 1 0 0 1.5
56 0.00745151 0.008176148 1.138806 1 0.008176148 0 0.3133908 0 0 0.9893617 0 0.0007246377 0 0 0.8837036 0.2326707 0 0 0 0 0 0 0 1.5
57 0.006958007 0.007682644 1.118642 1 0.007682644 0 0.3323912 0 0 0.9894356 0 0.0007246377 0 0 0.8723063 0.2162603 0 0 0 0 0 0 0 1.5
58 0.00682621 0.007550848 1.107595 1 0.007550848 0 0.3332357 0 0 0.9929078 0 0.0007246377 0 0 0.8808121 0.2313545 0 0 0 0 0 0 0 1.5
59 0.006519291 0.006519291 1.129492 1 0.006519291 0 0.3460117 0 0 0.9828996 0 0 0 0 0.8835697 0.2117255 -0.1666667 0 0 0 1 0 0 1.5
60 0.005346576 0.006071214 1.100603 1 0.006071214 0 0.3180458 0 0 0.9894356 0 0.0007246377 0 0 0.8855677 0.2319347 0 0 0 0 0 0 0 1.5
61 0.006447767 0.006447767 1.104235 1 0.006447767 0 0.3369809 0 0 0.9833166 0 0 0 0 0.8789932 0.1736262 -0.08333333 0 0 0 1 0 0 1.5
62 0.01459656 0.01459656 1.177559 1 0.01459656 0 0.3199869 0 0 0.9827689 0 0 0 0 0.8859388 0.1813911 -0.25 0 0 0 2 0 0 1.5
63 0.01129469 0.01198197 1.165805 1 0.01198197 0 0.3281012 0 0 0.9864298 0 0.0006872852 0 0 0.8731566 0.1177689 -0.1666667 0 0 0 1 0 0 1.5
64 0.008913592 0.008913592 1.136918 1 0.008913592 0 0.3559803 0 0 0.9823281 0 0 0 0 0.8844486 0.1903813 -0.08333333 0 0 0 1 0 0 1.5
65 0.01368984 0.01368984 1.158024 1 0.01368984 0 0.3218903 0 0 0.9827689 0 0 0 0 0.8864272 0.182222 -0.25 0 0 0 2 0 0 1.5
66 0.01147831 0.01147831 1.161808 1 0.01147831 0 0.314307 0 0 0.9827689 0 0 0 0 0.8878073 0.1825007 -0.25 0 0 0 2 0 0 1.5
67 0.0127549 0.0127549 1.171434 1 0.0127549 0 0.3329565 0 0 0.9862411 0 0 0 0 0.8768789 0.1608942 -0.25 0 0 0 2 0 0 1.5
68 0.01732475 0.01804939 1.184646 1 0.01804939 0 0.3241982 0 0 0.9861022 0 0.0007246377 0 0 0.8846026 0.2351777 -0.08333333 0 0 0 1 0 0 1.5
69 0.01313165 0.01381893 1.157837 1 0.01381893 0 0.3181922 0 0 0.9829576 0 0.0006872852 0 0 0.8833842 0.1397664 -0.1666667 0 0 0 1 0 0 1.5
70 0.008654626 0.008654626 1.135211 1 0.008654626 0 0.3109945 0 0 0.9829576 0 0 0 0 0.8837847 0.1390342 -0.1666667 0 0 0 1 0 0 1.5
71 0.01152116 0.01152116 1.14643 1 0.01152116 0 0.3199869 0 0 0.9827689 0 0 0 0 0.8859388 0.1813911 -0.25 0 0 0 2 0 0 1.5
72 0.01258996 0.01258996 1.151597 1 0.01258996 0 0.3185467 0 0 0.9827689 0 0 0 0 0.8861373 0.1940721 -0.25 0 0 0 2 0 0 1.5
73 0.01222547 0.01222547 1.155164 1 0.01222547 0 0.3209068 0 0 0.9862411 0 0 0 0 0.8878229 0.1605435 -0.25 0 0 0 2 0 0 1.5
74 0.007774426 0.007774426 1.128908 1 0.007774426 0 0.3332784 0 0 0.9862411 0 0 0 0 0.8787625 0.160959 -0.25 0 0 0 2 0 0 1.5
75 0.01279828 0.01348557 1.172494 1 0.01348557 0 0.3236138 0 0 0.9864298 0 0.0006872852 0 0 0.8810837 0.1182387 -0.1666667 0 0 0 1 0 0 1.5
76 0.009843573 0.01053086 1.144031 1 0.01053086 0 0.3181922 0 0 0.9829576 0 0.0006872852 0 0 0.8833842 0.1397664 -0.1666667 0 0 0 1 0 0 1.5
77 0.01004726 0.01004726 1.15625 1 0.01004726 0 0.3430326 0 0 0.9818225 0 0 0 0 0.8780403 0.1709003 -0.1666667 0 0 0 1 0 0 1.5
78 0.008113067 0.008113067 1.132929 1 0.008113067 0 0.3371995 0 0 0.9862411 0 0 0 0 0.8755625 0.1770134 -0.25 0 0 0 2 0 0 1.5
79 0.008220068 0.008907354 1.130364 1 0.008907354 0 0.3179549 0 0 0.9864298 0 0.0006872852 0 0 0.8845891 0.1182491 -0.1666667 0 0 0 1 0 0 1.5
80 0.01318497 0.01318497 1.162146 1 0.01318497 0 0.3131325 0 0 0.9827689 0 0 0 0 0.8877282 0.1825007 -0.25 0 0 0 2 0 0 1.5
81 0.01536478 0.01536478 1.182583 1 0.01536478 0 0.3160626 0 0 0.9827689 0 0 0 0 0.884448 0.1941532 -0.25 0 0 0 2 0 0 1.5
82 0.01567306 0.01567306 1.186051 1 0.01567306 0 0.3213034 0 0 0.9827689 0 0 0 0 0.8852429 0.1824562 -0.25 0 0 0 2 0 0 1.5
83 0.01561533 0.01561533 1.180684 1 0.01561533 0 0.3215217 0 0 0.9862411 0 0 0 0 0.8828363 0.1812187 -0.25 0 0 0 2 0 0 1.5
84 0.01236713 0.01236713 1.144898 1 0.01236713 0 0.3234564 0 0 0.9862411 0 0 0 0 0.8862882 0.1604447 -0.25 0 0 0 2 0 0 1.5
85 0.01206281 0.01275725 1.156763 1 0.01275725 0 0.3153871 0 0 0.9828971 0 0.0006944444 0 0 0.8808837 0.1398451 -0.1666667 0 0 0 1 0 0 1.5
86 0.0146633 0.0146633 1.172736 1 0.0146633 0 0.3206988 0 0 0.9827689 0 0 0 0 0.885698 0.1815709 -0.25 0 0 0 2 0 0 1.5
87 0.01257386 0.01257386 1.143785 1 0.01257386 0 0.315273 0 0 0.9862411 0 0 0 0 0.8867736 0.1610258 -0.25 0 0 0 2 0 0 1.5
88 0.008829423 0.008829423 1.10944 1 0.008829423 0 0.3544865 0 0 0.9864298 0 0 0 0 0.8788893 0.174305 0 0 0 0 0 0 0 1.5
89 0.01543219 0.01615683 1.178649 1 0.01615683 0 0.3261015 0 0 0.9861022 0 0.0007246377 0 0 0.8850911 0.2360086 -0.08333333 0 0 0 1 0 0 1.5
90 0.01164134 0.01164134 1.146959 1 0.01164134 0 0.3169316 0 0 0.982695 0 0 0 0 0.8818193 0.1818843 -0.25 0 0 0 2 0 0 1.5
91 0.0194604 0.0194604 1.183287 1 0.0194604 0 0.3386507 0 0 0.9827689 0 0 0 0 0.8883561 0.1820764 -0.25 0 0 0 2 0 0 1.5
92 0.0106689 0.0106689 1.137088 1 0.0106689 0 0.3218903 0 0 0.9827689 0 0 0 0 0.8864272 0.182222 -0.25 0 0 0 2 0 0 1.5
93 0.01136507 0.01208191 1.146707 1 0.01208191 0 0.3299457 0 0 0.9827009 0 0.0007168459 0 0 0.8863994 0.2234437 -0.08333333 0 0 0 1 0 0 1.5
94 0.01267368 0.01267368 1.159029 1 0.01267368 0 0.3160626 0 0 0.9827689 0 0 0 0 0.884448 0.1941532 -0.25 0 0 0 2 0 0 1.5
95 0.009907087 0.009907087 1.148575 1 0.009907087 0 0.3188892 0 0 0.9827689 0 0 0 0 0.8818978 0.174235 -0.1666667 0 0 0 1 0 0 1.5
96 0.0161659 0.0161659 1.164853 1 0.0161659 0 0.3218903 0 0 0.9827689 0 0 0 0 0.8864272 0.182222 -0.25 0 0 0 2 0 0 1.5
97 0.01868563 0.01868563 1.18498 1 0.01868563 0 0.3406225 0 0 0.9793676 0 0 0 0 0.887755 0.1820009 -0.25 0 0 0 2 0 0 1.5
98 0.014915 0.014915 1.169382 1 0.014915 0 0.3218903 0 0 0.9827689 0 0 0 0 0.8864272 0.182222 -0.25 0 0 0 2 0 0 1.5
99 0.0195125 0.0195125 1.189654 1 0.0195125 0 0.3472264 0 0 0.9793676 0 0 0 0 0.8884763 0.1818211 -0.25 0 0 0 2 0 0 1.5
100 0.01538933 0.01538933 1.15725 1 0.01538933 0 0.3592964 0 0 0.983036 0 0 0 0 0.879254 0.1815065 -0.25 0 0 0 2 0 0 1.5
101 0.01620538 0.01620538 1.181233 1 0.01620538 0 0.3213673 0 0 0.9862411 0 0 0 0 0.887542 0.1804173 -0.25 0 0 0 2 0 0 1.5
102 0.01738997 0.01738997 1.172077 1 0.01738997 0 0.3199869 0 0 0.9827689 0 0 0 0 0.8859388 0.1813911 -0.25 0 0 0 2 0 0 1.5
103 0.01716493 0.01716493 1.193634 1 0.01716493 0 0.3133831 0 0 0.9827689 0 0 0 0 0.8852175 0.1815709 -0.25 0 0 0 2 0 0 1.5
104 0.01434064 0.01434064 1.162335 1 0.01434064 0 0.3211423 0 0 0.9827689 0 0 0 0 0.8865216 0.1812523 -0.25 0 0 0 2 0 0 1.5
105 0.01355573 0.01355573 1.157368 1 0.01355573 0 0.3218903 0 0 0.9827689 0 0 0 0 0.8864272 0.182222 -0.25 0 0 0 2 0 0 1.5
106 0.01867121 0.01867121 1.198611 1 0.01867121 0 0.3462093 0 0 0.9827689 0 0 0 0 0.8818945 0.1816679 -0.25 0 0 0 2 0 0 1.5
107 0.01942268 0.01942268 1.177718 1 0.01942268 0 0.3491297 0 0 0.9793676 0 0 0 0 0.8889648 0.182652 -0.25 0 0 0 2 0 0 1.5
108 0.01282974 0.01282974 1.16004 1 0.01282974 0 0.3193293 0 0 0.9825374 0 0 0 0 0.8810903 0.1808946 -0.25 0 0 0 2 0 0 1.5
109 0.0146345 0.0146345 1.173431 1 0.0146345 0 0.3269347 0 0 0.9795638 0 0 0 0 0.8854344 0.1819449 -0.25 0 0 0 2 0 0 1.5
110 0.02118359 0.02118359 1.203335 1 0.02118359 0 0.3289763 0 0 0.9794271 0 0 0 0 0.884643 0.1792875 -0.25 0 0 0 2 0 0 1.5
111 0.01580202 0.01580202 1.197307 1 0.01580202 0 0.3222697 0 0 0.9862411 0 0 0 0 0.8811142 0.1809596 -0.25 0 0 0 2 0 0 1.5
112 0.01978287 0.01978287 1.205735 1 0.01978287 0 0.3149532 0 0 0.9827689 0 0 0 0 0.8857842 0.1815709 -0.25 0 0 0 2 0 0 1.5
113 0.01925653 0.01925653 1.191399 1 0.01925653 0 0.3421927 0 0 0.9793676 0 0 0 0 0.8883217 0.1820009 -0.25 0 0 0 2 0 0 1.5
114 0.01682011 0.01682011 1.179439 1 0.01682011 0 0.3472264 0 0 0.9793676 0 0 0 0 0.8884763 0.1818211 -0.25 0 0 0 2 0 0 1.5
115 0.01735813 0.01735813 1.172401 1 0.01735813 0 0.3469019 0 0 0.9791361 0 0 0 0 0.8835496 0.1821556 -0.25 0 0 0 2 0 0 1.5
116 0.0181111 0.0181111 1.178019 1 0.0181111 0 0.3491297 0 0 0.9793676 0 0 0 0 0.8889648 0.182652 -0.25 0 0 0 2 0 0 1.5
117 0.01785363 0.01785363 1.192916 1 0.01785363 0 0.3306777 0 0 0.9862411 0 0 0 0 0.876808 0.1610632 -0.25 0 0 0 2 0 0 1.5
118 0.01745633 0.01745633 1.176693 1 0.01745633 0 0.3425259 0 0 0.9793676 0 0 0 0 0.8882435 0.1828319 -0.25 0 0 0 2 0 0 1.5
119 0.01694889 0.01694889 1.178338 1 0.01694889 0 0.3241477 0 0 0.9862411 0 0 0 0 0.882348 0.1607326 -0.25 0 0 0 2 0 0 1.5
120 0.01749013 0.01749013 1.188667 1 0.01749013 0 0.3444364 0 0 0.9793676 0 0 0 0 0.8856791 0.1820009 -0.25 0 0 0 2 0 0 1.5
121 0.0209994 0.0209994 1.20667 1 0.0209994 0 0.3285066 0 0 0.9794899 0 0 0 0 0.8849957 0.178973 -0.25 0 0 0 2 0 0 1.5
122 0.01861611 0.01861611 1.195538 1 0.01861611 0 0.3587493 0 0 0.983036 0 0 0 0 0.8761475 0.1705364 -0.1666667 0 0 0 1 0 0 1.5
123 0.01380928 0.01380928 1.177096 1 0.01380928 0 0.3162628 0 0 0.9827689 0 0 0 0 0.8873944 0.1814899 -0.25 0 0 0 2 0 0 1.5
124 0.0184234 0.0184234 1.179826 1 0.0184234 0 0.3340172 0 0 0.9795009 0 0 0 0 0.8840653 0.1828406 -0.25 0 0 0 2 0 0 1.5
125 0.01842209 0.01842209 1.185503 1 0.01842209 0 0.3272608 0 0 0.9827689 0 0 0 0 0.8869289 0.1821746 -0.25 0 0 0 2 0 0 1.5
126 0.01644717 0.01644717 1.178238 1 0.01644717 0 0.3272608 0 0 0.9827689 0 0 0 0 0.8869289 0.1821746 -0.25 0 0 0 2 0 0 1.5
127 0.01948059 0.01948059 1.194221 1 0.01948059 0 0.3387882 0 0 0.983036 0 0 0 0 0.8789625 0.1612902 -0.25 0 0 0 2 0 0 1.5
128 0.01552757 0.01552757 1.175354 1 0.01552757 0 0.3291568 0 0 0.9862411 0 0 0 0 0.8796903 0.1999186 -0.25 0 0 0 2 0 0 1.5
129 0.01899268 0.01899268 1.205594 1 0.01899268 0 0.3475171 0 0 0.9829732 0 0 0 0 0.878417 0.1615455 -0.25 0 0 0 2 0 0 1.5
130 0.01933917 0.01933917 1.184926 1 0.01933917 0 0.3374139 0 0 0.9862411 0 0 0 0 0.8867854 0.1615296 -0.25 0 0 0 2 0 0 1.5
131 0.01751109 0.01751109 1.204458 1 0.01751109 0 0.3282489 0 0 0.9829078 0 0 0 0 0.8858743 0.1614868 -0.25 0 0 0 2 0 0 1.5
132 0.02098297 0.02098297 1.211767 1 0.02098297 0 0.3470053 0 0 0.9827689 0 0 0 0 0.8877733 0.1820996 -0.25 0 0 0 2 0 0 1.5
133 0.02232912 0.02232912 1.189984 1 0.02232912 0 0.3585812 0 0 0.9828398 0 0 0 0 0.8874647 0.2011539 -0.25 0 0 0 2 0 0 1.5
134 0.0248537 0.0248537 1.200743 1 0.0248537 0 0.3717797 0 0 0.9754324 0 0 0 0 0.8811278 0.17785 -0.25 0 0 0 2 0 0 1.5
135 0.02175482 0.02175482 1.208622 1 0.02175482 0 0.3372192 0 0 0.9862411 0 0 0 0 0.8828801 0.161124 -0.25 0 0 0 2 0 0 1.5
136 0.01682953 0.01682953 1.190666 1 0.01682953 0 0.32133 0 0 0.9862411 0 0 0 0 0.8834284 0.153591 -0.1666667 0 0 0 1 0 0 1.5
137 0.01934067 0.01934067 1.200867 1 0.01934067 0 0.3351921 0 0 0.9829732 0 0 0 0 0.8820213 0.1616855 -0.25 0 0 0 2 0 0 1.5
138 0.02027944 0.02027944 1.19362 1 0.02027944 0 0.3406225 0 0 0.9793676 0 0 0 0 0.887755 0.1820009 -0.25 0 0 0 2 0 0 1.5
139 0.01633337 0.01633337 1.184522 1 0.01633337 0 0.3238779 0 0 0.9827689 0 0 0 0 0.8863873 0.1821283 -0.25 0 0 0 2 0 0 1.5
140 0.02024278 0.02024278 1.203177 1 0.02024278 0 0.3313191 0 0 0.9795009 0 0 0 0 0.8810243 0.1827285 -0.25 0 0 0 2 0 0 1.5
141 0.019793 0.019793 1.201382 1 0.019793 0 0.3468245 0 0 0.9791361 0 0 0 0 0.8872266 0.1811534 -0.25 0 0 0 2 0 0 1.5
142 0.02091163 0.02091163 1.198846 1 0.02091163 0 0.3370905 0 0 0.9827689 0 0 0 0 0.8892566 0.1830872 -0.25 0 0 0 2 0 0 1.5
143 0.01676242 0.01676242 1.177249 1 0.01676242 0 0.3149532 0 0 0.9827689 0 0 0 0 0.8857842 0.1815709 -0.25 0 0 0 2 0 0 1.5
144 0.02413909 0.02413909 1.227459 1 0.02413909 0 0.356109 0 0 0.9791548 0 0 0 0 0.8869229 0.1809732 -0.1666667 0 0 0 1 0 0 1.5
145 0.01646455 0.01646455 1.188168 1 0.01646455 0 0.323486 0 0 0.9862411 0 0 0 0 0.8846705 0.1606717 -0.25 0 0 0 2 0 0 1.5
146 0.02497226 0.02497226 1.196586 1 0.02497226 0 0.3362324 0 0 0.9829732 0 0 0 0 0.8840248 0.1614179 -0.25 0 0 0 2 0 0 1.5
147 0.02266809 0.02266809 1.195762 1 0.02266809 0 0.3356116 0 0 0.9828398 0 0 0 0 0.8890606 0.1610176 -0.25 0 0 0 2 0 0 1.5
148 0.01894447 0.01894447 1.205086 1 0.01894447 0 0.3425609 0 0 0.9792937 0 0 0 0 0.8849371 0.1790322 -0.25 0 0 0 2 0 0 1.5
149 0.01991866 0.01991866 1.194127 1 0.01991866 0 0.3650459 0 0 0.9758953 0 0 0 0 0.8785105 0.1774291 -0.25 0 0 0 2 0 0 1.5
150 0.01909528 0.01909528 1.185895 1 0.01909528 0 0.3425259 0 0 0.9793676 0 0 0 0 0.8882435 0.1828319 -0.25 0 0 0 2 0 0 1.5
151 0.02188714 0.02188714 1.193161 1 0.02188714 0 0.3443786 0 0 0.9862411 0 0 0 0 0.884041 0.1650715 -0.25 0 0 0 2 0 0 1.5
152 0.0210229 0.0210229 1.205706 1 0.0210229 0 0.3281211 0 0 0.9827689 0 0 0 0 0.8816352 0.1833766 -0.25 0 0 0 2 0 0 1.5
153 0.02125412 0.02125412 1.216747 1 0.02125412 0 0.344131 0 0 0.9792937 0 0 0 0 0.8855038 0.1790322 -0.25 0 0 0 2 0 0 1.5
154 0.01341114 0.01341114 1.159913 1 0.01341114 0 0.3229911 0 0 0.9864298 0 0 0 0 0.8812853 0.1178369 -0.1666667 0 0 0 1 0 0 1.5
155 0.02254 0.02254 1.201699 1 0.02254 0 0.3425259 0 0 0.9793676 0 0 0 0 0.8882435 0.1828319 -0.25 0 0 0 2 0 0 1.5
156 0.02041396 0.02041396 1.182865 1 0.02041396 0 0.3426003 0 0 0.9827689 0 0 0 0 0.8845405 0.1863775 -0.25 0 0 0 2 0 0 1.5
157 0.02215469 0.02215469 1.219194 1 0.02215469 0 0.3406575 0 0 0.9792937 0 0 0 0 0.8844486 0.1782012 -0.25 0 0 0 2 0 0 1.5
158 0.01857102 0.01857102 1.192632 1 0.01857102 0 0.3254755 0 0 0.9862411 0 0 0 0 0.8844448 0.1605549 -0.25 0 0 0 2 0 0 1.5
159 0.0176188 0.0176188 1.190625 1 0.0176188 0 0.3277125 0 0 0.982695 0 0 0 0 0.8826537 0.1786509 -0.25 0 0 0 2 0 0 1.5
160 0.02285527 0.02285527 1.226498 1 0.02285527 0 0.3526949 0 0 0.9827689 0 0 0 0 0.885517 0.1605183 -0.25 0 0 0 2 0 0 1.5
161 0.02307005 0.02307005 1.210095 1 0.02307005 0 0.3422276 0 0 0.9792937 0 0 0 0 0.8850153 0.1782012 -0.25 0 0 0 2 0 0 1.5
162 0.01905115 0.01905115 1.193028 1 0.01905115 0 0.3446982 0 0 0.9827689 0 0 0 0 0.8788789 0.1827928 -0.4166667 0 0 0 3 0 0 1.5
163 0.02454432 0.02454432 1.201793 1 0.02454432 0 0.3406225 0 0 0.9793676 0 0 0 0 0.887755 0.1820009 -0.25 0 0 0 2 0 0 1.5
164 0.02343229 0.02343229 1.201834 1 0.02343229 0 0.353882 0 0 0.9828398 0 0 0 0 0.8870431 0.1612254 -0.25 0 0 0 2 0 0 1.5
165 0.02014991 0.02014991 1.196997 1 0.02014991 0 0.3481459 0 0 0.9828398 0 0 0 0 0.8843042 0.1604592 -0.25 0 0 0 2 0 0 1.5
166 0.02324749 0.02324749 1.185227 1 0.02324749 0 0.347442 0 0 0.9792937 0 0 0 0 0.8832992 0.1782244 -0.25 0 0 0 2 0 0 1.5
167 0.02274993 0.02274993 1.196961 1 0.02274993 0 0.3425259 0 0 0.9793676 0 0 0 0 0.8882435 0.1828319 -0.25 0 0 0 2 0 0 1.5
168 0.02340657 0.02340657 1.207895 1 0.02340657 0 0.3523119 0 0 0.9828398 0 0 0 0 0.8864765 0.1612254 -0.25 0 0 0 2 0 0 1.5
169 0.02510907 0.02510907 1.205477 1 0.02510907 0 0.344096 0 0 0.9793676 0 0 0 0 0.8888102 0.1828319 -0.25 0 0 0 2 0 0 1.5
170 0.02400973 0.02400973 1.19695 1 0.02400973 0 0.3421927 0 0 0.9793676 0 0 0 0 0.8883217 0.1820009 -0.25 0 0 0 2 0 0 1.5
171 0.0242509 0.0242509 1.220368 1 0.0242509 0 0.3490095 0 0 0.9828398 0 0 0 0 0.8857503 0.1612254 -0.25 0 0 0 2 0 0 1.5
172 0.02001737 0.02001737 1.196044 1 0.02001737 0 0.3331547 0 0 0.9827689 0 0 0 0 0.8817898 0.1831967 -0.25 0 0 0 2 0 0 1.5
173 0.02558481 0.02558481 1.212721 1 0.02558481 0 0.3489194 0 0 0.9828398 0 0 0 0 0.8845802 0.1814833 -0.25 0 0 0 2 0 0 1.5
174 0.02218736 0.02218736 1.209311 1 0.02218736 0 0.3272197 0 0 0.982695 0 0 0 0 0.8828976 0.17782 -0.25 0 0 0 2 0 0 1.5
175 0.02734288 0.02805972 1.214269 1 0.02805972 0 0.3512963 0 0 0.9828398 0 0.0007168459 0 0 0.886317 0.1821556 -0.25 0 0 0 2 0 0 1.5
176 0.02685125 0.02685125 1.214595 1 0.02685125 0 0.3523119 0 0 0.9828398 0 0 0 0 0.8864765 0.1612254 -0.25 0 0 0 2 0 0 1.5
177 0.02416772 0.02416772 1.200864 1 0.02416772 0 0.3606333 0 0 0.9827689 0 0 0 0 0.8898204 0.2094676 -0.25 0 0 0 2 0 0 1.5
178 0.0228664 0.0228664 1.166172 1 0.0228664 0 0.3488776 0 0 0.9760371 0 0 0 0 0.8828919 0.1943442 -0.25 0 0 0 2 0 0 1.5
179 0.02206167 0.02206167 1.239777 1 0.02206167 0 0.3503891 0 0 0.9793676 0 0 0 0 0.8885723 0.1838094 -0.25 0 0 0 2 0 0 1.5
180 0.02593229 0.02593229 1.205068 1 0.02593229 0 0.3491297 0 0 0.9793676 0 0 0 0 0.8889648 0.182652 -0.25 0 0 0 2 0 0 1.5
181 0.02589985 0.02589985 1.204698 1 0.02589985 0 0.347252 0 0 0.9828398 0 0 0 0 0.886153 0.1602707 -0.25 0 0 0 2 0 0 1.5
182 0.02588788 0.0265971 1.201085 1 0.0265971 0 0.3571412 0 0 0.9760342 0 0.0007092199 0 0 0.8871244 0.2118218 -0.25 0 0 0 2 0 0 1.5
183 0.0216077 0.0216077 1.200522 1 0.0216077 0 0.3202232 0 0 0.9828398 0 0 0 0 0.8893391 0.1824204 -0.25 0 0 0 2 0 0 1.5
184 0.01685013 0.01685013 1.171263 1 0.01685013 0 0.3220243 0 0 0.9827689 0 0 0 0 0.8871507 0.1815235 -0.25 0 0 0 2 0 0 1.5
185 0.02349414 0.02349414 1.213459 1 0.02349414 0 0.3734509 0 0 0.9757476 0 0 0 0 0.8803068 0.1774291 -0.25 0 0 0 2 0 0 1.5
186 0.02028928 0.0209985 1.211036 1 0.0209985 0 0.3338097 0 0 0.9793676 0 0.0007092199 0 0 0.8851216 0.1414641 -0.1666667 0 0 0 1 0 0 1.5
187 0.02532458 0.02532458 1.187623 1 0.02532458 0 0.3491297 0 0 0.9793676 0 0 0 0 0.8889648 0.182652 -0.25 0 0 0 2 0 0 1.5
188 0.02615711 0.02615711 1.215346 1 0.02615711 0 0.3656997 0 0 0.9757476 0 0 0 0 0.8788287 0.1776347 -0.08333333 0 0 1 2 0 0 1.5
189 0.02484395 0.02484395 1.217836 1 0.02484395 0 0.3811982 0 0 0.9792256 0 0 0 0 0.8765212 0.1758447 -0.1666667 0 0 0 1 0 0 1.5
190 0.02304716 0.02304716 1.200635 1 0.02304716 0 0.3331898 0 0 0.9792937 0 0 0 0 0.8884035 0.1797264 -0.25 0 0 0 2 0 0 1.5
191 0.02390666 0.02390666 1.195522 1 0.02390666 0 0.3403466 0 0 0.9792937 0 0 0 0 0.8827566 0.1782012 -0.25 0 0 0 2 0 0 1.5
192 0.03011336 0.03011336 1.228325 1 0.03011336 0 0.3425609 0 0 0.9792937 0 0 0 0 0.8849371 0.1790322 -0.25 0 0 0 2 0 0 1.5
193 0.02528047 0.02600511 1.196605 1 0.02600511 0 0.3646775 0 0 0.9792995 0 0.0007246377 0 0 0.8845685 0.2402774 -0.08333333 0 0 0 1 0 0 1.5
194 0.02885115 0.02885115 1.199483 1 0.02885115 0 0.3765541 0 0 0.9792995 0 0 0 0 0.8881182 0.1747885 -0.1666667 0 0 0 1 0 0 1.5
195 0.02284719 0.02359625 1.209823 1 0.02359625 0 0.3447955 0 0 0.982627 0 0.0007490637 0 0 0.8864366 0.1675683 -0.1666667 0 0 0 1 0 0 1.5
196 0.02371749 0.02444213 1.19954 1 0.02444213 0 0.3761913 0 0 0.9863693 0 0.0007246377 0 0 0.8765033 0.2578259 -0.08333333 0 0 0 1 0 0 1.5
197 0.0234883 0.02421293 1.182309 1 0.02421293 0 0.3742148 0 0 0.9861022 0 0.0007246377 0 0 0.8872504 0.2671522 -0.08333333 0 0 0 1 0 0 1.5
198 0.02473676 0.02473676 1.185787 1 0.02473676 0 0.3514161 0 0 0.9792967 0 0 0 0 0.8884938 0.1827758 -0.25 0 0 0 2 0 0 1.5
199 0.02483138 0.02483138 1.179316 1 0.02483138 0 0.349846 0 0 0.9792967 0 0 0 0 0.8879271 0.1827758 -0.25 0 0 0 2 0 0 1.5
200 0.02598159 0.02598159 1.195038 1 0.02598159 0 0.3484988 0 0 0.9793676 0 0 0 0 0.885528 0.1841772 -0.25 0 0 0 2 0 0 1.5
201 0.02742318 0.02742318 1.189273 1 0.02742318 0 0.3491297 0 0 0.9793676 0 0 0 0 0.8889648 0.182652 -0.25 0 0 0 2 0 0 1.5
202 0.02728598 0.02728598 1.216085 1 0.02728598 0 0.3342523 0 0 0.9794899 0 0 0 0 0.8849517 0.1790932 -0.25 0 0 0 2 0 0 1.5
203 0.02696246 0.02696246 1.208312 1 0.02696246 0 0.345734 0 0 0.9795638 0 0 0 0 0.8819375 0.1841772 -0.25 0 0 0 2 0 0 1.5
204 0.02994076 0.02994076 1.230142 1 0.02994076 0 0.3523104 0 0 0.9828398 0 0 0 0 0.8879002 0.1609849 -0.25 0 0 0 2 0 0 1.5
205 0.02893279 0.02893279 1.22653 1 0.02893279 0 0.3701104 0 0 0.9796346 0 0 0 0 0.8842647 0.2049851 -0.25 0 0 0 2 0 0 1.5
206 0.0227253 0.0227253 1.18113 1 0.0227253 0 0.347778 0 0 0.9828398 0 0 0 0 0.8865528 0.161497 -0.25 0 0 0 2 0 0 1.5
207 0.02478627 0.02478627 1.202419 1 0.02478627 0 0.3514161 0 0 0.9792967 0 0 0 0 0.8884938 0.1827758 -0.25 0 0 0 2 0 0 1.5
208 0.0238398 0.0238398 1.198479 1 0.0238398 0 0.344131 0 0 0.9792937 0 0 0 0 0.8855038 0.1790322 -0.25 0 0 0 2 0 0 1.5
209 0.03015936 0.03015936 1.220905 1 0.03015936 0 0.3569967 0 0 0.9828398 0 0 0 0 0.8870431 0.1606713 -0.25 0 0 0 2 0 0 1.5
210 0.03084027 0.03084027 1.24121 1 0.03084027 0 0.3590714 0 0 0.9730359 0 0 0 0 0.882594 0.1781468 -0.25 0 0 0 2 0 0 1.5
211 0.0254902 0.0290363 1.230674 1 0.0290363 0 0.3545985 0 0.003546099 0.9724176 0 0 0 0 0.8871668 0.1604242 -0.1666667 0 0 0 1 0 0 1.5
212 0.02458825 0.02458825 1.208558 1 0.02458825 0 0.3518333 0 0 0.9828398 0 0 0 0 0.8871945 0.1609849 -0.25 0 0 0 2 0 0 1.5
213 0.02702401 0.02702401 1.250311 1 0.02702401 0 0.3569642 0 0 0.9828398 0 0 0 0 0.8890055 0.2090519 -0.25 0 0 0 2 0 0 1.5
214 0.02338274 0.02484794 1.20614 1 0.02484794 0 0.3787978 0 0 0.9827662 0 0.001465201 0 0 0.8859783 0.1856629 0 0 0 0 0 0 0 1.5
215 0.0263822 0.02709904 1.206997 1 0.02709904 0 0.3671061 0 0 0.9794384 0 0.0007168459 0 0 0.8879996 0.2272226 -0.25 0 0 0 2 0 0 1.5
216 0.03092067 0.03092067 1.219071 1 0.03092067 0 0.3523119 0 0 0.9828398 0 0 0 0 0.8864765 0.1612254 -0.25 0 0 0 2 0 0 1.5
217 0.02618811 0.02618811 1.205206 1 0.02618811 0 0.3292068 0 0 0.9794899 0 0 0 0 0.8803802 0.1795905 -0.25 0 0 0 2 0 0 1.5
218 0.02914299 0.02914299 1.200267 1 0.02914299 0 0.3545312 0 0 0.9829051 0 0 0 0 0.8917471 0.1814755 -0.1666667 0 0 0 1 0 0 1.5
219 0.02944424 0.02944424 1.238363 1 0.02944424 0 0.34225 0 0 0.9792937 0 0 0 0 0.8832451 0.1790322 -0.25 0 0 0 2 0 0 1.5
220 0.02503279 0.02503279 1.201817 1 0.02503279 0 0.3490095 0 0 0.9828398 0 0 0 0 0.8857503 0.1612254 -0.25 0 0 0 2 0 0 1.5
221 0.01965072 0.01965072 1.196219 1 0.01965072 0 0.3442531 0 0 0.9792937 0 0 0 0 0.8836933 0.1716962 -0.1666667 0 0 0 1 0 0 1.5
222 0.02953362 0.02953362 1.233924 1 0.02953362 0 0.3466702 0 0 0.9792937 0 0 0 0 0.8852574 0.1791033 -0.25 0 0 0 2 0 0 1.5
223 0.02210511 0.023494 1.209667 1 0.023494 0 0.3549427 0 0 0.9795663 0 0.001388889 0 0 0.8860496 0.1274259 -0.1666667 0 0 0 1 0 0 1.5
224 0.02538275 0.02611535 1.200743 1 0.02611535 0 0.368142 0 0 0.9861731 0 0.0007326007 0 0 0.8828156 0.1934377 -0.08333333 0 0 0 1 0 0 1.5
225 0.02476267 0.02622787 1.216324 1 0.02622787 0 0.3754811 0 0 0.9861731 0 0.001465201 0 0 0.8853795 0.2358089 -0.08333333 0 0 0 1 0 0 1.5
226 0.0229213 0.0243865 1.185965 1 0.0243865 0 0.3662614 0 0 0.9861731 0 0.001465201 0 0 0.8827256 0.2396877 -0.08333333 0 0 0 1 0 0 1.5
227 0.03473099 0.03473099 1.239272 1 0.03473099 0 0.3656163 0 0 0.9795064 0 0 0 0 0.8874081 0.2137843 -0.25 0 0 0 2 0 0 1.5
228 0.03005592 0.03005592 1.238916 1 0.03005592 0 0.3480249 0 0 0.9793676 0 0 0 0 0.886181 0.1955608 -0.25 0 0 0 2 0 0 1.5
229 0.02938292 0.02938292 1.221728 1 0.02938292 0 0.3528201 0 0 0.9827689 0 0 0 0 0.8847273 0.1814484 -0.25 0 0 0 2 0 0 1.5
230 0.03121372 0.03121372 1.225596 1 0.03121372 0 0.3685057 0 0 0.98263 0 0 0 0 0.8844404 0.2161454 -0.08333333 0 0 0 1 0 0 1.5
231 0.02553656 0.02553656 1.230322 1 0.02553656 0 0.357256 0 0 0.9828398 0 0 0 0 0.8896605 0.1842403 -0.25 0 0 0 2 0 0 1.5
232 0.02871712 0.03499163 1.24293 1 0.03499163 0 0.3754539 0 0 0.9758273 0 0.00627451 0 0 0.8821196 0.1966874 -0.1666667 0 0 0 2 0 0 1.5
233 0.03311826 0.03311826 1.239002 1 0.03311826 0 0.3539 0 0 0.9759662 0 0 0 0 0.8861793 0.1831961 -0.25 0 0 0 2 0 0 1.5
234 0.02677339 0.02677339 1.227412 1 0.02677339 0 0.3447329 0 0 0.9828398 0 0 0 0 0.8854566 0.1611339 -0.25 0 0 0 2 0 0 1.5
235 0.02899723 0.03046243 1.219355 1 0.03046243 0 0.3648628 0 0 0.9827717 0 0.001465201 0 0 0.8826463 0.2396877 -0.08333333 0 0 0 1 0 0 1.5
236 0.03337774 0.03337774 1.249349 1 0.03337774 0 0.365837 0 0 0.98263 0 0 0 0 0.8890244 0.1847061 -0.1666667 0 0 0 1 0 0 1.5
237 0.02890364 0.02890364 1.244902 1 0.02890364 0 0.3921307 0 0 0.9792256 0 0 0 0 0.885341 0.157306 -0.1666667 0 0 0 1 0 0 1.5
238 0.02897536 0.02897536 1.221376 1 0.02897536 0 0.3631772 0 0 0.9793676 0 0 0 0 0.887093 0.1880752 -0.25 0 0 0 2 0 0 1.5
239 0.02956948 0.02956948 1.239374 1 0.02956948 0 0.3609078 0 0 0.9764295 0 0 0 0 0.8827535 0.1877222 -0.25 0 0 0 2 0 0 1.5
240 0.03076557 0.03076557 1.233036 1 0.03076557 0 0.371012 0 0 0.9730359 0 0 0 0 0.8850311 0.1788391 -0.25 0 0 0 2 0 0 1.5
241 0.0312183 0.0312183 1.233629 1 0.0312183 0 0.344398 0 0 0.9759662 0 0 0 0 0.8851165 0.1883653 -0.25 0 0 0 2 0 0 1.5
242 0.03358756 0.03425422 1.246349 1 0.03425422 0 0.3760341 0 0 0.9730782 0 0.0006666667 0 0 0.8902024 0.185796 -0.2222222 0 0 0 2 0 0 1.5
243 0.03213931 0.03213931 1.244473 1 0.03213931 0 0.3545308 0 0 0.9792967 0 0 0 0 0.8884938 0.1822217 -0.25 0 0 0 2 0 0 1.5
244 0.03224581 0.03224581 1.249116 1 0.03224581 0 0.3569449 0 0 0.9793676 0 0 0 0 0.8881557 0.182577 -0.25 0 0 0 2 0 0 1.5
245 0.03221403 0.03369551 1.220543 1 0.03369551 0 0.374079 0 0 0.9861731 0 0.001481481 0 0 0.8836509 0.2494235 -0.08333333 0 0 0 1 0 0 1.5
246 0.02607692 0.02607692 1.229622 1 0.02607692 0 0.3618702 0 0 0.9794384 0 0 0 0 0.8837896 0.1814608 -0.25 0 0 0 2 0 0 1.5
247 0.02726034 0.02862088 1.208978 1 0.02862088 0 0.3622111 0 0 0.9796706 0 0.001360544 0 0 0.8841498 0.2203701 -0.25 0 0 0 2 0 0 1.5
248 0.03431003 0.03431003 1.242672 1 0.03431003 0 0.3536259 0 0 0.9793676 0 0 0 0 0.8867618 0.1759193 -0.1666667 0 0 0 1 0 0 1.5
249 0.03409354 0.03409354 1.242975 1 0.03409354 0 0.3519337 0 0 0.9793676 0 0 0 0 0.8880056 0.1832553 -0.25 0 0 0 2 0 0 1.5
250 0.03084447 0.03230967 1.215367 1 0.03230967 0 0.3564884 0 0 0.9861022 0 0.001465201 0 0 0.8857832 0.2143696 -0.08333333 0 0 0 1 0 0 1.5
251 0.02954226 0.03021566 1.224086 1 0.03021566 0 0.3740188 0 0 0.9797414 0 0.0006734007 0 0 0.8830394 0.186455 -0.25 0 0 0 2 0 0 1.5
252 0.02524808 0.02524808 1.210194 1 0.02524808 0 0.3739386 0 0 0.9794384 0 0 0 0 0.8842211 0.1863185 -0.25 0 0 0 2 0 0 1.5
253 0.03271323 0.03898774 1.233766 1 0.03898774 0 0.3713815 0 0 0.9792287 0 0.00627451 0 0 0.882075 0.2286353 -0.1666667 0 0 0 2 0 0 1.5
254 0.03358583 0.03358583 1.241381 1 0.03358583 0 0.350481 0 0 0.9793676 0 0 0 0 0.8883285 0.1835175 -0.25 0 0 0 2 0 0 1.5
255 0.03546551 0.03546551 1.226355 1 0.03546551 0 0.3721209 0 0 0.9793704 0 0 0 0 0.8824955 0.1840267 -0.1666667 0 0 0 1 0 0 1.5
256 0.034951 0.034951 1.238125 1 0.034951 0 0.350481 0 0 0.9793676 0 0 0 0 0.8883285 0.1835175 -0.25 0 0 0 2 0 0 1.5
257 0.03180353 0.03180353 1.237195 1 0.03180353 0 0.3510961 0 0 0.9759662 0 0 0 0 0.8871385 0.1825928 -0.25 0 0 0 2 0 0 1.5
258 0.03202191 0.03273113 1.27049 1 0.03273113 0 0.3751674 0 0 0.9793676 0 0.0007092199 0 0 0.8913682 0.1585746 -0.1666667 0 0 0 1 0 0 1.5
259 0.03258727 0.03258727 1.232477 1 0.03258727 0 0.3555562 0 0 0.9764295 0 0 0 0 0.8865111 0.2153182 -0.25 0 0 0 2 0 0 1.5
260 0.03458013 0.03458013 1.255068 1 0.03458013 0 0.3294095 0 0 0.9829078 0 0 0 0 0.8940665 0.1872376 -0.25 0 0 0 2 0 0 1.5
261 0.03285134 0.03285134 1.232205 1 0.03285134 0 0.345139 0 0 0.9793676 0 0 0 0 0.8878428 0.1834352 -0.25 0 0 0 2 0 0 1.5
262 0.03432142 0.03647196 1.255065 1 0.03647196 0 0.3708003 0 0 0.9794329 0 0.002150538 0 0 0.8881733 0.1942427 -0.08333333 0 0 0 1 0 0 1.5
263 0.03671503 0.03671503 1.275916 1 0.03671503 0 0.3597368 0 0 0.9793676 0 0 0 0 0.8947429 0.1591192 -0.1666667 0 0 0 1 0 0 1.5
264 0.03187509 0.0333403 1.244458 1 0.0333403 0 0.3631225 0 0 0.9792995 0 0.001465201 0 0 0.8849932 0.2363044 -0.08333333 0 0 0 1 0 0 1.5
265 0.03486531 0.03486531 1.231284 1 0.03486531 0 0.3506743 0 0 0.9793676 0 0 0 0 0.8883981 0.1820979 -0.25 0 0 0 2 0 0 1.5
266 0.03264423 0.03264423 1.237504 1 0.03264423 0 0.348819 0 0 0.9793676 0 0 0 0 0.8880056 0.1838094 -0.25 0 0 0 2 0 0 1.5
267 0.03529036 0.03529036 1.234356 1 0.03529036 0 0.3615575 0 0 0.9794356 0 0 0 0 0.8892444 0.1583587 -0.1666667 0 0 0 1 0 0 1.5
268 0.03538088 0.03538088 1.239301 1 0.03538088 0 0.3519337 0 0 0.9793676 0 0 0 0 0.8880056 0.1832553 -0.25 0 0 0 2 0 0 1.5
269 0.03138748 0.0320967 1.23952 1 0.0320967 0 0.3789196 0 0 0.9828398 0 0.0007092199 0 0 0.8924565 0.1595596 -0.1666667 0 0 0 1 0 0 1.5
270 0.0348904 0.0348904 1.259044 1 0.0348904 0 0.3362232 0 0 0.9827689 0 0 0 0 0.8914969 0.1835106 -0.25 0 0 0 2 0 0 1.5
271 0.02177336 0.02177336 1.215324 1 0.02177336 0 0.3590754 0 0 0.9828398 0 0 0 0 0.8862503 0.1779141 -0.25 0 0 0 2 0 0 1.5
272 0.03479879 0.03615934 1.228596 1 0.03615934 0 0.3971239 0 0 0.9796026 0 0.001360544 0 0 0.8839342 0.2075072 -0.1666667 0 0 0 1 0 0 1.5
273 0.03253767 0.03389821 1.24396 1 0.03389821 0 0.3822465 0 0 0.9793002 0 0.001360544 0 0 0.8850181 0.2333017 -0.1666667 0 0 0 1 0 0 1.5
274 0.0269841 0.0330447 1.230827 1 0.0330447 0 0.3672542 0 0 0.9761649 0 0.006060606 0 0 0.8816891 0.2075106 -0.1666667 0 0 0 2 0 0 1.5
275 0.03324227 0.03324227 1.265601 1 0.03324227 0 0.3519337 0 0 0.9793676 0 0 0 0 0.8880056 0.1832553 -0.25 0 0 0 2 0 0 1.5
276 0.02827046 0.02827046 1.218958 1 0.02827046 0 0.3475593 0 0 0.9862411 0 0 0 0 0.8851977 0.1819865 -0.25 0 0 0 2 0 0 1.5
277 0.02384769 0.0301222 1.209842 1 0.0301222 0 0.3660859 0 0 0.9757564 0 0.00627451 0 0 0.8836504 0.2316361 -0.1666667 0 0 0 2 0 0 1.5
278 0.02995433 0.02995433 1.246985 1 0.02995433 0 0.3519337 0 0 0.9793676 0 0 0 0 0.8880056 0.1832553 -0.25 0 0 0 2 0 0 1.5
279 0.03192622 0.03192622 1.24209 1 0.03192622 0 0.3412104 0 0 0.9794356 0 0 0 0 0.8857525 0.1841045 -0.25 0 0 0 2 0 0 1.5
280 0.02540801 0.03140052 1.226539 1 0.03140052 0 0.3915557 0 0 0.9720482 0 0.005992509 0 0 0.8828525 0.1977984 -0.08333333 0 0 0 1 0 0 1.5
281 0.03370628 0.03370628 1.19895 1 0.03370628 0 0.3743042 0 0 0.9759662 0 0 0 0 0.8893678 0.157358 -0.1666667 0 0 0 1 0 0 1.5
282 0.03114292 0.03114292 1.226198 1 0.03114292 0 0.340121 0 0 0.9793676 0 0 0 0 0.8873544 0.1831584 -0.25 0 0 0 2 0 0 1.5
283 0.02871968 0.02871968 1.207248 1 0.02871968 0 0.3632399 0 0 0.9827009 0 0 0 0 0.8885362 0.1857398 -0.1666667 0 0 0 1 0 0 1.5
284 0.0318085 0.03316904 1.245267 1 0.03316904 0 0.384521 0 0 0.9797386 0 0.001360544 0 0 0.889473 0.1894622 -0.1666667 0 0 0 1 0 0 1.5
285 0.03035971 0.03106893 1.25323 1 0.03106893 0 0.3633547 0 0 0.9793676 0 0.0007092199 0 0 0.890717 0.1584776 -0.1666667 0 0 0 1 0 0 1.5
286 0.03280136 0.03280136 1.231417 1 0.03280136 0 0.3501503 0 0 0.9793676 0 0 0 0 0.8879929 0.1827569 -0.25 0 0 0 2 0 0 1.5
287 0.03188848 0.03324902 1.234522 1 0.03324902 0 0.3756011 0 0 0.9762692 0 0.001360544 0 0 0.8825217 0.213615 -0.25 0 0 0 2 0 0 1.5
288 0.03259776 0.03259776 1.229061 1 0.03259776 0 0.3725854 0 0 0.9827717 0 0 0 0 0.8915467 0.1720239 -0.1666667 0 0 0 1 0 0 1.5
289 0.03107064 0.03107064 1.226161 1 0.03107064 0 0.3706373 0 0 0.9827717 0 0 0 0 0.8845667 0.1838742 -0.1666667 0 0 0 1 0 0 1.5
290 0.03290865 0.03290865 1.227647 1 0.03290865 0 0.3502379 0 0 0.9791548 0 0 0 0 0.8868059 0.1819388 -0.1666667 0 0 0 1 0 0 1.5
291 0.03736653 0.03736653 1.254476 1 0.03736653 0 0.3519337 0 0 0.9793676 0 0 0 0 0.8880056 0.1832553 -0.25 0 0 0 2 0 0 1.5
292 0.03156718 0.03303238 1.223023 1 0.03303238 0 0.3681797 0 0 0.9861022 0 0.001465201 0 0 0.8834354 0.2190338 -0.08333333 0 0 0 1 0 0 1.5
293 0.03225839 0.03361893 1.215863 1 0.03361893 0 0.3897274 0 0 0.9830039 0 0.001360544 0 0 0.8880348 0.1976088 -0.1666667 0 0 0 1 0 0 1.5
294 0.02677125 0.02677125 1.225013 1 0.02677125 0 0.3538806 0 0 0.9828398 0 0 0 0 0.8884669 0.1609849 -0.25 0 0 0 2 0 0 1.5
295 0.03517921 0.03585261 1.237383 1 0.03585261 0 0.3943211 0 0 0.9830748 0 0.0006734007 0 0 0.8835619 0.2101522 -0.1666667 0 0 0 1 0 0 1.5
296 0.03492405 0.03492405 1.241636 1 0.03492405 0 0.3754528 0 0 0.9861731 0 0 0 0 0.8872453 0.18441 -0.1666667 0 0 0 1 0 0 1.5
297 0.03525817 0.03525817 1.224985 1 0.03525817 0 0.3713945 0 0 0.9827009 0 0 0 0 0.8866145 0.1901919 -0.1666667 0 0 0 1 0 0 1.5
298 0.04284509 0.04284509 1.292651 1 0.04284509 0 0.3665755 0 0 0.9794356 0 0 0 0 0.8897328 0.1586355 -0.1666667 0 0 0 1 0 0 1.5
299 0.03111332 0.03111332 1.215425 1 0.03111332 0 0.3558328 0 0 0.9793676 0 0 0 0 0.8856747 0.1879585 -0.25 0 0 0 2 0 0 1.5
300 0.03499622 0.03499622 1.260483 1 0.03499622 0 0.3543565 0 0 0.9760371 0 0 0 0 0.8852832 0.1820387 -0.25 0 0 0 2 0 0 1.5
301 0.03246846 0.03246846 1.25413 1 0.03246846 0 0.3420243 0 0 0.9793676 0 0 0 0 0.8878428 0.1839893 -0.25 0 0 0 2 0 0 1.5
302 0.03339155 0.03339155 1.230778 1 0.03339155 0 0.3526442 0 0 0.9793676 0 0 0 0 0.8868601 0.1886124 -0.25 0 0 0 2 0 0 1.5
303 0.03413078 0.03559599 1.244706 1 0.03559599 0 0.3643668 0 0 0.9792995 0 0.001465201 0 0 0.8836093 0.2414349 -0.08333333 0 0 0 1 0 0 1.5
304 0.03126463 0.03126463 1.245639 1 0.03126463 0 0.3750615 0 0 0.9762333 0 0 0 0 0.8831884 0.2047229 -0.25 0 0 0 2 0 0 1.5
305 0.04283799 0.04283799 1.2505 1 0.04283799 0 0.345764 0 0 0.9828398 0 0 0 0 0.8781285 0.1867793 -0.25 0 0 0 2 0 0 1.5
306 0.03498242 0.03498242 1.273274 1 0.03498242 0 0.3653896 0 0 0.9828398 0 0 0 0 0.8862785 0.1830829 -0.25 0 0 0 2 0 0 1.5
307 0.03462521 0.03462521 1.273871 1 0.03462521 0 0.3535038 0 0 0.9793676 0 0 0 0 0.8885723 0.1832553 -0.25 0 0 0 2 0 0 1.5
308 0.03688164 0.03688164 1.249646 1 0.03688164 0 0.3828895 0 0 0.9760371 0 0 0 0 0.8841941 0.1568615 -0.1666667 0 0 0 1 0 0 1.5
309 0.0374794 0.0374794 1.249914 1 0.0374794 0 0.3586228 0 0 0.9828398 0 0 0 0 0.8832682 0.1862123 -0.25 0 0 0 2 0 0 1.5
310 0.03510782 0.03850918 1.273128 1 0.03850918 0 0.3674854 0 0.003401361 0.9727009 0 0 0 0 0.8885234 0.143683 -0.1666667 0 0 0 1 0 0 1.5
311 0.03560333 0.03632797 1.269599 1 0.03632797 0 0.3941541 0 0 0.9755825 0 0.0007246377 0 0 0.8822256 0.2033026 -0.1666667 0 0 0 1 0 0 1.5
312 0.03262772 0.03262772 1.276086 1 0.03262772 0 0.3536303 0 0 0.9791548 0 0 0 0 0.8842982 0.1821306 -0.1666667 0 0 0 1 0 0 1.5
313 0.03329543 0.03329543 1.246753 1 0.03329543 0 0.3309987 0 0 0.9827689 0 0 0 0 0.8919008 0.1836905 -0.25 0 0 0 2 0 0 1.5
314 0.03397738 0.03397738 1.259645 1 0.03397738 0 0.345139 0 0 0.9793676 0 0 0 0 0.8878428 0.1834352 -0.25 0 0 0 2 0 0 1.5
315 0.03474816 0.03474816 1.246548 1 0.03474816 0 0.3670702 0 0 0.9760371 0 0 0 0 0.880731 0.1859944 -0.25 0 0 0 2 0 0 1.5
316 0.04186317 0.04186317 1.270606 1 0.04186317 0 0.3494548 0 0 0.9793676 0 0 0 0 0.8872707 0.1830496 -0.25 0 0 0 2 0 0 1.5
317 0.03275452 0.03275452 1.237323 1 0.03275452 0 0.3534663 0 0 0.9793676 0 0 0 0 0.8875763 0.1867299 -0.25 0 0 0 2 0 0 1.5
318 0.0315111 0.0315111 1.227424 1 0.0315111 0 0.3598694 0 0 0.9729573 0 0 0 0 0.8844916 0.2079091 -0.25 0 0 0 2 0 0 1.5
319 0.03240093 0.03240093 1.222997 1 0.03240093 0 0.3632024 0 0 0.9827009 0 0 0 0 0.8875403 0.1892144 -0.1666667 0 0 0 1 0 0 1.5
320 0.03090799 0.03090799 1.234236 1 0.03090799 0 0.3454375 0 0 0.9759662 0 0 0 0 0.8863057 0.183066 -0.25 0 0 0 2 0 0 1.5
321 0.03906197 0.03906197 1.280769 1 0.03906197 0 0.3849021 0 0 0.9760371 0 0 0 0 0.8797435 0.1757836 -0.1666667 0 0 0 1 0 0 1.5
322 0.04359184 0.04359184 1.275573 1 0.04359184 0 0.3630645 0 0 0.9793676 0 0 0 0 0.8884067 0.1587544 -0.1666667 0 0 0 1 0 0 1.5
323 0.03447589 0.03447589 1.237298 1 0.03447589 0 0.3523017 0 0 0.9861022 0 0 0 0 0.8827367 0.1911979 -0.1666667 0 0 0 1 0 0 1.5
324 0.03500935 0.03500935 1.263359 1 0.03500935 0 0.3420243 0 0 0.9793676 0 0 0 0 0.8878428 0.1839893 -0.25 0 0 0 2 0 0 1.5
325 0.03552598 0.04180049 1.249072 1 0.04180049 0 0.3745466 0 0 0.9758273 0 0.00627451 0 0 0.8774188 0.2338483 -0.1666667 0 0 0 2 0 0 1.5
326 0.02526956 0.03154407 1.249608 1 0.03154407 0 0.3662566 0 0 0.9757564 0 0.00627451 0 0 0.8832429 0.2193306 -0.1666667 0 0 0 2 0 0 1.5
327 0.04004356 0.04004356 1.271756 1 0.04004356 0 0.369862 0 0 0.9791548 0 0 0 0 0.891011 0.1677288 -0.1666667 0 0 0 1 0 0 1.5
328 0.0364855 0.0364855 1.248047 1 0.0364855 0 0.3692705 0 0 0.9759662 0 0 0 0 0.8892132 0.1575378 -0.1666667 0 0 0 1 0 0 1.5
329 0.04266133 0.04266133 1.266325 1 0.04266133 0 0.3729255 0 0 0.9862411 0 0 0 0 0.8832758 0.1619461 -0.1666667 0 0 0 1 0 0 1.5
330 0.03634519 0.03634519 1.2503 1 0.03634519 0 0.3595762 0 0 0.9760371 0 0 0 0 0.8820189 0.1817009 -0.25 0 0 0 2 0 0 1.5
331 0.03581141 0.03581141 1.266091 1 0.03581141 0 0.3668026 0 0 0.9793676 0 0 0 0 0.8906388 0.1587544 -0.1666667 0 0 0 1 0 0 1.5
332 0.03907137 0.03907137 1.277294 1 0.03907137 0 0.3701349 0 0 0.9828398 0 0 0 0 0.8818245 0.1571092 -0.1666667 0 0 0 1 0 0 1.5
333 0.03089363 0.03089363 1.219653 1 0.03089363 0 0.3594643 0 0 0.9827009 0 0 0 0 0.8853082 0.1892144 -0.1666667 0 0 0 1 0 0 1.5
334 0.03976682 0.03976682 1.238484 1 0.03976682 0 0.386421 0 0 0.9828398 0 0 0 0 0.8883718 0.1567682 -0.1666667 0 0 0 1 0 0 1.5
335 0.0400616 0.0400616 1.272637 1 0.0400616 0 0.3555214 0 0 0.9794384 0 0 0 0 0.8809923 0.1816014 -0.25 0 0 0 2 0 0 1.5
336 0.04037965 0.04037965 1.265239 1 0.04037965 0 0.3454883 0 0 0.9793676 0 0 0 0 0.8848734 0.1882446 -0.25 0 0 0 2 0 0 1.5
337 0.03242455 0.0337851 1.23595 1 0.0337851 0 0.3680481 0 0 0.9762692 0 0.001360544 0 0 0.8846543 0.2080646 -0.25 0 0 0 2 0 0 1.5
338 0.03915969 0.04256105 1.282599 1 0.04256105 0 0.3487805 0 0.003401361 0.9727009 0 0 0 0 0.8920734 0.144486 -0.1666667 0 0 0 1 0 0 1.5
339 0.04020114 0.04235168 1.271184 1 0.04235168 0 0.359013 0 0 0.9794329 0 0.002150538 0 0 0.8845555 0.1991498 -0.08333333 0 0 0 1 0 0 1.5
340 0.03593797 0.03593797 1.249357 1 0.03593797 0 0.3419854 0 0 0.976233 0 0 0 0 0.8905528 0.1840398 -0.08333333 0 0 0 1 0 0 1.5
341 0.04566914 0.04566914 1.258973 1 0.04566914 0 0.3752348 0 0 0.9794384 0 0 0 0 0.8840168 0.1568422 -0.1666667 0 0 0 1 0 0 1.5
342 0.03428423 0.03428423 1.243453 1 0.03428423 0 0.3500244 0 0 0.9827689 0 0 0 0 0.8901565 0.1908406 -0.1666667 0 0 0 1 0 0 1.5
343 0.03634495 0.03634495 1.216517 1 0.03634495 0 0.3526406 0 0 0.9759662 0 0 0 0 0.8865718 0.1820387 -0.25 0 0 0 2 0 0 1.5
344 0.03733544 0.03733544 1.268557 1 0.03733544 0 0.3502835 0 0 0.9791548 0 0 0 0 0.8840572 0.1825872 -0.1666667 0 0 0 1 0 0 1.5
345 0.03768321 0.03768321 1.268326 1 0.03768321 0 0.3430932 0 0 0.9793676 0 0 0 0 0.8843669 0.1760992 -0.1666667 0 0 0 1 0 0 1.5
346 0.03946667 0.03946667 1.245015 1 0.03946667 0 0.3409452 0 0 0.9794356 0 0 0 0 0.8864293 0.1871482 -0.25 0 0 0 2 0 0 1.5
347 0.04247843 0.04247843 1.274299 1 0.04247843 0 0.3858102 0 0 0.9828398 0 0 0 0 0.8895106 0.1572448 -0.1666667 0 0 0 1 0 0 1.5
348 0.0419102 0.0419102 1.251009 1 0.0419102 0 0.3452211 0 0 0.9762229 0 0 0 0 0.8829387 0.1888024 -0.1666667 0 0 0 1 0 0 1.5
349 0.03910894 0.03910894 1.255636 1 0.03910894 0 0.3592595 0 0 0.9794384 0 0 0 0 0.8832244 0.1816014 -0.25 0 0 0 2 0 0 1.5
350 0.04359652 0.04359652 1.250992 1 0.04359652 0 0.3555214 0 0 0.9794384 0 0 0 0 0.8809923 0.1816014 -0.25 0 0 0 2 0 0 1.5
351 0.03672029 0.03672029 1.263772 1 0.03672029 0 0.3332288 0 0 0.9793676 0 0 0 0 0.8915556 0.1840583 -0.25 0 0 0 2 0 0 1.5
352 0.03891983 0.03891983 1.268151 1 0.03891983 0 0.3414009 0 0 0.9793676 0 0 0 0 0.8856107 0.1834352 -0.25 0 0 0 2 0 0 1.5
353 0.04125108 0.04125108 1.266658 1 0.04125108 0 0.3555214 0 0 0.9794384 0 0 0 0 0.8809923 0.1816014 -0.25 0 0 0 2 0 0 1.5
354 0.04168789 0.04168789 1.277595 1 0.04168789 0 0.3853008 0 0 0.975969 0 0 0 0 0.8829844 0.1946189 -0.1666667 0 0 0 1 0 0 1.5
355 0.0410853 0.0410853 1.234483 1 0.0410853 0 0.3528141 0 0 0.9794384 0 0 0 0 0.8800922 0.1865908 -0.25 0 0 0 2 0 0 1.5
356 0.04415627 0.04553084 1.279084 1 0.04553084 0 0.3785451 0 0 0.9796145 0 0.00137457 0 0 0.8864137 0.1847755 -0.1666667 0 0 0 1 0 0 1.5
357 0.04061674 0.04061674 1.28373 1 0.04061674 0 0.3698592 0 0 0.9793676 0 0 0 0 0.8885694 0.1585746 -0.1666667 0 0 0 1 0 0 1.5
358 0.04129111 0.04129111 1.270969 1 0.04129111 0 0.368111 0 0 0.9792995 0 0 0 0 0.8866246 0.1752134 -0.1666667 0 0 0 1 0 0 1.5
359 0.04074786 0.04074786 1.27494 1 0.04074786 0 0.3471054 0 0 0.9759662 0 0 0 0 0.8860165 0.183376 -0.25 0 0 0 2 0 0 1.5
360 0.04443135 0.04443135 1.283608 1 0.04443135 0 0.3724542 0 0 0.9794219 0 0 0 0 0.8864613 0.1661148 -0.1666667 0 0 0 1 0 0 1.5
361 0.04412098 0.04412098 1.282097 1 0.04412098 0 0.3879359 0 0 0.975969 0 0 0 0 0.882412 0.1733204 -0.1666667 0 0 0 1 0 0 1.5
362 0.04423091 0.04423091 1.262445 1 0.04423091 0 0.3590733 0 0 0.9827689 0 0 0 0 0.88614 0.1580658 -0.1666667 0 0 0 1 0 0 1.5
363 0.04653003 0.04653003 1.26946 1 0.04653003 0 0.3473493 0 0 0.9794384 0 0 0 0 0.8869372 0.1822246 -0.25 0 0 0 2 0 0 1.5
364 0.04168279 0.04168279 1.267695 1 0.04168279 0 0.3414009 0 0 0.9793676 0 0 0 0 0.8856107 0.1834352 -0.25 0 0 0 2 0 0 1.5
365 0.04410246 0.04410246 1.283216 1 0.04410246 0 0.377185 0 0 0.9794384 0 0 0 0 0.8837883 0.1569207 -0.1666667 0 0 0 1 0 0 1.5
366 0.04113135 0.0418258 1.290689 1 0.0418258 0 0.3815377 0 0 0.9725648 0 0.0006944444 0 0 0.8898681 0.1692874 -0.1666667 0 0 0 1 0 0 1.5
367 0.04219033 0.04219033 1.286086 1 0.04219033 0 0.3599389 0 0 0.9792995 0 0 0 0 0.8925695 0.1758365 -0.1666667 0 0 0 1 0 0 1.5
368 0.04485829 0.04485829 1.271162 1 0.04485829 0 0.3910042 0 0 0.9756667 0 0 0 0 0.883833 0.2109999 -0.1666667 0 0 0 1 0 0 1.5
369 0.04265581 0.04265581 1.256187 1 0.04265581 0 0.3752348 0 0 0.9794384 0 0 0 0 0.8840168 0.1568422 -0.1666667 0 0 0 1 0 0 1.5
370 0.0331998 0.04514263 1.277094 1 0.04514263 0 0.4219626 0 0.01049356 0.9524726 0 0.001449275 0 0 0.8743654 0.2607986 0 0 0 0 0 0 0 1.5
371 0.0407489 0.0407489 1.251744 1 0.0407489 0 0.3447376 0 0 0.9828398 0 0 0 0 0.8818053 0.1819255 -0.25 0 0 0 2 0 0 1.5
372 0.04731216 0.04802138 1.282588 1 0.04802138 0 0.3706333 0 0 0.9796346 0 0.0007092199 0 0 0.886035 0.1569817 -0.1666667 0 0 0 1 0 0 1.5
373 0.04108082 0.04108082 1.248454 1 0.04108082 0 0.3555214 0 0 0.9794384 0 0 0 0 0.8809923 0.1816014 -0.25 0 0 0 2 0 0 1.5
374 0.04215436 0.04215436 1.257652 1 0.04215436 0 0.3474388 0 0 0.9759662 0 0 0 0 0.8852708 0.187279 -0.25 0 0 0 2 0 0 1.5
375 0.03869074 0.03869074 1.237131 1 0.03869074 0 0.3580606 0 0 0.9794384 0 0 0 0 0.8807459 0.1816725 -0.25 0 0 0 2 0 0 1.5
376 0.04423452 0.04423452 1.264663 1 0.04423452 0 0.3892243 0 0 0.975969 0 0 0 0 0.8830328 0.1734791 -0.1666667 0 0 0 1 0 0 1.5
377 0.04677969 0.04677969 1.269318 1 0.04677969 0 0.350658 0 0 0.9794384 0 0 0 0 0.8829842 0.1814489 -0.25 0 0 0 2 0 0 1.5
378 0.04146395 0.04146395 1.246985 1 0.04146395 0 0.3735088 0 0 0.9730282 0 0 0 0 0.878813 0.2029272 -0.25 0 0 0 2 0 0 1.5
379 0.04418633 0.04418633 1.256727 1 0.04418633 0 0.3789418 0 0 0.9794384 0 0 0 0 0.8860204 0.1569207 -0.1666667 0 0 0 1 0 0 1.5
380 0.03858509 0.03858509 1.245576 1 0.03858509 0 0.3367789 0 0 0.9795009 0 0 0 0 0.8871448 0.1835106 -0.25 0 0 0 2 0 0 1.5
381 0.04147123 0.04147123 1.26142 1 0.04147123 0 0.3519182 0 0 0.9828398 0 0 0 0 0.8786993 0.1823 -0.25 0 0 0 2 0 0 1.5
382 0.04016081 0.04016081 1.274056 1 0.04016081 0 0.3806101 0 0 0.9758982 0 0 0 0 0.8871932 0.1749743 -0.1666667 0 0 0 1 0 0 1.5
383 0.04263763 0.04263763 1.264255 1 0.04263763 0 0.3670627 0 0 0.9794384 0 0 0 0 0.8899617 0.1574654 -0.1666667 0 0 0 1 0 0 1.5
384 0.04363598 0.04363598 1.262556 1 0.04363598 0 0.3642556 0 0 0.9792256 0 0 0 0 0.8806927 0.1810776 -0.1666667 0 0 0 1 0 0 1.5
385 0.0466553 0.0466553 1.250913 1 0.0466553 0 0.3658238 0 0 0.979068 0 0 0 0 0.8858363 0.201553 -0.1666667 0 0 0 1 0 0 1.5
386 0.04885904 0.04885904 1.291128 1 0.04885904 0 0.3665755 0 0 0.9794356 0 0 0 0 0.8897328 0.1586355 -0.1666667 0 0 0 1 0 0 1.5
387 0.04329111 0.04329111 1.251539 1 0.04329111 0 0.3555214 0 0 0.9794384 0 0 0 0 0.8809923 0.1816014 -0.25 0 0 0 2 0 0 1.5
388 0.04800922 0.04800922 1.262101 1 0.04800922 0 0.3437154 0 0 0.9828398 0 0 0 0 0.885486 0.1821461 -0.25 0 0 0 2 0 0 1.5
389 0.03625161 0.04132408 1.254463 1 0.04132408 0 0.3611256 0 0 0.9796853 0 0.005072464 0 0 0.8804885 0.2072701 -0.1666667 0 0 0 2 0 0 1.5
390 0.04009595 0.04009595 1.264864 1 0.04009595 0 0.3549399 0 0 0.9824694 0 0 0 0 0.880128 0.1930841 -0.1666667 0 0 0 1 0 0 1.5
391 0.04282117 0.04353039 1.260931 1 0.04353039 0 0.3825094 0 0 0.9760371 0 0.0007092199 0 0 0.8849893 0.156783 -0.1666667 0 0 0 1 0 0 1.5
392 0.04445731 0.04445731 1.268901 1 0.04445731 0 0.355373 0 0 0.9794384 0 0 0 0 0.8822462 0.1819255 -0.25 0 0 0 2 0 0 1.5
393 0.04249131 0.04249131 1.263446 1 0.04249131 0 0.3517162 0 0 0.9759662 0 0 0 0 0.8867375 0.1822897 -0.25 0 0 0 2 0 0 1.5
394 0.04256479 0.04256479 1.266629 1 0.04256479 0 0.3732535 0 0 0.9794384 0 0 0 0 0.8840168 0.1568422 -0.1666667 0 0 0 1 0 0 1.5
395 0.0417455 0.0417455 1.287897 1 0.0417455 0 0.3786257 0 0 0.9794384 0 0 0 0 0.8792145 0.1745267 -0.1666667 0 0 0 1 0 0 1.5
396 0.04271471 0.04271471 1.250421 1 0.04271471 0 0.3654774 0 0 0.9828398 0 0 0 0 0.881153 0.1620201 -0.1666667 0 0 0 1 0 0 1.5
397 0.04369341 0.04369341 1.253029 1 0.04369341 0 0.3555214 0 0 0.9794384 0 0 0 0 0.8809923 0.1816014 -0.25 0 0 0 2 0 0 1.5
398 0.05076059 0.05076059 1.289588 1 0.05076059 0 0.3945009 0 0 0.9758982 0 0 0 0 0.8803402 0.1851319 -0.1666667 0 0 0 1 0 0 1.5
399 0.04598574 0.04598574 1.265977 1 0.04598574 0 0.3589657 0 0 0.9827717 0 0 0 0 0.8782157 0.1842446 -0.1666667 0 0 0 1 0 0 1.5
400 0.05268315 0.05268315 1.275325 1 0.05268315 0 0.3820721 0 0 0.9828398 0 0 0 0 0.8872785 0.1572448 -0.1666667 0 0 0 1 0 0 1.5
401 0.04583494 0.04583494 1.280791 1 0.04583494 0 0.3828895 0 0 0.9760371 0 0 0 0 0.8841941 0.1568615 -0.1666667 0 0 0 1 0 0 1.5
402 0.05004909 0.05075831 1.279313 1 0.05075831 0 0.3569641 0 0 0.9793676 0 0.0007092199 0 0 0.8953189 0.1582202 -0.1666667 0 0 0 1 0 0 1.5
403 0.0488447 0.0488447 1.296183 1 0.0488447 0 0.3879359 0 0 0.975969 0 0 0 0 0.882412 0.1733204 -0.1666667 0 0 0 1 0 0 1.5
404 0.0420841 0.04280874 1.26889 1 0.04280874 0 0.3689884 0 0 0.978913 0 0.0007246377 0 0 0.8926842 0.2046613 -0.1666667 0 0 0 1 0 0 1.5
405 0.05144071 0.05144071 1.277432 1 0.05144071 0 0.383919 0 0 0.9760371 0 0 0 0 0.880187 0.1744675 -0.1666667 0 0 0 1 0 0 1.5
406 0.04393636 0.04393636 1.285646 1 0.04393636 0 0.3859488 0 0 0.9758243 0 0 0 0 0.8845663 0.1658359 -0.1666667 0 0 0 1 0 0 1.5
407 0.04176138 0.04176138 1.248953 1 0.04176138 0 0.3499709 0 0 0.9828398 0 0 0 0 0.8842522 0.1865983 -0.25 0 0 0 2 0 0 1.5
408 0.04114518 0.04114518 1.263433 1 0.04114518 0 0.3575407 0 0 0.9760316 0 0 0 0 0.8874142 0.1871639 -0.25 0 0 0 2 0 0 1.5
409 0.05007951 0.05007951 1.302882 1 0.05007951 0 0.3773096 0 0 0.9827717 0 0 0 0 0.8795343 0.1747256 -0.1666667 0 0 0 1 0 0 1.5
410 0.03539434 0.04519331 1.26079 1 0.04519331 0 0.4024365 0 0.006802721 0.9658923 0 0.002996255 0 0 0.8783721 0.1977527 0 0 0 0 0 0 0 1.5
411 0.04931841 0.04931841 1.282429 1 0.04931841 0 0.3705038 0 0 0.9796346 0 0 0 0 0.8808946 0.1745877 -0.1666667 0 0 0 1 0 0 1.5
412 0.04581126 0.04581126 1.274991 1 0.04581126 0 0.3828895 0 0 0.9760371 0 0 0 0 0.8841941 0.1568615 -0.1666667 0 0 0 1 0 0 1.5
413 0.05266605 0.05341512 1.294848 1 0.05341512 0 0.4081037 0 0 0.9793704 0 0.0007490637 0 0 0.8826796 0.1943459 0 0 0 0 0 0 0 1.5
414 0.04664511 0.04733956 1.269568 1 0.04733956 0 0.4095347 0 0 0.9692343 0 0.0006944444 0 0 0.8797107 0.1667714 -0.1666667 0 0 0 1 0 0 1.5
415 0.04902918 0.04902918 1.292665 1 0.04902918 0 0.3843301 0 0 0.9760371 0 0 0 0 0.8796203 0.1744675 -0.1666667 0 0 0 1 0 0 1.5
```

</details>

<details><summary>Mode 2 · 416 states</summary>

```text
id F R H ok J repel N Npen rep3 D2 Dpen cross emptyPen Hpen noE meter rhyme E0 575 pairs bad short empty peak
0 0.02310786 0.004499943 0.9231707 1 0.004499943 0.07443169 0.3402094 0 0 0.9827067 0 0 0 0 0.8776736 0.2180381 0 0 0 0 0 0 0 1.5
1 0.01375909 0.002333771 1.007134 1 0.002333771 0.0484504 0.3390927 0 0 0.9796811 0 0.0006872852 0 0 0.8855954 0.1452383 -0.1666667 0 0 0 1 0 0 1.5
2 0.01239174 0.002619138 1.002802 1 0.002619138 0.04495121 0.3543965 0 0 0.9856099 0 0.001465201 0 0 0.8826657 0.1620828 0 0 0 0 0 0 0 1.5
3 0.01122266 0.004362972 1.042839 1 0.004362972 0.03329956 0.3529425 0 0 0.9788712 0 0.001465201 0 0 0.8766249 0.2289067 0 0 0 0 0 0 0 1.5
4 0.0110049 0.003580345 1.065998 1 0.003580345 0.03555904 0.3408404 0 0 0.9853277 0 0.001465201 0 0 0.8805828 0.1795163 0 0 0 0 0 0 0 1.069586
5 0.01887818 0.004659367 1.010558 1 0.004659367 0.05977381 0.3268302 0 0 0.9896483 0 0.0007246377 0 0 0.8832058 0.2526054 -0.1666667 0 0 0 1 0 0 1.5
6 0.01226788 0.001267691 1.008662 1 0.001267691 0.04986155 0.3332174 0 0 0.979643 0 0.001465201 0 0 0.8812264 0.2052536 0 0 0 0 0 0 0 1.14285
7 0.01270837 0.001712898 1.029513 1 0.001712898 0.04962958 0.3114502 0 0 0.9896483 0 0.001411923 0 0 0.8813627 0.1657841 0 0 0 0 0 0 0 1.5
8 0.01147672 0.001651708 1.041624 1 0.001651708 0.04219861 0.3538984 0 0 0.9858895 0 0.0007246377 0 0 0.8811225 0.225721 0 0 0 0 0 0 0 1.5
9 0.02256548 0.004493048 0.957483 1 0.004493048 0.07228972 0.3323734 0 0 0.9827776 0 0 0 0 0.8848798 0.1645749 0 0 0 0 0 0 0 1.413236
10 0.01396568 0.005664564 1.097703 1 0.005664564 0.03320446 0.3341841 0 0 0.9790379 0 0 0 0 0.8869322 0.1971613 0 0 0 0 0 0 0 1.5
11 0.01142057 0.001727779 0.9928556 1 0.001727779 0.04447673 0.3509863 0 0 0.986179 0 0.001426392 0 0 0.8730662 0.1962742 0 0 0 0 0 0 0 1.353993
12 0.01365881 0.002648287 1.04704 1 0.002648287 0.04990289 0.3127574 0 0 0.9756767 0 0.001465201 0 0 0.8836981 0.239587 0 0 0 0 0 0 0 1.5
13 0.01261502 0.001239988 1.03398 1 0.001239988 0.05136093 0.3438988 0 0 0.9787973 0 0.001465201 0 0 0.8741315 0.2044098 -0.08333333 0 0 0 1 0 0 1.5
14 0.01253596 0.001031674 1.023624 1 0.001031674 0.05187866 0.3368578 0 0 0.9893585 0 0.001465378 0 0 0.876229 0.177456 0 0 0 0 0 0 0 1.5
15 0.0177337 0.003944294 1.031175 1 0.003944294 0.05515762 0.317942 0 0 0.9897872 0 0 0 0 0.8871624 0.2193972 -0.1666667 0 0 0 1 0 0 1.5
16 0.02062394 0.005440038 0.9596173 1 0.005440038 0.07462451 0.3177361 0 0.003472222 0.9863178 0 0 0 0 0.8886865 0.2250519 0 0 0 0 0 0 0 1.5
17 0.01629121 0.001961306 0.9884657 1 0.001961306 0.06021819 0.3363622 0 0 0.9832381 0 0.0007246377 0 0 0.8771782 0.2151761 0 0 0 0 0 0 0 1.5
18 0.01963828 0.006362046 1.035659 1 0.006362046 0.05600347 0.3076933 0 0 0.9866426 0 0.0007246377 0 0 0.8912283 0.1938149 -0.1666667 0 0 0 1 0 0 1.5
19 0.009623347 0.0007829915 0.9870861 1 0.0007829915 0.05380085 0.3418209 0 0.003144654 0.9833366 0 0.001465201 0 0 0.8805282 0.2065698 0 0 0 0 0 0 0 1.5
20 0.02131281 0.003873513 0.9295602 1 0.003873513 0.07259406 0.3598027 0 0 0.9798444 0 0.0007092199 0 0 0.8783836 0.1608053 0 0 0 0 0 0 0 1.5
21 0.02152419 0.007351869 1.02543 1 0.007351869 0.05958782 0.3396807 0 0 0.9829045 0 0.0007246377 0 0 0.886388 0.2230202 0 0 0 0 0 0 0 1.5
22 0.0204335 0.005430366 1.002474 1 0.005430366 0.06587334 0.3218728 0 0 0.9931206 0 0.001465201 0 0 0.8839958 0.2490505 0 0 0 0 0 0 0 1.5
23 0.02289857 0.005087501 0.8994241 1 0.005087501 0.07707323 0.3211819 0 0 0.9824173 0 0.001457238 0 0 0.8780205 0.220561 0 0 0 0 0 0 0 1.5
24 0.01954242 0.005642358 0.9971714 1 0.005642358 0.05849881 0.3169977 0 0 0.9896483 0 0.0007246377 0 0 0.8869135 0.2280242 0 0 0 0 0 0 0 1.5
25 0.02031275 0.005922087 1.005057 1 0.005922087 0.06034043 0.3365281 0 0 0.9867757 0 0.0006944444 0 0 0.8830466 0.1258772 0 0 0 0 0 0 0 1.5
26 0.01982342 0.003772377 0.9596215 1 0.003772377 0.06713458 0.3407679 0 0 0.9894356 0 0.0007326007 0 0 0.8811561 0.2144909 0 0 0 0 0 0 0 1.5
27 0.02003897 0.00292831 0.9183144 1 0.00292831 0.07137304 0.3310021 0 0 0.9858895 0 0.0007326007 0 0 0.8825363 0.2431736 0 0 0 0 0 0 0 1.5
28 0.01400813 0.002980702 1.003779 1 0.002980702 0.0579986 0.3106088 0 0.003472222 0.9829845 0 0 0 0 0.8880411 0.1710454 -0.1666667 0 0 0 1 0 0 1.5
29 0.01604211 0.001394156 0.9673319 1 0.001394156 0.06149035 0.3254509 0 0 0.9827039 0 0.0007246377 0 0 0.8845413 0.2511999 0 0 0 0 0 0 0 1.295831
30 0.01863901 0.004777965 1.010737 1 0.004777965 0.06130498 0.3299304 0 0 0.9891938 0 0.001465201 0 0 0.882843 0.234861 0 0 0 0 0 0 0 1.5
31 0.0164498 0.002957775 1.008362 1 0.002957775 0.05396808 0.3500763 0 0 0.989918 0 0 0 0 0.885612 0.1806713 0 0 0 0 0 0 0 1.5
32 0.02098797 0.004096328 0.9349796 1 0.004096328 0.07339553 0.3394117 0 0 0.9894356 0 0.001457238 0 0 0.8814391 0.1944565 0 0 0 0 0 0 0 1.254745
33 0.02276186 0.006469411 0.9659311 1 0.006469411 0.06516981 0.3066428 0 0 0.9791092 0 0 0 0 0.8829742 0.1596099 0 0 0 0 0 0 0 1.5
34 0.02602441 0.006948543 0.9271888 1 0.006948543 0.07917083 0.323604 0 0 0.9895803 0 0.0007168459 0 0 0.8797514 0.1604161 0 0 0 0 0 0 0 1.5
35 0.02344053 0.004953982 0.9292349 1 0.004953982 0.07690918 0.3370245 0 0 0.9893585 0 0.0007407407 0 0 0.8757033 0.1610341 0 0 0 0 0 0 0 1.46526
36 0.0199729 0.004063319 0.9525689 1 0.004063319 0.06653688 0.3248575 0 0 0.9896483 0 0.0007246377 0 0 0.8824904 0.260101 0 0 0 0 0 0 0 1.5
37 0.0223354 0.006404301 0.9690682 1 0.006404301 0.06662293 0.3157293 0 0 0.9822409 0 0.0007246377 0 0 0.8859113 0.2026451 0 0 0 0 0 0 0 1.5
38 0.01789115 0.002582634 0.9411251 1 0.002582634 0.06706303 0.3350724 0 0 0.9826329 0 0.001457238 0 0 0.8762489 0.2159339 0 0 0 0 0 0 0 1.5
39 0.02168655 0.004591668 0.9478788 1 0.004591668 0.06837953 0.3255615 0 0 0.9898526 0 0 0 0 0.8850052 0.237219 -0.1666667 0 0 0 1 0 0 1.5
40 0.02318797 0.00634288 0.9762412 1 0.00634288 0.07027891 0.3255797 0 0 0.9761247 0 0.0007246377 0 0 0.8907047 0.2217368 0 0 0 0 0 0 0 1.5
41 0.02530262 0.005862142 0.9029295 1 0.005862142 0.07776191 0.3394341 0 0 0.9895095 0 0 0 0 0.880284 0.1533068 0 0 0 0 0 0 0 1.5
42 0.02225303 0.005902771 0.9567065 1 0.005902771 0.0682996 0.3122188 0 0 0.9861081 0 0.0007246377 0 0 0.8808819 0.2207306 0 0 0 0 0 0 0 1.5
43 0.02460184 0.005524673 0.9003344 1 0.005524673 0.07630866 0.3295929 0 0 0.9895095 0 0 0 0 0.8785217 0.2057746 0 0 0 0 0 0 0 1.5
44 0.0245899 0.005250697 0.9250469 1 0.005250697 0.07735682 0.3340096 0 0 0.986315 0 0 0 0 0.8786617 0.233043 0 0 0 0 0 0 0 1.5
45 0.01634045 0.003651683 0.9340831 1 0.003651683 0.06919448 0.3303949 0 0.003144654 0.9797166 0 0.001465201 0 0 0.8811042 0.2511502 0 0 0 0 0 0 0 1.5
46 0.02390406 0.005728188 0.9436898 1 0.005728188 0.07566644 0.3509715 0 0 0.9896256 0 0.0007407407 0 0 0.882893 0.2028094 -0.1111111 0 0 0 2 0 0 1.5
47 0.01717515 0.003951518 0.9200178 1 0.003951518 0.07226591 0.3160015 0 0.003401361 0.9796483 0 0.001441484 0 0 0.882119 0.2424322 0 0 0 0 0 0 0 1.5
48 0.02622367 0.006826474 0.9012059 1 0.006826474 0.08048734 0.3042769 0 0 0.986247 0 0.0007246377 0 0 0.8857422 0.2505234 0 0 0 0 0 0 0 1.5
49 0.0263314 0.007682419 0.9394038 1 0.007682419 0.08045672 0.3360537 0 0 0.9827776 0 0.001465201 0 0 0.8849527 0.2042756 0 0 0 0 0 0 0 1.5
50 0.01997831 0.004781451 0.9226851 1 0.004781451 0.07336607 0.344221 0 0.003144654 0.9833366 0 0 0 0 0.8814572 0.2058175 0 0 0 0 0 0 0 1.5
51 0.02611866 0.006382274 0.9207334 1 0.006382274 0.07894554 0.3496181 0 0 0.9862498 0 0 0 0 0.8826062 0.1434989 0 0 0 0 0 0 0 1.5
52 0.02710501 0.00733174 0.8999066 1 0.00733174 0.08205605 0.3298898 0 0 0.9893585 0 0.0007407407 0 0 0.8863648 0.16104 0 0 0 0 0 0 0 1.5
53 0.0190275 0.003000067 0.9287741 1 0.003000067 0.06700829 0.3298657 0 0 0.9790928 0 0.0007246377 0 0 0.8791312 0.1642064 0 0 0 0 0 0 0 1.5
54 0.02575637 0.006670654 0.9205956 1 0.006670654 0.0792414 0.3276929 0 0 0.9860372 0 0.0007246377 0 0 0.8774893 0.1955112 0 0 0 0 0 0 0 1.5
55 0.01975162 0.004442143 0.9277953 1 0.004442143 0.07381654 0.3435712 0 0.003144654 0.9833366 0 0 0 0 0.880293 0.2060812 0 0 0 0 0 0 0 1.5
56 0.0264709 0.006788961 0.8769567 1 0.006788961 0.08169071 0.3212048 0 0 0.9893585 0 0.0007407407 0 0 0.8875587 0.1845417 0 0 0 0 0 0 0 1.5
57 0.02133119 0.004203213 0.9358939 1 0.004203213 0.07141047 0.31162 0 0 0.9895803 0 0.0007246377 0 0 0.8891291 0.2708384 0 0 0 0 0 0 0 1.5
58 0.02487769 0.007127423 0.9588856 1 0.007127423 0.07386846 0.3143197 0 0 0.9895803 0 0.0007168459 0 0 0.8781236 0.1601785 0 0 0 0 0 0 0 1.5
59 0.02615324 0.006679478 0.9448464 1 0.006679478 0.07789504 0.3067203 0 0 0.986179 0 0 0 0 0.8868876 0.2275791 0 0 0 0 0 0 0 1.5
60 0.02309358 0.005321547 0.8965418 1 0.005321547 0.07694893 0.3387898 0 0 0.9861761 0 0.001465201 0 0 0.8742859 0.1891362 0 0 0 0 0 0 0 1.5
61 0.02396587 0.005215077 0.9324746 1 0.005215077 0.07793359 0.3332289 0 0 0.9858895 0 0.0007326007 0 0 0.8792482 0.2513236 0 0 0 0 0 0 0 1.5
62 0.02446673 0.00621478 0.8914654 1 0.00621478 0.0788686 0.321791 0 0 0.9928307 0 0.001465201 0 0 0.8813044 0.179836 0 0 0 0 0 0 0 1.5
63 0.01730193 0.004486273 0.939502 1 0.004486273 0.070634 0.3139907 0 0.003401361 0.9796483 0 0.001441484 0 0 0.881148 0.2425785 0 0 0 0 0 0 0 1.5
64 0.02650295 0.006971336 0.8991747 1 0.006971336 0.08102499 0.3088219 0 0 0.9896483 0 0.0007246377 0 0 0.8890111 0.2612265 0 0 0 0 0 0 0 1.5
65 0.02624298 0.00687536 0.9167237 1 0.00687536 0.08040089 0.332356 0 0 0.978942 0 0.0007326007 0 0 0.8839148 0.2124398 0 0 0 0 0 0 0 1.5
66 0.02596793 0.006426677 0.9097722 1 0.006426677 0.08112799 0.323971 0 0 0.9893585 0 0.0007407407 0 0 0.8805542 0.1688892 0 0 0 0 0 0 0 1.5
67 0.01850309 0.004991394 0.9403903 1 0.004991394 0.07379649 0.323219 0 0.003472222 0.9825558 0 0.001465201 0 0 0.8855037 0.1612218 0 0 0 0 0 0 0 1.5
68 0.02453718 0.005783866 0.9079981 1 0.005783866 0.07501327 0.3497788 0 0 0.9828258 0 0 0 0 0.8767755 0.1601699 0 0 0 0 0 0 0 1.5
69 0.02768612 0.00966813 0.9050486 1 0.00966813 0.08596083 0.3433013 0 0.003472222 0.9751134 0 0 0 0 0.8922149 0.1943804 0 0 0 0 0 0 0 1.5
70 0.02821442 0.007698449 0.8991427 1 0.007698449 0.08206387 0.3372636 0 0 0.9763125 0 0 0 0 0.8806644 0.1427748 -0.1666667 0 0 0 1 0 0 1.5
71 0.02836342 0.00797308 0.8843624 1 0.00797308 0.08445989 0.3173171 0 0 0.9897137 0 0.0007246377 0 0 0.8913161 0.2153563 0 0 0 0 0 0 0 1.5
72 0.02822689 0.00804706 0.8952304 1 0.00804706 0.08368227 0.3257007 0 0 0.9858124 0 0.0007407407 0 0 0.8806224 0.1714514 0 0 0 0 0 0 0 1.5
73 0.02535667 0.005834246 0.9299547 1 0.005834246 0.07808971 0.3226473 0 0 0.9896483 0 0 0 0 0.8864893 0.2683498 0 0 0 0 0 0 0 1.5
74 0.02742712 0.007429098 0.9240769 1 0.007429098 0.07999207 0.3438839 0 0 0.9861081 0 0 0 0 0.8796201 0.1858656 0 0 0 0 0 0 0 1.5
75 0.0254237 0.006352567 0.8980216 1 0.006352567 0.07918308 0.3485571 0 0 0.9858895 0 0.0007246377 0 0 0.8780798 0.1953277 0 0 0 0 0 0 0 1.5
76 0.0245933 0.006403826 0.9036465 1 0.006403826 0.07861869 0.3223217 0 0 0.9825558 0 0.001465201 0 0 0.8853197 0.1871359 0 0 0 0 0 0 0 1.5
77 0.02520992 0.005773995 0.8909228 1 0.005773995 0.07774368 0.3468887 0 0 0.9861676 0 0 0 0 0.8808135 0.1919974 0 0 0 0 0 0 0 1.5
78 0.02223982 0.005314228 0.9255638 1 0.005314228 0.07356318 0.3208542 0 0 0.9824173 0 0.001465201 0 0 0.8779926 0.2324165 0 0 0 0 0 0 0 1.5
79 0.02977799 0.009035549 0.9408684 1 0.009035549 0.08296975 0.3196796 0 0 0.9897192 0 0 0 0 0.8868319 0.2252422 0 0 0 0 0 0 0 1.5
80 0.02611272 0.007329488 0.9214038 1 0.007329488 0.07809588 0.3312236 0 0 0.9858124 0 0.0007407407 0 0 0.8840873 0.1627891 0 0 0 0 0 0 0 1.5
81 0.02550357 0.005902567 0.8876212 1 0.005902567 0.07840403 0.3539543 0 0 0.9862498 0 0 0 0 0.8863302 0.1690945 0 0 0 0 0 0 0 1.5
82 0.03406942 0.01171181 0.9098509 1 0.01171181 0.08943043 0.3127945 0 0 0.9895745 0 0 0 0 0.8880331 0.2665555 0 0 0 0 0 0 0 1.5
83 0.02778012 0.00995812 0.9368337 1 0.00995812 0.08517688 0.3330413 0 0.003472222 0.9755992 0 0 0 0 0.8860126 0.1813457 0 0 0 0 0 0 0 1.5
84 0.03281198 0.01072456 0.8893578 1 0.01072456 0.08834966 0.3205958 0 0 0.9897192 0 0 0 0 0.8864406 0.2252873 0 0 0 0 0 0 0 1.5
85 0.02357192 0.004960379 0.9059559 1 0.004960379 0.07444617 0.3420051 0 0 0.9862177 0 0 0 0 0.8851431 0.118878 0 0 0 0 0 0 0 1.5
86 0.03141576 0.009834478 0.8953348 1 0.009834478 0.08632512 0.3361289 0 0 0.9831152 0 0 0 0 0.887069 0.1200066 -0.1666667 0 0 0 1 0 0 1.5
87 0.02823816 0.01029227 0.8801198 1 0.01029227 0.08845026 0.3241091 0 0.004166667 0.9848516 0 0 0 0 0.8800373 0.1507246 0 0 0 0 0 0 0 1.5
88 0.03235653 0.009841685 0.8694943 1 0.009841685 0.09005938 0.3253923 0 0 0.986179 0 0 0 0 0.8833946 0.186531 0 0 0 0 0 0 0 1.5
89 0.02571868 0.006412016 0.8954572 1 0.006412016 0.08018961 0.3196792 0 0 0.982414 0 0.0007407407 0 0 0.8831564 0.1977877 0 0 0 0 0 0 0 1.5
90 0.02435008 0.00755701 0.9062377 1 0.00755701 0.08050561 0.3277623 0 0.003333333 0.9798444 0 0 0 0 0.8878203 0.2705129 0 0 0 0 0 0 0 1.5
91 0.03050152 0.01158171 0.9137936 1 0.01158171 0.08956813 0.3127454 0 0.003472222 0.986028 0 0 0 0 0.8894968 0.1747165 0 0 0 0 0 0 0 1.5
92 0.02491249 0.006149246 0.9090436 1 0.006149246 0.07795152 0.346913 0 0 0.9766924 0 0.0007246377 0 0 0.8875103 0.2587541 0 0 0 0 0 0 0 1.5
93 0.02596605 0.008869078 0.9227497 1 0.008869078 0.08145978 0.3332566 0 0.003267974 0.983309 0 0 0 0 0.8818806 0.190623 0 0 0 0 0 0 0 1.5
94 0.03066124 0.009943892 0.9483134 1 0.009943892 0.08286941 0.3164924 0 0 0.9897192 0 0 0 0 0.8867395 0.2239249 0 0 0 0 0 0 0 1.5
95 0.0294646 0.008808645 0.9176036 1 0.008808645 0.08262383 0.3483198 0 0 0.981793 0 0 0 0 0.8805808 0.1477472 0 0 0 0 0 0 0 1.5
96 0.02925607 0.008584508 0.8890047 1 0.008584508 0.08268625 0.3281544 0 0 0.9885957 0 0 0 0 0.879495 0.1473982 0 0 0 0 0 0 0 1.5
97 0.02784408 0.01018623 0.8806771 1 0.01018623 0.08729804 0.3400924 0 0.004166667 0.9775528 0 0 0 0 0.8819421 0.1535815 0 0 0 0 0 0 0 1.5
98 0.03376649 0.01125584 0.8855694 1 0.01125584 0.09004261 0.3210284 0 0 0.9829705 0 0 0 0 0.8841855 0.2096632 0 0 0 0 0 0 0 1.5
99 0.0304603 0.009782496 0.8858901 1 0.009782496 0.08857202 0.3208939 0 0 0.9929817 0 0.001465201 0 0 0.8768198 0.1812493 0 0 0 0 0 0 0 1.5
100 0.03507704 0.01217862 0.8841636 1 0.01217862 0.09159371 0.3278171 0 0 0.9886666 0 0 0 0 0.880112 0.2616077 0 0 0 0 0 0 0 1.5
101 0.03237333 0.01019169 0.8946512 1 0.01019169 0.08872655 0.3285912 0 0 0.986179 0 0 0 0 0.8840037 0.2114319 0 0 0 0 0 0 0 1.5
102 0.02893971 0.008361124 0.8966931 1 0.008361124 0.08231435 0.3293487 0 0 0.981929 0 0 0 0 0.8793415 0.1699303 0 0 0 0 0 0 0 1.5
103 0.03079374 0.009149951 0.896726 1 0.009149951 0.08657516 0.3328199 0 0 0.986179 0 0 0 0 0.8851115 0.2121062 0 0 0 0 0 0 0 1.5
104 0.03141719 0.01087479 0.890079 1 0.01087479 0.08803038 0.3149803 0 0 0.9863178 0 0.001465201 0 0 0.8844523 0.2686332 0 0 0 0 0 0 0 1.5
105 0.03384298 0.01158475 0.9086924 1 0.01158475 0.08903292 0.3204683 0 0 0.9931206 0 0 0 0 0.8892851 0.2469858 0 0 0 0 0 0 0 1.5
106 0.0321675 0.01058389 0.8939403 1 0.01058389 0.08633442 0.323196 0 0 0.9896512 0 0 0 0 0.8847012 0.2380378 0 0 0 0 0 0 0 1.5
107 0.03243625 0.01123613 0.9146158 1 0.01123613 0.08480051 0.3184438 0 0 0.9895803 0 0 0 0 0.8853455 0.2599657 0 0 0 0 0 0 0 1.5
108 0.03253664 0.01082675 0.9013627 1 0.01082675 0.08683955 0.3272758 0 0 0.9885957 0 0 0 0 0.8803044 0.1811174 0 0 0 0 0 0 0 1.5
109 0.03104069 0.01004167 0.921843 1 0.01004167 0.08399607 0.30848 0 0 0.9897192 0 0 0 0 0.8886005 0.2698891 0 0 0 0 0 0 0 1.5
110 0.02747439 0.007517452 0.8965517 1 0.007517452 0.07982774 0.3446151 0 0 0.9764459 0 0 0 0 0.8832618 0.1426546 -0.1666667 0 0 0 1 0 0 1.5
111 0.02924354 0.008188028 0.9020412 1 0.008188028 0.08422204 0.3312071 0 0 0.9860372 0 0 0 0 0.8845879 0.2122015 0 0 0 0 0 0 0 1.5
112 0.03159384 0.01030169 0.925305 1 0.01030169 0.08516861 0.3329423 0 0 0.9861022 0 0 0 0 0.8878984 0.2241924 0 0 0 0 0 0 0 1.5
113 0.03279829 0.01103183 0.9027344 1 0.01103183 0.08706585 0.3201887 0 0 0.9851841 0 0 0 0 0.8891144 0.2655789 0 0 0 0 0 0 0 1.5
114 0.03657455 0.01358709 0.9099607 1 0.01358709 0.09194986 0.3073596 0 0 0.9897192 0 0 0 0 0.8873628 0.2480286 0 0 0 0 0 0 0 1.5
115 0.03055341 0.01137839 0.8958431 1 0.01137839 0.089772 0.3359552 0 0.003267974 0.9832924 0 0 0 0 0.8858666 0.2413777 0 0 0 0 0 0 0 1.5
116 0.03528 0.01262024 0.9071106 1 0.01262024 0.09063905 0.316767 0 0 0.9824823 0 0 0 0 0.8861893 0.2737655 0 0 0 0 0 0 0 1.5
117 0.03254365 0.01259016 0.8890362 1 0.01259016 0.09370281 0.3142589 0 0.003472222 0.9863178 0 0 0 0 0.8881379 0.2340736 0 0 0 0 0 0 0 1.5
118 0.02930356 0.008483353 0.9023348 1 0.008483353 0.08328082 0.3219213 0 0 0.9793649 0 0 0 0 0.8841275 0.2047776 0 0 0 0 0 0 0 1.5
119 0.03518209 0.01222006 0.8723896 1 0.01222006 0.09184814 0.35694 0 0 0.9825461 0 0 0 0 0.8825706 0.175001 0 0 0 0 0 0 0 1.5
120 0.03317587 0.01082836 0.896016 1 0.01082836 0.08939004 0.3323415 0 0 0.9827748 0 0 0 0 0.8858465 0.2715608 0 0 0 0 0 0 0 1.5
121 0.03558817 0.01274994 0.9051803 1 0.01274994 0.09135295 0.3269417 0 0 0.9895064 0 0 0 0 0.8850124 0.2876505 0 0 0 0 0 0 0 1.5
122 0.02833902 0.009778797 0.8854907 1 0.009778797 0.0881298 0.3177361 0 0.003472222 0.9863178 0 0 0 0 0.8886865 0.2250519 0 0 0 0 0 0 0 1.5
123 0.02952509 0.009223438 0.9086578 1 0.009223438 0.08120662 0.3217688 0 0 0.9897192 0 0 0 0 0.8870844 0.2247188 0 0 0 0 0 0 0 1.5
124 0.03344928 0.01117664 0.8969146 1 0.01117664 0.08909058 0.3136582 0 0 0.9895745 0 0 0 0 0.8901318 0.2736618 0 0 0 0 0 0 0 1.5
125 0.03537231 0.0127374 0.911251 1 0.0127374 0.09053964 0.3152686 0 0 0.9887346 0 0 0 0 0.8850219 0.2231614 0 0 0 0 0 0 0 1.5
126 0.03388579 0.0112675 0.8910715 1 0.0112675 0.09047314 0.3435333 0 0 0.9897192 0 0 0 0 0.889132 0.2424616 0 0 0 0 0 0 0 1.5
127 0.03422261 0.01254032 0.9054528 1 0.01254032 0.08965958 0.3578287 0 0 0.9822566 0 0.0007326007 0 0 0.8817242 0.221516 0 0 0 0 0 0 0 1.5
128 0.03326323 0.01135566 0.9016914 1 0.01135566 0.08763026 0.3274238 0 0 0.9895064 0 0 0 0 0.8847693 0.2882191 0 0 0 0 0 0 0 1.5
129 0.0349785 0.01234584 0.9067031 1 0.01234584 0.09053062 0.3111039 0 0 0.9861731 0 0 0 0 0.8887166 0.2709328 0 0 0 0 0 0 0 1.5
130 0.03142414 0.01200911 0.9001891 1 0.01200911 0.09073199 0.3306361 0 0.003267974 0.9866423 0 0 0 0 0.8843303 0.2788222 0 0 0 0 0 0 0 1.5
131 0.03571185 0.01313083 0.9138115 1 0.01313083 0.09032408 0.3475501 0 0 0.9860342 0 0 0 0 0.884844 0.19841 0 0 0 0 0 0 0 1.5
132 0.03329 0.0116243 0.9210987 1 0.0116243 0.08666277 0.3534864 0 0 0.9858708 0 0 0 0 0.8868383 0.2982503 0 0 0 0 0 0 0 1.5
133 0.02991642 0.01105451 0.9175653 1 0.01105451 0.08729946 0.3299013 0 0 0.9897192 0 0.002962963 0 0 0.887908 0.2840922 0 0 0 0 0 0 0 1.5
134 0.03298841 0.01157186 0.9146561 1 0.01157186 0.08856475 0.3133285 0 0 0.9931206 0 0.0007246377 0 0 0.8899447 0.2720444 0 0 0 0 0 0 0 1.5
135 0.03447834 0.01249741 0.9158353 1 0.01249741 0.09085413 0.3202506 0 0 0.9931206 0 0.0007326007 0 0 0.8888138 0.2806943 -0.08333333 0 0 0 1 0 0 1.5
136 0.03666832 0.01359839 0.9087027 1 0.01359839 0.09227974 0.3229005 0 0 0.9895745 0 0 0 0 0.8885499 0.2891867 0 0 0 0 0 0 0 1.5
137 0.0355365 0.01289853 0.9037429 1 0.01289853 0.09055189 0.3310743 0 0 0.9860284 0 0 0 0 0.8880416 0.2689515 0 0 0 0 0 0 0 1.5
138 0.0372136 0.01452445 0.9183569 1 0.01452445 0.09365515 0.3197327 0 0 0.9931206 0 0.0007246377 0 0 0.8881539 0.2883734 0 0 0 0 0 0 0 1.5
139 0.03703451 0.01401729 0.9281991 1 0.01401729 0.09206888 0.3263306 0 0 0.9851885 0 0 0 0 0.8827251 0.2406836 0 0 0 0 0 0 0 1.5
140 0.03791457 0.01480456 0.9171494 1 0.01480456 0.09244006 0.3398803 0 0 0.9851205 0 0 0 0 0.8817845 0.2395589 0 0 0 0 0 0 0 1.5
141 0.03199646 0.01312402 0.9372211 1 0.01312402 0.08937864 0.3331143 0 0.003472222 0.9827717 0 0 0 0 0.8917937 0.2494017 0 0 0 0 0 0 0 1.5
142 0.03621272 0.01331383 0.9112283 1 0.01331383 0.09159554 0.342561 0 0 0.9930525 0 0 0 0 0.8869301 0.2699701 0 0 0 0 0 0 0 1.5
143 0.03520173 0.01256386 0.9003046 1 0.01256386 0.09055147 0.3214657 0 0 0.9854013 0 0 0 0 0.8830992 0.222289 0 0 0 0 0 0 0 1.5
144 0.03532249 0.01284794 0.9274953 1 0.01284794 0.0898982 0.3277174 0 0 0.9895745 0 0 0 0 0.8886683 0.2975949 0 0 0 0 0 0 0 1.5
145 0.0374623 0.01485382 0.9164598 1 0.01485382 0.09613948 0.3267718 0 0 0.9929078 0 0.001426392 0 0 0.8850099 0.1959315 0 0 0 0 0 0 0 1.5
146 0.03319013 0.01146988 0.9188063 1 0.01146988 0.086881 0.3228661 0 0 0.9895745 0 0 0 0 0.8879392 0.2733137 0 0 0 0 0 0 0 1.5
147 0.03875315 0.01501262 0.9113867 1 0.01501262 0.0949621 0.3216528 0 0 0.9931206 0 0 0 0 0.8882387 0.2871931 0 0 0 0 0 0 0 1.5
148 0.0337724 0.0119234 0.9286882 1 0.0119234 0.08739598 0.3229005 0 0 0.9895745 0 0 0 0 0.8885499 0.2891867 0 0 0 0 0 0 0 1.5
149 0.03672669 0.01325925 0.9049962 1 0.01325925 0.09386976 0.3153878 0 0 0.9895745 0 0 0 0 0.8884507 0.2672884 0 0 0 0 0 0 0 1.5
150 0.03822706 0.01535425 0.9104569 1 0.01535425 0.09442163 0.3389306 0 0 0.9929078 0 0.0007326007 0 0 0.8787023 0.1725908 0 0 0 0 0 0 0 1.5
151 0.03941442 0.01532253 0.9060263 1 0.01532253 0.09636755 0.3493606 0 0 0.9862411 0 0 0 0 0.8876189 0.2496614 0 0 0 0 0 0 0 1.5
152 0.03617909 0.01366297 0.9259533 1 0.01366297 0.09290138 0.3208266 0 0 0.9894974 0 0.0007092199 0 0 0.8838203 0.1441716 -0.1666667 0 0 0 1 0 0 1.5
153 0.03620273 0.01328793 0.9226488 1 0.01328793 0.09165923 0.3229005 0 0 0.9895745 0 0 0 0 0.8885499 0.2891867 0 0 0 0 0 0 0 1.5
154 0.03483054 0.01209805 0.9228844 1 0.01209805 0.09092998 0.3283867 0 0 0.9851885 0 0 0 0 0.88335 0.2414065 0 0 0 0 0 0 0 1.5
155 0.0379455 0.01448653 0.9116187 1 0.01448653 0.09383586 0.3216185 0 0 0.9931206 0 0 0 0 0.887628 0.2713201 0 0 0 0 0 0 0 1.5
156 0.03930814 0.01541937 0.9181493 1 0.01541937 0.09555507 0.324507 0 0 0.9851885 0 0 0 0 0.8835932 0.248696 0 0 0 0 0 0 0 1.5
157 0.03596595 0.01428359 0.9322797 1 0.01428359 0.09259093 0.3293307 0 0 0.9928307 0 0.001465378 0 0 0.8851843 0.1951405 0 0 0 0 0 0 0 1.5
158 0.03254281 0.01131715 0.9240186 1 0.01131715 0.08780121 0.3201618 0 0 0.9931206 0 0.0007246377 0 0 0.8872312 0.2720724 0 0 0 0 0 0 0 1.5
159 0.03617401 0.01375957 0.9345073 1 0.01375957 0.08965776 0.3601398 0 0 0.9930525 0 0 0 0 0.8827722 0.2626604 0 0 0 0 0 0 0 1.5
160 0.03675158 0.01352407 0.9021472 1 0.01352407 0.09291006 0.327562 0 0 0.9931206 0 0 0 0 0.8862516 0.2602022 0 0 0 0 0 0 0 1.5
161 0.03887445 0.01485822 0.9128486 1 0.01485822 0.09606493 0.3277349 0 0 0.9895064 0 0 0 0 0.8832068 0.2566865 0 0 0 0 0 0 0 1.5
162 0.03559668 0.01310912 0.9218292 1 0.01310912 0.08995026 0.3216185 0 0 0.9931206 0 0 0 0 0.887628 0.2713201 0 0 0 0 0 0 0 1.5
163 0.0373157 0.01397418 0.9263943 1 0.01397418 0.09336607 0.3263653 0 0 0.9931206 0 0 0 0 0.8810765 0.2146617 0 0 0 0 0 0 0 1.5
164 0.03881718 0.01518185 0.9124485 1 0.01518185 0.09454133 0.3302969 0 0 0.9896398 0 0 0 0 0.8853408 0.2180218 0 0 0 0 0 0 0 1.5
165 0.03534641 0.01273556 0.9251453 1 0.01273556 0.09044342 0.3238572 0 0 0.9851885 0 0 0 0 0.882429 0.2489597 0 0 0 0 0 0 0 1.5
166 0.04012003 0.01566228 0.901342 1 0.01566228 0.097831 0.319546 0 0 0.9895745 0 0 0 0 0.8879734 0.2735492 0 0 0 0 0 0 0 1.5
167 0.03878657 0.0148079 0.9085169 1 0.0148079 0.09591466 0.313514 0 0 0.9851885 0 0 0 0 0.8877363 0.258467 0 0 0 0 0 0 0 1.5
168 0.04026754 0.01641487 0.9231753 1 0.01641487 0.09830926 0.3127311 0 0 0.9861731 0 0.0007246377 0 0 0.8892678 0.2729009 0 0 0 0 0 0 0 1.5
169 0.03468663 0.0126064 0.9253237 1 0.0126064 0.08832094 0.3362368 0 0 0.9851235 0 0 0 0 0.8792361 0.1671448 0 0 0 0 0 0 0 1.5
170 0.03615118 0.01307981 0.909715 1 0.01307981 0.09228549 0.3401727 0 0 0.9782366 0 0 0 0 0.8785702 0.2104198 0 0 0 0 0 0 0 1.5
171 0.03932683 0.01554178 0.9193285 1 0.01554178 0.09514017 0.3540893 0 0 0.9858027 0 0 0 0 0.8833764 0.2808513 0 0 0 0 0 0 0 1.5
172 0.03680905 0.01375555 0.9163763 1 0.01375555 0.092214 0.3441713 0 0 0.9895745 0 0 0 0 0.8858524 0.2501748 0 0 0 0 0 0 0 1.5
173 0.03879177 0.01535546 0.9178572 1 0.01535546 0.09374526 0.3216185 0 0 0.9931206 0 0 0 0 0.887628 0.2713201 0 0 0 0 0 0 0 1.5
174 0.03925502 0.01486436 0.8886224 1 0.01486436 0.09756261 0.313375 0 0 0.9897192 0 0 0 0 0.8851229 0.2606298 0 0 0 0 0 0 0 1.5
175 0.03924629 0.01561684 0.9037389 1 0.01561684 0.09741633 0.3197571 0 0 0.9931206 0 0.0007246377 0 0 0.8875085 0.2638813 0 0 0 0 0 0 0 1.5
176 0.03812435 0.0145179 0.9146405 1 0.0145179 0.09442578 0.3255945 0 0 0.9861731 0 0 0 0 0.8907478 0.2725709 0 0 0 0 0 0 0 1.5
177 0.03700973 0.01369996 0.9158409 1 0.01369996 0.09323909 0.3298375 0 0 0.9851205 0 0 0 0 0.8813412 0.2558233 0 0 0 0 0 0 0 1.5
178 0.03782633 0.01452042 0.8973434 1 0.01452042 0.0961222 0.3397817 0 0 0.9897192 0 0.0007246377 0 0 0.8863892 0.2724385 0 0 0 0 0 0 0 1.5
179 0.03764796 0.0141563 0.8923034 1 0.0141563 0.09396661 0.3285136 0 0 0.9851841 0 0 0 0 0.8878563 0.2726009 0 0 0 0 0 0 0 1.5
180 0.03215963 0.01054737 0.8880167 1 0.01054737 0.08937944 0.3498292 0 0 0.9791548 0 0.0007326007 0 0 0.8849439 0.2108296 0 0 0 0 0 0 0 1.5
181 0.03939915 0.01515673 0.9111129 1 0.01515673 0.0969697 0.3288267 0 0 0.9895064 0 0 0 0 0.884318 0.2562723 0 0 0 0 0 0 0 1.5
182 0.03814313 0.01473379 0.9190065 1 0.01473379 0.09653591 0.3297433 0 0 0.9896512 0 0.0007246377 0 0 0.8844784 0.1989644 0 0 0 0 0 0 0 1.5
183 0.03392359 0.01400465 0.9262595 1 0.01400465 0.09356468 0.3180715 0 0.003472222 0.9862498 0 0 0 0 0.8857693 0.2373475 0 0 0 0 0 0 0 1.5
184 0.03598362 0.013049 0.9236779 1 0.013049 0.09173849 0.3135445 0 0 0.9861051 0 0 0 0 0.8887382 0.2636269 0 0 0 0 0 0 0 1.5
185 0.03755272 0.01392692 0.907978 1 0.01392692 0.09450317 0.3290732 0 0 0.9798838 0 0 0 0 0.8921097 0.2717018 0 0 0 0 0 0 0 1.5
186 0.03488872 0.01304004 0.9263375 1 0.01304004 0.09017252 0.3484953 0 0 0.9830962 0 0.0006944444 0 0 0.8837214 0.189889 0 0 0 0 0 0 0 1.5
187 0.03762769 0.01407294 0.9139257 1 0.01407294 0.09421901 0.3141492 0 0 0.9861051 0 0 0 0 0.8848522 0.2623179 0 0 0 0 0 0 0 1.5
188 0.03802248 0.01463368 0.9359346 1 0.01463368 0.09355521 0.3679489 0 0 0.9788312 0 0 0 0 0.8771941 0.2397051 0 0 0 0 0 0 0 1.5
189 0.03489723 0.01260911 0.9084702 1 0.01260911 0.09208288 0.3576858 0 0 0.9892041 0 0.0007326007 0 0 0.8797614 0.2213745 0 0 0 0 0 0 0 1.5
190 0.03560771 0.01339103 0.9222935 1 0.01339103 0.09176525 0.3041509 0 0 0.9897192 0 0.0007246377 0 0 0.8889567 0.2703818 0 0 0 0 0 0 0 1.5
191 0.03621364 0.0133976 0.9229929 1 0.0133976 0.09126416 0.3324591 0 0 0.9896398 0 0 0 0 0.8871995 0.2412783 0 0 0 0 0 0 0 1.5
192 0.0378801 0.01436224 0.9228109 1 0.01436224 0.09407145 0.3237874 0 0 0.9823434 0 0 0 0 0.8811219 0.198247 0 0 0 0 0 0 0 1.5
193 0.03595302 0.01324575 0.9308527 1 0.01324575 0.09082911 0.3258958 0 0 0.9851885 0 0 0 0 0.8847684 0.2724613 0 0 0 0 0 0 0 1.5
194 0.04081569 0.01660331 0.9080035 1 0.01660331 0.09974809 0.3218276 0 0 0.9931206 0 0.0007246377 0 0 0.8854137 0.2411814 0 0 0 0 0 0 0 1.5
195 0.03814738 0.01395958 0.9087978 1 0.01395958 0.09675122 0.3275791 0 0 0.9930525 0 0 0 0 0.8840068 0.2542787 0 0 0 0 0 0 0 1.5
196 0.03754113 0.01409766 0.9162029 1 0.01409766 0.09377386 0.3215606 0 0 0.9895745 0 0 0 0 0.886524 0.2260119 0 0 0 0 0 0 0 1.5
197 0.03738261 0.0138043 0.9047379 1 0.0138043 0.09431326 0.3292845 0 0 0.9930525 0 0 0 0 0.8826179 0.2620477 0 0 0 0 0 0 0 1.5
198 0.0367263 0.01432321 0.9333068 1 0.01432321 0.09251088 0.3214214 0 0 0.9931206 0 0.0007246377 0 0 0.8862221 0.2714304 0 0 0 0 0 0 0 1.5
199 0.03936116 0.01501238 0.8974636 1 0.01501238 0.09739514 0.3304664 0 0 0.9931206 0 0 0 0 0.8834651 0.2238107 0 0 0 0 0 0 0 1.5
200 0.03672918 0.01291856 0.8783508 1 0.01291856 0.09524249 0.3322908 0 0 0.9859634 0 0 0 0 0.8879118 0.2099243 0 0 0 0 0 0 0 1.5
201 0.03804461 0.01649365 0.9082621 1 0.01649365 0.09927574 0.3342422 0 0.003267974 0.9867103 0 0 0 0 0.8811862 0.2147219 0 0 0 0 0 0 0 1.5
202 0.04325978 0.01801617 0.9241707 1 0.01801617 0.1009744 0.3391563 0 0 0.9895745 0 0 0 0 0.8881373 0.2817885 0 0 0 0 0 0 0 1.5
203 0.04082405 0.01616093 0.8928269 1 0.01616093 0.09865249 0.3280612 0 0 0.9930525 0 0 0 0 0.8837636 0.2548472 0 0 0 0 0 0 0 1.5
204 0.04128865 0.01634639 0.9111215 1 0.01634639 0.09976902 0.3100098 0 0 0.9861022 0 0 0 0 0.8887166 0.2709328 0 0 0 0 0 0 0 1.5
205 0.03989084 0.01573185 0.9026674 1 0.01573185 0.09663595 0.3275791 0 0 0.9930525 0 0 0 0 0.8840068 0.2542787 0 0 0 0 0 0 0 1.5
206 0.04016147 0.01606553 0.8979388 1 0.01606553 0.09931416 0.3229125 0 0 0.9858156 0 0.0007326007 0 0 0.8872756 0.247326 0 0 0 0 0 0 0 1.5
207 0.03772193 0.01496657 0.9280987 1 0.01496657 0.09392002 0.3196797 0 0 0.9931206 0 0.0007246377 0 0 0.8874743 0.2715038 0 0 0 0 0 0 0 1.5
208 0.03835569 0.01431385 0.8818819 1 0.01431385 0.09616735 0.3448471 0 0 0.9858027 0 0 0 0 0.8849583 0.2653264 0 0 0 0 0 0 0 1.5
209 0.03672476 0.01427458 0.8991798 1 0.01427458 0.0956622 0.3317847 0 0 0.9894294 0 0.001465378 0 0 0.8846362 0.1716238 0 0 0 0 0 0 0 1.5
210 0.03702073 0.01395917 0.8997291 1 0.01395917 0.0951448 0.320723 0 0 0.9896512 0 0.0007246377 0 0 0.8860622 0.1747435 0 0 0 0 0 0 0 1.5
211 0.04091032 0.01666165 0.9182224 1 0.01666165 0.09989321 0.3318664 0 0 0.9930525 0 0.0007246377 0 0 0.8850676 0.2708687 0 0 0 0 0 0 0 1.5
212 0.03907138 0.01606173 0.9392016 1 0.01606173 0.09493715 0.336538 0 0 0.9895745 0 0.0007246377 0 0 0.8891453 0.2741122 0 0 0 0 0 0 0 1.5
213 0.03697911 0.01482046 0.9160841 1 0.01482046 0.09739742 0.3329317 0 0 0.9860284 0 0.002190701 0 0 0.8880761 0.2806012 0 0 0 0 0 0 0 1.5
214 0.03570958 0.01518528 0.9069138 1 0.01518528 0.09691202 0.3423026 0 0.003703704 0.9858742 0 0 0 0 0.8849619 0.2446594 0 0 0 0 0 0 0 1.5
215 0.04544062 0.02000471 0.8795993 1 0.02000471 0.1046422 0.3350529 0 0 0.9930525 0 0.0007246377 0 0 0.8856657 0.2623667 0 0 0 0 0 0 0 1.5
216 0.04092954 0.01624393 0.8937173 1 0.01624393 0.09874247 0.3131761 0 0 0.9895745 0 0 0 0 0.890375 0.2730932 0 0 0 0 0 0 0 1.5
217 0.04173116 0.01748878 0.8993575 1 0.01748878 0.09986803 0.3304855 0 0 0.9859603 0 0.0007246377 0 0 0.8842393 0.2720778 0 0 0 0 0 0 0 1.5
218 0.0393079 0.01550915 0.8872112 1 0.01550915 0.09809353 0.3205449 0 0 0.9931206 0 0.0007246377 0 0 0.8862269 0.2410982 0 0 0 0 0 0 0 1.5
219 0.03809775 0.01429275 0.904902 1 0.01429275 0.09522003 0.320508 0 0 0.9897192 0 0 0 0 0.8847853 0.238412 0 0 0 0 0 0 0 1.5
220 0.0405293 0.01662974 0.8929375 1 0.01662974 0.0984968 0.3222428 0 0 0.9930525 0 0.0007246377 0 0 0.8838531 0.2623204 0 0 0 0 0 0 0 1.5
221 0.03649879 0.01392066 0.9232026 1 0.01392066 0.09321107 0.3175174 0 0 0.9931206 0 0.0007246377 0 0 0.8852394 0.2621711 0 0 0 0 0 0 0 1.5
222 0.0409432 0.01704179 0.9064222 1 0.01704179 0.0985042 0.3221474 0 0 0.9931206 0 0.0007246377 0 0 0.8869986 0.2635723 0 0 0 0 0 0 0 1.5
223 0.03786019 0.01497776 0.9260558 1 0.01497776 0.09442826 0.3218947 0 0 0.9931206 0 0.0007246377 0 0 0.8904422 0.2480595 0 0 0 0 0 0 0 1.5
224 0.04655354 0.02045147 0.9169167 1 0.02045147 0.1044083 0.3262636 0 0 0.9895745 0 0 0 0 0.8879392 0.2654557 0 0 0 0 0 0 0 1.5
225 0.04329364 0.01836658 0.9264767 1 0.01836658 0.09970827 0.334031 0 0 0.9895745 0 0 0 0 0.889207 0.2732865 0 0 0 0 0 0 0 1.5
226 0.04103875 0.01681994 0.9164026 1 0.01681994 0.09977376 0.3201618 0 0 0.9931206 0 0.0007246377 0 0 0.8872312 0.2720724 0 0 0 0 0 0 0 1.5
227 0.03785576 0.01389658 0.8963027 1 0.01389658 0.09583675 0.3282859 0 0 0.9895064 0 0 0 0 0.8845958 0.2643228 0 0 0 0 0 0 0 1.5
228 0.04269556 0.01806279 0.9031888 1 0.01806279 0.1014296 0.3222428 0 0 0.9930525 0 0.0007246377 0 0 0.8838531 0.2623204 0 0 0 0 0 0 0 1.5
229 0.04479773 0.01936038 0.9189981 1 0.01936038 0.1017494 0.3191273 0 0 0.9896483 0 0 0 0 0.8853851 0.2169296 -0.1666667 0 0 0 1 0 0 1.5
230 0.03612018 0.01320898 0.8993643 1 0.01320898 0.09454336 0.3231198 0 0 0.9931206 0 0.0007246377 0 0 0.8853059 0.2560374 0 0 0 0 0 0 0 1.5
231 0.0398433 0.01619408 0.9154444 1 0.01619408 0.09749543 0.3398008 0 0 0.9931206 0 0.0007246377 0 0 0.8891455 0.2792638 0 0 0 0 0 0 0 1.5
232 0.04133236 0.01721966 0.9020855 1 0.01721966 0.09934935 0.3222428 0 0 0.9930525 0 0.0007246377 0 0 0.8838531 0.2623204 0 0 0 0 0 0 0 1.5
233 0.04132673 0.01628657 0.8939885 1 0.01628657 0.1001607 0.3187699 0 0 0.9861051 0 0 0 0 0.8837065 0.2616604 0 0 0 0 0 0 0 1.5
234 0.04195808 0.01745541 0.8846292 1 0.01745541 0.1009092 0.31875 0 0 0.9931206 0 0.0007246377 0 0 0.8869986 0.2714304 0 0 0 0 0 0 0 1.5
235 0.04079544 0.01610347 0.897543 1 0.01610347 0.0987679 0.325016 0 0 0.9931206 0 0 0 0 0.887628 0.263462 0 0 0 0 0 0 0 1.5
236 0.03980467 0.01540689 0.8968284 1 0.01540689 0.0975911 0.3298542 0 0 0.9896512 0 0 0 0 0.8820303 0.2379488 0 0 0 0 0 0 0 1.5
237 0.04340752 0.01776652 0.8835136 1 0.01776652 0.102564 0.3246637 0 0 0.9930525 0 0 0 0 0.8837636 0.2627053 0 0 0 0 0 0 0 1.5
238 0.04181789 0.01746677 0.9037859 1 0.01746677 0.100303 0.3225364 0 0 0.9931206 0 0.0007246377 0 0 0.8877521 0.2716963 0 0 0 0 0 0 0 1.5
239 0.0448197 0.01954388 0.8938946 1 0.01954388 0.1040019 0.3222428 0 0 0.9930525 0 0.0007246377 0 0 0.884076 0.2622754 0 0 0 0 0 0 0 1.5
240 0.04379639 0.0186134 0.9182005 1 0.0186134 0.100732 0.3438278 0 0 0.9859513 0 0 0 0 0.8894868 0.2242289 0 0 0 0 0 0 0 1.5
241 0.04396392 0.01949219 0.9232784 1 0.01949219 0.1037477 0.338096 0 0 0.9931206 0 0.001465201 0 0 0.8889014 0.2716821 0 0 0 0 0 0 0 1.5
242 0.04550607 0.02030391 0.9067029 1 0.02030391 0.1037072 0.3366978 0 0 0.9930525 0 0.0007246377 0 0 0.8854566 0.2623667 0 0 0 0 0 0 0 1.5
243 0.04509687 0.01936397 0.912819 1 0.01936397 0.1029316 0.3369917 0 0 0.9930525 0 0 0 0 0.8858194 0.262183 0 0 0 0 0 0 0 1.5
244 0.0473389 0.02073332 0.8893523 1 0.02073332 0.1064223 0.3288267 0 0 0.9895064 0 0 0 0 0.884318 0.2562723 0 0 0 0 0 0 0 1.5
245 0.04002008 0.0164864 0.9510138 1 0.0164864 0.09413474 0.332682 0 0 0.9930525 0 0 0 0 0.8826179 0.2541897 0 0 0 0 0 0 0 1.5
246 0.04405855 0.01888394 0.9256221 1 0.01888394 0.1006985 0.3433135 0 0 0.9831642 0 0 0 0 0.8918705 0.2733137 0 0 0 0 0 0 0 1.5
247 0.04047076 0.01682663 0.9229434 1 0.01682663 0.09747509 0.3238529 0 0 0.9931206 0 0.0007246377 0 0 0.8856097 0.2713413 0 0 0 0 0 0 0 1.5
248 0.04248187 0.01779636 0.9282734 1 0.01779636 0.09874203 0.3206887 0 0 0.9931206 0 0 0 0 0.8871523 0.2712466 0 0 0 0 0 0 0 1.5
249 0.04348431 0.01844018 0.9032444 1 0.01844018 0.1030751 0.3297591 0 0 0.9931206 0 0.0007246377 0 0 0.8858423 0.2641253 0 0 0 0 0 0 0 1.5
250 0.04800597 0.0216605 0.8788738 1 0.0216605 0.1083782 0.3348051 0 0 0.9930525 0 0.0007490637 0 0 0.8829338 0.225076 0 0 0 0 0 0 0 1.5
251 0.03906111 0.0161239 0.9391426 1 0.0161239 0.09464742 0.3275303 0 0 0.9931206 0 0.0007246377 0 0 0.8849213 0.2638204 0 0 0 0 0 0 0 1.5
252 0.04615006 0.02291207 0.8957694 1 0.02291207 0.1097394 0.3486442 0 0.003472222 0.9828485 0 0.0007246377 0 0 0.8856352 0.2146196 0 0 0 0 0 0 0 1.5
253 0.04285803 0.01786442 0.8996664 1 0.01786442 0.102873 0.3208563 0 0 0.9931206 0 0.0007246377 0 0 0.8852741 0.2629321 0 0 0 0 0 0 0 1.5
254 0.04760662 0.02138305 0.9318045 1 0.02138305 0.1048943 0.3402709 0 0 0.9895745 0 0 0 0 0.8888238 0.265997 0 0 0 0 0 0 0 1.5
255 0.04402761 0.01887924 0.890092 1 0.01887924 0.103492 0.3256403 0 0 0.9930525 0 0.0007246377 0 0 0.8838531 0.2544624 0 0 0 0 0 0 0 1.5
256 0.05118321 0.02409481 0.8684951 1 0.02409481 0.1112521 0.3221297 0 0 0.9930525 0 0.0007246377 0 0 0.8843858 0.2715797 0 0 0 0 0 0 0 1.5
257 0.04737585 0.02348124 0.9177577 1 0.02348124 0.1103933 0.3392249 0 0.003703704 0.9858742 0 0 0 0 0.8865467 0.2749083 0 0 0 0 0 0 0 1.5
258 0.04594158 0.01991382 0.9082847 1 0.01991382 0.104111 0.3473784 0 0 0.9896398 0 0 0 0 0.8880048 0.2652217 0 0 0 0 0 0 0 1.5
259 0.04165028 0.01771782 0.9355096 1 0.01771782 0.0986284 0.3281801 0 0 0.9931206 0 0.0007246377 0 0 0.8860854 0.2635567 0 0 0 0 0 0 0 1.5
260 0.05137853 0.02428363 0.8821335 1 0.02428363 0.1112782 0.3222428 0 0 0.9930525 0 0.0007246377 0 0 0.8838531 0.2623204 0 0 0 0 0 0 0 1.5
261 0.0499364 0.0233507 0.9304327 1 0.0233507 0.1063428 0.3251124 0 0 0.9861731 0 0 0 0 0.8909909 0.2720024 0 0 0 0 0 0 0 1.5
262 0.04975099 0.02284728 0.8719161 1 0.02284728 0.1105134 0.3238414 0 0 0.9895803 0 0.0007246377 0 0 0.8862339 0.2599857 0 0 0 0 0 0 0 1.5
263 0.04587208 0.01977301 0.9047481 1 0.01977301 0.1043963 0.312455 0 0 0.9896512 0 0 0 0 0.8852119 0.2613477 0 0 0 0 0 0 0 1.5
264 0.04725411 0.02145481 0.9143022 1 0.02145481 0.1060957 0.3334993 0 0 0.9931206 0 0.0007246377 0 0 0.8886583 0.2721914 0 0 0 0 0 0 0 1.5
265 0.04618295 0.02008495 0.8889366 1 0.02008495 0.104392 0.3245415 0 0 0.9930525 0 0 0 0 0.8854648 0.2620916 0 0 0 0 0 0 0 1.5
266 0.04662358 0.02113348 0.906289 1 0.02113348 0.1048589 0.3316024 0 0 0.9931206 0 0.0007246377 0 0 0.8876075 0.2490476 0 0 0 0 0 0 0 1.5
267 0.04998228 0.02254497 0.8798228 1 0.02254497 0.1097493 0.3445703 0 0 0.9863013 0 0 0 0 0.8888408 0.2640853 0 0 0 0 0 0 0 1.5
268 0.04291268 0.0176296 0.8783758 1 0.0176296 0.1011323 0.3257891 0 0 0.9895064 0 0 0 0 0.885776 0.2640853 0 0 0 0 0 0 0 1.5
269 0.04844583 0.02146473 0.8987983 1 0.02146473 0.1079244 0.3254292 0 0 0.9895064 0 0 0 0 0.884318 0.2641303 0 0 0 0 0 0 0 1.5
270 0.04670719 0.02009339 0.8850411 1 0.02009339 0.1064552 0.335826 0 0 0.9895745 0 0 0 0 0.8882124 0.2429995 0 0 0 0 0 0 0 1.5
271 0.05206636 0.02396696 0.8801105 1 0.02396696 0.1123976 0.3475451 0 0 0.9859513 0 0 0 0 0.8892815 0.2166832 0 0 0 0 0 0 0 1.5
272 0.04968063 0.02237293 0.8591466 1 0.02237293 0.1092308 0.3219364 0 0 0.9895745 0 0 0 0 0.8876864 0.2731952 0 0 0 0 0 0 0 1.5
273 0.04786756 0.02151074 0.8992149 1 0.02151074 0.1083258 0.3222428 0 0 0.9930525 0 0.0007246377 0 0 0.884076 0.2622754 0 0 0 0 0 0 0 1.5
274 0.05069898 0.02294754 0.8859476 1 0.02294754 0.1110058 0.3219364 0 0 0.9895745 0 0 0 0 0.8874635 0.2732403 0 0 0 0 0 0 0 1.5
275 0.04893973 0.0219282 0.8835479 1 0.0219282 0.1080461 0.3293089 0 0 0.9895064 0 0 0 0 0.8842978 0.2567958 0 0 0 0 0 0 0 1.5
276 0.05315815 0.02488079 0.8813711 1 0.02488079 0.1131094 0.3400832 0 0 0.9895745 0 0 0 0 0.8891232 0.2661433 0 0 0 0 0 0 0 1.5
277 0.04893048 0.02168377 0.889474 1 0.02168377 0.1089868 0.3309498 0 0 0.9851205 0 0 0 0 0.8797288 0.2322231 0 0 0 0 0 0 0 1.5
278 0.04983779 0.02259131 0.8727142 1 0.02259131 0.1089859 0.3368963 0 0 0.9931206 0 0 0 0 0.8889649 0.2634348 0 0 0 0 0 0 0 1.5
279 0.04663301 0.02068268 0.878499 1 0.02068268 0.1066999 0.3261224 0 0 0.9930525 0 0.0007246377 0 0 0.8838329 0.2549859 0 0 0 0 0 0 0 1.5
280 0.05035104 0.02272783 0.8749752 1 0.02272783 0.1104929 0.3240862 0 0 0.9931206 0 0 0 0 0.8871523 0.2633886 0 0 0 0 0 0 0 1.5
281 0.05056293 0.02345307 0.8868901 1 0.02345307 0.111338 0.3226296 0 0 0.9931206 0 0.0007246377 0 0 0.8869784 0.2640958 0 0 0 0 0 0 0 1.5
282 0.04732978 0.02122463 0.8863377 1 0.02122463 0.1073192 0.31875 0 0 0.9931206 0 0.0007246377 0 0 0.8869986 0.2714304 0 0 0 0 0 0 0 1.5
283 0.04824123 0.02422838 0.8631232 1 0.02422838 0.1115553 0.3641947 0 0.003875969 0.9819307 0 0 0 0 0.8844518 0.2302116 0 0 0 0 0 0 0 1.5
284 0.05034541 0.02386487 0.8690612 1 0.02386487 0.1119828 0.3449266 0 0 0.9930525 0 0.001515152 0 0 0.8839129 0.2094329 0 0 0 0 0 0 0 1.5
285 0.05008137 0.02524263 0.8641024 1 0.02524263 0.1151718 0.3345676 0 0.003205128 0.9832852 0 0.0007490637 0 0 0.8881891 0.2201328 0 0 0 0 0 0 0 1.5
286 0.0546035 0.02864244 0.8557478 1 0.02864244 0.1193481 0.3626986 0 0.003875969 0.9854768 0 0 0 0 0.8843893 0.2279794 0 0 0 0 0 0 0 1.5
287 0.05211186 0.02400224 0.8790487 1 0.02400224 0.1124385 0.3288267 0 0 0.9895064 0 0 0 0 0.8845409 0.2562272 0 0 0 0 0 0 0 1.5
288 0.04910382 0.02176379 0.8743112 1 0.02176379 0.1093601 0.316927 0 0 0.9895745 0 0 0 0 0.891769 0.2803548 0 0 0 0 0 0 0 1.5
289 0.0506645 0.02558635 0.8763266 1 0.02558635 0.1158165 0.3460203 0 0.003875969 0.9855448 0 0 0 0 0.881311 0.2365221 0 0 0 0 0 0 0 1.5
290 0.05246786 0.0248449 0.8761133 1 0.0248449 0.1133904 0.3405774 0 0 0.9930525 0 0.0007246377 0 0 0.8852134 0.2550772 0 0 0 0 0 0 0 1.5
291 0.05129017 0.02338525 0.8654057 1 0.02338525 0.1116197 0.3372944 0 0 0.9931206 0 0 0 0 0.8843534 0.2116451 -0.1666667 0 0 0 1 0 0 1.5
292 0.04930304 0.02487053 0.8854227 1 0.02487053 0.1132339 0.3533797 0 0.003875969 0.9819987 0 0 0 0 0.8874118 0.2390486 0 0 0 0 0 0 0 1.5
293 0.05388019 0.02572823 0.8557977 1 0.02572823 0.1156041 0.3393027 0 0 0.9895064 0 0.0007490637 0 0 0.883167 0.2125978 0 0 0 0 0 0 0 1.5
294 0.05589368 0.02681436 0.8649135 1 0.02681436 0.1163173 0.3535124 0 0 0.9930525 0 0 0 0 0.8795626 0.2521847 0 0 0 0 0 0 0 1.5
295 0.05114133 0.02831672 0.8393746 1 0.02831672 0.1196228 0.3490148 0 0.007081097 0.9791875 0 0 0 0 0.8850495 0.2352875 0 0 0 0 0 0 0 1.5
296 0.0501036 0.02298829 0.8747326 1 0.02298829 0.1114575 0.3394159 0 0 0.9895064 0 0.0007490637 0 0 0.8828573 0.2032935 0 0 0 0 0 0 0 1.5
297 0.05353937 0.02541012 0.8610648 1 0.02541012 0.1154155 0.3396562 0 0 0.9895064 0 0.0007246377 0 0 0.8859072 0.2565023 0 0 0 0 0 0 0 1.5
298 0.05348177 0.02511798 0.8798294 1 0.02511798 0.1134551 0.3496788 0 0 0.9930525 0 0 0 0 0.8782565 0.2036107 0 0 0 0 0 0 0 1.5
299 0.0474083 0.02131465 0.8919935 1 0.02131465 0.1072731 0.3403896 0 0 0.9930525 0 0.0007246377 0 0 0.8855128 0.2552234 0 0 0 0 0 0 0 1.5
300 0.05576476 0.02690391 0.8436208 1 0.02690391 0.1184397 0.3385983 0 0 0.9930525 0 0.0007490637 0 0 0.8848278 0.2338836 0 0 0 0 0 0 0 1.5
301 0.05290803 0.02465565 0.8813908 1 0.02465565 0.1130095 0.3432817 0 0 0.9895064 0 0 0 0 0.8859215 0.2563186 0 0 0 0 0 0 0 1.5
302 0.05483872 0.0267123 0.8648138 1 0.0267123 0.1155019 0.3481131 0 0 0.9895064 0 0.0007490637 0 0 0.8843779 0.2112428 0 0 0 0 0 0 0 1.5
303 0.05087303 0.02303682 0.8631061 1 0.02303682 0.1113448 0.3369386 0 0 0.9931206 0 0 0 0 0.8877612 0.2410058 0 0 0 0 0 0 0 1.5
304 0.0557502 0.02701879 0.8290088 1 0.02701879 0.1178561 0.3435916 0 0 0.9930525 0 0.0007326007 0 0 0.8819014 0.2383093 -0.1666667 0 0 0 1 0 0 1.5
305 0.06058227 0.0309485 0.8300596 1 0.0309485 0.1245276 0.3576536 0 0 0.9929755 0 0.001498127 0 0 0.8843278 0.2396097 -0.1666667 0 0 0 1 0 0 1.5
306 0.05791066 0.02863253 0.8334046 1 0.02863253 0.1200429 0.3593423 0 0 0.9895745 0 0.0007326007 0 0 0.8863369 0.2474819 -0.1666667 0 0 0 1 0 0 1.5
307 0.05244347 0.02480877 0.851183 1 0.02480877 0.1135351 0.3458601 0 0 0.9895745 0 0.0007490637 0 0 0.8861456 0.1984923 0 0 0 0 0 0 0 1.5
308 0.0540613 0.02542096 0.8668238 1 0.02542096 0.1145613 0.3449535 0 0 0.9931206 0 0 0 0 0.8798658 0.2034163 0 0 0 0 0 0 0 1.5
309 0.05453158 0.02701835 0.8861321 1 0.02701835 0.1161135 0.3379277 0 0 0.9931206 0 0.001515152 0 0 0.8845743 0.2094298 0 0 0 0 0 0 0 1.5
310 0.05514486 0.02659113 0.8720953 1 0.02659113 0.1142149 0.356504 0 0 0.9895803 0 0 0 0 0.8832289 0.1995226 0 0 0 0 0 0 0 1.5
311 0.04451233 0.02237762 0.8893961 1 0.02237762 0.1082885 0.3528793 0 0.003472222 0.9862498 0 0.001465201 0 0 0.8849423 0.2245554 0 0 0 0 0 0 0 1.5
312 0.05183945 0.02663574 0.8632292 1 0.02663574 0.1165657 0.3508804 0 0.003205128 0.9832852 0 0.0007326007 0 0 0.8874696 0.2158324 -0.1666667 0 0 0 1 0 0 1.5
313 0.06065001 0.0309696 0.856729 1 0.0309696 0.121652 0.3471853 0 0 0.9930525 0 0.0007326007 0 0 0.8841753 0.2143125 -0.1666667 0 0 0 1 0 0 1.5
314 0.05402287 0.02647753 0.8542788 1 0.02647753 0.1161073 0.3501204 0 0 0.9898474 0 0.001481481 0 0 0.8866416 0.2142586 -0.1666667 0 0 0 1 0 0 1.5
315 0.05511111 0.02668712 0.8503245 1 0.02668712 0.1166264 0.3391723 0 0 0.9930525 0 0.0007326007 0 0 0.8825503 0.2064545 -0.1666667 0 0 0 1 0 0 1.5
316 0.05390356 0.02576832 0.8498046 1 0.02576832 0.1154713 0.3402623 0 0 0.9930525 0 0.0007326007 0 0 0.8830459 0.2455767 -0.1666667 0 0 0 1 0 0 1.5
317 0.05071758 0.02296785 0.8723033 1 0.02296785 0.1109989 0.336525 0 0 0.9825499 0 0 0 0 0.8919262 0.1994808 0 0 0 0 0 0 0 1.5
318 0.05507949 0.02684725 0.8594439 1 0.02684725 0.1158594 0.3486207 0 0 0.9895064 0 0.0007326007 0 0 0.8841872 0.2161599 -0.1666667 0 0 0 1 0 0 1.5
319 0.0589274 0.0294391 0.841054 1 0.0294391 0.1208836 0.3560928 0 0 0.9930525 0 0.0007326007 0 0 0.883712 0.1900006 -0.1666667 0 0 0 1 0 0 1.5
320 0.05550929 0.02666657 0.847618 1 0.02666657 0.1183013 0.3355315 0 0 0.9895745 0 0.0007326007 0 0 0.8879269 0.2325086 -0.1666667 0 0 0 1 0 0 1.5
321 0.05910306 0.029046 0.8481988 1 0.029046 0.1202282 0.3453134 0 0 0.9931206 0 0 0 0 0.8811009 0.2034163 0 0 0 0 0 0 0 1.5
322 0.06503742 0.03313361 0.8411108 1 0.03313361 0.1276153 0.3685489 0 0 0.9863339 0 0 0 0 0.8793918 0.2458981 0 0 0 0 0 0 0 1.5
323 0.05926131 0.03176877 0.8300675 1 0.03176877 0.1257869 0.3482645 0 0.003205128 0.9835581 0 0.0007490637 0 0 0.883281 0.1936545 0 0 0 0 0 0 0 1.5
324 0.05846999 0.02956267 0.848703 1 0.02956267 0.1216218 0.3368721 0 0 0.989889 0 0.001498127 0 0 0.8835348 0.2148159 -0.1666667 0 0 0 1 0 0 1.5
325 0.05721551 0.0283311 0.838988 1 0.0283311 0.118468 0.3559993 0 0 0.9930525 0 0.0007326007 0 0 0.8838373 0.1898991 -0.1666667 0 0 0 1 0 0 1.5
326 0.06024766 0.02995946 0.8575485 1 0.02995946 0.1211528 0.3602064 0 0 0.9929755 0 0 0 0 0.8797703 0.2124462 0 0 0 0 0 0 0 1.5
327 0.05412508 0.02546767 0.8527549 1 0.02546767 0.1146297 0.3302666 0 0 0.9931206 0 0 0 0 0.8861575 0.2864545 0 0 0 0 0 0 0 1.5
328 0.05691954 0.030157 0.8451407 1 0.030157 0.1228011 0.3394922 0 0.003205128 0.9832171 0 0.0007326007 0 0 0.8855257 0.2173411 -0.1666667 0 0 0 1 0 0 1.5
329 0.05698614 0.02837872 0.8615015 1 0.02837872 0.1173601 0.3295675 0 0 0.9861731 0 0.0007326007 0 0 0.8836722 0.1917434 -0.1666667 0 0 0 1 0 0 1.5
330 0.05716903 0.02744839 0.84269 1 0.02744839 0.1188826 0.3484317 0 0 0.9895713 0 0 0 0 0.8878919 0.1946628 0 0 0 0 0 0 0 1.5
331 0.0515203 0.02369929 0.8752038 1 0.02369929 0.111284 0.3457814 0 0 0.9895745 0 0 0 0 0.8881487 0.2886857 0 0 0 0 0 0 0 1.5
332 0.06694145 0.03478359 0.8408019 1 0.03478359 0.1286314 0.3628837 0 0 0.9930525 0 0 0 0 0.8798944 0.2108649 0 0 0 0 0 0 0 1.5
333 0.05563644 0.02701788 0.8372127 1 0.02701788 0.1174372 0.3484672 0 0 0.9929755 0 0.0007407407 0 0 0.8839438 0.2149138 -0.1666667 0 0 0 1 0 0 1.5
334 0.05730211 0.027619 0.851698 1 0.027619 0.1187325 0.3351738 0 0 0.9861022 0 0 0 0 0.883323 0.2091787 0 0 0 0 0 0 0 1.5
335 0.05841811 0.02973766 0.8571989 1 0.02973766 0.1206477 0.326254 0 0 0.9931206 0 0.001481481 0 0 0.883728 0.2141093 -0.1666667 0 0 0 1 0 0 1.5
336 0.06245256 0.03182769 0.8348908 1 0.03182769 0.1254299 0.3481139 0 0 0.9895745 0 0.0007326007 0 0 0.8895464 0.2228732 -0.1666667 0 0 0 1 0 0 1.5
337 0.05850892 0.02842127 0.8404103 1 0.02842127 0.1203506 0.361574 0 0 0.9929755 0 0 0 0 0.8785544 0.2435338 0 0 0 0 0 0 0 1.5
338 0.06127604 0.03359441 0.8613471 1 0.03359441 0.1264774 0.3343104 0 0.003205128 0.9867632 0 0.0007326007 0 0 0.8835176 0.21421 -0.1666667 0 0 0 1 0 0 1.5
339 0.05919685 0.02956697 0.8285225 1 0.02956697 0.1215158 0.3507956 0 0 0.9895064 0 0.0007490637 0 0 0.8824058 0.2112428 0 0 0 0 0 0 0 1.5
340 0.06113549 0.03071173 0.8384295 1 0.03071173 0.1246255 0.3326847 0 0 0.9861051 0 0.0007326007 0 0 0.8819504 0.1911439 -0.1666667 0 0 0 1 0 0 1.5
341 0.06398917 0.03278336 0.8294924 1 0.03278336 0.1277862 0.3567118 0 0 0.9894203 0 0.0007407407 0 0 0.8855013 0.2187293 -0.1666667 0 0 0 1 0 0 1.5
342 0.05930689 0.03191175 0.848542 1 0.03191175 0.1253315 0.3482486 0 0.003205128 0.9832171 0 0.0007326007 0 0 0.8822098 0.1920633 -0.1666667 0 0 0 1 0 0 1.5
343 0.05816482 0.02936359 0.8544648 1 0.02936359 0.1211974 0.3376814 0 0 0.9930435 0 0.001498127 0 0 0.8850856 0.2332351 -0.1666667 0 0 0 1 0 0 1.5
344 0.06236533 0.03196702 0.8568674 1 0.03196702 0.1244918 0.3514272 0 0 0.9930525 0 0.0007246377 0 0 0.8826371 0.1998653 0 0 0 0 0 0 0 1.5
345 0.05624853 0.0320549 0.8560306 1 0.0320549 0.1250989 0.3578078 0 0.007081097 0.9791875 0 0 0 0 0.8856476 0.269059 0 0 0 0 0 0 0 1.5
346 0.0577571 0.0285003 0.859752 1 0.0285003 0.1199576 0.352091 0 0 0.9861051 0 0.0007326007 0 0 0.8836055 0.1922073 -0.1666667 0 0 0 1 0 0 1.5
347 0.06609004 0.03495211 0.827111 1 0.03495211 0.1305442 0.3465241 0 0 0.9930435 0 0.001498127 0 0 0.8888461 0.2216646 -0.1666667 0 0 0 1 0 0 1.5
348 0.05856594 0.02974903 0.8402617 1 0.02974903 0.1213979 0.3437882 0 0 0.9930435 0 0.001532567 0 0 0.8856885 0.1967151 0 0 0 0 0 0 0 1.5
349 0.06104589 0.03353987 0.851651 1 0.03353987 0.125775 0.3343104 0 0.003205128 0.9867632 0 0.0007326007 0 0 0.8835176 0.21421 -0.1666667 0 0 0 1 0 0 1.5
350 0.05737799 0.02884038 0.860019 1 0.02884038 0.1200763 0.3437364 0 0 0.9931206 0 0.001481481 0 0 0.8858732 0.1931728 -0.1666667 0 0 0 1 0 0 1.5
351 0.06072997 0.02997974 0.8409809 1 0.02997974 0.1230009 0.3431821 0 0 0.9864432 0 0 0 0 0.8818614 0.16952 0 0 0 0 0 0 0 1.5
352 0.07109595 0.03807106 0.8242362 1 0.03807106 0.13503 0.3457514 0 0 0.9867632 0 0.0007326007 0 0 0.8816321 0.1898896 -0.1666667 0 0 0 1 0 0 1.5
353 0.06613646 0.03440665 0.8334256 1 0.03440665 0.1298822 0.3402851 0 0 0.9930435 0 0.0007407407 0 0 0.8839689 0.2390841 -0.1666667 0 0 0 1 0 0 1.5
354 0.06721886 0.03711016 0.8445469 1 0.03711016 0.132556 0.3482192 0 0.003030303 0.9840469 0 0 0 0 0.8791795 0.2212402 0 0 0 0 0 0 0 1.5
355 0.05852379 0.02853602 0.8830751 1 0.02853602 0.1199511 0.3607747 0 0 0.9899571 0 0 0 0 0.8821338 0.2301707 0 0 0 0 0 0 0 1.5
356 0.06546949 0.03444773 0.8342741 1 0.03444773 0.1300795 0.3429571 0 0 0.9899571 0 0.001498127 0 0 0.8854627 0.2391788 -0.1666667 0 0 0 1 0 0 1.5
357 0.05979803 0.02986848 0.8565558 1 0.02986848 0.1226486 0.3294404 0 0 0.9895745 0 0.0007326007 0 0 0.88397 0.2159643 -0.1666667 0 0 0 1 0 0 1.5
358 0.06344093 0.03223311 0.8182677 1 0.03223311 0.1277617 0.34308 0 0 0.9900341 0 0.0007326007 0 0 0.8887776 0.2399666 0 0 0 0 0 0 0 1.5
359 0.06582125 0.03394448 0.8397553 1 0.03394448 0.1304375 0.3550642 0 0 0.98642 0 0.0007326007 0 0 0.8858729 0.2154207 -0.1666667 0 0 0 1 0 0 1.5
360 0.06055518 0.02976554 0.8346694 1 0.02976554 0.1231585 0.3662914 0 0 0.9930435 0 0 0 0 0.8816982 0.2368091 0 0 0 0 0 0 0 1.5
361 0.06074223 0.03115289 0.8401394 1 0.03115289 0.1243499 0.3417499 0 0 0.9929755 0 0.001498127 0 0 0.8830035 0.1904465 -0.1666667 0 0 0 1 0 0 1.5
362 0.05362546 0.02998101 0.8586071 1 0.02998101 0.1229022 0.3527334 0 0.007081097 0.9792555 0 0 0 0 0.8868624 0.197555 0 0 0 0 0 0 0 1.5
363 0.06499496 0.03370967 0.836841 1 0.03370967 0.1281714 0.3468195 0 0 0.9930435 0 0.0007575758 0 0 0.8852215 0.2018431 0 0 0 0 0 0 0 1.5
364 0.064899 0.03401278 0.8179353 1 0.03401278 0.1296751 0.345462 0 0 0.9929755 0 0.001532567 0 0 0.8830211 0.2341321 0 0 0 0 0 0 0 1.5
365 0.06188778 0.03067004 0.8344058 1 0.03067004 0.124871 0.3462011 0 0 0.9895745 0 0 0 0 0.880177 0.2054099 0 0 0 0 0 0 0 1.5
366 0.0644207 0.03379945 0.854154 1 0.03379945 0.1284775 0.3390209 0 0 0.9930435 0 0.001498127 0 0 0.8852694 0.2392228 -0.1666667 0 0 0 1 0 0 1.5
367 0.06339583 0.03320311 0.8183252 1 0.03320311 0.1267634 0.3525582 0 0 0.9930435 0 0.001498127 0 0 0.8864787 0.2262906 -0.1666667 0 0 0 1 0 0 1.5
368 0.06275539 0.03195559 0.842173 1 0.03195559 0.1261296 0.336739 0 0 0.9931206 0 0.0007326007 0 0 0.8798361 0.1896324 -0.1666667 0 0 0 1 0 0 1.5
369 0.07343838 0.03936006 0.8219374 1 0.03936006 0.1363133 0.3849071 0 0 0.9865023 0 0 0 0 0.8797887 0.2272501 0 0 0 0 0 0 0 1.5
370 0.05847392 0.02850901 0.8588597 1 0.02850901 0.1198596 0.3559073 0 0 0.9898474 0 0 0 0 0.8761187 0.1870185 0 0 0 0 0 0 0 1.5
371 0.07091751 0.03798519 0.8278783 1 0.03798519 0.1346922 0.3447326 0 0 0.9898384 0 0.0007407407 0 0 0.8867763 0.2013131 -0.1666667 0 0 0 1 0 0 1.5
372 0.06361594 0.03436399 0.8356848 1 0.03436399 0.129129 0.3593312 0 0.003030303 0.9771024 0 0 0 0 0.881238 0.2238145 0 0 0 0 0 0 0 1.5
373 0.06277484 0.03184677 0.8349746 1 0.03184677 0.1266427 0.3422445 0 0 0.9930525 0 0.0007326007 0 0 0.8810432 0.1991845 -0.1666667 0 0 0 1 0 0 1.5
374 0.0540067 0.02625934 0.8565902 1 0.02625934 0.116982 0.3148284 0 0 0.9863768 0 0.001498127 0 0 0.8787488 0.1773336 -0.1666667 0 0 0 1 0 0 1.5
375 0.06852779 0.03851235 0.834441 1 0.03851235 0.1355708 0.3419512 0 0.003144654 0.9869477 0 0.0007326007 0 0 0.8813273 0.189447 -0.1666667 0 0 0 1 0 0 1.5
376 0.06683168 0.03538157 0.8484525 1 0.03538157 0.131793 0.3334652 0 0 0.9930435 0 0.001498127 0 0 0.8837227 0.2394079 -0.1666667 0 0 0 1 0 0 1.5
377 0.05364252 0.02580602 0.8394395 1 0.02580602 0.1172719 0.3243405 0 0 0.9930525 0 0.001481481 0 0 0.8879281 0.2304399 -0.1666667 0 0 0 1 0 0 1.5
378 0.07073248 0.03761562 0.8452903 1 0.03761562 0.1324674 0.3333199 0 0 0.9931206 0 0 0 0 0.8846581 0.2050266 0 0 0 0 0 0 0 1.5
379 0.06395883 0.0327448 0.8252558 1 0.0327448 0.1278191 0.351086 0 0 0.9930435 0 0.0007407407 0 0 0.8861036 0.2462211 -0.1666667 0 0 0 1 0 0 1.5
380 0.06776673 0.03548485 0.847834 1 0.03548485 0.1320579 0.3599572 0 0 0.9898474 0 0.0007326007 0 0 0.8860487 0.1845096 0 0 0 0 0 0 0 1.5
381 0.06854797 0.03571047 0.8422592 1 0.03571047 0.13135 0.3534905 0 0 0.9931264 0 0 0 0 0.882691 0.194397 0 0 0 0 0 0 0 1.5
382 0.05638624 0.02704063 0.8725903 1 0.02704063 0.1173824 0.3600333 0 0 0.9930525 0 0 0 0 0.8775757 0.2359359 0 0 0 0 0 0 0 1.5
383 0.061745 0.03074106 0.8522738 1 0.03074106 0.1240157 0.3562478 0 0 0.9929755 0 0 0 0 0.8800473 0.2434816 0 0 0 0 0 0 0 1.5
384 0.07038685 0.03765759 0.8166929 1 0.03765759 0.1338474 0.3661597 0 0 0.9865141 0 0.0007326007 0 0 0.8820958 0.2383261 -0.1666667 0 0 0 1 0 0 1.5
385 0.06846852 0.03581619 0.8376915 1 0.03581619 0.1306093 0.3542238 0 0 0.9899661 0 0 0 0 0.8767661 0.1964086 0 0 0 0 0 0 0 1.5
386 0.06935362 0.03627859 0.8386884 1 0.03627859 0.1323001 0.357064 0 0 0.9900341 0 0 0 0 0.8815501 0.1867741 0 0 0 0 0 0 0 1.5
387 0.07169706 0.03844653 0.8067163 1 0.03844653 0.1359325 0.3373272 0 0 0.9931206 0 0.0007326007 0 0 0.88417 0.1766061 -0.1666667 0 0 0 1 0 0 1.5
388 0.07150038 0.03786078 0.8292643 1 0.03786078 0.1345584 0.3458093 0 0 0.9859979 0 0 0 0 0.8820674 0.2393204 0 0 0 0 0 0 0 1.5
389 0.07155521 0.03811951 0.8528893 1 0.03811951 0.1337428 0.3752552 0 0 0.9899893 0 0 0 0 0.8828521 0.2223609 0 0 0 0 0 0 0 1.5
390 0.06557694 0.03364254 0.8336691 1 0.03364254 0.1277376 0.348032 0 0 0.990108 0 0 0 0 0.8792746 0.1971493 0 0 0 0 0 0 0 1.5
391 0.06454032 0.03542789 0.8364689 1 0.03542789 0.1309425 0.3646801 0 0.003623188 0.9761249 0 0 0 0 0.8853972 0.285913 -0.1666667 0 0 0 1 0 0 1.5
392 0.0637309 0.03368949 0.8464379 1 0.03368949 0.1286516 0.3516172 0 0 0.9834372 0 0.00212149 0 0 0.8809934 0.2434149 -0.1666667 0 0 0 1 0 0 1.5
393 0.07390762 0.03948277 0.8180666 1 0.03948277 0.1376994 0.3671989 0 0 0.9899265 0 0 0 0 0.8791211 0.2038163 0 0 0 0 0 0 0 1.5
394 0.06499412 0.03552182 0.8467687 1 0.03552182 0.1300104 0.3557248 0 0.003030303 0.9811478 0 0 0 0 0.8794509 0.2111754 0 0 0 0 0 0 0 1.5
395 0.07174718 0.03796094 0.8404346 1 0.03796094 0.135145 0.3656688 0 0 0.9898474 0 0 0 0 0.8771664 0.1871493 0 0 0 0 0 0 0 1.5
396 0.06475033 0.03337847 0.830864 1 0.03337847 0.1284178 0.3508058 0 0 0.9867632 0 0.0007326007 0 0 0.8849686 0.1897066 -0.1666667 0 0 0 1 0 0 1.5
397 0.06962433 0.0366098 0.8515874 1 0.0366098 0.1320581 0.3617317 0 0 0.99004 0 0 0 0 0.8777977 0.2300271 0 0 0 0 0 0 0 1.5
398 0.06913201 0.03589766 0.8285645 1 0.03589766 0.1329374 0.3405836 0 0 0.9900341 0 0 0 0 0.8894149 0.1885031 0 0 0 0 0 0 0 1.5
399 0.07112888 0.03798763 0.8257562 1 0.03798763 0.1355279 0.3742629 0 0 0.9897703 0 0.0007407407 0 0 0.8819445 0.1953588 0 0 0 0 0 0 0 1.5
400 0.06390054 0.0327579 0.8426506 1 0.0327579 0.1275335 0.3449655 0 0 0.9867519 0 0.0007407407 0 0 0.8838591 0.1766792 -0.1666667 0 0 0 1 0 0 1.5
401 0.07157952 0.03792004 0.8108823 1 0.03792004 0.1346379 0.3426886 0 0 0.9798214 0 0 0 0 0.8802516 0.1728225 0 0 0 0 0 0 0 1.5
402 0.07233894 0.0386169 0.8257601 1 0.0386169 0.1348881 0.3596014 0 0 0.9899213 0 0 0 0 0.8799642 0.2473701 0 0 0 0 0 0 0 1.5
403 0.06778165 0.03579793 0.8228197 1 0.03579793 0.1308653 0.3370375 0 0 0.9930525 0 0.0007326007 0 0 0.880056 0.1898445 -0.1666667 0 0 0 1 0 0 1.5
404 0.05984266 0.0322325 0.8188339 1 0.0322325 0.1272281 0.3395752 0 0.003472222 0.9863178 0 0.0007246377 0 0 0.8856774 0.2025109 0 0 0 0 0 0 0 1.5
405 0.07447515 0.04007793 0.8066826 1 0.04007793 0.1375889 0.3770704 0 0 0.9863013 0 0 0 0 0.8818134 0.2532089 0 0 0 0 0 0 0 1.5
406 0.06954644 0.03650744 0.8356859 1 0.03650744 0.132156 0.3336899 0 0 0.9931206 0 0 0 0 0.8838936 0.2181963 0 0 0 0 0 0 0 1.5
407 0.07441863 0.04033796 0.7852257 1 0.04033796 0.1392213 0.3307196 0 0 0.9864598 0 0.0007246377 0 0 0.8759862 0.1978562 -0.1666667 0 0 0 1 0 0 1.5
408 0.06498092 0.0357892 0.8214831 1 0.0357892 0.1318185 0.3541639 0 0.003030303 0.9812158 0 0.0007326007 0 0 0.8805482 0.1428464 -0.1666667 0 0 0 1 0 0 1.5
409 0.06288616 0.03193097 0.8288765 1 0.03193097 0.126817 0.3382046 0 0 0.986087 0 0.0007490637 0 0 0.8740368 0.1195532 0 0 0 0 0 0 0 1.5
410 0.0627173 0.03200533 0.8320217 1 0.03200533 0.1257783 0.3417321 0 0 0.9930525 0 0.0007326007 0 0 0.8819345 0.1897066 -0.1666667 0 0 0 1 0 0 1.5
411 0.07027029 0.03756332 0.8227558 1 0.03756332 0.1337909 0.3346566 0 0 0.9895741 0 0.0007407407 0 0 0.8819861 0.1998816 -0.1666667 0 0 0 1 0 0 1.5
412 0.06667248 0.03446299 0.8040813 1 0.03446299 0.1317684 0.3457104 0 0 0.9868313 0 0.0007326007 0 0 0.8871195 0.1763875 -0.1666667 0 0 0 1 0 0 1.5
413 0.05314964 0.02984465 0.8365146 1 0.02984465 0.1226179 0.358621 0 0.006616876 0.9799999 0 0.0007326007 0 0 0.8825104 0.1977996 0 0 0 0 0 0 0 1.5
414 0.06965051 0.03667242 0.8160174 1 0.03667242 0.1348428 0.3484329 0 0 0.9898474 0 0.0007326007 0 0 0.8853895 0.2232902 -0.1666667 0 0 0 1 0 0 1.5
415 0.06590246 0.03400631 0.8310521 1 0.03400631 0.1305476 0.3437045 0 0 0.9929755 0 0.0007407407 0 0 0.8817877 0.1905265 -0.1666667 0 0 0 1 0 0 1.5
```

</details>

<details><summary>Mode 3 · 416 states</summary>

```text
id F R H ok J repel N Npen rep3 D2 Dpen cross emptyPen Hpen noE meter rhyme E0 575 pairs bad short empty peak
0 0.008757248 0.002090306 0.9665352 1 0.002090306 0.04635376 0.3138989 0 0.003472222 0.9827067 0 0.001449275 0 0 0.8815138 0.1618434 0 0 0 0 0 0 0 1.5
1 0.01235832 0.001376294 0.9980759 1 0.001376294 0.0439281 0.3307757 0 0 0.9758783 0 0 0 0 0.8810573 0.120298 0 0 0 0 0 0 0 1.386292
2 0.01769302 0.006324878 1.117932 1 0.006324878 0.04547256 0.3532687 0 0 0.9758273 0 0 0 0 0.8790945 0.1709833 -0.25 0 0 0 2 0 0 1.5
3 0.01185129 0.001653463 1.031782 1 0.001653463 0.046439 0.3404357 0 0 0.9895803 0 0.001411923 0 0 0.8749931 0.1685161 0 0 0 0 0 0 0 1.5
4 0.0119285 0.001490658 1.002335 1 0.001490658 0.04464993 0.321522 0 0 0.9827689 0 0.0007246377 0 0 0.8845898 0.284498 0 0 0 0 0 0 0 1.5
5 0.01207804 0.001674326 1.049633 1 0.001674326 0.04451342 0.3530841 0 0 0.9896483 0 0.0007246377 0 0 0.8827136 0.224033 0 0 0 0 0 0 0 1.5
6 0.01142992 0.001720217 1.012646 1 0.001720217 0.04469962 0.3341067 0 0 0.9788679 0 0.001465201 0 0 0.8793071 0.202526 0 0 0 0 0 0 0 1.239381
7 0.012268 0.0009612163 0.9823885 1 0.0009612163 0.04522713 0.330974 0 0 0.9798871 0 0 0 0 0.8864367 0.1695215 0 0 0 0 0 0 0 1.5
8 0.01480427 0.004710326 1.069308 1 0.004710326 0.04327431 0.3242624 0 0 0.9861022 0 0.0007246377 0 0 0.8875093 0.2639102 0 0 0 0 0 0 0 1.5
9 0.01525819 0.004209447 1.041869 1 0.004209447 0.04419496 0.3193591 0 0 0.9897192 0 0 0 0 0.8835259 0.1939756 -0.1666667 0 0 0 1 0 0 1.5
10 0.01181928 0.002140853 1.027363 1 0.002140853 0.04457452 0.3341047 0 0 0.9817575 0 0.001465201 0 0 0.8858868 0.2185455 0 0 0 0 0 0 0 1.32444
11 0.01389091 0.004080142 1.001266 1 0.004080142 0.0451046 0.3222508 0 0 0.9928307 0 0.001465378 0 0 0.8893398 0.1713549 0 0 0 0 0 0 0 1.328795
12 0.008631999 0.002197283 1.054133 1 0.002197283 0.04420707 0.3286171 0 0.003205128 0.9835477 0 0.001411923 0 0 0.8726257 0.1584954 0 0 0 0 0 0 0 1.5
13 0.01212296 0.002279349 1.037391 1 0.002279349 0.04523523 0.3436665 0 0 0.9852297 0 0.001465201 0 0 0.8728393 0.2263183 0 0 0 0 0 0 0 1.5
14 0.01195265 0.001348592 1.025194 1 0.001348592 0.04531478 0.3283835 0 0 0.9896483 0 0.0007246377 0 0 0.8840754 0.2745074 0 0 0 0 0 0 0 1.468422
15 0.0116221 0.0009346715 1.011319 1 0.0009346715 0.04564826 0.3346137 0 0 0.9790577 0 0.0007246377 0 0 0.8764085 0.2113315 0 0 0 0 0 0 0 1.5
16 0.01369059 0.00229985 1.035395 1 0.00229985 0.04556294 0.3270529 0 0 0.9861731 0 0 0 0 0.8838793 0.2397446 -0.1666667 0 0 0 1 0 0 1.5
17 0.01575433 0.006070349 1.075209 1 0.006070349 0.04456629 0.3454133 0 0 0.9858833 0 0.001457587 0 0 0.8805322 0.177289 0 0 0 0 0 0 0 1.5
18 0.01190597 0.002277779 1.041689 1 0.002277779 0.04437356 0.3346711 0 0 0.9759662 0 0.001465201 0 0 0.8784986 0.2566657 0 0 0 0 0 0 0 1.5
19 0.01152839 0.00217803 1.019691 1 0.00217803 0.04326223 0.3142692 0 0 0.9861022 0 0.001465201 0 0 0.8886751 0.24037 0 0 0 0 0 0 0 1.5
20 0.017892 0.007079826 1.11447 1 0.007079826 0.0432487 0.3479081 0 0 0.9860284 0 0 0 0 0.8767838 0.1734775 -0.25 0 0 0 2 0 0 1.5
21 0.01087566 0.002164128 1.066373 1 0.002164128 0.04345028 0.3408595 0 0 0.9797052 0 0.00215104 0 0 0.8830154 0.2187832 0 0 0 0 0 0 0 1.235036
22 0.01297956 0.001951718 0.9793977 1 0.001951718 0.04411137 0.3234097 0 0 0.9897872 0 0 0 0 0.8810414 0.1942392 -0.1666667 0 0 0 1 0 0 1.5
23 0.01319045 0.003475917 1.057968 1 0.003475917 0.04175666 0.3159001 0 0 0.986247 0 0.0007246377 0 0 0.8851725 0.227376 0 0 0 0 0 0 0 1.5
24 0.01273395 0.003667126 1.079705 1 0.003667126 0.04212809 0.3405295 0 0 0.9826329 0 0.001465201 0 0 0.8800524 0.2115408 0 0 0 0 0 0 0 1.5
25 0.01429975 0.00408551 1.054754 1 0.00408551 0.04375552 0.3319483 0 0 0.986247 0 0.0007246377 0 0 0.8757489 0.161612 0 0 0 0 0 0 0 1.5
26 0.01476104 0.004189025 1.047239 1 0.004189025 0.0451866 0.3152369 0 0 0.9827039 0 0.0007246377 0 0 0.8824493 0.2514194 0 0 0 0 0 0 0 1.5
27 0.01308615 0.003137282 0.9691093 1 0.003137282 0.04565698 0.3245582 0 0 0.9826238 0 0.001465378 0 0 0.8851216 0.1614454 0 0 0 0 0 0 0 1.5
28 0.02349689 0.0120033 1.136233 1 0.0120033 0.04597438 0.316602 0 0 0.9827689 0 0 0 0 0.8851441 0.182097 -0.25 0 0 0 2 0 0 1.5
29 0.01158039 0.00213705 1.055245 1 0.00213705 0.04357048 0.3290267 0 0 0.9791637 0 0.001449275 0 0 0.880782 0.1614476 0 0 0 0 0 0 0 1.5
30 0.01502949 0.004890203 1.085278 1 0.004890203 0.04345568 0.3271243 0 0 0.9896483 0 0.0007246377 0 0 0.8781817 0.2150326 0 0 0 0 0 0 0 1.5
31 0.01639611 0.005174566 1.092823 1 0.005174566 0.04488619 0.3445624 0 0 0.986558 0 0 0 0 0.8840569 0.1741139 0 0 0 0 0 0 0 1.5
32 0.02314162 0.01238312 1.15011 1 0.01238312 0.04578313 0.3220889 0 0 0.9865037 0 0.0006872852 0 0 0.8809415 0.1374027 -0.1666667 0 0 0 1 0 0 1.5
33 0.0177905 0.007813027 1.121862 1 0.007813027 0.04577071 0.3571053 0 0 0.9756884 0 0.001465201 0 0 0.8775433 0.2145753 -0.08333333 0 0 0 1 0 0 1.5
34 0.01383489 0.004426605 1.103846 1 0.004426605 0.04349395 0.3522287 0 0 0.9856477 0 0.001465201 0 0 0.8723529 0.2215401 0 0 0 0 0 0 0 1.5
35 0.01763209 0.006413002 1.09767 1 0.006413002 0.04487635 0.33139 0 0 0.9863693 0 0 0 0 0.8844626 0.1411055 -0.1666667 0 0 0 1 0 0 1.5
36 0.0146915 0.004947994 1.098066 1 0.004947994 0.04483483 0.3396272 0 0 0.978845 0 0.001465201 0 0 0.8709337 0.2387151 0 0 0 0 0 0 0 1.5
37 0.01496679 0.004510703 1.091877 1 0.004510703 0.04457348 0.3384726 0 0 0.9766259 0 0.0006872852 0 0 0.8801826 0.1215133 -0.1666667 0 0 0 1 0 0 1.5
38 0.0224443 0.011022 1.130159 1 0.011022 0.04568918 0.3169683 0 0 0.9861022 0 0 0 0 0.8833735 0.1411392 -0.1666667 0 0 0 1 0 0 1.5
39 0.02034886 0.009903089 1.113548 1 0.009903089 0.04461998 0.3687607 0 0 0.9862411 0 0.0007092199 0 0 0.8820305 0.1747885 0 0 0 0 0 0 0 1.5
40 0.02303359 0.01107882 1.123137 1 0.01107882 0.0478191 0.355102 0 0 0.9826954 0 0 0 0 0.8742907 0.1822071 -0.08333333 0 0 0 1 0 0 1.5
41 0.02573543 0.01443429 1.14027 1 0.01443429 0.0479537 0.3203296 0 0 0.9899759 0 0.0006872852 0 0 0.8832083 0.1631838 -0.1666667 0 0 0 1 0 0 1.5
42 0.01601045 0.006584985 1.113666 1 0.006584985 0.04349897 0.3352567 0 0 0.9895095 0 0.001449275 0 0 0.8741011 0.2349202 0 0 0 0 0 0 0 1.5
43 0.0176448 0.006208823 1.083768 1 0.006208823 0.04574392 0.3349864 0 0 0.9830385 0 0 0 0 0.8891927 0.1733177 -0.1666667 0 0 0 1 0 0 1.5
44 0.02163184 0.01047042 1.131876 1 0.01047042 0.04464569 0.3123143 0 0 0.986315 0 0 0 0 0.8852598 0.179929 -0.25 0 0 0 2 0 0 1.5
45 0.01787289 0.008444036 1.116623 1 0.008444036 0.043421 0.3821433 0 0 0.9831124 0 0.001426392 0 0 0.8672822 0.1896634 0 0 0 0 0 0 0 1.5
46 0.01592431 0.00647255 1.094548 1 0.00647255 0.04366783 0.3325119 0 0 0.9824911 0 0.001465201 0 0 0.8751251 0.2021195 0 0 0 0 0 0 0 1.5
47 0.02065892 0.009924203 1.123326 1 0.009924203 0.04580626 0.3256621 0 0 0.9895745 0 0.0007168459 0 0 0.8794145 0.1180199 -0.1666667 0 0 0 1 0 0 1.5
48 0.02100828 0.01019851 1.134546 1 0.01019851 0.04616951 0.3381325 0 0 0.9820641 0 0.0007326007 0 0 0.8811696 0.1420397 0 0 0 0 0 0 0 1.5
49 0.02433562 0.01230582 1.139355 1 0.01230582 0.04811918 0.32951 0 0 0.9864952 0 0 0 0 0.8794714 0.138478 0 0 0 0 0 0 0 1.5
50 0.02372334 0.01274686 1.126245 1 0.01274686 0.04674278 0.3196325 0 0 0.976233 0 0.0007092199 0 0 0.8868326 0.179345 -0.1666667 0 0 0 1 0 0 1.5
51 0.02363651 0.0126067 1.129354 1 0.0126067 0.04686838 0.3283736 0 0 0.9866426 0 0.0006872852 0 0 0.8745519 0.1148729 -0.1666667 0 0 0 1 0 0 1.5
52 0.01832282 0.006771541 1.101498 1 0.006771541 0.04620511 0.3548556 0 0 0.9758273 0 0 0 0 0.8792598 0.1717716 -0.25 0 0 0 2 0 0 1.5
53 0.01991056 0.009696306 1.119966 1 0.009696306 0.04671783 0.3217933 0 0 0.9858895 0 0.001465201 0 0 0.8754701 0.1781469 0 0 0 0 0 0 0 1.5
54 0.02495963 0.01336393 1.143395 1 0.01336393 0.04638279 0.3368629 0 0 0.9861022 0 0 0 0 0.8858037 0.1951415 -0.3333333 0 0 0 3 0 0 1.5
55 0.02501276 0.01529949 1.143241 1 0.01529949 0.04716323 0.32801 0 0 0.9795562 0 0.002077532 0 0 0.8799818 0.165891 -0.1666667 0 0 0 1 0 0 1.5
56 0.02299224 0.01195845 1.134756 1 0.01195845 0.04703369 0.3501727 0 0 0.9828428 0 0.0007246377 0 0 0.8738321 0.148336 -0.1666667 0 0 0 1 0 0 1.5
57 0.02590045 0.01427888 1.153693 1 0.01427888 0.04935364 0.3715687 0 0 0.9793704 0 0.0007168459 0 0 0.8845846 0.1982803 0 0 0 0 0 0 0 1.5
58 0.01763455 0.007534774 1.109895 1 0.007534774 0.04314824 0.3453564 0 0 0.9832272 0 0.0006872852 0 0 0.8732787 0.1179731 0 0 0 0 0 0 0 1.5
59 0.02451683 0.01333616 1.127957 1 0.01333616 0.04759003 0.3402417 0 0 0.9863178 0 0.0007168459 0 0 0.8858406 0.1990774 -0.1666667 0 0 0 1 0 0 1.5
60 0.02413623 0.01267807 1.134383 1 0.01267807 0.04866956 0.341163 0 0 0.9829051 0 0.0007092199 0 0 0.8731508 0.135393 0 0 0 0 0 0 0 1.5
61 0.02735931 0.01532975 1.138024 1 0.01532975 0.04811827 0.3438649 0 0 0.986315 0 0 0 0 0.8811195 0.1842819 -0.1666667 0 0 0 1 0 0 1.5
62 0.02131586 0.009983899 1.127855 1 0.009983899 0.04532786 0.3214001 0 0 0.9863719 0 0 0 0 0.8847551 0.155915 0 0 0 0 0 0 0 1.5
63 0.02615056 0.01507899 1.158571 1 0.01507899 0.04718483 0.3344453 0 0 0.9861022 0 0.0007246377 0 0 0.8826474 0.2199024 -0.08333333 0 0 0 1 0 0 1.5
64 0.02958952 0.01742583 1.159714 1 0.01742583 0.04865478 0.3380369 0 0 0.9862411 0 0 0 0 0.8868331 0.208266 -0.25 0 0 0 2 0 0 1.5
65 0.02212393 0.01084032 1.124509 1 0.01084032 0.04788357 0.3476041 0 0 0.9830285 0 0.0006872852 0 0 0.8757399 0.1332489 -0.1666667 0 0 0 1 0 0 1.5
66 0.03016661 0.01753954 1.139741 1 0.01753954 0.05050827 0.321014 0 0 0.9827689 0 0 0 0 0.8854729 0.1820033 -0.25 0 0 0 2 0 0 1.5
67 0.02470959 0.01318249 1.155025 1 0.01318249 0.0461084 0.3352267 0 0 0.9864539 0 0 0 0 0.876822 0.1500058 -0.1666667 0 0 0 1 0 0 1.5
68 0.02177199 0.01430421 1.145263 1 0.01430421 0.04604136 0.3326452 0 0.003333333 0.9764345 0 0.0007092199 0 0 0.8871908 0.1755778 0 0 0 0 0 0 0 1.5
69 0.02592234 0.01373224 1.128534 1 0.01373224 0.04876039 0.3645993 0 0 0.9766308 0 0 0 0 0.8794133 0.1564901 0 0 0 0 0 0 0 1.5
70 0.03066192 0.01834054 1.162031 1 0.01834054 0.0492855 0.3347353 0 0 0.9862411 0 0 0 0 0.8866718 0.208266 -0.25 0 0 0 2 0 0 1.5
71 0.02482137 0.01333542 1.146137 1 0.01333542 0.0459438 0.3371558 0 0 0.9797052 0 0 0 0 0.875873 0.1842243 -0.08333333 0 0 0 1 0 0 1.5
72 0.02573695 0.01450084 1.13638 1 0.01450084 0.04769357 0.3274036 0 0 0.9865037 0 0.0006872852 0 0 0.8835403 0.1364925 -0.1666667 0 0 0 1 0 0 1.5
73 0.02315653 0.01172965 1.126702 1 0.01172965 0.04570751 0.3152553 0 0 0.9895745 0 0 0 0 0.8817305 0.1561012 -0.1666667 0 0 0 1 0 0 1.5
74 0.02237168 0.01144871 1.135376 1 0.01144871 0.04652878 0.3269 0 0 0.9863065 0 0.0007092199 0 0 0.8823494 0.1192393 0 0 0 0 0 0 0 1.5
75 0.0313614 0.01870418 1.170646 1 0.01870418 0.0506289 0.3266223 0 0 0.9861022 0 0 0 0 0.8823265 0.1782599 -0.1666667 0 0 0 1 0 0 1.5
76 0.02395594 0.01236543 1.120354 1 0.01236543 0.04908313 0.3345196 0 0 0.9769138 0 0.0006802721 0 0 0.8895373 0.1749183 -0.3333333 0 0 0 2 0 0 1.5
77 0.02490149 0.01390716 1.150803 1 0.01390716 0.04672646 0.3281246 0 0 0.9899759 0 0.0006872852 0 0 0.8827229 0.162742 -0.1666667 0 0 0 1 0 0 1.5
78 0.01810444 0.007691303 1.109826 1 0.007691303 0.04455109 0.3304814 0 0 0.98263 0 0.0007246377 0 0 0.8827187 0.1601904 -0.1666667 0 0 0 1 0 0 1.5
79 0.02426707 0.01318134 1.118736 1 0.01318134 0.04709203 0.3189887 0 0 0.9899759 0 0.0006872852 0 0 0.8809916 0.1334228 -0.1666667 0 0 0 1 0 0 1.5
80 0.02808059 0.01650911 1.148637 1 0.01650911 0.0491845 0.3473675 0 0 0.9859446 0 0.0007246377 0 0 0.885672 0.2398509 -0.1666667 0 0 0 1 0 0 1.5
81 0.03015728 0.01861344 1.183703 1 0.01861344 0.0489245 0.3281246 0 0 0.9899759 0 0.0006872852 0 0 0.8827229 0.162742 -0.1666667 0 0 0 1 0 0 1.5
82 0.03205396 0.01964296 1.171732 1 0.01964296 0.049644 0.3336249 0 0 0.9862411 0 0 0 0 0.8865043 0.2083597 -0.25 0 0 0 2 0 0 1.5
83 0.0332754 0.02065634 1.181859 1 0.02065634 0.05047623 0.3661778 0 0 0.9795663 0 0 0 0 0.8830878 0.1868634 -0.08333333 0 0 0 1 0 0 1.5
84 0.03095519 0.01818513 1.152622 1 0.01818513 0.05108026 0.3267104 0 0 0.9895745 0 0 0 0 0.8835277 0.2040596 -0.1666667 0 0 0 1 0 0 1.5
85 0.03178275 0.01900471 1.156861 1 0.01900471 0.05111217 0.3457605 0 0 0.9860284 0 0 0 0 0.8790023 0.183083 -0.1666667 0 0 0 1 0 0 1.5
86 0.0291929 0.01693991 1.161827 1 0.01693991 0.04901197 0.3246788 0 0 0.9861022 0 0 0 0 0.8820837 0.1777402 -0.1666667 0 0 0 1 0 0 1.5
87 0.03709785 0.02461657 1.20885 1 0.02461657 0.05282368 0.3550563 0 0 0.9831099 0 0.0007246377 0 0 0.8819585 0.2354024 -0.25 0 0 0 2 0 0 1.5
88 0.0181516 0.009714255 1.12809 1 0.009714255 0.0449006 0.3351499 0 0 0.9831704 0 0.002787809 0 0 0.8744467 0.1872891 0 0 0 0 0 0 0 1.5
89 0.03362519 0.02083682 1.182501 1 0.02083682 0.05115349 0.3380369 0 0 0.9862411 0 0 0 0 0.8868331 0.208266 -0.25 0 0 0 2 0 0 1.5
90 0.03103245 0.01861909 1.16217 1 0.01861909 0.04965345 0.3718965 0 0 0.9863859 0 0 0 0 0.8853201 0.2382399 -0.08333333 0 0 0 1 0 0 1.5
91 0.03376923 0.0211151 1.188975 1 0.0211151 0.0506165 0.3374467 0 0 0.9829137 0 0 0 0 0.8865378 0.1960009 -0.25 0 0 0 2 0 0 1.5
92 0.03136451 0.02072228 1.164582 1 0.02072228 0.05071024 0.3419216 0 0 0.9835657 0 0.002035324 0 0 0.8788627 0.1899759 -0.1666667 0 0 0 1 0 0 1.5
93 0.03400385 0.02109256 1.160449 1 0.02109256 0.05164518 0.3501527 0 0 0.9863859 0 0 0 0 0.8846379 0.2067721 -0.25 0 0 0 2 0 0 1.5
94 0.03181154 0.01895359 1.150168 1 0.01895359 0.0514318 0.3630017 0 0 0.9795663 0 0 0 0 0.8823113 0.1824136 -0.08333333 0 0 0 1 0 0 1.5
95 0.02756857 0.01542351 1.127824 1 0.01542351 0.04858026 0.3306315 0 0 0.9860284 0 0 0 0 0.8857402 0.2068654 -0.1666667 0 0 0 1 0 0 1.5
96 0.03000687 0.01750841 1.176434 1 0.01750841 0.04999384 0.3128899 0 0 0.986315 0 0 0 0 0.8844707 0.1842972 -0.1666667 0 0 0 1 0 0 1.5
97 0.03339164 0.02097079 1.184983 1 0.02097079 0.04968342 0.3667072 0 0 0.9897872 0 0 0 0 0.8802166 0.1788399 -0.25 0 0 0 2 0 0 1.5
98 0.0362859 0.02409855 1.183574 1 0.02409855 0.05152721 0.3686534 0 0 0.9799756 0 0.0006944444 0 0 0.8805629 0.2093806 -0.25 0 0 0 2 0 0 1.5
99 0.03795502 0.02456928 1.192281 1 0.02456928 0.05354298 0.3508815 0 0 0.9863859 0 0 0 0 0.8864395 0.2105446 -0.1666667 0 0 0 1 0 0 1.5
100 0.02517744 0.01325072 1.147598 1 0.01325072 0.04770687 0.3209772 0 0 0.9861022 0 0 0 0 0.8808994 0.1785285 -0.1666667 0 0 0 1 0 0 1.5
101 0.03574686 0.02340756 1.197381 1 0.02340756 0.05216421 0.3384318 0 0 0.9830385 0 0.0007017544 0 0 0.8823405 0.2292099 -0.1666667 0 0 0 1 0 0 1.5
102 0.02654496 0.01431412 1.145756 1 0.01431412 0.04892336 0.3128899 0 0 0.986315 0 0 0 0 0.8844707 0.1842972 -0.1666667 0 0 0 1 0 0 1.5
103 0.02943481 0.01738666 1.15945 1 0.01738666 0.04819259 0.3158626 0 0 0.986315 0 0 0 0 0.8838534 0.1797365 -0.25 0 0 0 2 0 0 1.5
104 0.02763388 0.0156189 1.162034 1 0.0156189 0.04805993 0.3227081 0 0 0.9895745 0 0 0 0 0.8842418 0.2048479 -0.1666667 0 0 0 1 0 0 1.5
105 0.03621852 0.02320561 1.178253 1 0.02320561 0.05205165 0.347374 0 0 0.983036 0 0 0 0 0.8845704 0.2132106 -0.25 0 0 0 2 0 0 1.5
106 0.03074111 0.01880863 1.171939 1 0.01880863 0.0505973 0.3336757 0 0 0.9861731 0 0.0007168459 0 0 0.8798697 0.2309147 -0.1666667 0 0 0 1 0 0 1.5
107 0.02931801 0.01699601 1.170768 1 0.01699601 0.04928801 0.3434455 0 0 0.9794924 0 0 0 0 0.8818448 0.2353943 -0.1666667 0 0 0 1 0 0 1.5
108 0.02799868 0.01593422 1.171417 1 0.01593422 0.04825785 0.3626484 0 0 0.9858708 0 0 0 0 0.8870438 0.2090008 -0.25 0 0 0 2 0 0 1.5
109 0.03798562 0.02456361 1.186822 1 0.02456361 0.05368805 0.3614983 0 0 0.9897872 0 0 0 0 0.8754529 0.1979253 -0.25 0 0 0 2 0 0 1.5
110 0.03560668 0.02337872 1.194805 1 0.02337872 0.05168962 0.3823342 0 0 0.983377 0 0.0006944444 0 0 0.8779099 0.2334503 -0.08333333 0 0 0 1 0 0 1.5
111 0.03107982 0.01935579 1.151258 1 0.01935579 0.04979466 0.3585071 0 0 0.9829137 0 0.0007246377 0 0 0.8835845 0.2356822 -0.25 0 0 0 2 0 0 1.5
112 0.03844592 0.02479057 1.203425 1 0.02479057 0.05462142 0.326687 0 0 0.9862411 0 0 0 0 0.8843303 0.1834588 -0.1666667 0 0 0 1 0 0 1.5
113 0.03652973 0.02351377 1.185552 1 0.02351377 0.05206381 0.3464488 0 0 0.9861731 0 0 0 0 0.8847294 0.2045833 -0.1666667 0 0 0 1 0 0 1.5
114 0.03958801 0.02661664 1.201332 1 0.02661664 0.05478402 0.3417696 0 0 0.986315 0 0.0007246377 0 0 0.8844425 0.2351585 -0.25 0 0 0 2 0 0 1.5
115 0.03466496 0.02167111 1.191308 1 0.02167111 0.05197541 0.3621628 0 0 0.9833141 0 0 0 0 0.8830305 0.2182276 -0.1666667 0 0 0 1 0 0 1.5
116 0.03253714 0.01986351 1.178157 1 0.01986351 0.05069452 0.3340093 0 0 0.9897872 0 0 0 0 0.8780418 0.1767775 -0.25 0 0 0 2 0 0 1.5
117 0.04124455 0.02745373 1.206102 1 0.02745373 0.05516328 0.3554717 0 0 0.983377 0 0 0 0 0.8780908 0.2016373 -0.25 0 0 0 2 0 0 1.5
118 0.03708664 0.02362825 1.196261 1 0.02362825 0.05383357 0.3342119 0 0 0.9895745 0 0 0 0 0.8797865 0.205128 -0.1666667 0 0 0 1 0 0 1.5
119 0.03423227 0.02118298 1.182771 1 0.02118298 0.05219715 0.3468583 0 0 0.9793704 0 0 0 0 0.8816616 0.1785074 -0.1666667 0 0 0 1 0 0 1.5
120 0.03559516 0.02247731 1.200905 1 0.02247731 0.05247138 0.3441411 0 0 0.9897872 0 0 0 0 0.8792863 0.2067778 -0.25 0 0 0 2 0 0 1.5
121 0.03701741 0.02357447 1.188492 1 0.02357447 0.05377177 0.3388182 0 0 0.9828232 0 0 0 0 0.8831751 0.2070579 -0.1666667 0 0 0 1 0 0 1.5
122 0.03715068 0.02391554 1.198518 1 0.02391554 0.05294054 0.3514781 0 0 0.9894169 0 0 0 0 0.8850376 0.2062887 -0.25 0 0 0 2 0 0 1.5
123 0.03432607 0.02104791 1.158596 1 0.02104791 0.05311266 0.3728584 0 0 0.982968 0 0 0 0 0.8804599 0.2069303 -0.1666667 0 0 0 1 0 0 1.5
124 0.03738748 0.02444179 1.18676 1 0.02444179 0.05178276 0.3608368 0 0 0.9828398 0 0 0 0 0.8854241 0.209039 -0.25 0 0 0 2 0 0 1.5
125 0.03676576 0.0236596 1.183123 1 0.0236596 0.05242464 0.3803686 0 0 0.983036 0 0 0 0 0.8790431 0.2039802 -0.25 0 0 0 2 0 0 1.5
126 0.03456155 0.02152573 1.166115 1 0.02152573 0.05214329 0.3336724 0 0 0.9827009 0 0 0 0 0.8842902 0.1780714 -0.1666667 0 0 0 1 0 0 1.5
127 0.02653114 0.01515681 1.15881 1 0.01515681 0.0483647 0.3403903 0 0 0.9861731 0 0.0007168459 0 0 0.8798891 0.222957 -0.1666667 0 0 0 1 0 0 1.5
128 0.04396047 0.03025325 1.219105 1 0.03025325 0.05769623 0.3595621 0 0 0.9829845 0 0.0007168459 0 0 0.8823323 0.232643 -0.25 0 0 0 2 0 0 1.5
129 0.03537637 0.02222688 1.182449 1 0.02222688 0.05259796 0.324422 0 0 0.9895745 0 0 0 0 0.8854661 0.2041533 -0.1666667 0 0 0 1 0 0 1.5
130 0.03903178 0.02564579 1.218663 1 0.02564579 0.05354395 0.3318274 0 0 0.9897872 0 0 0 0 0.8865589 0.2055538 -0.25 0 0 0 2 0 0 1.5
131 0.0352552 0.02289571 1.213879 1 0.02289571 0.05221572 0.3581208 0 0 0.9798309 0 0.0006944444 0 0 0.8826563 0.235851 -0.25 0 0 0 2 0 0 1.5
132 0.03049211 0.0186309 1.172769 1 0.0186309 0.05025184 0.3232471 0 0 0.9797791 0 0.0007017544 0 0 0.8825357 0.2106611 -0.1666667 0 0 0 1 0 0 1.5
133 0.03421936 0.02117636 1.184759 1 0.02117636 0.052172 0.3332714 0 0 0.9895745 0 0 0 0 0.8811388 0.2045241 -0.1666667 0 0 0 1 0 0 1.5
134 0.04422746 0.03011243 1.201782 1 0.03011243 0.05646012 0.3881387 0 0 0.9831807 0 0 0 0 0.8806909 0.2247154 -0.08333333 0 0 0 1 0 0 1.5
135 0.02519255 0.01331475 1.165698 1 0.01331475 0.0475112 0.3296866 0 0 0.9897872 0 0 0 0 0.8763825 0.162034 -0.1666667 0 0 0 1 0 0 1.5
136 0.03286434 0.02071774 1.186608 1 0.02071774 0.05145376 0.357156 0 0 0.9861731 0 0.0007168459 0 0 0.8768911 0.2340834 -0.1666667 0 0 0 1 0 0 1.5
137 0.0288053 0.01628808 1.163183 1 0.01628808 0.05006889 0.3181063 0 0 0.986315 0 0 0 0 0.8812108 0.1797365 -0.25 0 0 0 2 0 0 1.5
138 0.03946796 0.0258014 1.200602 1 0.0258014 0.05466622 0.3558339 0 0 0.9897872 0 0 0 0 0.8866204 0.2108548 -0.1666667 0 0 0 1 0 0 1.5
139 0.03024658 0.0178963 1.185137 1 0.0178963 0.04940112 0.3142419 0 0 0.9895745 0 0 0 0 0.8801175 0.17548 -0.1666667 0 0 0 1 0 0 1.5
140 0.03644618 0.02318509 1.186602 1 0.02318509 0.05304439 0.3609776 0 0 0.9897872 0 0 0 0 0.8821847 0.2057041 -0.25 0 0 0 2 0 0 1.5
141 0.03232046 0.01935408 1.181904 1 0.01935408 0.05186554 0.3371823 0 0 0.9797052 0 0 0 0 0.8758725 0.1918304 -0.1666667 0 0 0 1 0 0 1.5
142 0.03329484 0.02103986 1.183769 1 0.02103986 0.05188731 0.3395467 0 0 0.9861731 0 0.0007168459 0 0 0.8822733 0.2427323 -0.1666667 0 0 0 1 0 0 1.5
143 0.03795915 0.02455104 1.182247 1 0.02455104 0.05363247 0.3396963 0 0 0.9863693 0 0 0 0 0.8829422 0.2043035 -0.1666667 0 0 0 1 0 0 1.5
144 0.04716534 0.03232415 1.184329 1 0.03232415 0.05936478 0.3688866 0 0 0.9796346 0 0 0 0 0.8835874 0.2049722 -0.25 0 0 0 2 0 0 1.5
145 0.04181146 0.02821504 1.182023 1 0.02821504 0.05719272 0.360916 0 0 0.976841 0 0.0007017544 0 0 0.8759596 0.228738 -0.25 0 0 0 2 0 0 1.5
146 0.04637254 0.03246541 1.21778 1 0.03246541 0.05840633 0.3787186 0 0 0.9798309 0 0.0006944444 0 0 0.8790881 0.2360236 -0.25 0 0 0 2 0 0 1.5
147 0.03835379 0.02479633 1.184593 1 0.02479633 0.05422982 0.3100282 0 0 0.986315 0 0 0 0 0.8839954 0.1792912 -0.25 0 0 0 2 0 0 1.5
148 0.04468368 0.03039094 1.201493 1 0.03039094 0.05717099 0.3509252 0 0 0.9865821 0 0 0 0 0.8787367 0.2026462 -0.25 0 0 0 2 0 0 1.5
149 0.03983638 0.02622994 1.198586 1 0.02622994 0.05442575 0.3452717 0 0 0.9862411 0 0 0 0 0.8810552 0.2094613 -0.25 0 0 0 2 0 0 1.5
150 0.03992962 0.02637737 1.187371 1 0.02637737 0.05420904 0.3542906 0 0 0.9863859 0 0 0 0 0.8878931 0.2059838 -0.25 0 0 0 2 0 0 1.5
151 0.04139919 0.02777877 1.200772 1 0.02777877 0.0544817 0.3679127 0 0 0.9793676 0 0 0 0 0.8863488 0.2050761 -0.08333333 0 0 0 1 0 0 1.5
152 0.03503084 0.02196888 1.188298 1 0.02196888 0.05224782 0.3414432 0 0 0.9865821 0 0 0 0 0.8845983 0.2102134 -0.1666667 0 0 0 1 0 0 1.5
153 0.04246338 0.02861183 1.196129 1 0.02861183 0.05540621 0.34718 0 0 0.9863859 0 0 0 0 0.8852551 0.2113329 -0.1666667 0 0 0 1 0 0 1.5
154 0.04149196 0.02818077 1.206885 1 0.02818077 0.05602251 0.3665109 0 0 0.9801718 0 0.0006944444 0 0 0.8756942 0.2324377 -0.25 0 0 0 2 0 0 1.5
155 0.0381298 0.02481427 1.185395 1 0.02481427 0.05326214 0.3431424 0 0 0.9865821 0 0 0 0 0.8806674 0.1795767 -0.25 0 0 0 2 0 0 1.5
156 0.03793685 0.02511059 1.179078 1 0.02511059 0.05408282 0.3695977 0 0 0.9769667 0 0.0006944444 0 0 0.8750092 0.2334319 -0.1666667 0 0 0 1 0 0 1.5
157 0.03696129 0.02426869 1.195631 1 0.02426869 0.05351956 0.3590829 0 0 0.9833694 0 0.0006872852 0 0 0.877143 0.1599873 -0.1666667 0 0 0 1 0 0 1.5
158 0.03333746 0.02109049 1.195529 1 0.02109049 0.0517949 0.3431245 0 0 0.9830385 0 0.0007017544 0 0 0.8737074 0.2319908 -0.1666667 0 0 0 1 0 0 1.5
159 0.03637525 0.02296428 1.189265 1 0.02296428 0.05364387 0.3212335 0 0 0.9895745 0 0 0 0 0.8831997 0.2048479 -0.1666667 0 0 0 1 0 0 1.5
160 0.04429184 0.02997641 1.207978 1 0.02997641 0.05726174 0.3446931 0 0 0.9864539 0 0 0 0 0.8828218 0.2104854 -0.1666667 0 0 0 1 0 0 1.5
161 0.045804 0.03182754 1.188139 1 0.03182754 0.05877321 0.3701481 0 0 0.9762333 0 0.0007168459 0 0 0.8746902 0.231578 -0.25 0 0 0 2 0 0 1.5
162 0.03470616 0.02753936 1.171984 1 0.02753936 0.05644498 0.3514398 0 0.006944444 0.9729767 0 0 0 0 0.8773476 0.1746678 -0.25 0 0 0 2 0 0 1.5
163 0.04097904 0.02761166 1.19895 1 0.02761166 0.05627653 0.3531044 0 0 0.9796372 0 0.0007017544 0 0 0.88161 0.2317355 -0.1666667 0 0 0 1 0 0 1.5
164 0.04963371 0.03539182 1.209993 1 0.03539182 0.05974531 0.3742543 0 0 0.9767705 0 0.0006944444 0 0 0.8729937 0.2276195 -0.25 0 0 0 2 0 0 1.5
165 0.0425722 0.02849486 1.19307 1 0.02849486 0.05630935 0.3629889 0 0 0.9762443 0 0 0 0 0.885048 0.1873755 -0.25 0 0 0 2 0 0 1.5
166 0.04623279 0.03226667 1.212652 1 0.03226667 0.05864225 0.3855965 0 0 0.9732244 0 0.0006944444 0 0 0.8805392 0.2319568 -0.25 0 0 0 2 0 0 1.5
167 0.045475 0.03104188 1.20797 1 0.03104188 0.05773248 0.3539787 0 0 0.9865821 0 0 0 0 0.8803036 0.2065586 -0.25 0 0 0 2 0 0 1.5
168 0.04616599 0.03216901 1.214244 1 0.03216901 0.05876569 0.3549459 0 0 0.9799756 0 0.0006944444 0 0 0.8783856 0.2378473 -0.25 0 0 0 2 0 0 1.5
169 0.04838019 0.03412263 1.189174 1 0.03412263 0.05983723 0.3604181 0 0 0.9832513 0 0.0007017544 0 0 0.8774861 0.2233467 -0.25 0 0 0 2 0 0 1.5
170 0.03989111 0.02628607 1.188694 1 0.02628607 0.05442012 0.3525806 0 0 0.9863859 0 0 0 0 0.8825086 0.1799079 -0.25 0 0 0 2 0 0 1.5
171 0.0464669 0.0324033 1.211827 1 0.0324033 0.0590322 0.3855965 0 0 0.9732244 0 0.0006944444 0 0 0.8805392 0.2319568 -0.25 0 0 0 2 0 0 1.5
172 0.04719606 0.03334016 1.20942 1 0.03334016 0.05826047 0.3898973 0 0 0.9761731 0 0.0007092199 0 0 0.8787489 0.2338274 -0.08333333 0 0 0 1 0 0 1.5
173 0.04415717 0.02985634 1.197298 1 0.02985634 0.05720331 0.3704482 0 0 0.9862411 0 0 0 0 0.878873 0.2052284 -0.08333333 0 0 0 1 0 0 1.5
174 0.04151934 0.0276399 1.187316 1 0.0276399 0.05551776 0.3537848 0 0 0.9831807 0 0 0 0 0.8758077 0.2027054 -0.25 0 0 0 2 0 0 1.5
175 0.04690073 0.03266434 1.191441 1 0.03266434 0.05978242 0.3682537 0 0 0.9724881 0 0.0007092199 0 0 0.8776086 0.2327791 0 0 0 0 0 0 0 1.5
176 0.05144047 0.0368642 1.210766 1 0.0368642 0.06108286 0.3821496 0 0 0.9764806 0 0.0006944444 0 0 0.8768964 0.24409 -0.1666667 0 0 0 1 0 0 1.5
177 0.0430143 0.02940259 1.184112 1 0.02940259 0.05734538 0.3511818 0 0 0.9861022 0 0.0007246377 0 0 0.8801527 0.2343657 -0.1666667 0 0 0 1 0 0 1.5
178 0.04437018 0.03032961 1.17745 1 0.03032961 0.05906085 0.3642367 0 0 0.9829137 0 0.0007246377 0 0 0.8816165 0.208818 -0.25 0 0 0 2 0 0 1.5
179 0.04437872 0.03069831 1.207287 1 0.03069831 0.05749943 0.3647814 0 0 0.9799756 0 0.0006944444 0 0 0.881909 0.2316152 -0.25 0 0 0 2 0 0 1.5
180 0.04613219 0.03156554 1.188497 1 0.03156554 0.05826661 0.3609447 0 0 0.9828398 0 0 0 0 0.8796148 0.194111 -0.25 0 0 0 2 0 0 1.5
181 0.04743026 0.03305181 1.175293 1 0.03305181 0.06029161 0.3737885 0 0 0.9732244 0 0.0006944444 0 0 0.8750009 0.2365864 -0.25 0 0 0 2 0 0 1.5
182 0.05233614 0.03701138 1.199896 1 0.03701138 0.06129905 0.3786148 0 0 0.9864432 0 0 0 0 0.8831165 0.1761372 -0.1666667 0 0 0 1 0 0 1.5
183 0.04236163 0.02863929 1.16929 1 0.02863929 0.05775673 0.3616279 0 0 0.9828398 0 0.0007168459 0 0 0.8727327 0.1995131 -0.1666667 0 0 0 1 0 0 1.5
184 0.04505645 0.03135177 1.200485 1 0.03135177 0.05765561 0.3664234 0 0 0.9761731 0 0.0007092199 0 0 0.8772406 0.211029 -0.25 0 0 0 2 0 0 1.5
185 0.04872654 0.03459777 1.208301 1 0.03459777 0.05935194 0.3613649 0 0 0.9831206 0 0.0007092199 0 0 0.8751664 0.2126259 -0.25 0 0 0 2 0 0 1.5
186 0.05090863 0.0379588 1.22162 1 0.0379588 0.06028134 0.3837789 0 0 0.9693024 0 0.00212051 0 0 0.8902842 0.1954244 -0.1666667 0 0 0 1 0 0 1.5
187 0.04272678 0.02847939 1.161764 1 0.02847939 0.05698953 0.3691139 0 0 0.9828398 0 0 0 0 0.885288 0.1891133 -0.1666667 0 0 0 1 0 0 1.5
188 0.04641141 0.03255566 1.20939 1 0.03255566 0.05825989 0.3929347 0 0 0.9763693 0 0.0007092199 0 0 0.8795125 0.2564522 -0.08333333 0 0 0 1 0 0 1.5
189 0.04620652 0.03163918 1.17942 1 0.03163918 0.05826939 0.380453 0 0 0.9795718 0 0 0 0 0.8790351 0.2020739 -0.25 0 0 0 2 0 0 1.5
190 0.04900435 0.03429118 1.211318 1 0.03429118 0.05885266 0.3714138 0 0 0.9863859 0 0 0 0 0.8794241 0.2113757 -0.08333333 0 0 0 1 0 0 1.5
191 0.05243673 0.0377611 1.204715 1 0.0377611 0.06156991 0.362594 0 0 0.9797794 0 0.0007168459 0 0 0.8739559 0.2334018 -0.25 0 0 0 2 0 0 1.5
192 0.0495816 0.03558665 1.221432 1 0.03558665 0.0589102 0.3794138 0 0 0.976072 0 0.0007326007 0 0 0.8805511 0.1978303 -0.1666667 0 0 0 1 0 0 1.5
193 0.05062323 0.03538986 1.178571 1 0.03538986 0.0609335 0.3540729 0 0 0.9863693 0 0 0 0 0.8787188 0.2126045 -0.1666667 0 0 0 1 0 0 1.5
194 0.04677537 0.03238942 1.211944 1 0.03238942 0.05754381 0.3831996 0 0 0.983036 0 0 0 0 0.8814783 0.2211927 -0.25 0 0 0 2 0 0 1.5
195 0.05484209 0.03994809 1.211345 1 0.03994809 0.06238301 0.371049 0 0 0.9864512 0 0.0007017544 0 0 0.8784734 0.1235818 -0.1666667 0 0 0 1 0 0 1.5
196 0.05210084 0.03683201 1.210706 1 0.03683201 0.06107532 0.3603232 0 0 0.983036 0 0 0 0 0.8812773 0.2046637 -0.25 0 0 0 2 0 0 1.5
197 0.05082259 0.03584766 1.220241 1 0.03584766 0.05989974 0.3617781 0 0 0.983036 0 0 0 0 0.884153 0.2104673 -0.25 0 0 0 2 0 0 1.5
198 0.04933602 0.03504153 1.203169 1 0.03504153 0.05995577 0.4004146 0 0 0.9794605 0 0.0006944444 0 0 0.8813133 0.2166118 0 0 0 0 0 0 0 1.5
199 0.04948871 0.03551794 1.209816 1 0.03551794 0.05871996 0.3816594 0 0 0.9831206 0 0.0007092199 0 0 0.8789667 0.2356631 -0.08333333 0 0 0 1 0 0 1.5
200 0.05015629 0.03569478 1.208818 1 0.03569478 0.06062381 0.4108999 0 0 0.9799591 0 0.0006944444 0 0 0.8731272 0.2506328 0 0 0 0 0 0 0 1.5
201 0.0529225 0.03753753 1.220283 1 0.03753753 0.06153989 0.3457202 0 0 0.9863859 0 0 0 0 0.8789631 0.1846087 -0.25 0 0 0 2 0 0 1.5
202 0.04817025 0.03390013 1.193523 1 0.03390013 0.05994787 0.3627559 0 0 0.9795666 0 0.0007168459 0 0 0.8721343 0.2274557 -0.1666667 0 0 0 1 0 0 1.5
203 0.05051574 0.03713836 1.213401 1 0.03713836 0.06181778 0.3835293 0 0 0.9764295 0 0.002077065 0 0 0.8775428 0.1855703 -0.3333333 0 0 0 2 0 0 1.5
204 0.0573822 0.04174469 1.209943 1 0.04174469 0.06532785 0.3760699 0 0 0.9767705 0 0.0006944444 0 0 0.8777901 0.232178 -0.25 0 0 0 2 0 0 1.5
205 0.04814058 0.0341698 1.230862 1 0.0341698 0.05866091 0.3751399 0 0 0.9766258 0 0.0006944444 0 0 0.8777782 0.2318553 -0.25 0 0 0 2 0 0 1.5
206 0.05225726 0.03685073 1.20823 1 0.03685073 0.06162614 0.3443235 0 0 0.9863859 0 0 0 0 0.8793176 0.1837493 -0.25 0 0 0 2 0 0 1.5
207 0.04511063 0.03082322 1.174739 1 0.03082322 0.05714964 0.3563191 0 0 0.9865821 0 0 0 0 0.8802724 0.2186346 -0.25 0 0 0 2 0 0 1.5
208 0.05028776 0.03628679 1.21517 1 0.03628679 0.05893427 0.3806257 0 0 0.9794219 0 0.0007326007 0 0 0.8790903 0.2066125 -0.1666667 0 0 0 1 0 0 1.5
209 0.04752477 0.03341554 1.216033 1 0.03341554 0.05921469 0.3961552 0 0 0.9767705 0 0.0006944444 0 0 0.8730109 0.2503467 -0.08333333 0 0 0 1 0 0 1.5
210 0.04909973 0.0348326 1.202392 1 0.0348326 0.05984629 0.3631488 0 0 0.9797629 0 0.0006944444 0 0 0.8756473 0.2238926 -0.1666667 0 0 0 1 0 0 1.5
211 0.05365971 0.04018429 1.217335 1 0.04018429 0.06226792 0.3832716 0 0 0.9765062 0 0.002091562 0 0 0.879981 0.190085 -0.1666667 0 0 0 1 0 0 1.5
212 0.05697588 0.04092895 1.214595 1 0.04092895 0.06418771 0.3709279 0 0 0.9827717 0 0 0 0 0.8761295 0.2200568 0 0 0 0 0 0 0 1.5
213 0.05082668 0.03643503 1.210624 1 0.03643503 0.06043396 0.3796908 0 0 0.9863178 0 0.0007168459 0 0 0.8847829 0.1905877 -0.1666667 0 0 0 1 0 0 1.5
214 0.05862957 0.04405808 1.220162 1 0.04405808 0.06682777 0.3801343 0 0 0.9795151 0 0.002135446 0 0 0.8780919 0.2022996 -0.1666667 0 0 0 1 0 0 1.5
215 0.04951546 0.03476876 1.191467 1 0.03476876 0.05898681 0.3613252 0 0 0.9796346 0 0 0 0 0.8789702 0.2093525 -0.25 0 0 0 2 0 0 1.5
216 0.05790639 0.04360543 1.211969 1 0.04360543 0.06557007 0.3869661 0 0 0.9765062 0 0.002091562 0 0 0.8778898 0.2026783 -0.1666667 0 0 0 1 0 0 1.5
217 0.0510737 0.03612414 1.218764 1 0.03612414 0.05979823 0.3739282 0 0 0.9860284 0 0 0 0 0.8860339 0.1669482 -0.1666667 0 0 0 1 0 0 1.5
218 0.05271712 0.03741496 1.208392 1 0.03741496 0.06120864 0.3568383 0 0 0.9831807 0 0 0 0 0.8773746 0.2066178 -0.25 0 0 0 2 0 0 1.5
219 0.04973011 0.03471315 1.195878 1 0.03471315 0.06006785 0.3551984 0 0 0.9828398 0 0 0 0 0.8791675 0.1987407 -0.25 0 0 0 2 0 0 1.5
220 0.05148305 0.03658953 1.216571 1 0.03658953 0.06235183 0.3840959 0 0 0.9767705 0 0.0006944444 0 0 0.8809579 0.2276722 -0.25 0 0 0 2 0 0 1.5
221 0.05508983 0.03927961 1.206482 1 0.03927961 0.06324088 0.3558934 0 0 0.982968 0 0 0 0 0.8788041 0.2013048 -0.1666667 0 0 0 1 0 0 1.5
222 0.05240651 0.03776439 1.202118 1 0.03776439 0.06140534 0.3530968 0 0 0.9796512 0 0.0007092199 0 0 0.8773854 0.2197013 -0.25 0 0 0 2 0 0 1.5
223 0.05224399 0.0367615 1.193417 1 0.0367615 0.06192994 0.365481 0 0 0.9828456 0 0 0 0 0.8798537 0.1715022 -0.1666667 0 0 0 1 0 0 1.5
224 0.06091942 0.0443903 1.211732 1 0.0443903 0.06611647 0.3819453 0 0 0.9824694 0 0 0 0 0.8800135 0.1932562 -0.1666667 0 0 0 1 0 0 1.5
225 0.05737399 0.04176212 1.198587 1 0.04176212 0.06528439 0.3553918 0 0 0.9828398 0 0.0007092199 0 0 0.8763575 0.2183848 -0.1666667 0 0 0 1 0 0 1.5
226 0.05953514 0.04376873 1.212567 1 0.04376873 0.06593302 0.383475 0 0 0.9826141 0 0.0007168459 0 0 0.8743636 0.223787 -0.1666667 0 0 0 1 0 0 1.5
227 0.05372823 0.03852198 1.203958 1 0.03852198 0.06360275 0.4024609 0 0 0.9867103 0 0.0006944444 0 0 0.8822538 0.151076 -0.1666667 0 0 0 1 0 0 1.5
228 0.05666245 0.0405299 1.2077 1 0.0405299 0.06453021 0.3863993 0 0 0.982627 0 0 0 0 0.8828625 0.1784047 -0.1666667 0 0 0 1 0 0 1.5
229 0.05319715 0.03791962 1.208876 1 0.03791962 0.06111011 0.3609395 0 0 0.9796372 0 0 0 0 0.8800124 0.1875504 -0.08333333 0 0 0 1 0 0 1.5
230 0.05251837 0.03699166 1.185639 1 0.03699166 0.06210687 0.3362306 0 0 0.9827717 0 0 0 0 0.8825189 0.1791316 -0.1666667 0 0 0 1 0 0 1.5
231 0.05582209 0.04001101 1.214494 1 0.04001101 0.0632443 0.3557906 0 0 0.982968 0 0 0 0 0.8757924 0.2006006 -0.1666667 0 0 0 1 0 0 1.5
232 0.05897348 0.04616702 1.201597 1 0.04616702 0.06861718 0.3641121 0 0.003623188 0.9720626 0 0.0007246377 0 0 0.881236 0.1728225 -0.1666667 0 0 0 1 0 0 1.5
233 0.053198 0.03765279 1.201897 1 0.03765279 0.06218086 0.3636987 0 0 0.9831807 0 0 0 0 0.8809201 0.2019171 -0.25 0 0 0 2 0 0 1.5
234 0.05413607 0.03925351 1.206983 1 0.03925351 0.06239763 0.340685 0 0 0.9793704 0 0.0007168459 0 0 0.8761171 0.2051984 -0.1666667 0 0 0 1 0 0 1.5
235 0.05179114 0.03698334 1.21007 1 0.03698334 0.06206808 0.3835449 0 0 0.9792937 0 0.0007092199 0 0 0.8774565 0.2440544 0 0 0 0 0 0 0 1.5
236 0.0475422 0.03326784 1.199251 1 0.03326784 0.05987525 0.3585302 0 0 0.9763615 0 0.0006944444 0 0 0.8740592 0.22362 -0.1666667 0 0 0 1 0 0 1.5
237 0.05064947 0.03623057 1.192058 1 0.03623057 0.06048261 0.3566419 0 0 0.9797 0 0.0007017544 0 0 0.879296 0.2215352 -0.1666667 0 0 0 1 0 0 1.5
238 0.06359172 0.0470582 1.219597 1 0.0470582 0.06900149 0.3737519 0 0 0.9863178 0 0.0007168459 0 0 0.8834458 0.1754445 -0.1666667 0 0 0 1 0 0 1.5
239 0.05315031 0.03965586 1.209659 1 0.03965586 0.06246372 0.3948917 0 0 0.9726707 0 0.00212149 0 0 0.8813603 0.197776 -0.1666667 0 0 0 1 0 0 1.5
240 0.05844247 0.04268027 1.206974 1 0.04268027 0.06591619 0.3840718 0 0 0.9829165 0 0.0007168459 0 0 0.8895365 0.1755054 -0.1666667 0 0 0 1 0 0 1.5
241 0.05247099 0.03770133 1.202267 1 0.03770133 0.06191552 0.3518257 0 0 0.9794384 0 0.0007092199 0 0 0.8758897 0.2185342 -0.1666667 0 0 0 1 0 0 1.5
242 0.06137302 0.04524258 1.227349 1 0.04524258 0.06732874 0.3804636 0 0 0.9796372 0 0.0007017544 0 0 0.8777797 0.2491285 -0.1666667 0 0 0 1 0 0 1.5
243 0.05811183 0.04172174 1.218429 1 0.04172174 0.06556038 0.3894339 0 0 0.9794219 0 0 0 0 0.8822105 0.200916 -0.1666667 0 0 0 1 0 0 1.5
244 0.05902498 0.04615642 1.224223 1 0.04615642 0.06767494 0.3852794 0 0.003333333 0.9765139 0 0.0007168459 0 0 0.8839666 0.1774064 -0.1666667 0 0 0 1 0 0 1.5
245 0.05822062 0.04236161 1.21213 1 0.04236161 0.06627291 0.3712601 0 0 0.9863859 0 0.0007092199 0 0 0.8800988 0.1673343 -0.1666667 0 0 0 1 0 0 1.5
246 0.05334286 0.038334 1.201025 1 0.038334 0.06290281 0.3639807 0 0 0.982627 0 0.0007168459 0 0 0.8828699 0.2077194 -0.1666667 0 0 0 1 0 0 1.5
247 0.05779105 0.04158071 1.206492 1 0.04158071 0.06484137 0.3762697 0 0 0.9861731 0 0 0 0 0.8802424 0.1763871 -0.1666667 0 0 0 1 0 0 1.5
248 0.05847492 0.0420385 1.187421 1 0.0420385 0.0657457 0.3562786 0 0 0.9828398 0 0 0 0 0.8789365 0.2035687 -0.25 0 0 0 2 0 0 1.5
249 0.05728097 0.04262136 1.210588 1 0.04262136 0.06706198 0.3855872 0 0 0.9797819 0 0.002105885 0 0 0.8859312 0.2024442 -0.1666667 0 0 0 1 0 0 1.5
250 0.05959965 0.0464795 1.211163 1 0.0464795 0.06892292 0.3874126 0 0.003401361 0.9728398 0 0.0007092199 0 0 0.8858222 0.2403223 -0.1666667 0 0 0 1 0 0 1.5
251 0.05203687 0.03947597 1.205982 1 0.03947597 0.06357693 0.3822478 0 0.003333333 0.9763692 0 0 0 0 0.8812459 0.1579298 -0.1666667 0 0 0 1 0 0 1.5
252 0.05803909 0.04236658 1.221163 1 0.04236658 0.06549704 0.3816506 0 0 0.9798334 0 0.0007017544 0 0 0.8855029 0.1906264 -0.1666667 0 0 0 1 0 0 1.5
253 0.05682197 0.04445452 1.20785 1 0.04445452 0.06682993 0.3575678 0 0.003623188 0.9721334 0 0.0007168459 0 0 0.8794304 0.1687236 -0.1666667 0 0 0 1 0 0 1.5
254 0.06150865 0.04511344 1.202937 1 0.04511344 0.0684177 0.3818105 0 0 0.9828398 0 0.0007092199 0 0 0.8807254 0.203995 -0.1666667 0 0 0 1 0 0 1.5
255 0.05416037 0.03811571 1.171704 1 0.03811571 0.06417861 0.3558859 0 0 0.9792256 0 0 0 0 0.8788993 0.199276 -0.1666667 0 0 0 1 0 0 1.5
256 0.06293126 0.04880136 1.21108 1 0.04880136 0.07101234 0.3493845 0 0.003623188 0.9789362 0 0 0 0 0.8886439 0.1416473 -0.1666667 0 0 0 1 0 0 1.5
257 0.06127303 0.04517633 1.213298 1 0.04517633 0.0672542 0.3832727 0 0 0.979632 0 0.0007168459 0 0 0.8873634 0.1784436 0 0 0 0 0 0 0 1.5
258 0.05596119 0.04196515 1.230655 1 0.04196515 0.06440707 0.3782276 0 0 0.9797192 0 0.002105725 0 0 0.8776292 0.1830659 -0.1666667 0 0 0 1 0 0 1.5
259 0.05968478 0.04356612 1.207568 1 0.04356612 0.06725242 0.3883164 0 0 0.9797573 0 0.0006944444 0 0 0.8817631 0.2173469 0 0 0 0 0 0 0 1.5
260 0.05719868 0.04381205 1.212587 1 0.04381205 0.06803929 0.3711119 0 0.003623188 0.9755348 0 0 0 0 0.8897425 0.1554334 -0.1666667 0 0 0 1 0 0 1.5
261 0.06270463 0.04599203 1.188854 1 0.04599203 0.06971775 0.3719306 0 0 0.9829165 0 0.0007168459 0 0 0.8810165 0.1802725 -0.1666667 0 0 0 1 0 0 1.5
262 0.06676508 0.05225769 1.219341 1 0.05225769 0.07221397 0.3731966 0 0.003546099 0.9722842 0 0 0 0 0.8886834 0.1442161 -0.1666667 0 0 0 1 0 0 1.5
263 0.05333028 0.03786522 1.208501 1 0.03786522 0.06186025 0.3646948 0 0 0.9861731 0 0 0 0 0.8840431 0.1949405 -0.1666667 0 0 0 1 0 0 1.5
264 0.05026755 0.03653007 1.212239 1 0.03653007 0.06343198 0.3746585 0 0 0.9729792 0 0.00212051 0 0 0.8805606 0.2038039 0 0 0 0 0 0 0 1.5
265 0.05600622 0.04068059 1.226033 1 0.04068059 0.06410954 0.3990818 0 0 0.9798334 0 0.0007017544 0 0 0.878376 0.2122458 -0.2222222 0 0 0 2 0 0 1.5
266 0.05877866 0.04238588 1.225019 1 0.04238588 0.06557112 0.3613252 0 0 0.9796346 0 0 0 0 0.8789702 0.2093525 -0.25 0 0 0 2 0 0 1.5
267 0.06469891 0.04819188 1.224224 1 0.04819188 0.06883512 0.3895717 0 0 0.9830385 0 0.0007017544 0 0 0.884914 0.2030063 -0.1666667 0 0 0 1 0 0 1.5
268 0.05729142 0.04475974 1.219329 1 0.04475974 0.0677193 0.3865951 0 0.003703704 0.9688162 0 0.0006944444 0 0 0.8860498 0.1846166 -0.1666667 0 0 0 1 0 0 1.5
269 0.05907729 0.04351231 1.212082 1 0.04351231 0.06503769 0.398627 0 0 0.9796181 0 0.0006944444 0 0 0.8808872 0.2058271 -0.1666667 0 0 0 1 0 0 1.5
270 0.06512389 0.04966294 1.222882 1 0.04966294 0.07038624 0.3711525 0 0 0.986315 0 0.002135612 0 0 0.8799345 0.1854175 -0.3333333 0 0 0 2 0 0 1.5
271 0.0652226 0.04844969 1.222797 1 0.04844969 0.06984076 0.3875877 0 0 0.9798838 0 0.0006872852 0 0 0.8785563 0.1884863 -0.1666667 0 0 0 1 0 0 1.5
272 0.0610887 0.04770542 1.221791 1 0.04770542 0.07049529 0.3855905 0 0.003546099 0.9694201 0 0.0006944444 0 0 0.8856179 0.1794544 -0.1666667 0 0 0 1 0 0 1.5
273 0.05585063 0.04042166 1.205443 1 0.04042166 0.06449368 0.3929286 0 0 0.9797629 0 0.0006944444 0 0 0.8795 0.184415 -0.1666667 0 0 0 1 0 0 1.5
274 0.06513942 0.04853222 1.205789 1 0.04853222 0.06923583 0.3711222 0 0 0.9796372 0 0.0007017544 0 0 0.8782349 0.2364664 -0.1666667 0 0 0 1 0 0 1.5
275 0.05952521 0.04493274 1.234882 1 0.04493274 0.06691167 0.373985 0 0 0.97631 0 0.002135446 0 0 0.8858095 0.1897672 -0.1666667 0 0 0 1 0 0 1.5
276 0.06572341 0.0482242 1.200584 1 0.0482242 0.06999682 0.3703059 0 0 0.9865442 0 0 0 0 0.8865814 0.179925 -0.1666667 0 0 0 1 0 0 1.5
277 0.06690914 0.05105773 1.226728 1 0.05105773 0.07177062 0.3834195 0 0 0.9764486 0 0.002091246 0 0 0.8852858 0.1827507 -0.1666667 0 0 0 1 0 0 1.5
278 0.0579697 0.04369056 1.224014 1 0.04369056 0.06560252 0.3970457 0 0 0.9726707 0 0.00212149 0 0 0.8766315 0.2190198 -0.1666667 0 0 0 1 0 0 1.5
279 0.05911057 0.04334017 1.225863 1 0.04334017 0.06583077 0.4050316 0 0 0.9800172 0 0.0006872852 0 0 0.8834636 0.2012722 -0.1666667 0 0 0 1 0 0 1.5
280 0.06439639 0.05079884 1.228472 1 0.05079884 0.07201203 0.3646365 0 0.003703704 0.9688239 0 0.0007017544 0 0 0.8841096 0.1718728 -0.1666667 0 0 0 1 0 0 1.5
281 0.06903955 0.05176309 1.240484 1 0.05176309 0.07194272 0.3727145 0 0 0.9897872 0 0.0007092199 0 0 0.8813173 0.1678488 -0.1666667 0 0 0 1 0 0 1.5
282 0.0631898 0.04910573 1.212225 1 0.04910573 0.06994171 0.3429412 0 0.003401361 0.9797192 0 0 0 0 0.8852829 0.1518669 -0.1666667 0 0 0 1 0 0 1.5
283 0.05649391 0.04088628 1.20809 1 0.04088628 0.06520831 0.3944999 0 0 0.9797629 0 0.0006944444 0 0 0.8776462 0.2028327 -0.1666667 0 0 0 1 0 0 1.5
284 0.06487473 0.04800484 1.22024 1 0.04800484 0.07037809 0.3909907 0 0 0.9757534 0 0.0007246377 0 0 0.8812701 0.2145845 -0.1666667 0 0 0 1 0 0 1.5
285 0.06526694 0.04841329 1.211581 1 0.04841329 0.0702216 0.3568686 0 0 0.9800462 0 0.0007017544 0 0 0.8824193 0.2345315 -0.25 0 0 0 2 0 0 1.5
286 0.06238011 0.04852973 1.223507 1 0.04852973 0.0698943 0.3545425 0 0.003623188 0.9755348 0 0 0 0 0.8808487 0.1588821 -0.1666667 0 0 0 1 0 0 1.5
287 0.06744781 0.05055092 1.238504 1 0.05055092 0.07036531 0.3757489 0 0 0.9865141 0 0.0006944444 0 0 0.8873434 0.1670153 -0.1666667 0 0 0 1 0 0 1.5
288 0.06068845 0.04421911 1.227715 1 0.04421911 0.06587736 0.3679238 0 0 0.9828398 0 0 0 0 0.8865771 0.1865227 -0.25 0 0 0 2 0 0 1.5
289 0.06381924 0.04715922 1.23407 1 0.04715922 0.06947697 0.3822315 0 0 0.9863859 0 0.0007092199 0 0 0.8858863 0.1685723 -0.1666667 0 0 0 1 0 0 1.5
290 0.06824212 0.05063851 1.240134 1 0.05063851 0.07041445 0.3768974 0 0 0.983036 0 0 0 0 0.879875 0.2015069 -0.1666667 0 0 0 1 0 0 1.5
291 0.06589039 0.05012598 1.21198 1 0.05012598 0.07136591 0.3765669 0 0 0.9799756 0 0.002077065 0 0 0.8764136 0.1806294 -0.1666667 0 0 0 1 0 0 1.5
292 0.06157641 0.04783381 1.217113 1 0.04783381 0.06978523 0.3569453 0 0.003703704 0.9786278 0 0 0 0 0.8895716 0.1501568 -0.1666667 0 0 0 1 0 0 1.5
293 0.06216095 0.04818024 1.212467 1 0.04818024 0.06952828 0.3729567 0 0.003401361 0.9797192 0 0 0 0 0.8756164 0.1970999 -0.1666667 0 0 0 1 0 0 1.5
294 0.07016347 0.05402035 1.237466 1 0.05402035 0.07317934 0.3748699 0 0 0.9796935 0 0.002151715 0 0 0.8756855 0.1897575 -0.3333333 0 0 0 2 0 0 1.5
295 0.06967262 0.05528759 1.225879 1 0.05528759 0.07481066 0.38692 0 0.003623188 0.9659194 0 0.0006944444 0 0 0.8837639 0.1934469 -0.1666667 0 0 0 1 0 0 1.5
296 0.06065997 0.04751326 1.239878 1 0.04751326 0.06957824 0.3766148 0 0.003546099 0.9692944 0 0.0007017544 0 0 0.8893509 0.1825856 -0.1666667 0 0 0 1 0 0 1.5
297 0.05801201 0.04349411 1.223352 1 0.04349411 0.06661405 0.3754906 0 0 0.986315 0 0.002135612 0 0 0.8807471 0.1853616 -0.1666667 0 0 0 1 0 0 1.5
298 0.06716564 0.05303231 1.227958 1 0.05303231 0.07352475 0.3686759 0 0.003546099 0.9692944 0 0.0007017544 0 0 0.8867056 0.1683132 -0.1666667 0 0 0 1 0 0 1.5
299 0.06652377 0.05197587 1.235415 1 0.05197587 0.07268434 0.3629238 0 0.003623188 0.9755348 0 0 0 0 0.8910591 0.1534152 -0.1666667 0 0 0 1 0 0 1.5
300 0.06094559 0.04588094 1.218789 1 0.04588094 0.0686236 0.3817693 0 0 0.9798499 0 0.002091246 0 0 0.8844753 0.1822113 -0.1666667 0 0 0 1 0 0 1.5
301 0.06235152 0.04715013 1.215819 1 0.04715013 0.06922847 0.3820025 0 0 0.9864539 0 0.002105725 0 0 0.8790638 0.2085798 -0.1666667 0 0 0 1 0 0 1.5
302 0.06092863 0.04689869 1.219974 1 0.04689869 0.06869836 0.3798535 0 0.003144654 0.9769138 0 0 0 0 0.889959 0.1579208 -0.1666667 0 0 0 1 0 0 1.5
303 0.0626846 0.04643119 1.233469 1 0.04643119 0.06785053 0.3865539 0 0 0.9828398 0 0.0007092199 0 0 0.8889216 0.1698271 -0.1666667 0 0 0 1 0 0 1.5
304 0.06705406 0.05289921 1.247305 1 0.05289921 0.07200502 0.3916378 0 0.003144654 0.9741202 0 0.0007017544 0 0 0.8822417 0.1938714 -0.2222222 0 0 0 2 0 0 1.5
305 0.06253854 0.04758659 1.249032 1 0.04758659 0.06817282 0.38041 0 0 0.9800462 0 0.002091246 0 0 0.8819228 0.1948734 -0.1666667 0 0 0 1 0 0 1.5
306 0.07072997 0.05610771 1.223807 1 0.05610771 0.07575956 0.3640578 0 0.003623188 0.9725259 0 0.0006944444 0 0 0.8860503 0.1677552 -0.1666667 0 0 0 1 0 0 1.5
307 0.06091144 0.04490588 1.251734 1 0.04490588 0.06685913 0.3715437 0 0 0.9831807 0 0.0007092199 0 0 0.8771654 0.1785214 -0.1666667 0 0 0 1 0 0 1.5
308 0.0641751 0.04871155 1.232139 1 0.04871155 0.07021922 0.4001283 0 0 0.9798499 0 0.002091246 0 0 0.8835972 0.1812162 -0.2222222 0 0 0 2 0 0 1.5
309 0.06841717 0.05423433 1.24367 1 0.05423433 0.07400189 0.3918526 0 0.003623188 0.9691246 0 0.0006944444 0 0 0.8860908 0.1764351 -0.1666667 0 0 0 1 0 0 1.5
310 0.07157267 0.05486539 1.229461 1 0.05486539 0.07519408 0.3729143 0 0 0.9800462 0 0.002091246 0 0 0.8826281 0.1822113 -0.1666667 0 0 0 1 0 0 1.5
311 0.05674079 0.04217849 1.219908 1 0.04217849 0.06661415 0.3776137 0 0 0.9798499 0 0.002091246 0 0 0.8725443 0.1948683 -0.3333333 0 0 0 2 0 0 1.5
312 0.06456352 0.04883012 1.248543 1 0.04883012 0.07124188 0.3964786 0 0 0.983377 0 0.002077065 0 0 0.8827767 0.1889172 -0.1666667 0 0 0 1 0 0 1.5
313 0.06524861 0.04863327 1.239271 1 0.04863327 0.06929826 0.3696635 0 0 0.9863859 0 0.0007092199 0 0 0.8782838 0.1676602 -0.1666667 0 0 0 1 0 0 1.5
314 0.06724235 0.04961677 1.242081 1 0.04961677 0.07050232 0.3821605 0 0 0.9865141 0 0 0 0 0.8849617 0.1831444 -0.1666667 0 0 0 1 0 0 1.5
315 0.06713741 0.05316543 1.226437 1 0.05316543 0.07315845 0.3700729 0 0.003623188 0.9691246 0 0.0006944444 0 0 0.8792616 0.1717812 -0.1666667 0 0 0 1 0 0 1.5
316 0.06799197 0.0537364 1.239464 1 0.0537364 0.07432208 0.3627784 0 0.003623188 0.9724002 0 0.0007017544 0 0 0.8871857 0.169276 -0.1666667 0 0 0 1 0 0 1.5
317 0.07201566 0.05707558 1.236025 1 0.05707558 0.07511674 0.3965476 0 0.003144654 0.9740497 0 0.0006944444 0 0 0.8850143 0.1950738 -0.1666667 0 0 0 1 0 0 1.5
318 0.06913926 0.05177438 1.227759 1 0.05177438 0.07226651 0.3671132 0 0 0.9797705 0 0.0007017544 0 0 0.8785212 0.2172647 -0.1666667 0 0 0 1 0 0 1.5
319 0.06979226 0.05348215 1.246041 1 0.05348215 0.0735487 0.3983963 0 0 0.9799756 0 0.002077065 0 0 0.8831014 0.1950179 -0.1666667 0 0 0 1 0 0 1.5
320 0.06383057 0.04845731 1.234927 1 0.04845731 0.06985801 0.3946526 0 0 0.9799833 0 0.002091246 0 0 0.8804611 0.1812162 -0.2222222 0 0 0 2 0 0 1.5
321 0.06843485 0.05075006 1.230427 1 0.05075006 0.07073916 0.3582586 0 0 0.9862411 0 0 0 0 0.880225 0.1907178 -0.1666667 0 0 0 1 0 0 1.5
322 0.07018068 0.05385084 1.247178 1 0.05385084 0.07351515 0.3960161 0 0 0.976754 0 0.002048955 0 0 0.8856968 0.1869735 -0.1666667 0 0 0 1 0 0 1.5
323 0.06936977 0.0549903 1.237817 1 0.0549903 0.07478843 0.3658079 0 0.003623188 0.9692579 0 0.0006944444 0 0 0.8826498 0.1687496 -0.1666667 0 0 0 1 0 0 1.5
324 0.06701688 0.0511522 1.226425 1 0.0511522 0.07188418 0.3820356 0 0 0.9797659 0 0.002106367 0 0 0.8829591 0.1976512 -0.1666667 0 0 0 1 0 0 1.5
325 0.06805846 0.05344283 1.220122 1 0.05344283 0.07295525 0.3727495 0 0.003623188 0.9755348 0 0 0 0 0.8877068 0.1544272 -0.1666667 0 0 0 1 0 0 1.5
326 0.0724279 0.05468454 1.25104 1 0.05468454 0.07375122 0.3947811 0 0 0.9794958 0 0.0006944444 0 0 0.8786219 0.1717771 -0.1666667 0 0 0 1 0 0 1.5
327 0.06723891 0.05340112 1.245336 1 0.05340112 0.0726217 0.3828631 0 0.003623188 0.9659194 0 0.0006944444 0 0 0.8840641 0.1920236 -0.1666667 0 0 0 1 0 0 1.5
328 0.06564617 0.05004815 1.228474 1 0.05004815 0.07064474 0.3941288 0 0 0.9765505 0 0.002063172 0 0 0.8761889 0.1958615 -0.1666667 0 0 0 1 0 0 1.5
329 0.06605662 0.05031433 1.224767 1 0.05031433 0.07145902 0.3837866 0 0 0.9798747 0 0.00212247 0 0 0.8743914 0.1942992 -0.3333333 0 0 0 2 0 0 1.5
330 0.06432322 0.04913921 1.22043 1 0.04913921 0.06915896 0.3699378 0 0 0.9795064 0 0.002105725 0 0 0.8875007 0.1996577 -0.1666667 0 0 0 1 0 0 1.5
331 0.07343041 0.05571144 1.234614 1 0.05571144 0.0762973 0.385581 0 0 0.9800968 0 0.001355349 0 0 0.8856629 0.1993727 -0.1666667 0 0 0 1 0 0 1.5
332 0.06695594 0.05130922 1.235802 1 0.05130922 0.07095186 0.3821213 0 0 0.9799833 0 0.002091246 0 0 0.8831004 0.1827507 -0.1666667 0 0 0 1 0 0 1.5
333 0.07405816 0.05793396 1.233358 1 0.05793396 0.0770754 0.3793543 0 0.003144654 0.980528 0 0 0 0 0.8856006 0.1680264 -0.1666667 0 0 0 1 0 0 1.5
334 0.07244282 0.05434232 1.219168 1 0.05434232 0.07512311 0.386382 0 0 0.9765001 0 0.0006802721 0 0 0.8829625 0.1976792 -0.1666667 0 0 0 1 0 0 1.5
335 0.0665542 0.05238341 1.220343 1 0.05238341 0.07398292 0.3722918 0 0.003623188 0.9691322 0 0.0007017544 0 0 0.8834871 0.1825856 -0.1666667 0 0 0 1 0 0 1.5
336 0.07498661 0.05881925 1.233307 1 0.05881925 0.07748998 0.4040435 0 0.003205128 0.9771507 0 0 0 0 0.886494 0.179306 -0.1666667 0 0 0 1 0 0 1.5
337 0.07287592 0.05670831 1.225496 1 0.05670831 0.07724906 0.3713798 0 0.003144654 0.9804599 0 0 0 0 0.8899846 0.1549683 -0.1666667 0 0 0 1 0 0 1.5
338 0.07351962 0.05599701 1.232958 1 0.05599701 0.07557219 0.3673134 0 0 0.9714067 0 0.001370441 0 0 0.8918212 0.1556963 0 0 0 0 0 0 0 1.5
339 0.07108564 0.05583155 1.233808 1 0.05583155 0.0755091 0.3539722 0 0.003623188 0.9789362 0 0 0 0 0.8870508 0.1418966 -0.1666667 0 0 0 1 0 0 1.5
340 0.07116753 0.05345071 1.244359 1 0.05345071 0.07364507 0.3675192 0 0 0.9735654 0 0.0006944444 0 0 0.8831902 0.1869606 -0.1666667 0 0 0 1 0 0 1.5
341 0.07470316 0.0564776 1.234198 1 0.0564776 0.07586518 0.3613172 0 0 0.9894974 0 0.0007407407 0 0 0.8804593 0.1501773 -0.3333333 0 0 0 2 0 0 1.5
342 0.07002118 0.05256353 1.247115 1 0.05256353 0.07266746 0.3767825 0 0 0.9865193 0 0.0007092199 0 0 0.8826708 0.1553712 -0.1666667 0 0 0 1 0 0 1.5
343 0.06978229 0.053492 1.243614 1 0.053492 0.07383661 0.3638454 0 0 0.9829224 0 0.002168866 0 0 0.8760903 0.1775441 -0.1666667 0 0 0 1 0 0 1.5
344 0.06999058 0.05532252 1.22552 1 0.05532252 0.07597198 0.3572581 0 0.003623188 0.9689989 0 0.0007017544 0 0 0.8799691 0.1690207 -0.1666667 0 0 0 1 0 0 1.5
345 0.07281703 0.05784142 1.220711 1 0.05784142 0.07729374 0.3720073 0 0.003623188 0.9685165 0 0.0007246377 0 0 0.8814719 0.1865583 -0.1666667 0 0 0 1 0 0 1.5
346 0.07649556 0.0579739 1.236858 1 0.0579739 0.0769235 0.382109 0 0 0.9865821 0 0.0007092199 0 0 0.8856373 0.1904268 -0.1666667 0 0 0 1 0 0 1.5
347 0.07674662 0.0580083 1.230083 1 0.0580083 0.07759356 0.3853782 0 0 0.9766887 0 0.000660066 0 0 0.8850416 0.1913166 -0.2222222 0 0 0 2 0 0 1.5
348 0.0634872 0.04825805 1.242281 1 0.04825805 0.06939866 0.3880694 0 0 0.9863859 0 0.00212051 0 0 0.8836541 0.208725 -0.1666667 0 0 0 1 0 0 1.5
349 0.06365548 0.0482125 1.227906 1 0.0482125 0.07002337 0.3782956 0 0 0.9801744 0 0.002062865 0 0 0.8805358 0.1781544 -0.1666667 0 0 0 1 0 0 1.5
350 0.07110946 0.05341374 1.237957 1 0.05341374 0.07339727 0.384697 0 0 0.98008 0 0.0006535948 0 0 0.8828433 0.1665891 -0.1666667 0 0 0 1 0 0 1.5
351 0.06539629 0.0485255 1.220449 1 0.0485255 0.07014983 0.3832525 0 0 0.9734256 0 0.0006666667 0 0 0.8830198 0.1682873 0 0 0 0 0 0 0 1.5
352 0.07009969 0.05247166 1.227921 1 0.05247166 0.073349 0.3625253 0 0 0.9863859 0 0.0007092199 0 0 0.889663 0.1560978 -0.1666667 0 0 0 1 0 0 1.5
353 0.07356176 0.05550102 1.223663 1 0.05550102 0.07527327 0.3559699 0 0 0.9893327 0 0.0007575758 0 0 0.8784664 0.1505595 -0.1666667 0 0 0 1 0 0 1.5
354 0.06375073 0.04943871 1.234358 1 0.04943871 0.0708535 0.3626256 0 0.003401361 0.9799154 0 0 0 0 0.8828538 0.1801046 -0.1666667 0 0 0 1 0 0 1.5
355 0.06554032 0.05136855 1.233546 1 0.05136855 0.07231464 0.3781185 0 0.003205128 0.9739455 0 0.0007017544 0 0 0.8840394 0.2123016 -0.1666667 0 0 0 1 0 0 1.5
356 0.05900529 0.04312515 1.224889 1 0.04312515 0.06635746 0.3799857 0 0 0.9863859 0 0.0007092199 0 0 0.8780101 0.1679095 -0.1666667 0 0 0 1 0 0 1.5
357 0.07577105 0.06014553 1.248256 1 0.06014553 0.07780178 0.385105 0 0.003144654 0.970741 0 0.0006802721 0 0 0.8875292 0.1859193 -0.1666667 0 0 0 1 0 0 1.5
358 0.07845676 0.06238327 1.254974 1 0.06238327 0.07962173 0.404271 0 0.003144654 0.974304 0 0.0006872852 0 0 0.8816302 0.1933336 -0.1666667 0 0 0 1 0 0 1.5
359 0.07030648 0.05273616 1.228461 1 0.05273616 0.07311816 0.3703837 0 0 0.983036 0 0.0007092199 0 0 0.8868354 0.1583415 -0.1666667 0 0 0 1 0 0 1.5
360 0.07246002 0.05710476 1.244666 1 0.05710476 0.07680669 0.3800675 0 0.003144654 0.9773254 0 0.0007017544 0 0 0.8861039 0.1988077 -0.1666667 0 0 0 1 0 0 1.5
361 0.0743251 0.05860986 1.250175 1 0.05860986 0.07801366 0.3804584 0 0.00308642 0.9773189 0 0.0007017544 0 0 0.8825251 0.1870415 -0.1666667 0 0 0 1 0 0 1.5
362 0.07023604 0.05531204 1.234703 1 0.05531204 0.075142 0.3817324 0 0.003144654 0.9740497 0 0.0007168459 0 0 0.8798639 0.1946306 -0.1666667 0 0 0 1 0 0 1.5
363 0.06899292 0.05084025 1.209844 1 0.05084025 0.07261068 0.3832678 0 0 0.9865821 0 0 0 0 0.8799379 0.2029711 -0.1666667 0 0 0 1 0 0 1.5
364 0.07101045 0.05284286 1.24775 1 0.05284286 0.07267039 0.4087891 0 0 0.9800003 0 0 0 0 0.8844912 0.1987349 -0.2222222 0 0 0 2 0 0 1.5
365 0.06445061 0.04869654 1.24044 1 0.04869654 0.07126893 0.3888874 0 0 0.9834979 0 0.002063172 0 0 0.8830014 0.180803 -0.1666667 0 0 0 1 0 0 1.5
366 0.07545539 0.05649146 1.21242 1 0.05649146 0.0758557 0.351739 0 0 0.9897872 0 0 0 0 0.8848817 0.1884272 -0.25 0 0 0 2 0 0 1.5
367 0.06963549 0.05226779 1.243966 1 0.05226779 0.07230768 0.3595196 0 0 0.9865821 0 0.0007092199 0 0 0.885406 0.1514532 -0.1666667 0 0 0 1 0 0 1.5
368 0.07663636 0.0584107 1.240845 1 0.0584107 0.0782408 0.3902347 0 0 0.9801405 0 0.001334534 0 0 0.8869265 0.1912654 -0.1666667 0 0 0 1 0 0 1.5
369 0.0779107 0.05895161 1.245768 1 0.05895161 0.07850303 0.3734396 0 0 0.9798914 0 0.0006666667 0 0 0.8883006 0.1947016 -0.1666667 0 0 0 1 0 0 1.5
370 0.07578742 0.05946838 1.237572 1 0.05946838 0.07762184 0.3927739 0 0.00308642 0.9772246 0 0 0 0 0.8874911 0.204189 -0.1666667 0 0 0 1 0 0 1.5
371 0.07766123 0.06034987 1.238256 1 0.06034987 0.07792712 0.3704156 0 0 0.9721319 0 0.002170415 0 0 0.8790082 0.1986278 -0.1666667 0 0 0 1 0 0 1.5
372 0.07406945 0.05571403 1.231905 1 0.05571403 0.07617081 0.3783721 0 0 0.9763135 0 0.0006872852 0 0 0.878944 0.1693698 -0.1666667 0 0 0 1 0 0 1.5
373 0.07398043 0.05694544 1.236843 1 0.05694544 0.07662983 0.3815126 0 0 0.9729926 0 0.00212247 0 0 0.8773911 0.1787752 -0.3333333 0 0 0 2 0 0 1.5
374 0.07424857 0.05856064 1.233291 1 0.05856064 0.07784656 0.3983042 0 0.00308642 0.9739566 0 0.0006872852 0 0 0.8860329 0.2040575 -0.1666667 0 0 0 1 0 0 1.5
375 0.07221126 0.05699966 1.237295 1 0.05699966 0.07725888 0.357387 0 0.003401361 0.970041 0 0.0007017544 0 0 0.8820953 0.1815213 -0.1666667 0 0 0 1 0 0 1.5
376 0.07550162 0.05759928 1.236613 1 0.05759928 0.07705667 0.3806815 0 0 0.9764925 0 0.00136182 0 0 0.887139 0.1912924 -0.1666667 0 0 0 1 0 0 1.5
377 0.07479218 0.05696387 1.23662 1 0.05696387 0.07665138 0.3849134 0 0 0.9801405 0 0.001334534 0 0 0.8863671 0.1911129 -0.1666667 0 0 0 1 0 0 1.5
378 0.06875596 0.05159939 1.234223 1 0.05159939 0.07140405 0.3924627 0 0 0.9763615 0 0.0006944444 0 0 0.8759927 0.221809 -0.1666667 0 0 0 1 0 0 1.5
379 0.07011893 0.05530984 1.242859 1 0.05530984 0.07456409 0.3970235 0 0.003144654 0.9708208 0 0.0006872852 0 0 0.8853891 0.1961901 -0.1666667 0 0 0 1 0 0 1.5
380 0.07523292 0.05722673 1.243264 1 0.05722673 0.07752538 0.4033473 0 0 0.9732346 0 0.001375155 0 0 0.8865544 0.1832812 -0.1666667 0 0 0 1 0 0 1.5
381 0.06902388 0.05262138 1.241623 1 0.05262138 0.07386148 0.391372 0 0 0.9801744 0 0.002062865 0 0 0.8789419 0.1770965 -0.2222222 0 0 0 2 0 0 1.5
382 0.07549212 0.05971624 1.239625 1 0.05971624 0.07843128 0.3881337 0 0.003144654 0.9706245 0 0.0006872852 0 0 0.8872374 0.1841414 -0.1666667 0 0 0 1 0 0 1.5
383 0.07595809 0.06003635 1.242478 1 0.06003635 0.07875374 0.4078699 0 0.00308642 0.977341 0 0.0006802721 0 0 0.8852971 0.1894137 -0.1666667 0 0 0 1 0 0 1.5
384 0.06750392 0.05321421 1.245394 1 0.05321421 0.07351344 0.4009801 0 0.003401361 0.9700172 0 0.0006872852 0 0 0.8810039 0.240804 -0.1666667 0 0 0 1 0 0 1.5
385 0.07351272 0.05550158 1.248746 1 0.05550158 0.07468482 0.3893437 0 0 0.973399 0 0.000660066 0 0 0.8830248 0.1857319 -0.1666667 0 0 0 1 0 0 1.5
386 0.07606959 0.05894188 1.237334 1 0.05894188 0.07681849 0.3812135 0 0 0.9833166 0 0.002076909 0 0 0.8780338 0.1981096 -0.1666667 0 0 0 1 0 0 1.5
387 0.0762687 0.06070504 1.243835 1 0.06070504 0.0791882 0.3715458 0 0.003546099 0.9729424 0 0.0006872852 0 0 0.8869345 0.1666955 -0.1666667 0 0 0 1 0 0 1.5
388 0.07541391 0.05707541 1.248137 1 0.05707541 0.07610315 0.3910745 0 0 0.9734134 0 0.0006872852 0 0 0.8827801 0.1703368 -0.1666667 0 0 0 1 0 0 1.5
389 0.06733573 0.05107205 1.226177 1 0.05107205 0.07336297 0.4026727 0 0 0.980109 0 0.002077065 0 0 0.8808303 0.1767391 -0.1666667 0 0 0 1 0 0 1.5
390 0.06655233 0.0506872 1.242659 1 0.0506872 0.07171199 0.3838702 0 0 0.9801744 0 0.002062865 0 0 0.8813205 0.1649109 -0.2222222 0 0 0 2 0 0 1.5
391 0.06983142 0.05472172 1.236246 1 0.05472172 0.07553362 0.393448 0 0.00308642 0.9775027 0 0.0006872852 0 0 0.8853757 0.2012516 -0.1666667 0 0 0 1 0 0 1.5
392 0.07903506 0.06060567 1.226994 1 0.06060567 0.07908431 0.390614 0 0 0.983561 0 0.001341694 0 0 0.8858168 0.2044088 -0.1666667 0 0 0 1 0 0 1.5
393 0.07271241 0.05504782 1.242294 1 0.05504782 0.07597162 0.3872274 0 0 0.9739072 0 0.001328311 0 0 0.889285 0.1872365 -0.1666667 0 0 0 1 0 0 1.5
394 0.0767122 0.05958326 1.258653 1 0.05958326 0.07712263 0.3758119 0 0 0.9761474 0 0.002151715 0 0 0.8766303 0.1799012 -0.3333333 0 0 0 2 0 0 1.5
395 0.07657422 0.0590897 1.22548 1 0.0590897 0.07867395 0.3759788 0 0 0.9792506 0 0.002183968 0 0 0.8785089 0.1776628 -0.1666667 0 0 0 1 0 0 1.5
396 0.06948087 0.05520305 1.246514 1 0.05520305 0.07435321 0.3744655 0 0.003623188 0.9693789 0 0.0006872852 0 0 0.8843445 0.167542 -0.1666667 0 0 0 1 0 0 1.5
397 0.08526694 0.06595128 1.241483 1 0.06595128 0.08270994 0.3896048 0 0 0.9798939 0 0.00136182 0 0 0.8889848 0.1752639 -0.1666667 0 0 0 1 0 0 1.5
398 0.07209169 0.05526199 1.220234 1 0.05526199 0.07568375 0.4028899 0 0 0.9799833 0 0.002091246 0 0 0.8791354 0.1765866 -0.1666667 0 0 0 1 0 0 1.5
399 0.07114359 0.05395146 1.246222 1 0.05395146 0.07421577 0.3776451 0 0 0.9802977 0 0.00136182 0 0 0.8826656 0.1727362 -0.1666667 0 0 0 1 0 0 1.5
400 0.07881922 0.06071769 1.26771 1 0.06071769 0.07774424 0.3782123 0 0 0.9836866 0 0.001334534 0 0 0.8859889 0.1847011 -0.1666667 0 0 0 1 0 0 1.5
401 0.07083344 0.05616786 1.236651 1 0.05616786 0.0756537 0.3756084 0 0.003546099 0.9691496 0 0.0007017544 0 0 0.8865492 0.1693509 -0.1666667 0 0 0 1 0 0 1.5
402 0.07121527 0.05394611 1.245088 1 0.05394611 0.07466511 0.3674736 0 0 0.9798447 0 0.001397118 0 0 0.883581 0.2082997 -0.1666667 0 0 0 1 0 0 1.5
403 0.07921534 0.06028625 1.267245 1 0.06028625 0.07852337 0.3908107 0 0 0.9763719 0 0.0007017544 0 0 0.8853159 0.1522438 -0.1666667 0 0 0 1 0 0 1.5
404 0.07938662 0.06337926 1.242646 1 0.06337926 0.08096295 0.3720236 0 0.003546099 0.9731466 0 0.0006872852 0 0 0.886588 0.1655661 -0.1666667 0 0 0 1 0 0 1.5
405 0.07507954 0.05715257 1.234317 1 0.05715257 0.07696866 0.4054037 0 0 0.9770472 0 0.001315193 0 0 0.8832967 0.2018767 -0.1666667 0 0 0 1 0 0 1.5
406 0.07218653 0.05443574 1.252473 1 0.05443574 0.07381016 0.360236 0 0 0.9799833 0 0.0007017544 0 0 0.886387 0.1714484 -0.1666667 0 0 0 1 0 0 1.5
407 0.0784212 0.06004719 1.226359 1 0.06004719 0.07888817 0.3960751 0 0 0.9800196 0 0.001348039 0 0 0.8851536 0.186565 -0.1666667 0 0 0 1 0 0 1.5
408 0.06624899 0.05210446 1.243334 1 0.05210446 0.07362989 0.3653558 0 0.003546099 0.9759012 0 0.0007168459 0 0 0.8808084 0.1787121 -0.1666667 0 0 0 1 0 0 1.5
409 0.07819815 0.06180683 1.256056 1 0.06180683 0.08086497 0.3918627 0 0.003144654 0.9643308 0 0.0006802721 0 0 0.8826197 0.2134724 -0.2222222 0 0 0 2 0 0 1.5
410 0.08140671 0.0633746 1.23932 1 0.0633746 0.0807353 0.3765832 0 0 0.9829614 0 0.002151715 0 0 0.8767441 0.174768 -0.3333333 0 0 0 2 0 0 1.5
411 0.08104624 0.06168373 1.225682 1 0.06168373 0.08001413 0.3892814 0 0 0.9801987 0 0.0006410256 0 0 0.8867002 0.2006237 -0.1666667 0 0 0 1 0 0 1.5
412 0.07854554 0.05970126 1.250026 1 0.05970126 0.07804381 0.384614 0 0 0.9866426 0 0.0006666667 0 0 0.8884074 0.186749 -0.1666667 0 0 0 1 0 0 1.5
413 0.07638262 0.0597982 1.25153 1 0.0597982 0.07868339 0.3729999 0 0.00308642 0.9707425 0 0 0 0 0.8887943 0.1850431 -0.1666667 0 0 0 1 0 0 1.5
414 0.06685536 0.05258175 1.223675 1 0.05258175 0.07344904 0.3685375 0 0.003401361 0.9736261 0 0.0006872852 0 0 0.8836448 0.1821094 -0.1666667 0 0 0 1 0 0 1.5
415 0.0805941 0.06381645 1.230958 1 0.06381645 0.08246697 0.3997433 0 0.003144654 0.9771101 0 0.0006944444 0 0 0.8861531 0.190277 -0.1666667 0 0 0 1 0 0 1.5
```

</details>

<details><summary>Mode 4 · 416 states</summary>

```text
id F R H ok J repel N Npen rep3 D2 Dpen cross emptyPen Hpen noE meter rhyme E0 575 pairs bad short empty peak
0 0.01374142 0.001401961 1.009527 1 0.001401961 0.05225639 0.3439036 0 0 0.9929817 0 0.0007246377 0 0 0.8846946 0.2246359 0 0 0 0 0 0 0 1.465089
1 0.01387265 0.0009164701 1.00533 1 0.0009164701 0.05182471 0.3378981 0 0 0.9801744 0 0 0 0 0.8737684 0.1422523 0 0 0 0 0 0 0 1.5
2 0.0175176 0.004118385 0.9582667 1 0.004118385 0.05933228 0.3275381 0 0 0.9827039 0 0.001433858 0 0 0.882424 0.2072536 0 0 0 0 0 0 0 1.279258
3 0.01282852 0.001606583 1.00479 1 0.001606583 0.05056406 0.3633135 0 0 0.9865714 0 0.001419082 0 0 0.8720278 0.2697728 0 0 0 0 0 0 0 1.5
4 0.01424043 0.002290971 0.9873881 1 0.002290971 0.05365866 0.347222 0 0 0.975767 0 0.001465201 0 0 0.8766784 0.2110405 0 0 0 0 0 0 0 1.286703
5 0.01649393 0.001977613 0.9445974 1 0.001977613 0.05806529 0.3244106 0 0 0.9792797 0 0 0 0 0.8821248 0.1593552 0 0 0 0 0 0 0 1.5
6 0.01225098 0.000638397 1.009681 1 0.000638397 0.05215591 0.3331461 0 0 0.986315 0 0.001426392 0 0 0.879368 0.1602932 0 0 0 0 0 0 0 1.200641
7 0.01509018 0.002301975 0.9640649 1 0.002301975 0.05405136 0.3215527 0 0 0.9896483 0 0.0007246377 0 0 0.8818853 0.1818582 0 0 0 0 0 0 0 1.5
8 0.01532395 0.002004184 0.9265083 1 0.002004184 0.05913987 0.3234323 0 0 0.9894356 0 0.001465201 0 0 0.880022 0.237649 0 0 0 0 0 0 0 1.5
9 0.013422 0.003249308 0.9977828 1 0.003249308 0.05616792 0.3590324 0 0.003144654 0.9799353 0 0.0007246377 0 0 0.8797713 0.2308232 0 0 0 0 0 0 0 1.5
10 0.009863439 0.002717218 1.039494 1 0.002717218 0.04805113 0.3282202 0 0.003401361 0.9761022 0 0.001465201 0 0 0.8775006 0.2579559 0 0 0 0 0 0 0 1.5
11 0.01289989 0.001778993 1.030198 1 0.001778993 0.05034439 0.3412751 0 0 0.9893585 0 0.001465201 0 0 0.8694535 0.1616182 0 0 0 0 0 0 0 1.15577
12 0.01317028 0.001301233 1.009586 1 0.001301233 0.0532421 0.3439184 0 0 0.9793676 0 0.001441484 0 0 0.8818224 0.2280205 0 0 0 0 0 0 0 0.8411434
13 0.01211491 0.001727323 1.040681 1 0.001727323 0.04731627 0.3488174 0 0 0.9860342 0 0.001441484 0 0 0.877274 0.1834354 0 0 0 0 0 0 0 1.5
14 0.01346425 0.0007826728 0.9612557 1 0.0007826728 0.05362487 0.3380448 0 0 0.9895095 0 0.0007246377 0 0 0.8812077 0.246034 0 0 0 0 0 0 0 1.431678
15 0.0129437 0.001761531 1.040043 1 0.001761531 0.04762723 0.3261432 0 0 0.9786938 0 0.0007246377 0 0 0.8814986 0.1950134 0 0 0 0 0 0 0 1.5
16 0.01375831 0.001597191 0.9648777 1 0.001597191 0.05450529 0.3310421 0 0 0.9861761 0 0.001465201 0 0 0.880326 0.2200901 0 0 0 0 0 0 0 1.5
17 0.01585386 0.002439004 0.9896145 1 0.002439004 0.05655797 0.3341929 0 0 0.9891938 0 0.0007246377 0 0 0.8851845 0.2514122 0 0 0 0 0 0 0 1.5
18 0.01911053 0.00500885 0.9516681 1 0.00500885 0.06223568 0.3261064 0 0 0.9787973 0 0.001457238 0 0 0.8798061 0.2353813 0 0 0 0 0 0 0 1.0701
19 0.01680228 0.002698976 0.952401 1 0.002698976 0.05937618 0.3207089 0 0 0.9893585 0 0.0007407407 0 0 0.8864818 0.1619559 0 0 0 0 0 0 0 1.416129
20 0.01413818 0.001688442 0.9856097 1 0.001688442 0.0526975 0.3374126 0 0 0.9860372 0 0.0007246377 0 0 0.8808171 0.1652412 0 0 0 0 0 0 0 1.5
21 0.01711053 0.002598154 0.9466928 1 0.002598154 0.05804952 0.3461829 0 0 0.9861081 0 0 0 0 0.8811604 0.2014219 0 0 0 0 0 0 0 1.133691
22 0.01691771 0.003057183 0.8835208 1 0.003057183 0.06127106 0.3307256 0 0 0.9894356 0 0.001457238 0 0 0.8808149 0.1941517 0 0 0 0 0 0 0 1.5
23 0.01555398 0.002332649 0.9303926 1 0.002332649 0.05874611 0.3239682 0 0 0.9895095 0 0.001465201 0 0 0.876466 0.1618245 0 0 0 0 0 0 0 1.5
24 0.01465606 0.001513568 0.9314173 1 0.001513568 0.05843079 0.3384626 0 0 0.9893585 0 0.001465201 0 0 0.876885 0.1691455 0 0 0 0 0 0 0 1.5
25 0.0140458 0.001858289 0.9905906 1 0.001858289 0.05454715 0.3296409 0 0 0.9895095 0 0.001449275 0 0 0.8771548 0.1862145 -0.1666667 0 0 0 1 0 0 1.5
26 0.01446569 0.002168788 0.9457256 1 0.002168788 0.05504843 0.3162487 0 0 0.9861022 0 0.001465201 0 0 0.8877627 0.2174877 0 0 0 0 0 0 0 1.5
27 0.01526625 0.002242595 0.9610374 1 0.002242595 0.05795543 0.324925 0 0 0.9792345 0 0.001465201 0 0 0.8819729 0.1884824 0 0 0 0 0 0 0 1.5
28 0.01378044 0.001230083 0.9362777 1 0.001230083 0.05606222 0.3093439 0 0 0.9826329 0 0.001465201 0 0 0.8809495 0.2171588 0 0 0 0 0 0 0 1.5
29 0.01407884 0.001230624 0.9355161 1 0.001230624 0.05725366 0.3139145 0 0 0.9826329 0 0.001465201 0 0 0.8820366 0.21737 0 0 0 0 0 0 0 1.5
30 0.01393248 0.00370163 0.9471535 1 0.00370163 0.06064126 0.3230909 0 0.003472222 0.9826329 0 0.001457238 0 0 0.8845849 0.1941939 0 0 0 0 0 0 0 1.493085
31 0.01866416 0.004434285 0.9540896 1 0.004434285 0.05981804 0.3252279 0 0 0.978945 0 0.0007246377 0 0 0.8805096 0.1923004 0 0 0 0 0 0 0 1.5
32 0.01728008 0.002986174 0.963018 1 0.002986174 0.05717562 0.3333108 0 0 0.9861081 0 0 0 0 0.8802438 0.1622513 0 0 0 0 0 0 0 1.245065
33 0.01723271 0.003363067 0.9575521 1 0.003363067 0.05840898 0.3408762 0 0 0.9858895 0 0.0007326007 0 0 0.8817255 0.2427966 0 0 0 0 0 0 0 1.363993
34 0.01621564 0.002427651 0.9627318 1 0.002427651 0.05805049 0.3276105 0 0 0.9860372 0 0.0007246377 0 0 0.8817058 0.2269011 0 0 0 0 0 0 0 1.112338
35 0.0181345 0.004377215 0.9515099 1 0.004377215 0.06085809 0.3195041 0 0 0.9894356 0 0.001457238 0 0 0.8808473 0.1939513 0 0 0 0 0 0 0 1.5
36 0.01835269 0.003953372 0.9586431 1 0.003953372 0.05759728 0.3344291 0 0 0.9864457 0 0 0 0 0.8815784 0.1626473 0 0 0 0 0 0 0 1.34986
37 0.02158198 0.00663686 0.9482227 1 0.00663686 0.06274343 0.3383355 0 0 0.9828934 0 0.0007407407 0 0 0.8865619 0.1179509 0 0 0 0 0 0 0 1.477723
38 0.02096574 0.005972419 0.9455117 1 0.005972419 0.06290368 0.3360813 0 0 0.9858895 0 0.0007326007 0 0 0.8860072 0.2443331 0 0 0 0 0 0 0 1.170106
39 0.01488383 0.001913231 0.9885364 1 0.001913231 0.05478095 0.3378155 0 0 0.9929817 0 0.0007246377 0 0 0.8859498 0.2241475 0 0 0 0 0 0 0 1.047352
40 0.01822784 0.00445515 0.9370795 1 0.00445515 0.06095227 0.3212356 0 0 0.982414 0 0.001465378 0 0 0.8793067 0.1850511 0 0 0 0 0 0 0 1.5
41 0.01817338 0.003776469 0.9376162 1 0.003776469 0.06055061 0.327841 0 0 0.9862948 0 0.0007407407 0 0 0.885323 0.1181962 0 0 0 0 0 0 0 0.9328685
42 0.01910886 0.004347743 0.9364974 1 0.004347743 0.06197488 0.3268542 0 0 0.9894356 0 0.0007326007 0 0 0.8825513 0.242126 0 0 0 0 0 0 0 1.5
43 0.01702805 0.00347111 0.9556996 1 0.00347111 0.06002486 0.311444 0 0 0.9895095 0 0.001449275 0 0 0.8786972 0.1619057 0 0 0 0 0 0 0 1.236319
44 0.0163288 0.002692784 0.9689114 1 0.002692784 0.05747446 0.3162038 0 0 0.9860342 0 0.0007326007 0 0 0.8844843 0.2120588 0 0 0 0 0 0 0 1.359656
45 0.02255132 0.006349318 0.9340398 1 0.006349318 0.06480801 0.3117357 0 0 0.9825561 0 0 0 0 0.880887 0.2058219 0 0 0 0 0 0 0 1.332261
46 0.0177251 0.004263445 0.946207 1 0.004263445 0.05970815 0.3139253 0 0 0.9893585 0 0.001465378 0 0 0.8892615 0.1940511 0 0 0 0 0 0 0 1.5
47 0.01722005 0.003056366 0.9433718 1 0.003056366 0.05955328 0.3406243 0 0 0.9929817 0 0.0007246377 0 0 0.8816328 0.2428807 0 0 0 0 0 0 0 1.381251
48 0.02103314 0.006303829 0.9588507 1 0.006303829 0.06188022 0.3390574 0 0 0.9828934 0 0.0007407407 0 0 0.8864721 0.1168002 0 0 0 0 0 0 0 1.5
49 0.0223705 0.007087825 0.9431979 1 0.007087825 0.06402926 0.3085121 0 0 0.9860284 0 0.0007246377 0 0 0.8837994 0.2162476 0 0 0 0 0 0 0 1.375985
50 0.0230572 0.007218674 0.9161898 1 0.007218674 0.06628449 0.3207262 0 0 0.9894356 0 0.0007326007 0 0 0.8840711 0.1935846 0 0 0 0 0 0 0 1.368102
51 0.02192615 0.006920521 0.9503727 1 0.006920521 0.0629529 0.3376307 0 0 0.9758813 0 0.0007326007 0 0 0.8838135 0.187141 0 0 0 0 0 0 0 1.256258
52 0.02469917 0.008599273 0.9344399 1 0.008599273 0.06717736 0.3161253 0 0 0.9832381 0 0.0006944444 0 0 0.881892 0.2124362 0 0 0 0 0 0 0 1.424346
53 0.02712851 0.0104924 0.9447272 1 0.0104924 0.06654441 0.3256305 0 0 0.9897846 0 0 0 0 0.8851403 0.2222837 0 0 0 0 0 0 0 1.407463
54 0.01971785 0.006631482 0.9463667 1 0.006631482 0.06375466 0.3444432 0 0 0.9860937 0 0.002852292 0 0 0.88018 0.2321941 0 0 0 0 0 0 0 1.303353
55 0.02145271 0.006441749 0.9376059 1 0.006441749 0.06297424 0.3349375 0 0 0.976023 0 0.0007326007 0 0 0.8860701 0.1877678 0 0 0 0 0 0 0 1.187479
56 0.01902162 0.006528316 0.882482 1 0.006528316 0.06644603 0.3198255 0 0.003401361 0.9796483 0 0.0007168459 0 0 0.881268 0.2471202 0 0 0 0 0 0 0 1.5
57 0.02488855 0.008827337 0.9279074 1 0.008827337 0.06720781 0.3230508 0 0 0.9787202 0 0.0007407407 0 0 0.8792988 0.1865795 0 0 0 0 0 0 0 1.396456
58 0.02100343 0.005728237 0.9659171 1 0.005728237 0.06110077 0.3258351 0 0 0.9830444 0 0 0 0 0.8820882 0.1417202 0 0 0 0 0 0 0 1.5
59 0.02102749 0.006183318 0.9566724 1 0.006183318 0.06230709 0.3416397 0 0 0.9794244 0 0.0007326007 0 0 0.8844825 0.1676338 0 0 0 0 0 0 0 1.5
60 0.02212276 0.007064188 0.9324307 1 0.007064188 0.06319725 0.3376758 0 0 0.9793503 0 0.0007407407 0 0 0.8872534 0.1376872 0 0 0 0 0 0 0 1.5
61 0.02027368 0.006116865 0.9697313 1 0.006116865 0.05952579 0.3164669 0 0 0.9864939 0 0.0007246377 0 0 0.8847578 0.1957197 0 0 0 0 0 0 0 1.5
62 0.02208202 0.007360186 0.938638 1 0.007360186 0.06471628 0.3209282 0 0 0.9824173 0 0.001457238 0 0 0.8820903 0.2331171 0 0 0 0 0 0 0 1.408877
63 0.02247568 0.006740754 0.9137749 1 0.006740754 0.06587012 0.3280298 0 0 0.9824911 0 0.0007326007 0 0 0.8807997 0.2224426 0 0 0 0 0 0 0 1.5
64 0.02962689 0.01232399 0.9054194 1 0.01232399 0.07214198 0.3356483 0 0 0.9897631 0 0.0007326007 0 0 0.8842509 0.2310267 0 0 0 0 0 0 0 1.496357
65 0.02629296 0.01182807 0.9120824 1 0.01182807 0.07068006 0.3383443 0 0.003205128 0.9798129 0 0 0 0 0.8969166 0.2682363 0 0 0 0 0 0 0 1.475989
66 0.02421781 0.007715806 0.9392264 1 0.007715806 0.06600802 0.3297756 0 0 0.9821016 0 0 0 0 0.8802616 0.218672 0 0 0 0 0 0 0 1.429537
67 0.02534934 0.009213159 0.9300852 1 0.009213159 0.06747512 0.3340963 0 0 0.9790644 0 0.0007326007 0 0 0.8785658 0.2252159 -0.08333333 0 0 0 1 0 0 1.5
68 0.02129429 0.006228395 0.9549204 1 0.006228395 0.06304134 0.3250748 0 0 0.9832381 0 0.0006944444 0 0 0.8811442 0.2599019 0 0 0 0 0 0 0 1.5
69 0.01888642 0.006764403 0.9395421 1 0.006764403 0.06459919 0.3338392 0 0.003333333 0.9693001 0 0.0006944444 0 0 0.8831676 0.2483801 0 0 0 0 0 0 0 1.357011
70 0.02031164 0.009176099 0.9591734 1 0.009176099 0.06394539 0.3259108 0 0.003401361 0.9768313 0 0.001449447 0 0 0.8851747 0.2417041 0 0 0 0 0 0 0 1.437725
71 0.0287615 0.01160618 0.9270665 1 0.01160618 0.07158424 0.3287475 0 0 0.9893585 0 0.0007407407 0 0 0.8828555 0.2085043 0 0 0 0 0 0 0 1.5
72 0.022046 0.009377072 0.9695047 1 0.009377072 0.06302137 0.335506 0 0.00308642 0.9838908 0 0 0 0 0.8837729 0.2054974 0 0 0 0 0 0 0 1.5
73 0.02850637 0.01106852 0.9052267 1 0.01106852 0.06975142 0.3261113 0 0 0.9899759 0 0 0 0 0.8870746 0.3092715 0 0 0 0 0 0 0 1.5
74 0.01957842 0.005232791 0.9282174 1 0.005232791 0.06321147 0.3201192 0 0 0.9824911 0 0.001457238 0 0 0.8795521 0.2300797 0 0 0 0 0 0 0 1.405182
75 0.02614849 0.009827698 0.9334595 1 0.009827698 0.06806094 0.3113537 0 0 0.9798367 0 0.0006944444 0 0 0.881898 0.2350242 0 0 0 0 0 0 0 1.5
76 0.02218193 0.007575088 0.9747404 1 0.007575088 0.06123439 0.3533177 0 0 0.9763407 0 0.0007017544 0 0 0.8868067 0.1954308 0 0 0 0 0 0 0 1.5
77 0.01806298 0.006157097 0.9456682 1 0.006157097 0.06359397 0.3112189 0 0.003267974 0.9761459 0 0.0007246377 0 0 0.8832626 0.2061044 0 0 0 0 0 0 0 1.123635
78 0.02290304 0.007831945 0.9284311 1 0.007831945 0.06611333 0.3220195 0 0 0.9894356 0 0.001457238 0 0 0.8813553 0.1934648 0 0 0 0 0 0 0 1.476007
79 0.02591305 0.009369197 0.9636724 1 0.009369197 0.06617542 0.3221409 0 0 0.9827748 0 0 0 0 0.8877957 0.2500741 0 0 0 0 0 0 0 1.5
80 0.02832694 0.01067428 0.9180526 1 0.01067428 0.07061064 0.3077445 0 0 0.9896483 0 0 0 0 0.8862586 0.2326775 0 0 0 0 0 0 0 1.5
81 0.02398337 0.008053484 0.9239859 1 0.008053484 0.06664994 0.3184148 0 0 0.9929078 0 0.0007326007 0 0 0.8844074 0.2216551 0 0 0 0 0 0 0 1.5
82 0.02798905 0.01107881 0.9545764 1 0.01107881 0.06764096 0.3309756 0 0 0.9895745 0 0 0 0 0.8891544 0.2698269 0 0 0 0 0 0 0 1.5
83 0.02087823 0.008125676 0.9235473 1 0.008125676 0.06655179 0.3451505 0 0.003144654 0.9831857 0 0.0007407407 0 0 0.8933161 0.1897297 0 0 0 0 0 0 0 1.5
84 0.02289668 0.00978491 0.92709 1 0.00978491 0.06929892 0.3315531 0 0.003472222 0.9767078 0 0.0007407407 0 0 0.8888876 0.1612342 -0.1666667 0 0 0 1 0 0 1.5
85 0.02655025 0.009985858 0.9098173 1 0.009985858 0.06922053 0.3338953 0 0 0.9825558 0 0.0007407407 0 0 0.8894264 0.1810495 0 0 0 0 0 0 0 1.5
86 0.03129051 0.01323818 0.9293534 1 0.01323818 0.07220931 0.3338612 0 0 0.9837265 0 0 0 0 0.8907699 0.2973447 0 0 0 0 0 0 0 1.5
87 0.02837433 0.01186334 0.927567 1 0.01186334 0.06891136 0.3120984 0 0 0.986028 0 0.0007168459 0 0 0.8860367 0.155993 0 0 0 0 0 0 0 1.5
88 0.02993574 0.01188971 0.9239533 1 0.01188971 0.07218414 0.3294721 0 0 0.9861022 0 0 0 0 0.8862347 0.2778596 0 0 0 0 0 0 0 1.5
89 0.02757036 0.01079743 0.9080977 1 0.01079743 0.07002214 0.3390729 0 0 0.9827448 0 0.0007326007 0 0 0.8818329 0.263091 0 0 0 0 0 0 0 1.5
90 0.02620751 0.00979441 0.9123893 1 0.00979441 0.0685828 0.3178804 0 0 0.9929078 0 0.0007326007 0 0 0.8839136 0.2309143 0 0 0 0 0 0 0 1.428116
91 0.03137204 0.01358755 0.935843 1 0.01358755 0.07113797 0.325391 0 0 0.9897192 0 0 0 0 0.8879804 0.253519 0 0 0 0 0 0 0 1.5
92 0.02369191 0.01044732 0.9175941 1 0.01044732 0.06872927 0.3403715 0 0.003205128 0.9795263 0 0.0007326007 0 0 0.8860186 0.229014 0 0 0 0 0 0 0 1.5
93 0.02761052 0.01256477 0.9191064 1 0.01256477 0.07276163 0.3464998 0 0.003144654 0.9834755 0 0 0 0 0.8902164 0.2758659 0 0 0 0 0 0 0 1.5
94 0.02807441 0.0103556 0.9067961 1 0.0103556 0.07087525 0.3253816 0 0 0.9865193 0 0 0 0 0.8857571 0.2233454 0 0 0 0 0 0 0 1.5
95 0.02323894 0.009611974 0.9068129 1 0.009611974 0.07001687 0.3430376 0 0.003144654 0.9727692 0 0.0007326007 0 0 0.887519 0.2359504 0 0 0 0 0 0 0 1.279734
96 0.02784589 0.01122087 0.9369562 1 0.01122087 0.06946304 0.3190608 0 0 0.9894294 0 0.0007407407 0 0 0.8867862 0.1935992 0 0 0 0 0 0 0 1.5
97 0.03060175 0.0131005 0.9448481 1 0.0131005 0.07000502 0.3206434 0 0 0.9858124 0 0 0 0 0.8870805 0.2057012 -0.1666667 0 0 0 1 0 0 1.5
98 0.02433053 0.01083236 0.9347238 1 0.01083236 0.06946984 0.3353681 0 0.003144654 0.9763833 0 0.0007246377 0 0 0.8884134 0.261672 0 0 0 0 0 0 0 1.5
99 0.03168899 0.01385036 0.9339516 1 0.01385036 0.07135454 0.3431895 0 0 0.9860284 0 0 0 0 0.8898754 0.2566149 0 0 0 0 0 0 0 1.5
100 0.03173365 0.01484971 0.9265042 1 0.01484971 0.07339657 0.3282058 0 0 0.976193 0 0.001465201 0 0 0.8882455 0.2739304 0 0 0 0 0 0 0 1.5
101 0.02772557 0.01155306 0.9127468 1 0.01155306 0.07055086 0.3245838 0 0 0.9897192 0 0.001465201 0 0 0.8946265 0.2770821 0 0 0 0 0 0 0 1.5
102 0.03043823 0.01371492 0.9336286 1 0.01371492 0.07275404 0.3339631 0 0 0.9832852 0 0.001465201 0 0 0.8946413 0.3056361 0 0 0 0 0 0 0 1.5
103 0.02859381 0.01160875 0.9313048 1 0.01160875 0.07090322 0.3453194 0 0 0.9760509 0 0.0007407407 0 0 0.8930838 0.2063872 0 0 0 0 0 0 0 1.5
104 0.03123342 0.01323483 0.9228609 1 0.01323483 0.07199437 0.3284037 0 0 0.9782242 0 0 0 0 0.8822106 0.2092385 0 0 0 0 0 0 0 1.5
105 0.02677621 0.0122963 0.9249632 1 0.0122963 0.07074013 0.3157733 0 0.003205128 0.9834299 0 0 0 0 0.8903776 0.2694187 0 0 0 0 0 0 0 1.5
106 0.02604919 0.01137927 0.9389587 1 0.01137927 0.07125829 0.3353536 0 0.003144654 0.9728372 0 0 0 0 0.8889125 0.2637175 0 0 0 0 0 0 0 1.5
107 0.02781407 0.013351 0.9116324 1 0.013351 0.07336132 0.3463205 0 0.003144654 0.9726244 0 0.0007326007 0 0 0.8842527 0.2351976 0 0 0 0 0 0 0 1.5
108 0.02466369 0.01107634 0.911224 1 0.01107634 0.06985845 0.3396638 0 0.003144654 0.9869477 0 0.0007326007 0 0 0.8927861 0.2561472 0 0 0 0 0 0 0 1.5
109 0.02842122 0.01115836 0.9114464 1 0.01115836 0.07201442 0.3219108 0 0 0.9858124 0 0.0007407407 0 0 0.8898401 0.1962527 0 0 0 0 0 0 0 1.5
110 0.02780551 0.01035034 0.9136453 1 0.01035034 0.06982068 0.333798 0 0 0.9897137 0 0 0 0 0.8872 0.2292092 0 0 0 0 0 0 0 1.5
111 0.03331663 0.01486165 0.9396685 1 0.01486165 0.07381993 0.3383068 0 0 0.9799294 0 0 0 0 0.8895289 0.2872288 0 0 0 0 0 0 0 1.5
112 0.02874964 0.01411856 0.945467 1 0.01411856 0.07134485 0.3154447 0 0.003205128 0.9798129 0 0 0 0 0.8909319 0.2708437 0 0 0 0 0 0 0 1.5
113 0.03149721 0.01380778 0.9394939 1 0.01380778 0.07075772 0.3242191 0 0 0.9861731 0 0 0 0 0.8904601 0.2709328 0 0 0 0 0 0 0 1.5
114 0.02996184 0.0123391 0.9446682 1 0.0123391 0.07049098 0.3221817 0 0 0.9757945 0 0 0 0 0.8832255 0.2472802 0 0 0 0 0 0 0 1.5
115 0.02404025 0.008882964 0.9683963 1 0.008882964 0.06648995 0.3231215 0 0 0.9767082 0 0.001465201 0 0 0.8889115 0.2627304 0 0 0 0 0 0 0 1.5
116 0.02822234 0.01352141 0.9291039 1 0.01352141 0.07162424 0.3320787 0 0.003205128 0.975427 0 0 0 0 0.8865908 0.2461178 0 0 0 0 0 0 0 1.5
117 0.03214898 0.01642162 0.920837 1 0.01642162 0.07572992 0.3074792 0 0.003205128 0.9688816 0 0 0 0 0.8876023 0.2435482 0 0 0 0 0 0 0 1.5
118 0.03167247 0.01493333 0.9434694 1 0.01493333 0.07281737 0.3266359 0 0 0.9797391 0 0.001465201 0 0 0.8879486 0.2719368 0 0 0 0 0 0 0 1.5
119 0.02902325 0.01398863 0.9177598 1 0.01398863 0.0727171 0.3357282 0 0.003144654 0.9763094 0 0 0 0 0.8891276 0.2739121 0 0 0 0 0 0 0 1.5
120 0.03104985 0.013104 0.9548415 1 0.013104 0.07178341 0.3296278 0 0 0.9781657 0 0 0 0 0.8919412 0.2641594 0 0 0 0 0 0 0 1.5
121 0.02709582 0.01360635 0.9297878 1 0.01360635 0.0723973 0.3323593 0 0.003144654 0.9765531 0 0.001465201 0 0 0.8895488 0.1916044 -0.1666667 0 0 0 1 0 0 1.5
122 0.03108937 0.01377963 0.9295133 1 0.01377963 0.07216934 0.3251369 0 0 0.9824142 0 0.0007326007 0 0 0.8834411 0.246145 0 0 0 0 0 0 0 1.5
123 0.0329988 0.01529 0.9157941 1 0.01529 0.07379816 0.3348744 0 0 0.9794492 0 0.0007407407 0 0 0.8844008 0.205137 0 0 0 0 0 0 0 1.5
124 0.02841108 0.0118359 0.9502639 1 0.0118359 0.06923114 0.3355829 0 0 0.9893617 0 0.0007326007 0 0 0.8819335 0.2468868 0 0 0 0 0 0 0 1.5
125 0.02900875 0.01149532 0.94088 1 0.01149532 0.07005371 0.3163285 0 0 0.9861022 0 0 0 0 0.8884048 0.2707182 0 0 0 0 0 0 0 1.5
126 0.03242835 0.01466693 0.9413206 1 0.01466693 0.07104567 0.3444041 0 0 0.9895745 0 0 0 0 0.8897698 0.2545299 0 0 0 0 0 0 0 1.5
127 0.03403216 0.01602415 0.9590345 1 0.01602415 0.07203206 0.3475298 0 0 0.9859634 0 0 0 0 0.8838324 0.2054709 0 0 0 0 0 0 0 1.5
128 0.02833921 0.01436974 0.9385146 1 0.01436974 0.07129337 0.3357088 0 0.003144654 0.9799294 0 0.0007092199 0 0 0.8838216 0.1951396 0 0 0 0 0 0 0 1.5
129 0.03097178 0.01402245 0.8993308 1 0.01402245 0.07365815 0.3488708 0 0 0.9830724 0 0.001465201 0 0 0.8882011 0.2704325 0 0 0 0 0 0 0 1.5
130 0.03497618 0.01676266 0.9455888 1 0.01676266 0.07285409 0.334278 0 0 0.9798838 0 0 0 0 0.8898505 0.2798642 0 0 0 0 0 0 0 1.5
131 0.02672133 0.01645757 0.9466508 1 0.01645757 0.0726794 0.340919 0 0.007189239 0.9649911 0 0.0007168459 0 0 0.8826936 0.2078168 0 0 0 0 0 0 0 1.5
132 0.02732401 0.01138082 0.9395318 1 0.01138082 0.06963358 0.3472147 0 0 0.9895745 0 0.001465201 0 0 0.887962 0.2983454 0 0 0 0 0 0 0 1.5
133 0.03218731 0.01489151 0.9181411 1 0.01489151 0.07504401 0.3353444 0 0 0.9868313 0 0.001465201 0 0 0.890393 0.2950051 0 0 0 0 0 0 0 1.5
134 0.029544 0.01283024 0.9300177 1 0.01283024 0.06978544 0.3253172 0 0 0.9744069 0 0.0007326007 0 0 0.8848737 0.2453543 0 0 0 0 0 0 0 1.5
135 0.03232943 0.0142497 0.9402811 1 0.0142497 0.0723189 0.3203283 0 0 0.9861731 0 0 0 0 0.8857426 0.264511 0 0 0 0 0 0 0 1.5
136 0.0311066 0.01351605 0.9420198 1 0.01351605 0.07036217 0.3371949 0 0 0.9899759 0 0 0 0 0.8856009 0.240642 0 0 0 0 0 0 0 1.5
137 0.03033227 0.01596136 0.9320298 1 0.01596136 0.07326709 0.3366125 0 0.003205128 0.9786093 0 0.0007407407 0 0 0.8837215 0.1722963 0 0 0 0 0 0 0 1.5
138 0.03085655 0.01305377 0.9364518 1 0.01305377 0.07121111 0.345468 0 0 0.9722662 0 0 0 0 0.885605 0.2208051 0 0 0 0 0 0 0 1.5
139 0.03042769 0.01389961 0.9181255 1 0.01389961 0.07197312 0.3397997 0 0 0.9896483 0 0.001465201 0 0 0.8879809 0.2535765 0 0 0 0 0 0 0 1.5
140 0.03050719 0.01323473 0.9418371 1 0.01323473 0.06908983 0.332533 0 0 0.9896483 0 0 0 0 0.8892083 0.2686163 0 0 0 0 0 0 0 1.5
141 0.03311124 0.01766221 0.9284185 1 0.01766221 0.07461665 0.3265106 0 0.003205128 0.9798129 0 0 0 0 0.8906371 0.27991 0 0 0 0 0 0 0 1.5
142 0.03453348 0.01631651 0.9238564 1 0.01631651 0.07286788 0.3270973 0 0 0.9861022 0 0 0 0 0.8876579 0.2647256 0 0 0 0 0 0 0 1.5
143 0.0303715 0.01309224 0.9099651 1 0.01309224 0.07207997 0.3371863 0 0 0.9829953 0 0.0007407407 0 0 0.8911848 0.2008374 0 0 0 0 0 0 0 1.5
144 0.03525884 0.01681647 0.9297815 1 0.01681647 0.0737695 0.3291854 0 0 0.9895745 0 0 0 0 0.8941123 0.3144437 0 0 0 0 0 0 0 1.5
145 0.03285636 0.01443449 0.9392952 1 0.01443449 0.0736875 0.3170783 0 0 0.97901 0 0 0 0 0.8846196 0.2637175 0 0 0 0 0 0 0 1.5
146 0.03499686 0.01667214 0.9352062 1 0.01667214 0.07329888 0.3205339 0 0 0.9861731 0 0 0 0 0.8877761 0.2705737 0 0 0 0 0 0 0 1.5
147 0.03082033 0.01618859 0.9754617 1 0.01618859 0.07087264 0.3244643 0 0.00308642 0.9736808 0 0 0 0 0.888851 0.2739367 0 0 0 0 0 0 0 1.5
148 0.03366493 0.0150707 0.9352492 1 0.0150707 0.07437691 0.3335945 0 0 0.9727207 0 0 0 0 0.8881446 0.2540573 0 0 0 0 0 0 0 1.5
149 0.0325978 0.01436015 0.9502939 1 0.01436015 0.07295062 0.3304596 0 0 0.9798783 0 0 0 0 0.8939234 0.2513467 0 0 0 0 0 0 0 1.5
150 0.02929717 0.01501131 0.9542835 1 0.01501131 0.06996395 0.3550308 0 0.003205128 0.9797391 0 0 0 0 0.889499 0.2450863 -0.08333333 0 0 0 1 0 0 1.5
151 0.02691744 0.01353945 0.934171 1 0.01353945 0.07195138 0.3356054 0 0.003144654 0.9834016 0 0.001465201 0 0 0.8948574 0.306037 0 0 0 0 0 0 0 1.5
152 0.03373772 0.01554292 0.9680491 1 0.01554292 0.07277923 0.3417391 0 0 0.9765961 0 0 0 0 0.8866521 0.2471225 0 0 0 0 0 0 0 1.5
153 0.02911554 0.01192662 0.9183472 1 0.01192662 0.06875567 0.3327035 0 0 0.9861731 0 0 0 0 0.8845645 0.2446479 -0.08333333 0 0 0 1 0 0 1.5
154 0.03759652 0.01935555 0.9372991 1 0.01935555 0.07589428 0.3264079 0 0 0.9801124 0 0.0007326007 0 0 0.8859533 0.2462006 0 0 0 0 0 0 0 1.5
155 0.02847011 0.01183382 0.9231304 1 0.01183382 0.06947556 0.3384728 0 0 0.9858156 0 0.0007326007 0 0 0.8872219 0.2317474 0 0 0 0 0 0 0 1.5
156 0.0314654 0.01385299 0.9396989 1 0.01385299 0.07044964 0.3206403 0 0 0.9861022 0 0 0 0 0.8894906 0.2801648 0 0 0 0 0 0 0 1.5
157 0.02673004 0.01243633 0.9356932 1 0.01243633 0.07262084 0.3514272 0 0.003144654 0.97646 0 0.0007168459 0 0 0.8847807 0.2399318 0 0 0 0 0 0 0 1.5
158 0.03359289 0.01751804 0.9142292 1 0.01751804 0.07642061 0.3437937 0 0.003030303 0.9735537 0 0 0 0 0.8829401 0.2648201 0 0 0 0 0 0 0 1.5
159 0.03339305 0.0151892 0.9350481 1 0.0151892 0.0728154 0.3305012 0 0 0.9861022 0 0 0 0 0.8873147 0.2800682 0 0 0 0 0 0 0 1.5
160 0.0340212 0.01609952 0.9393382 1 0.01609952 0.07168673 0.3403369 0 0 0.9816424 0 0 0 0 0.8877028 0.2476352 0 0 0 0 0 0 0 1.5
161 0.02998571 0.01583499 0.950257 1 0.01583499 0.07109563 0.3393956 0 0.003623188 0.9789362 0 0 0 0 0.8808903 0.277382 0 0 0 0 0 0 0 1.5
162 0.03238542 0.01481135 0.9671036 1 0.01481135 0.07029626 0.3247879 0 0 0.9851885 0 0 0 0 0.8881837 0.2802869 0 0 0 0 0 0 0 1.5
163 0.03493964 0.01693983 0.9480247 1 0.01693983 0.07199923 0.3483907 0 0 0.9861022 0 0 0 0 0.8868877 0.2446131 -0.08333333 0 0 0 1 0 0 1.5
164 0.04063593 0.02141817 0.9577386 1 0.02141817 0.07687103 0.3281915 0 0 0.9861731 0 0 0 0 0.8876579 0.2647256 0 0 0 0 0 0 0 1.5
165 0.03748985 0.01861256 0.9219361 1 0.01861256 0.07550914 0.3470786 0 0 0.9896483 0 0 0 0 0.8883396 0.2281422 0 0 0 0 0 0 0 1.5
166 0.03188808 0.01486142 0.9307308 1 0.01486142 0.07097406 0.3270834 0 0 0.9895064 0 0.0007168459 0 0 0.8898824 0.1733027 0 0 0 0 0 0 0 1.5
167 0.03320794 0.01507436 0.9416019 1 0.01507436 0.07253433 0.3164718 0 0 0.9861022 0 0 0 0 0.8864229 0.2794391 0 0 0 0 0 0 0 1.5
168 0.0331143 0.01528273 0.9288425 1 0.01528273 0.07132627 0.3392174 0 0 0.9822695 0 0 0 0 0.8855852 0.2481634 0 0 0 0 0 0 0 1.5
169 0.03866089 0.01948918 0.9400177 1 0.01948918 0.07668684 0.3465 0 0 0.9858833 0 0 0 0 0.8835813 0.2793694 0 0 0 0 0 0 0 1.5
170 0.03166926 0.0166358 0.9475355 1 0.0166358 0.07295433 0.3297391 0 0.003205128 0.9832171 0 0 0 0 0.8899371 0.2688266 0 0 0 0 0 0 0 1.5
171 0.02837345 0.01417297 0.9520282 1 0.01417297 0.06962246 0.3160044 0 0.003205128 0.9798838 0 0 0 0 0.8904382 0.280103 0 0 0 0 0 0 0 1.5
172 0.03146993 0.01382551 0.9087987 1 0.01382551 0.07354065 0.3401978 0 0 0.9795231 0 0.0007407407 0 0 0.8890372 0.1619498 -0.1666667 0 0 0 1 0 0 1.5
173 0.03657327 0.01791367 0.9262556 1 0.01791367 0.07463842 0.3459143 0 0 0.9861022 0 0 0 0 0.8899897 0.2793653 0 0 0 0 0 0 0 1.5
174 0.03471177 0.01629118 0.9343353 1 0.01629118 0.07368239 0.3578516 0 0 0.9861731 0 0 0 0 0.8871285 0.2492397 0 0 0 0 0 0 0 1.5
175 0.03818172 0.01926261 0.9482124 1 0.01926261 0.07567644 0.3281915 0 0 0.9861731 0 0 0 0 0.8876579 0.2647256 0 0 0 0 0 0 0 1.5
176 0.03616012 0.02027827 0.9595078 1 0.02027827 0.07564862 0.3381221 0 0.003030303 0.9771765 0 0 0 0 0.8855871 0.2709791 0 0 0 0 0 0 0 1.5
177 0.0419132 0.0220962 0.9375105 1 0.0220962 0.07926803 0.3269973 0 0 0.9861051 0 0 0 0 0.8856814 0.2708593 0 0 0 0 0 0 0 1.5
178 0.03782118 0.01892972 0.9288041 1 0.01892972 0.07556582 0.3648426 0 0 0.9863013 0 0 0 0 0.887062 0.2183364 0 0 0 0 0 0 0 1.5
179 0.03452116 0.01847979 0.9322631 1 0.01847979 0.07674413 0.3418778 0 0.003144654 0.9797875 0 0 0 0 0.8853317 0.2644855 0 0 0 0 0 0 0 1.5
180 0.04201335 0.02229576 0.9461169 1 0.02229576 0.07887036 0.3733307 0 0 0.9802543 0 0 0 0 0.8851099 0.2553425 0 0 0 0 0 0 0 1.5
181 0.04266472 0.02254352 0.9201948 1 0.02254352 0.08048482 0.3328515 0 0 0.9837265 0 0 0 0 0.8925456 0.2986378 0 0 0 0 0 0 0 1.5
182 0.0355617 0.01725547 0.9631889 1 0.01725547 0.07322493 0.3219407 0 0 0.9861022 0 0 0 0 0.8888022 0.2804557 0 0 0 0 0 0 0 1.5
183 0.03605802 0.01741553 0.9462238 1 0.01741553 0.07456994 0.3287259 0 0 0.9861731 0 0 0 0 0.8881516 0.2554663 0 0 0 0 0 0 0 1.5
184 0.04226277 0.02261345 0.9432156 1 0.02261345 0.07859731 0.3440368 0 0 0.9860342 0 0 0 0 0.8862747 0.2703099 0 0 0 0 0 0 0 1.5
185 0.03668473 0.01820734 0.9646819 1 0.01820734 0.07390957 0.3406043 0 0 0.9861022 0 0 0 0 0.8898183 0.2800589 0 0 0 0 0 0 0 1.5
186 0.03537548 0.01931935 0.9393181 1 0.01931935 0.07704502 0.3385401 0 0.003205128 0.9767391 0 0 0 0 0.8877699 0.2741117 0 0 0 0 0 0 0 1.5
187 0.0405542 0.02148786 0.9640445 1 0.02148786 0.07626537 0.3281053 0 0 0.9861731 0 0 0 0 0.8876579 0.2647256 0 0 0 0 0 0 0 1.5
188 0.03454505 0.01598703 0.9253635 1 0.01598703 0.07423207 0.3268627 0 0 0.9861022 0 0 0 0 0.8888717 0.2801648 0 0 0 0 0 0 0 1.5
189 0.03766287 0.02134052 0.9496384 1 0.02134052 0.07810991 0.3329321 0 0.003205128 0.975427 0 0 0 0 0.8855728 0.2308852 0 0 0 0 0 0 0 1.5
190 0.037741 0.01875723 0.9451308 1 0.01875723 0.07593507 0.3290079 0 0 0.9861022 0 0 0 0 0.8883608 0.2554212 0 0 0 0 0 0 0 1.5
191 0.03908403 0.0197219 0.9483547 1 0.0197219 0.0774485 0.3452768 0 0 0.9860284 0 0 0 0 0.8897354 0.2565686 0 0 0 0 0 0 0 1.5
192 0.04110895 0.02129846 0.9235753 1 0.02129846 0.07924198 0.336888 0 0 0.9851885 0 0 0 0 0.8879515 0.2650541 0 0 0 0 0 0 0 1.5
193 0.0398772 0.02322586 0.9598298 1 0.02322586 0.07918399 0.3392777 0 0.003144654 0.972349 0 0 0 0 0.8872668 0.2261237 0 0 0 0 0 0 0 1.5
194 0.03665487 0.02075945 0.9651281 1 0.02075945 0.07640217 0.361677 0 0.003205128 0.9798158 0 0 0 0 0.8848305 0.2291805 -0.08333333 0 0 0 1 0 0 1.5
195 0.0384056 0.01950412 0.9319387 1 0.01950412 0.07560592 0.3374929 0 0 0.9861022 0 0 0 0 0.890447 0.2802035 0 0 0 0 0 0 0 1.5
196 0.03809782 0.01904247 0.9442084 1 0.01904247 0.07622139 0.3441429 0 0 0.9860342 0 0 0 0 0.8873071 0.2708979 0 0 0 0 0 0 0 1.5
197 0.03806936 0.02151678 0.9268259 1 0.02151678 0.07954363 0.3309053 0 0.003333333 0.9763692 0 0 0 0 0.8880831 0.2815755 0 0 0 0 0 0 0 1.5
198 0.03414264 0.0188412 0.9658242 1 0.0188412 0.07378439 0.3188906 0 0.003144654 0.9800003 0 0 0 0 0.8887151 0.2644712 0 0 0 0 0 0 0 1.5
199 0.03691429 0.02067503 0.9254141 1 0.02067503 0.07777755 0.3066139 0 0.003205128 0.9802852 0 0 0 0 0.8891155 0.2691316 0 0 0 0 0 0 0 1.5
200 0.03900448 0.0196355 0.9509569 1 0.0196355 0.07747591 0.3420404 0 0 0.9801804 0 0 0 0 0.8852342 0.2850854 0 0 0 0 0 0 0 1.5
201 0.03860776 0.01981111 0.9761614 1 0.01981111 0.07518661 0.3270397 0 0 0.9861051 0 0 0 0 0.8853866 0.2712273 0 0 0 0 0 0 0 1.5
202 0.03810459 0.02197714 0.9453139 1 0.02197714 0.07733031 0.3289888 0 0.003205128 0.9802797 0 0 0 0 0.8876683 0.2228005 0 0 0 0 0 0 0 1.5
203 0.03814583 0.01944314 0.963882 1 0.01944314 0.07481076 0.3269267 0 0 0.9817871 0 0 0 0 0.885974 0.246315 0 0 0 0 0 0 0 1.5
204 0.03757016 0.01970282 0.9320768 1 0.01970282 0.07739528 0.323141 0 0 0.9872726 0 0.001481481 0 0 0.8935468 0.2764163 0 0 0 0 0 0 0 1.5
205 0.04226443 0.02215273 0.916679 1 0.02215273 0.08044682 0.349363 0 0 0.9859603 0 0 0 0 0.8842703 0.2852643 0 0 0 0 0 0 0 1.5
206 0.04016226 0.02317936 0.9496657 1 0.02317936 0.0807521 0.312496 0 0.003205128 0.9723532 0 0 0 0 0.8835831 0.2320645 0 0 0 0 0 0 0 1.5
207 0.03933067 0.02248022 0.9253185 1 0.02248022 0.07998043 0.3425531 0 0.003144654 0.9790924 0 0 0 0 0.8847223 0.2316758 0 0 0 0 0 0 0 1.5
208 0.03628286 0.02034696 0.9425518 1 0.02034696 0.07632223 0.3355583 0 0.003144654 0.9754046 0 0 0 0 0.8860441 0.2109408 0 0 0 0 0 0 0 1.5
209 0.03609849 0.02018214 0.9512176 1 0.02018214 0.07648592 0.3426005 0 0.003205128 0.9798129 0 0 0 0 0.8898747 0.2076828 0 0 0 0 0 0 0 1.5
210 0.03739097 0.01870754 0.9528973 1 0.01870754 0.0747337 0.354971 0 0 0.9895745 0 0 0 0 0.8893163 0.2638989 -0.1666667 0 0 0 1 0 0 1.5
211 0.03337942 0.01789586 0.9493823 1 0.01789586 0.07475479 0.3208564 0 0.003205128 0.9795231 0 0 0 0 0.8878477 0.2055377 0 0 0 0 0 0 0 1.5
212 0.03470683 0.01902543 0.948911 1 0.01902543 0.07554613 0.3635047 0 0.003205128 0.9761988 0 0 0 0 0.8824516 0.2624761 0 0 0 0 0 0 0 1.5
213 0.04155763 0.02223722 0.9661118 1 0.02223722 0.07728166 0.3473966 0 0 0.9862305 0 0 0 0 0.880942 0.2213791 0 0 0 0 0 0 0 1.5
214 0.03945582 0.02021679 0.9298462 1 0.02021679 0.07695612 0.3362263 0 0 0.9822601 0 0 0 0 0.8874229 0.1955245 0 0 0 0 0 0 0 1.5
215 0.04239719 0.02258396 0.9369495 1 0.02258396 0.07925293 0.3543753 0 0 0.978232 0 0 0 0 0.8784816 0.2486611 0 0 0 0 0 0 0 1.5
216 0.04292319 0.0228601 0.9496946 1 0.0228601 0.08025237 0.3294028 0 0 0.9829604 0 0 0 0 0.8851101 0.2756844 0 0 0 0 0 0 0 1.5
217 0.04015171 0.02315532 0.9185212 1 0.02315532 0.08056416 0.32609 0 0.003144654 0.9834783 0 0 0 0 0.8884848 0.2702176 0 0 0 0 0 0 0 1.5
218 0.04093932 0.02143022 0.9521259 1 0.02143022 0.07803641 0.3395879 0 0 0.9861022 0 0 0 0 0.8865759 0.2662049 0 0 0 0 0 0 0 1.5
219 0.04098568 0.02099983 0.9305202 1 0.02099983 0.07994339 0.3367898 0 0 0.9832852 0 0 0 0 0.8926451 0.2717963 0 0 0 0 0 0 0 1.5
220 0.03651676 0.01784388 0.9388387 1 0.01784388 0.07469149 0.3572297 0 0 0.9861051 0 0 0 0 0.8846583 0.2645865 0 0 0 0 0 0 0 1.5
221 0.04083183 0.0215023 0.9553448 1 0.0215023 0.07731811 0.356239 0 0 0.9802543 0 0 0 0 0.8885053 0.214664 0 0 0 0 0 0 0 1.5
222 0.03396289 0.02141651 0.9712094 1 0.02141651 0.07749879 0.3378645 0 0.006828317 0.9691746 0 0 0 0 0.8821656 0.2599489 0 0 0 0 0 0 0 1.5
223 0.03280739 0.01765685 0.9717131 1 0.01765685 0.07342269 0.3151747 0 0.003205128 0.9798158 0 0 0 0 0.8870109 0.2708349 0 0 0 0 0 0 0 1.5
224 0.03687802 0.01800088 0.9412732 1 0.01800088 0.07550854 0.3455125 0 0 0.9895745 0 0 0 0 0.889334 0.2846939 0 0 0 0 0 0 0 1.5
225 0.03596952 0.01980107 0.9277831 1 0.01980107 0.0772524 0.339979 0 0.003144654 0.9838613 0 0 0 0 0.8914012 0.2878968 0 0 0 0 0 0 0 1.5
226 0.04337443 0.02298715 0.9086753 1 0.02298715 0.08154911 0.354094 0 0 0.9895064 0 0 0 0 0.8878635 0.2701819 -0.1666667 0 0 0 1 0 0 1.5
227 0.04093472 0.02105678 0.9277164 1 0.02105678 0.07951174 0.3580142 0 0 0.9865037 0 0 0 0 0.8876681 0.2834995 0 0 0 0 0 0 0 1.5
228 0.03325152 0.01751352 0.9317908 1 0.01751352 0.0757725 0.345105 0 0.003205128 0.98314 0 0 0 0 0.8879855 0.2713279 0 0 0 0 0 0 0 1.5
229 0.04065541 0.0211689 0.9527053 1 0.0211689 0.07794606 0.3511197 0 0 0.9861051 0 0 0 0 0.8841012 0.2642932 0 0 0 0 0 0 0 1.5
230 0.0380193 0.0214535 0.932722 1 0.0214535 0.07908371 0.3086081 0 0.003205128 0.9758284 0 0 0 0 0.8869844 0.2457031 0 0 0 0 0 0 0 1.5
231 0.03792424 0.02154063 0.9250979 1 0.02154063 0.07835493 0.3268943 0 0.003205128 0.9722143 0 0 0 0 0.8819401 0.2372894 0 0 0 0 0 0 0 1.5
232 0.04205094 0.02199042 0.9305986 1 0.02199042 0.08024208 0.3293699 0 0 0.9824823 0 0 0 0 0.8880359 0.273197 0 0 0 0 0 0 0 1.5
233 0.03509835 0.01911945 0.9239897 1 0.01911945 0.07724892 0.3233163 0 0.003333333 0.9762303 0 0 0 0 0.886735 0.2445982 0 0 0 0 0 0 0 1.5
234 0.03852261 0.02000733 0.9214615 1 0.02000733 0.07692851 0.362636 0 0 0.9862498 0 0.0007168459 0 0 0.8829283 0.2345631 0 0 0 0 0 0 0 1.5
235 0.04050756 0.02121488 0.9596706 1 0.02121488 0.07717072 0.3351256 0 0 0.9895064 0 0 0 0 0.8893141 0.2505785 0 0 0 0 0 0 0 1.5
236 0.03708652 0.02058246 0.9202624 1 0.02058246 0.07883674 0.312395 0 0.003205128 0.9802144 0 0 0 0 0.8844101 0.2757277 0 0 0 0 0 0 0 1.5
237 0.03893912 0.02287263 0.9353697 1 0.02287263 0.07995384 0.3192036 0 0.003205128 0.9801405 0 0.0007168459 0 0 0.8938112 0.2841351 -0.08333333 0 0 0 1 0 0 1.5
238 0.04189202 0.0220366 0.9448417 1 0.0220366 0.07942166 0.3247772 0 0 0.9931206 0 0 0 0 0.8948388 0.2817253 0 0 0 0 0 0 0 1.5
239 0.03549347 0.02064618 0.9847057 1 0.02064618 0.07586199 0.3347241 0 0.003401361 0.9761022 0 0.0007168459 0 0 0.8863766 0.2417666 0 0 0 0 0 0 0 1.5
240 0.04286835 0.02254988 0.9116866 1 0.02254988 0.08127385 0.3647981 0 0 0.9861051 0 0 0 0 0.885667 0.2438266 0 0 0 0 0 0 0 1.5
241 0.04043092 0.02340719 0.9395941 1 0.02340719 0.08091543 0.3239298 0 0.003205128 0.9765294 0 0 0 0 0.8816854 0.2321135 0 0 0 0 0 0 0 1.5
242 0.03833356 0.02160735 0.9104018 1 0.02160735 0.07972538 0.3430929 0 0.003205128 0.9767391 0 0 0 0 0.8850468 0.2584742 0 0 0 0 0 0 0 1.5
243 0.04262924 0.02265625 0.9392706 1 0.02265625 0.07989196 0.3658049 0 0 0.9803905 0 0 0 0 0.8868102 0.1975007 0 0 0 0 0 0 0 1.5
244 0.041179 0.02123935 0.9241435 1 0.02123935 0.0797586 0.328095 0 0 0.9828866 0 0 0 0 0.8898963 0.2701635 0 0 0 0 0 0 0 1.5
245 0.0423717 0.02524682 0.9610846 1 0.02524682 0.08132004 0.3162665 0 0.003205128 0.9786093 0 0 0 0 0.8899999 0.2327684 0 0 0 0 0 0 0 1.5
246 0.04311352 0.02343409 0.9133633 1 0.02343409 0.08164812 0.358422 0 0 0.9828066 0 0.0007326007 0 0 0.8803385 0.2330583 -0.05555556 0 0 0 1 0 0 1.5
247 0.03760384 0.02402618 0.9035306 1 0.02402618 0.08263502 0.325004 0 0.007081097 0.9726415 0 0 0 0 0.8857436 0.2290079 0 0 0 0 0 0 0 1.5
248 0.0369073 0.0204128 0.9181415 1 0.0204128 0.07879853 0.3228374 0 0.003205128 0.9788992 0 0 0 0 0.8915598 0.2802733 0 0 0 0 0 0 0 1.5
249 0.04390112 0.02362795 0.9278883 1 0.02362795 0.08109269 0.350821 0 0 0.9895745 0 0 0 0 0.8876956 0.2689459 0 0 0 0 0 0 0 1.5
250 0.04125318 0.02163244 0.9473811 1 0.02163244 0.07848298 0.33289 0 0 0.9851885 0 0 0 0 0.890894 0.2804933 0 0 0 0 0 0 0 1.5
251 0.0368355 0.020108 0.8992767 1 0.020108 0.07973053 0.3278976 0 0.003205128 0.9802797 0 0 0 0 0.8812907 0.2198582 0 0 0 0 0 0 0 1.5
252 0.03898494 0.01998873 0.9110285 1 0.01998873 0.0788217 0.3334131 0 0 0.9931206 0 0.0007092199 0 0 0.8865114 0.2097559 0 0 0 0 0 0 0 1.5
253 0.04274658 0.02294145 0.9508347 1 0.02294145 0.07922051 0.3241244 0 0 0.9837265 0 0 0 0 0.8929884 0.2802736 0 0 0 0 0 0 0 1.5
254 0.03988866 0.02269554 0.9332504 1 0.02269554 0.08135109 0.3418309 0 0.003144654 0.9799322 0 0 0 0 0.8868243 0.2660387 0 0 0 0 0 0 0 1.5
255 0.03818307 0.01897714 0.9538174 1 0.01897714 0.07682372 0.3273734 0 0 0.9824823 0 0 0 0 0.8877002 0.2731235 0 0 0 0 0 0 0 1.5
256 0.04114164 0.02398728 0.939315 1 0.02398728 0.08119606 0.3491766 0 0.003144654 0.9789476 0 0 0 0 0.884013 0.2351256 0 0 0 0 0 0 0 1.5
257 0.04584013 0.02527578 0.9377158 1 0.02527578 0.08225738 0.3551846 0 0 0.9859513 0 0 0 0 0.8889441 0.2826051 0 0 0 0 0 0 0 1.5
258 0.04240487 0.02232279 0.9180539 1 0.02232279 0.08032831 0.3460048 0 0 0.9895745 0 0 0 0 0.8896549 0.2844574 0 0 0 0 0 0 0 1.5
259 0.04034485 0.02297974 0.9086526 1 0.02297974 0.08228098 0.3198708 0 0.003205128 0.983359 0 0 0 0 0.8864438 0.1623561 -0.1666667 0 0 0 1 0 0 1.5
260 0.03787732 0.02136203 0.9408473 1 0.02136203 0.07863977 0.3525385 0 0.003144654 0.9755463 0 0 0 0 0.8822038 0.2307002 0 0 0 0 0 0 0 1.5
261 0.04638659 0.02560602 0.9157885 1 0.02560602 0.08312228 0.348871 0 0 0.9826709 0 0 0 0 0.8806346 0.2442848 0 0 0 0 0 0 0 1.5
262 0.03631043 0.02030013 0.9118881 1 0.02030013 0.07979211 0.3339059 0 0.003205128 0.9734498 0 0.0007326007 0 0 0.8785127 0.2441572 0 0 0 0 0 0 0 1.5
263 0.04225734 0.02251623 0.9395111 1 0.02251623 0.07896442 0.3307682 0 0 0.9930525 0 0 0 0 0.8919836 0.2771898 0 0 0 0 0 0 0 1.5
264 0.04376958 0.0264596 0.9804688 1 0.0264596 0.08181856 0.3438135 0 0.003144654 0.9788705 0 0 0 0 0.8819187 0.2536904 0 0 0 0 0 0 0 1.5
265 0.03594733 0.01980238 0.9316296 1 0.01980238 0.07692551 0.3556349 0 0.00308642 0.9805489 0 0 0 0 0.8898455 0.2429182 0 0 0 0 0 0 0 1.5
266 0.04183449 0.02435463 0.9304116 1 0.02435463 0.08249806 0.3570585 0 0.003144654 0.9752568 0 0 0 0 0.8811585 0.2079781 0 0 0 0 0 0 0 1.5
267 0.04349483 0.02336312 0.9392919 1 0.02336312 0.08052685 0.3219604 0 0 0.9803252 0 0 0 0 0.8900923 0.2798253 0 0 0 0 0 0 0 1.5
268 0.04115227 0.02169573 0.9027159 1 0.02169573 0.08075654 0.3403199 0 0 0.9821924 0 0.0007326007 0 0 0.8797606 0.2508791 0 0 0 0 0 0 0 1.5
269 0.03974833 0.02036349 0.954152 1 0.02036349 0.07753937 0.3476128 0 0 0.9864539 0 0 0 0 0.8858874 0.2769182 0 0 0 0 0 0 0 1.5
270 0.04765312 0.0266983 0.920141 1 0.0266983 0.08381931 0.3708859 0 0 0.979671 0 0 0 0 0.8849932 0.2495524 -0.08333333 0 0 0 1 0 0 1.5
271 0.04554279 0.02519597 0.9603214 1 0.02519597 0.08138727 0.3479093 0 0 0.9859513 0 0 0 0 0.8844004 0.2823455 0 0 0 0 0 0 0 1.5
272 0.03907168 0.02228822 0.9494762 1 0.02228822 0.07995432 0.3259568 0 0.003205128 0.97232 0 0 0 0 0.880579 0.1904115 0 0 0 0 0 0 0 1.5
273 0.04147961 0.02480285 0.9070669 1 0.02480285 0.08317986 0.3497445 0 0.003401361 0.9688992 0 0.0007168459 0 0 0.8833027 0.2042266 0 0 0 0 0 0 0 1.5
274 0.04634886 0.02555556 0.9070682 1 0.02555556 0.08317322 0.3340362 0 0 0.9783149 0 0 0 0 0.8797435 0.237512 0 0 0 0 0 0 0 1.5
275 0.04468327 0.02500461 0.938014 1 0.02500461 0.08158202 0.3694599 0 0 0.9780959 0 0.0007168459 0 0 0.8796583 0.2210034 0 0 0 0 0 0 0 1.5
276 0.04169631 0.02453771 0.9534763 1 0.02453771 0.08121301 0.3529812 0 0.003144654 0.9753925 0 0 0 0 0.8864506 0.2489826 0 0 0 0 0 0 0 1.5
277 0.04789976 0.0296974 0.9478818 1 0.0296974 0.08562993 0.336806 0 0.003205128 0.9795939 0 0 0 0 0.8843747 0.288379 0 0 0 0 0 0 0 1.5
278 0.04541676 0.02486032 0.918942 1 0.02486032 0.08222575 0.354905 0 0 0.9849725 0 0 0 0 0.8810004 0.1749412 0 0 0 0 0 0 0 1.5
279 0.03731245 0.02099335 0.9353432 1 0.02099335 0.07809689 0.3206922 0 0.003205128 0.9799492 0 0 0 0 0.889198 0.2244627 0 0 0 0 0 0 0 1.5
280 0.04718392 0.02913282 0.9541461 1 0.02913282 0.08502492 0.3378199 0 0.003205128 0.9787541 0 0 0 0 0.8802112 0.2525084 0 0 0 0 0 0 0 1.5
281 0.04760991 0.02706118 0.9643623 1 0.02706118 0.08219489 0.3572363 0 0 0.9815653 0 0 0 0 0.8855725 0.2489732 0 0 0 0 0 0 0 1.5
282 0.04450821 0.02644437 0.9158652 1 0.02644437 0.08437654 0.3633328 0 0.003030303 0.97326 0 0 0 0 0.8802232 0.2577753 0 0 0 0 0 0 0 1.5
283 0.04069377 0.02062163 0.9052454 1 0.02062163 0.08028855 0.3566922 0 0 0.9860166 0 0 0 0 0.8826546 0.20626 -0.1666667 0 0 0 1 0 0 1.5
284 0.03654031 0.02018857 0.9149444 1 0.02018857 0.07822747 0.3139483 0 0.003205128 0.9793006 0 0 0 0 0.8893556 0.2305345 0 0 0 0 0 0 0 1.5
285 0.04041546 0.02102151 0.9398746 1 0.02102151 0.0775758 0.3498199 0 0 0.9859513 0 0 0 0 0.8851033 0.2730412 0 0 0 0 0 0 0 1.5
286 0.05061742 0.02981306 0.9391197 1 0.02981306 0.08608484 0.3530651 0 0 0.9858833 0 0.0007168459 0 0 0.881629 0.2946913 -0.08333333 0 0 0 1 0 0 1.5
287 0.04146599 0.02419788 0.928244 1 0.02419788 0.08240578 0.3551237 0 0.003333333 0.9719832 0 0 0 0 0.8819738 0.2402325 0 0 0 0 0 0 0 1.5
288 0.0431792 0.02605092 0.976863 1 0.02605092 0.08109173 0.3543767 0 0.003144654 0.9799322 0 0 0 0 0.8865958 0.2644056 0 0 0 0 0 0 0 1.5
289 0.05302614 0.03164805 0.927046 1 0.03164805 0.08837976 0.3556403 0 0 0.979662 0 0.0007168459 0 0 0.8865173 0.2943658 -0.08333333 0 0 0 1 0 0 1.5
290 0.045365 0.02476729 0.949205 1 0.02476729 0.08239087 0.3385239 0 0 0.9816424 0 0 0 0 0.8845578 0.2427582 0 0 0 0 0 0 0 1.5
291 0.04667253 0.02606802 0.9525818 1 0.02606802 0.08241805 0.3478811 0 0 0.9894294 0 0 0 0 0.8830534 0.2865591 0 0 0 0 0 0 0 1.5
292 0.04612189 0.02786959 0.9288582 1 0.02786959 0.0851304 0.3408061 0 0.003030303 0.9726458 0 0 0 0 0.8788935 0.2514861 0 0 0 0 0 0 0 1.5
293 0.03827732 0.02307326 0.95459 1 0.02307326 0.07974894 0.3435546 0 0.003267974 0.9801038 0 0.001465201 0 0 0.8859176 0.2372468 0 0 0 0 0 0 0 1.5
294 0.03489455 0.02207599 0.9184462 1 0.02207599 0.07924627 0.3471521 0 0.006993007 0.969187 0 0 0 0 0.8885078 0.2208821 0 0 0 0 0 0 0 1.5
295 0.04545686 0.02494162 0.9133952 1 0.02494162 0.08206097 0.3465958 0 0 0.9815653 0 0 0 0 0.8821814 0.2642992 0 0 0 0 0 0 0 1.5
296 0.05041312 0.02870939 0.9073781 1 0.02870939 0.08681491 0.3406621 0 0 0.9812087 0 0 0 0 0.8842494 0.2081529 0 0 0 0 0 0 0 1.5
297 0.0544328 0.03216574 0.9003017 1 0.03216574 0.08906823 0.3627746 0 0 0.9754978 0 0 0 0 0.8854538 0.2397144 0 0 0 0 0 0 0 1.5
298 0.04461877 0.0270561 0.912392 1 0.0270561 0.08307122 0.3357507 0 0.003205128 0.9795939 0 0 0 0 0.8841705 0.288379 0 0 0 0 0 0 0 1.5
299 0.04788967 0.02688794 0.9285898 1 0.02688794 0.08400689 0.3449824 0 0 0.9895745 0 0 0 0 0.8913151 0.2792061 -0.08333333 0 0 0 1 0 0 1.5
300 0.04724566 0.02631333 0.9317328 1 0.02631333 0.08372934 0.3591596 0 0 0.9722325 0 0 0 0 0.8834864 0.247988 0 0 0 0 0 0 0 1.5
301 0.05343717 0.03119542 0.9064716 1 0.03119542 0.08896701 0.3635773 0 0 0.98314 0 0 0 0 0.8872274 0.2711713 0 0 0 0 0 0 0 1.5
302 0.03792204 0.02183959 0.9719939 1 0.02183959 0.07715029 0.3385981 0 0.003205128 0.9766455 0 0 0 0 0.8829095 0.2469419 0 0 0 0 0 0 0 1.5
303 0.04922169 0.02814081 0.9529455 1 0.02814081 0.08432353 0.3559908 0 0 0.9851205 0 0 0 0 0.8826018 0.2346224 0 0 0 0 0 0 0 1.5
304 0.05268089 0.03132459 0.9264229 1 0.03132459 0.08829258 0.3831814 0 0 0.9803012 0 0.0007168459 0 0 0.8861061 0.2817345 -0.08333333 0 0 0 1 0 0 1.5
305 0.04464001 0.02642956 0.8883413 1 0.02642956 0.08496302 0.3226652 0 0.003030303 0.9775253 0 0 0 0 0.8904975 0.2571115 0 0 0 0 0 0 0 1.5
306 0.04646028 0.0282258 0.9392371 1 0.0282258 0.08575844 0.3470986 0 0.003205128 0.9753793 0 0 0 0 0.8835893 0.2259369 0 0 0 0 0 0 0 1.5
307 0.04672465 0.0286557 0.9433909 1 0.0286557 0.08439703 0.3480419 0 0.003030303 0.9763366 0 0 0 0 0.880518 0.2287003 0 0 0 0 0 0 0 1.5
308 0.04621808 0.02539293 0.9235382 1 0.02539293 0.08330058 0.353632 0 0 0.9820844 0 0 0 0 0.8801831 0.2294388 0 0 0 0 0 0 0 1.5
309 0.04540942 0.02717482 0.9055828 1 0.02717482 0.08505962 0.3243525 0 0.003030303 0.9727138 0 0 0 0 0.880876 0.2413055 0 0 0 0 0 0 0 1.5
310 0.05347586 0.03135265 0.939616 1 0.03135265 0.08849284 0.3516102 0 0 0.9797784 0 0 0 0 0.8886223 0.2972984 0 0 0 0 0 0 0 1.5
311 0.04782581 0.02906114 0.8993947 1 0.02906114 0.08740434 0.3302889 0 0.00308642 0.9804065 0 0 0 0 0.8861275 0.2956998 0 0 0 0 0 0 0 1.5
312 0.04973497 0.02889065 0.8968333 1 0.02889065 0.08634024 0.3724101 0 0 0.9862411 0 0.0007407407 0 0 0.8845594 0.2627665 0 0 0 0 0 0 0 1.5
313 0.04811369 0.02969532 0.9145873 1 0.02969532 0.08579467 0.3381717 0 0.003030303 0.9805008 0 0 0 0 0.8823764 0.2863446 0 0 0 0 0 0 0 1.5
314 0.04589608 0.02752264 0.9127642 1 0.02752264 0.08561495 0.3441634 0 0.003030303 0.9726458 0 0 0 0 0.8786205 0.2360867 0 0 0 0 0 0 0 1.5
315 0.05358086 0.0345945 0.919167 1 0.0345945 0.09093406 0.3274379 0 0.003030303 0.9739551 0 0.0007168459 0 0 0.8809337 0.2208493 -0.08333333 0 0 0 1 0 0 1.5
316 0.04784289 0.02927258 0.9219465 1 0.02927258 0.08640242 0.3625091 0 0.003030303 0.9728586 0 0 0 0 0.8793306 0.254755 0 0 0 0 0 0 0 1.5
317 0.04814738 0.03034382 0.9394056 1 0.03034382 0.08620281 0.3362379 0 0.003030303 0.9770227 0 0.0007168459 0 0 0.8831933 0.2754921 -0.08333333 0 0 0 1 0 0 1.5
318 0.04783389 0.02991692 0.9393132 1 0.02991692 0.08616065 0.3629005 0 0.003623188 0.9725017 0 0 0 0 0.8773565 0.2562481 0 0 0 0 0 0 0 1.5
319 0.05004857 0.02879056 0.9465395 1 0.02879056 0.08503203 0.3451615 0 0 0.9859513 0 0 0 0 0.8854392 0.278892 0 0 0 0 0 0 0 1.5
320 0.05332891 0.03160214 0.9471411 1 0.03160214 0.08690708 0.3421451 0 0 0.9861022 0 0 0 0 0.8813105 0.2608729 0 0 0 0 0 0 0 1.5
321 0.05666498 0.03399875 0.9310651 1 0.03399875 0.0906649 0.3644435 0 0 0.9752851 0 0 0 0 0.8827018 0.2366253 0 0 0 0 0 0 0 1.5
322 0.04586809 0.02809914 0.9423134 1 0.02809914 0.08440912 0.3265372 0 0.003333333 0.9798444 0 0 0 0 0.8774263 0.2188171 0 0 0 0 0 0 0 1.5
323 0.05138644 0.02950706 0.9063148 1 0.02950706 0.08751751 0.3438326 0 0 0.9780283 0 0 0 0 0.8759658 0.2333225 -0.1666667 0 0 0 1 0 0 1.5
324 0.05554387 0.03312265 0.9301562 1 0.03312265 0.0896849 0.3666648 0 0 0.9797784 0 0 0 0 0.882674 0.2325742 0 0 0 0 0 0 0 1.5
325 0.05437206 0.03525866 0.9208087 1 0.03525866 0.09214151 0.3395061 0 0.003205128 0.973589 0 0.0007168459 0 0 0.8791965 0.2231145 -0.08333333 0 0 0 1 0 0 1.5
326 0.05167637 0.0298506 0.9374866 1 0.0298506 0.08730305 0.3794432 0 0 0.982562 0 0 0 0 0.8840601 0.2117436 0 0 0 0 0 0 0 1.5
327 0.05356942 0.03153741 0.9234345 1 0.03153741 0.08812806 0.3437257 0 0 0.976193 0 0 0 0 0.8816719 0.2603743 0 0 0 0 0 0 0 1.5
328 0.05132082 0.02966267 0.9034986 1 0.02966267 0.08663263 0.3527402 0 0 0.9757827 0 0 0 0 0.8825047 0.2083313 0 0 0 0 0 0 0 1.5
329 0.05211547 0.03260298 0.8870411 1 0.03260298 0.09087051 0.3566366 0 0.003205128 0.9767391 0 0 0 0 0.8839995 0.1970952 -0.1666667 0 0 0 1 0 0 1.5
330 0.04756292 0.02919401 0.8689248 1 0.02919401 0.08898468 0.3501906 0 0.003144654 0.9766302 0 0.0007326007 0 0 0.8815973 0.171086 -0.1666667 0 0 0 1 0 0 1.5
331 0.05039759 0.03093609 0.8780304 1 0.03093609 0.09019169 0.3306118 0 0.00308642 0.9733914 0 0 0 0 0.8806862 0.1586779 -0.1666667 0 0 0 1 0 0 1.5
332 0.05288305 0.03386064 0.9161208 1 0.03386064 0.09090445 0.3778942 0 0.003703704 0.9728941 0 0 0 0 0.8838326 0.2951522 0 0 0 0 0 0 0 1.5
333 0.0448325 0.02748944 0.9140164 1 0.02748944 0.08436084 0.3267668 0 0.003030303 0.9714672 0 0.0007168459 0 0 0.8851615 0.305526 -0.08333333 0 0 0 1 0 0 1.5
334 0.04621001 0.02812199 0.9061445 1 0.02812199 0.0849307 0.3430644 0 0.003144654 0.9797104 0 0 0 0 0.8842972 0.2882983 0 0 0 0 0 0 0 1.5
335 0.04605851 0.02747072 0.8996035 1 0.02747072 0.08647239 0.3400683 0 0.003030303 0.9760734 0 0 0 0 0.8798967 0.251586 0 0 0 0 0 0 0 1.5
336 0.05516109 0.0357373 0.9216763 1 0.0357373 0.09268378 0.3424813 0 0.003030303 0.9769547 0 0.0007168459 0 0 0.8824328 0.2851528 -0.08333333 0 0 0 1 0 0 1.5
337 0.05198002 0.03028951 0.9296743 1 0.03028951 0.08676203 0.3744658 0 0 0.9755659 0 0 0 0 0.8833262 0.2482443 0 0 0 0 0 0 0 1.5
338 0.05285136 0.03147504 0.9268612 1 0.03147504 0.08834215 0.3625354 0 0 0.9804585 0 0.0007092199 0 0 0.8820024 0.2299814 0 0 0 0 0 0 0 1.5
339 0.05150817 0.03237508 0.9500163 1 0.03237508 0.08865357 0.3300147 0 0.003030303 0.9807198 0 0 0 0 0.8790636 0.2609399 0 0 0 0 0 0 0 1.5
340 0.05358206 0.03128068 0.9138294 1 0.03128068 0.0892055 0.3511108 0 0 0.9797875 0 0 0 0 0.8823885 0.2751668 0 0 0 0 0 0 0 1.5
341 0.0444152 0.0295915 0.9409564 1 0.0295915 0.08590875 0.3531252 0 0.006653491 0.9663164 0 0 0 0 0.8781612 0.2687621 0 0 0 0 0 0 0 1.5
342 0.04639971 0.0254695 0.9194954 1 0.0254695 0.08372082 0.3250593 0 0 0.9791834 0 0 0 0 0.8796194 0.2272791 0 0 0 0 0 0 0 1.5
343 0.05191093 0.03227339 0.9092592 1 0.03227339 0.09067138 0.332031 0 0.003030303 0.9738163 0 0 0 0 0.87788 0.2052362 0 0 0 0 0 0 0 1.5
344 0.04986739 0.0283571 0.8935263 1 0.0283571 0.08604118 0.3513376 0 0 0.9801804 0 0 0 0 0.8873744 0.2615488 0 0 0 0 0 0 0 1.5
345 0.04540197 0.02728659 0.9177527 1 0.02728659 0.085282 0.3383986 0 0.003205128 0.975208 0 0 0 0 0.8799011 0.2545779 0 0 0 0 0 0 0 1.5
346 0.05082856 0.03167395 0.9097522 1 0.03167395 0.08873963 0.3545855 0 0.003030303 0.9769547 0 0 0 0 0.8823127 0.2386047 0 0 0 0 0 0 0 1.5
347 0.05422346 0.03486665 0.9135996 1 0.03486665 0.09241581 0.31973 0 0.003030303 0.9772445 0 0.0007168459 0 0 0.8893243 0.2767186 -0.08333333 0 0 0 1 0 0 1.5
348 0.05249109 0.03367757 0.9114254 1 0.03367757 0.09024266 0.3240563 0 0.003030303 0.9806459 0 0.0007168459 0 0 0.8915089 0.2986725 -0.08333333 0 0 0 1 0 0 1.5
349 0.05593339 0.03578229 0.922571 1 0.03578229 0.09272558 0.3511081 0 0.003030303 0.9724502 0 0 0 0 0.8815859 0.2478252 0 0 0 0 0 0 0 1.5
350 0.05577089 0.03323315 0.9387897 1 0.03323315 0.09015098 0.3665734 0 0 0.979662 0 0 0 0 0.88398 0.2326214 0 0 0 0 0 0 0 1.5
351 0.0593549 0.03598137 0.9079577 1 0.03598137 0.09349411 0.3430362 0 0 0.9783694 0 0 0 0 0.8766162 0.2494785 0 0 0 0 0 0 0 1.5
352 0.05279398 0.03414305 0.9253702 1 0.03414305 0.08959231 0.3313838 0 0.003030303 0.9733315 0 0.0007168459 0 0 0.8856981 0.2453933 -0.08333333 0 0 0 1 0 0 1.5
353 0.05645797 0.03678531 0.9166876 1 0.03678531 0.09367925 0.3528316 0 0.003030303 0.9737015 0 0.0007168459 0 0 0.8857152 0.2654631 -0.08333333 0 0 0 1 0 0 1.5
354 0.04910354 0.03004158 0.9064417 1 0.03004158 0.08859354 0.3347326 0 0.00308642 0.9724983 0 0 0 0 0.8731921 0.1926718 0 0 0 0 0 0 0 1.5
355 0.05661523 0.03618401 0.9015095 1 0.03618401 0.09384609 0.3447331 0 0.003030303 0.9730473 0 0 0 0 0.8798259 0.2398645 0 0 0 0 0 0 0 1.5
356 0.05443395 0.03499562 0.9110913 1 0.03499562 0.09296642 0.347209 0 0.00308642 0.9804894 0 0.0007168459 0 0 0.8814719 0.2622827 -0.08333333 0 0 0 1 0 0 1.5
357 0.05693994 0.03704872 0.9149978 1 0.03704872 0.09455347 0.3309769 0 0.003030303 0.9805688 0 0.0007168459 0 0 0.8839753 0.2188493 -0.08333333 0 0 0 1 0 0 1.5
358 0.05337577 0.03122027 0.9216847 1 0.03122027 0.08862201 0.3631636 0 0 0.9798129 0 0 0 0 0.8861834 0.2841586 0 0 0 0 0 0 0 1.5
359 0.05142613 0.03214486 0.9260562 1 0.03214486 0.08924631 0.3524141 0 0.003030303 0.9730787 0 0 0 0 0.8830389 0.2173904 0 0 0 0 0 0 0 1.5
360 0.04230643 0.02502734 0.9234329 1 0.02502734 0.08244971 0.3264432 0 0.003333333 0.9763692 0 0 0 0 0.8835297 0.2644734 0 0 0 0 0 0 0 1.5
361 0.05569515 0.03372815 0.9151141 1 0.03372815 0.09073539 0.353772 0 0 0.9800353 0 0.0007168459 0 0 0.8846965 0.2942078 -0.08333333 0 0 0 1 0 0 1.5
362 0.05436319 0.03518901 0.9170514 1 0.03518901 0.09168532 0.3450119 0 0.003030303 0.9805779 0 0.0007168459 0 0 0.8844859 0.2657836 -0.08333333 0 0 0 1 0 0 1.5
363 0.05883772 0.03569404 0.9241287 1 0.03569404 0.09257473 0.3590765 0 0 0.9799678 0 0 0 0 0.8874387 0.2940809 0 0 0 0 0 0 0 1.5
364 0.04628219 0.02878735 0.915927 1 0.02878735 0.08563676 0.3500658 0 0.003205128 0.9765264 0 0.0007092199 0 0 0.8814772 0.2319778 0 0 0 0 0 0 0 1.5
365 0.05913627 0.03673078 0.9337335 1 0.03673078 0.09248936 0.3710605 0 0 0.9833336 0 0.0007168459 0 0 0.8846056 0.2657679 -0.08333333 0 0 0 1 0 0 1.5
366 0.05625383 0.03597746 0.9218162 1 0.03597746 0.0932267 0.3567744 0 0.003030303 0.9666128 0 0 0 0 0.8821832 0.2269394 0 0 0 0 0 0 0 1.5
367 0.05210334 0.03269601 0.9137435 1 0.03269601 0.09044981 0.3342975 0 0.003205128 0.9689452 0 0 0 0 0.8808232 0.2008506 0 0 0 0 0 0 0 1.5
368 0.0552222 0.03276694 0.9406668 1 0.03276694 0.08982101 0.3405234 0 0 0.9793464 0 0 0 0 0.8772601 0.2334897 0 0 0 0 0 0 0 1.5
369 0.05501458 0.03316143 0.9152167 1 0.03316143 0.09027999 0.374827 0 0 0.9835137 0 0.0007168459 0 0 0.8869967 0.2428277 -0.08333333 0 0 0 1 0 0 1.5
370 0.05739821 0.03456058 0.9267211 1 0.03456058 0.09135053 0.3754205 0 0 0.9763892 0 0 0 0 0.8862881 0.2686936 0 0 0 0 0 0 0 1.5
371 0.05091902 0.03406614 0.9341338 1 0.03406614 0.09144835 0.3405411 0 0.00308642 0.9765705 0 0.002922788 0 0 0.8783255 0.198884 -0.08333333 0 0 0 1 0 0 1.5
372 0.05786277 0.03474975 0.9273523 1 0.03474975 0.0924521 0.371874 0 0 0.978971 0 0 0 0 0.8830211 0.2563634 0 0 0 0 0 0 0 1.5
373 0.06187997 0.03830891 0.8853802 1 0.03830891 0.09724721 0.3546012 0 0 0.9826521 0 0.0007407407 0 0 0.8800722 0.1377029 -0.3333333 0 0 0 2 0 0 1.5
374 0.06277602 0.0394236 0.9294211 1 0.0394236 0.09627709 0.3594534 0 0 0.979662 0 0.0007168459 0 0 0.8830463 0.2597627 -0.08333333 0 0 0 1 0 0 1.5
375 0.05589673 0.03284923 0.9073621 1 0.03284923 0.09219 0.3265513 0 0 0.9801804 0 0 0 0 0.8835785 0.2100821 0 0 0 0 0 0 0 1.5
376 0.05539093 0.03273068 0.8948838 1 0.03273068 0.090641 0.3603312 0 0 0.9836585 0 0 0 0 0.889353 0.2816989 0 0 0 0 0 0 0 1.5
377 0.055706 0.03288611 0.912904 1 0.03288611 0.09127957 0.3566311 0 0 0.9752505 0 0 0 0 0.8782601 0.2138783 0 0 0 0 0 0 0 1.5
378 0.05686247 0.03706061 0.9255371 1 0.03706061 0.09370018 0.3510458 0 0.003623188 0.9699676 0 0 0 0 0.884925 0.2539828 0 0 0 0 0 0 0 1.5
379 0.0607893 0.03998302 0.9494707 1 0.03998302 0.09534633 0.3467307 0 0.003030303 0.9805008 0 0 0 0 0.8788738 0.2414278 -0.08333333 0 0 0 1 0 0 1.5
380 0.05830724 0.03542674 0.9285929 1 0.03542674 0.09152198 0.3511521 0 0 0.9753244 0 0 0 0 0.8759709 0.2355413 0 0 0 0 0 0 0 1.5
381 0.05659271 0.03402712 0.9215121 1 0.03402712 0.09026236 0.3540756 0 0 0.9797104 0 0 0 0 0.8830204 0.269266 0 0 0 0 0 0 0 1.5
382 0.05577322 0.03589171 0.8956855 1 0.03589171 0.09483469 0.3458415 0 0.00308642 0.9837398 0 0.0007407407 0 0 0.8825612 0.1399068 -0.3333333 0 0 0 2 0 0 1.5
383 0.05806534 0.03540073 0.8981165 1 0.03540073 0.0935258 0.332432 0 0 0.9801804 0 0.0007168459 0 0 0.8840945 0.2157668 -0.08333333 0 0 0 1 0 0 1.5
384 0.05556579 0.03815733 0.8982688 1 0.03815733 0.09696382 0.3347683 0 0.00308642 0.9731015 0 0.003746069 0 0 0.8781367 0.1637023 -0.2222222 0 0 0 2 0 0 1.5
385 0.06098311 0.03733481 0.927604 1 0.03733481 0.09459321 0.341211 0 0 0.9755046 0 0 0 0 0.8803516 0.1860953 0 0 0 0 0 0 0 1.5
386 0.05416238 0.03538371 0.9365236 1 0.03538371 0.09158751 0.3394988 0 0.003401361 0.9691449 0 0.0007168459 0 0 0.8794555 0.2137818 0 0 0 0 0 0 0 1.5
387 0.06505235 0.04128407 0.9117662 1 0.04128407 0.0979405 0.3920835 0 0 0.9828291 0 0.0007168459 0 0 0.8863959 0.2712623 -0.08333333 0 0 0 1 0 0 1.5
388 0.05506486 0.03562022 0.9002099 1 0.03562022 0.0942514 0.3473286 0 0.003401361 0.973792 0 0.0007168459 0 0 0.8826958 0.2133204 -0.1666667 0 0 0 1 0 0 1.5
389 0.05439073 0.03723297 0.9329135 1 0.03723297 0.09364502 0.3678048 0 0.003401361 0.9762411 0 0.002852131 0 0 0.8874139 0.2518452 -0.08333333 0 0 0 1 0 0 1.5
390 0.05682319 0.03402028 0.9159813 1 0.03402028 0.09121163 0.337025 0 0 0.979154 0 0 0 0 0.883872 0.2180289 0 0 0 0 0 0 0 1.5
391 0.05741538 0.03458619 0.8726476 1 0.03458619 0.09427975 0.3525796 0 0 0.9826521 0 0.0007407407 0 0 0.8757419 0.1370392 -0.1666667 0 0 0 1 0 0 1.5
392 0.06012591 0.03718246 0.9106616 1 0.03718246 0.0946412 0.3703248 0 0 0.9797875 0 0.0007168459 0 0 0.8841169 0.2699385 -0.08333333 0 0 0 1 0 0 1.5
393 0.05795645 0.03511998 0.9470468 1 0.03511998 0.09134588 0.3502724 0 0 0.9797784 0 0 0 0 0.8827003 0.2226965 0 0 0 0 0 0 0 1.5
394 0.0594706 0.03881182 0.9398412 1 0.03881182 0.09475633 0.3614847 0 0.003030303 0.9770227 0 0 0 0 0.8796434 0.2238568 0 0 0 0 0 0 0 1.5
395 0.05654378 0.03430668 0.919872 1 0.03430668 0.09181578 0.3527639 0 0 0.9800353 0 0.0007168459 0 0 0.8841941 0.2664216 -0.08333333 0 0 0 1 0 0 1.5
396 0.05729574 0.03452736 0.9191769 1 0.03452736 0.09107354 0.3631798 0 0 0.9752059 0 0 0 0 0.8771101 0.2437593 0 0 0 0 0 0 0 1.5
397 0.05074924 0.03176371 0.9094041 1 0.03176371 0.09099376 0.3222349 0 0.003030303 0.9770998 0 0.0007326007 0 0 0.8819895 0.18406 -0.05555556 0 0 0 1 0 0 1.5
398 0.06304765 0.03919185 0.9301015 1 0.03919185 0.09542321 0.3466577 0 0 0.9753925 0 0 0 0 0.8778809 0.2355413 0 0 0 0 0 0 0 1.5
399 0.05660029 0.03670163 0.9081669 1 0.03670163 0.09490327 0.3329131 0 0.00308642 0.9801166 0 0.0007407407 0 0 0.8809137 0.2012002 0 0 0 0 0 0 0 1.5
400 0.05953256 0.03681825 0.9319664 1 0.03681825 0.0937246 0.3580477 0 0 0.98314 0 0.0007168459 0 0 0.8840391 0.2654099 -0.08333333 0 0 0 1 0 0 1.5
401 0.05669142 0.03710984 0.8997846 1 0.03710984 0.09479914 0.3446116 0 0.003401361 0.9729419 0 0.0007168459 0 0 0.8773256 0.1748569 -0.1666667 0 0 0 1 0 0 1.5
402 0.05707785 0.03760163 0.9316196 1 0.03760163 0.09437774 0.3704623 0 0.003401361 0.9688971 0 0.0007168459 0 0 0.883464 0.2175379 0 0 0 0 0 0 0 1.5
403 0.06547663 0.04172023 0.9100429 1 0.04172023 0.09798857 0.3808112 0 0 0.9798614 0 0.0007407407 0 0 0.8821113 0.212442 0 0 0 0 0 0 0 1.5
404 0.06233625 0.03883481 0.9253882 1 0.03883481 0.09696872 0.359285 0 0 0.9897443 0 0.0007407407 0 0 0.88329 0.1861084 -0.1666667 0 0 0 1 0 0 1.5
405 0.06324326 0.03938004 0.9265182 1 0.03938004 0.09545288 0.3811261 0 0 0.9796428 0 0 0 0 0.8871518 0.2467945 0 0 0 0 0 0 0 1.5
406 0.06182398 0.03810694 0.9331976 1 0.03810694 0.09486818 0.3685088 0 0 0.9783692 0 0 0 0 0.8839466 0.239498 0 0 0 0 0 0 0 1.5
407 0.06250099 0.03933135 0.9305449 1 0.03933135 0.09554594 0.366116 0 0 0.9764572 0 0.0007168459 0 0 0.8879944 0.2747958 -0.08333333 0 0 0 1 0 0 1.5
408 0.05486301 0.03255229 0.9085514 1 0.03255229 0.09217327 0.3411646 0 0 0.9825558 0 0.0007326007 0 0 0.8817577 0.1413834 -0.1666667 0 0 0 1 0 0 1.5
409 0.06109265 0.03814404 0.9191141 1 0.03814404 0.09466182 0.3750475 0 0 0.9798129 0 0.0007168459 0 0 0.8850895 0.2647922 -0.08333333 0 0 0 1 0 0 1.5
410 0.05789651 0.03540434 0.9029869 1 0.03540434 0.09283605 0.358523 0 0 0.9830158 0 0.0007168459 0 0 0.883741 0.224569 -0.08333333 0 0 0 1 0 0 1.5
411 0.06370535 0.03958475 0.9326302 1 0.03958475 0.0964824 0.3851947 0 0 0.983359 0 0 0 0 0.8850137 0.2095211 0 0 0 0 0 0 0 1.5
412 0.0550276 0.03523205 0.9025985 1 0.03523205 0.09449083 0.3449739 0 0.00308642 0.9766476 0 0.0007407407 0 0 0.8848119 0.1385004 -0.1666667 0 0 0 1 0 0 1.5
413 0.05444441 0.03482044 0.9001827 1 0.03482044 0.09380454 0.3430871 0 0.00308642 0.9766476 0 0.0007407407 0 0 0.8817357 0.1381322 -0.1666667 0 0 0 1 0 0 1.5
414 0.06173627 0.03810214 0.9364216 1 0.03810214 0.09453653 0.3379922 0 0 0.975276 0 0 0 0 0.8848428 0.246616 0 0 0 0 0 0 0 1.5
415 0.05809433 0.03459385 0.8968164 1 0.03459385 0.09400194 0.341414 0 0 0.9864975 0 0 0 0 0.8814682 0.1608902 -0.1666667 0 0 0 1 0 0 1.5
```

</details>
