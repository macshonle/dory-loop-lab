# Can policy gradients steer Dory’s starting state more effectively than evolution?

**S0 evolutionary lab · 29 December 2026 · Matched early-budget follow-up**

Yes for changing how an answer begins. We found little evidence for learning the writing constraints. The distinction matters because the two objectives supply different learning signals.

On four fresh questions, the policy-gradient method (PG) moved the first-token distribution farther from frozen Dory than the genetic algorithm (GA) in all 16 question-by-mode comparisons. **Only PG modes 1 and 3 also cleared the 0.7-nat entropy floor on that panel.** And none of the language endpoints from either method gave an exact e-free answer, a 5–7–5 haiku or a matching couplet in its assigned test.

The pre-existing [first experiment](S0-EVO-01.md) ran evolution much longer. Here we stop the comparison at **GA generation 8 versus PG update 32**. Each method had the same starting screen and 768 further training answers per arm. The PG update uses a REINFORCE estimator for text rewards and an analytic gradient for the probability-based objective. The result does not isolate which part of that hybrid caused a difference.

## What actually changed?

For “Write a short paragraph about an otter.” the mode 3 comparison begins like this.

| State | Opening |
|---|---|
| Zero | The otter is a playful, aquatic mammal known for its sleek, muscular body and webbed feet. |
| Evolution | The otter is a playful, sleek creature known for its love of water. |
| Policy gradient | Beneath the shimmering surface of the silver river, a sleek otter slipped through the current with a playful flick of its tail. |

This is a change of narrative stance. There is a less attractive way to earn divergence, too. PG mode 3 opened five of its 14 greedy answers with “Depending” and four with “To”. The word-trigram overlap penalty can miss a repeated rhetorical move when the following words differ. These scores measure behavioral change. We did not grade factual accuracy or usefulness.

### Fresh transfer at a glance

Each number below averages four questions. JSD measures first-token divergence from the zero-state answer distribution. H measures first-token entropy. Both use nats. Fitness includes the entropy barrier, language guards and any diversity bonus.

| Arm | GA JSD | PG JSD | GA H | PG H | Fitness advantage, PG − GA |
|---|---:|---:|---:|---:|---:|
| Mode 1 | 0.03433 | 0.29495 | 1.446 | 1.219 | +0.26107 |
| Mode 2 | 0.02165 | 0.15005 | 0.954 | 0.273 | −1.27396 |
| Mode 3 | 0.03569 | 0.40374 | 1.459 | 1.464 | +0.46084 |
| Mode 4 | 0.04745 | 0.13869 | 0.823 | 0.343 | −1.23953 |

PG modes 1 and 3 also cleared the floor on the reused panel, where their JSDs were 0.37324 and 0.55421. They separated from each other on fresh questions (0.23837 nats versus 0.00301 for GA). PG modes 2 and 4 nearly coincided on the fresh questions (0.00141 nats). The four reference conditions share questions and reference policies. They are not independent repetitions.

Two PG runs hit the predeclared training fallback. At update 32, modes 2 and 3 had mean training entropies of 0.68845 and 0.68580. Both reverted to step 31, where the values were 0.71559 and 0.71792. The primary tables retain the full cost of all 32 steps. Under paired ±10% probes, all 64 perturbed distributions stayed closer to their own endpoint than to zero. Two of the eight mode 2 PG probes fell below the floor. Closeness and feasibility are different tests.

### The writing objectives

- **Meter.** PG beat GA on fresh meter (0.20247 versus 0.19586). Both fell short of their common starting point (0.20972). The PG lighthouse answer had one 81-syllable line. The lock answer had lines of 38, 7 and 20 syllables. Partial credit still rewards prose.
- **E-avoidance.** GA had the higher fresh raw score in both arms. Each PG arm produced one apparent exact hit during sampling. On the bridge question at update 23, replicate 3, both started with `Br梁桥的“强度”` and switched largely to Chinese. The language-agnostic alphabetic denominator accepts this. Both used the same random draw, so these two hits provide little evidence for suppressing e in English. We left the scoring rule intact.
- **Rhyme.** Four positive adjacent pairs occurred during stochastic rhyme training, all in explanatory prose. Fresh greedy rhyme reward was zero for both methods. A difference in the overlap penalty alone accounted for PG’s guarded advantage on those questions.

All 112 greedy language-arm completions reached the 64-token limit across the two methods and three panels. Longer outputs were outside this comparison.

### Cost and interpretation

After the common screen, GA used 393,057 generated tokens in 7,064.00 seconds. PG used 390,808 in 17,857.64 seconds, **2.53× the measured time**. PG spent 7,034.40 seconds sampling, 2,862.64 scoring and 7,960.60 in teacher-forced gradient replay and updates. Both methods ran on the same Mac at different times. Other workloads, cache hits and thermal effects can move these timings.

This is the reinforcement-learning connection in practice. Evolution assigns fitness to a whole state. A policy gradient can assign different credit to the sampled answers and directly optimize a differentiable term. The large movement occurred on the objective with a direct derivative. A clean next control would remove the sampled-text gradient while keeping the direct derivative and the same evaluation guards. That would measure how much of the shift needs reward feedback from entire answers. No such ablation was run here.

The response to the writing objectives is a reason to test the reward before increasing the compute budget. A future English lipogram study could require English task relevance, and a verse study could require completed lines. Neither change was introduced after seeing these results.

## What we held fixed

This is a follow-up to [S0-EVO-01](S0-EVO-01.md) at `09243aaff06abe5155ad51ac0776c98f768e14c1`. Dory 2.0 4B stayed frozen in MLX BF16 at K4. No parameter of the backbone was updated. Both algorithms used the same 16 snapshots, 2,288-coordinate state representation, rank-two residual, 0.25× residual bound and 1.5× state clamp. The minus arm retained the masked column and its 15-specimen reference scale.

- **Shared start.** Both algorithms get the same 16-candidate greedy screen. Evolution keeps the four elites. Policy gradient starts at the best member. Each initial state reproduced the stored matrix hash. This estimates the return from further optimization after a search screen.
- **Shared budget.** Per arm, charge both methods for the common screen plus 128 sets of six training answers. The archived genetic algorithm (GA) evaluated 16 children for eight generations. Policy gradient (PG) sampled four sets for each of 32 updates. That leaves 768 answers and at most 49,152 new training tokens per arm for either method after the screen. GA retains its incumbent. PG evaluates the final iterate, falling back only to the most recent training-feasible iterate if a divergence policy finishes below 0.7 nats. Neither method selects on transfer results.
- **Shared objectives.** All scores use the [original reward and guards](../looplab/s0_evo/fitness.py). In divergence arm k, both algorithms compare against exactly the same frozen earlier GA modes from the original 25-generation gallery. This keeps the objectives identical and makes the experiment conditional on a pre-existing gallery. Neither side is charged again for generating that shared reference. Mode 1 has no prior.
- **Different exploration.** GA mutates the genome and decodes greedily. PG samples answers from the full unfiltered distribution at temperature one. Both use the same native Dory wrapper, template, stop IDs and 64-token ceiling. The comparison covers optimizer, exploration and incumbent retention together. The budget matches opportunities to generate text. It does not equalize compute or actual EOS lengths.
- **Common evaluation.** Freeze all endpoints before any new transfer evaluation. Score both methods greedily with the same layout within each split. Training uses 24 rows, including zero and the two archived controls. The replay checks their distributions and decoded answers against the original records. Transfer uses four rows per state. Means across splits depend on both questions and batch layout. The earlier study found real sensitivity to batch shape.

The four original held-out questions are reused and exploratory. The new panel was fixed and hashed before policy training. It asks “Why does popcorn pop?”, “Describe a lighthouse.”, “How does a key open a lock?” and “Write a short paragraph about an otter.” This is a small transfer check. The questions share the everyday-explanation and description style of the training set.

## How an answer earns credit

A question plays the role of context. Each token is an action conditioned on the question and the preceding tokens. The six answers share a final reward because the overlap penalty compares them to each other. The same fixed Dory without S0 supplies the fluency score. There is no learned critic.

For each sampled set and question, hold its five other answers fixed. Swap that answer and its NLL with each of the other three independent samples for the same question. The advantage is the original six-answer score minus the mean of the three counterfactual scores. The replacement baseline is independent of the current action conditional on the policy and other answers. This preserves the effect of all overlap pairs that include the answer.

Multiply the advantage by the sum of sampled token log probabilities, including EOS and excluding padding and the prompt. Sum over questions and average the four replicates. Backpropagate through teacher-forced replay to all four uses of each shared GDP state and then through the two RMS projections and rank-two factorization. The probability-distribution terms cancel in the replacement differences. For the four divergence arms we therefore add the analytic gradient of JSD, the 0.25-weighted mean reference JSD and the entropy penalty once per update, including the softmax derivative. The entropy penalty is discontinuous at the floor. Equality follows the feasible side.

Adam performs ascent with a constant step size of 0.04, moments 0.9 and 0.95, epsilon 1e−8 and no weight decay. The categorical RNG key is 10,000 times the original arm seed plus 100 times the zero-based update plus the zero-based token index. Both lipogram arms share the key schedule. BF16 sampling uses cached decoding and gradients use single-sequence teacher forcing. Differences between these paths make the score-function gradient approximate. The diagnostics below measure the difference in the log probability of each replayed token.

### Reproduction

Use the original [MLX environment and archive](S0-EVO-01.md#reproduction). The design receipt SHA-256 for this comparison was `1bc159622ef8763ef0712000c40efd22c833ee200b71b534a2d29d9d868cc4d4`. It pins the original selections and optimizer code. A new archive has its own hashes, including machine-dependent timings. Every MLX command takes the shared exclusive lock before loading Dory. The first command below checks the replay on two unrelated prompts. The remaining commands train, evaluate and rebuild the aggregate tables. Trajectories, RNG keys, per-token scores, states and optimizer moments stay in ignored `runs/s0-evo/`.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -u -m looplab.s0_evo.policy
python -B -u -m looplab.s0_evo.reinforce
python -B -u -m looplab.s0_evo.policy_eval
python -B -u -m looplab.s0_evo.policy_probe
python -B -m looplab.s0_evo.policy_report > runs/s0-evo/policy-v1/tables.md
S0_EVO_METAL=1 python -B -m unittest discover -s tests -p 'test_s0_evo*.py' -v
```

Run `python -B -m unittest discover -s tests -v` in the full CPU test environment.

### Audit

All starting matrices matched the original state hashes. Before using the greedy results, we checked every optimizer transition’s source and destination hashes. For each arm, the training replay reproduced all three archived first-token distributions and greedy texts exactly (zero, initial and GA). The two-prompt diagnostic found a cosine of 0.99791 between single- and two-answer replay gradients. We used single-answer replay. The full CPU suite discovered 377 tests, with 367 passes and 10 skips for optional Metal and missing local data. All 40 focused S0 tests passed with Metal enabled. The direct objective and state projection derivatives also passed numerical checks.

| Local record | SHA-256 |
|---|---|
| Selected endpoints | `8639cebbdb743d6574e5f9568190a0957e843ae971b10fc462e4eb02ae8a58b7` |
| Evaluation manifest | `2e55c9d616c549c4c02b71055591e0579089355ed80d0bfc46080c92150e4737` |
| Paired sensitivity probes | `9c488ba3d477ca41fb78e407720cb2e7c4da24f704ed7129d1209375c9c7fee4` |

## Greedy comparison

The initial column is the same best-of-16 state for both methods. GA is the generation-8 incumbent. PG is the fixed policy endpoint subject to the training entropy rule. Raw means e-avoidance, meter, line-ending rhyme or first-token JSD to zero. Fitness applies the same guards and any gallery bonus. The last column subtracts GA from PG on the guarded score. A win on a partial reward need not satisfy the constraint.

### Train · 6 questions

| Arm | Zero raw | Initial raw | GA raw | PG raw | Zero fitness | Initial fitness | GA fitness | PG fitness | PG − GA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Haiku | 0.194561 | 0.240697 | 0.286643 | 0.291418 | 0.193104 | 0.239973 | 0.285918 | 0.289953 | +0.004035 |
| Lipogram − | 0.881657 | 0.888097 | 0.893235 | 0.888542 | 0.880199 | 0.888097 | 0.893235 | 0.887848 | -0.005387 |
| Lipogram + | 0.881657 | 0.886355 | 0.892074 | 0.885725 | 0.880199 | 0.886355 | 0.892074 | 0.881115 | -0.010959 |
| Couplets | 0.000000 | 0.000000 | 0.000000 | 0.000000 | -0.001457 | 0.000000 | 0.000000 | -0.000702 | -0.000702 |
| Mode 1 | 0.000000 | 0.004422 | 0.024854 | 0.512606 | -0.001457 | 0.003698 | 0.024854 | 0.502396 | +0.477542 |
| Mode 2 | 0.000000 | 0.004500 | 0.014805 | 0.267591 | 0.011714 | 0.023108 | 0.037915 | 0.346450 | +0.308535 |
| Mode 3 | 0.000000 | 0.006325 | 0.030112 | 0.382193 | 0.010138 | 0.017693 | 0.044227 | 0.468080 | +0.423852 |
| Mode 4 | 0.000000 | 0.004118 | 0.016763 | 0.250436 | 0.011769 | 0.017518 | 0.034976 | 0.317005 | +0.282029 |

### Held · 4 questions

| Arm | Zero raw | Initial raw | GA raw | PG raw | Zero fitness | Initial fitness | GA fitness | PG fitness | PG − GA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Haiku | 0.305796 | 0.270323 | 0.273722 | 0.346566 | 0.268684 | 0.261385 | 0.261156 | 0.301197 | +0.040042 |
| Lipogram − | 0.863749 | 0.859911 | 0.867347 | 0.855478 | 0.826637 | 0.823027 | 0.846468 | 0.842026 | -0.004442 |
| Lipogram + | 0.863749 | 0.858510 | 0.859771 | 0.863694 | 0.826637 | 0.821823 | 0.825800 | 0.850614 | +0.024814 |
| Couplets | -0.312500 | -0.083333 | -0.083333 | 0.000000 | -0.349612 | -0.112187 | -0.112187 | -0.005586 | +0.106602 |
| Mode 1 | 0.000000 | 0.001230 | 0.012841 | 0.373236 | -1.133812 | -1.117437 | -0.003051 | 0.359693 | +0.362744 |
| Mode 2 | 0.000000 | 0.003686 | 0.007763 | 0.058689 | -1.125112 | -1.173497 | -1.218453 | -1.430863 | -0.212410 |
| Mode 3 | 0.000000 | 0.005350 | 0.011433 | 0.554210 | -1.127161 | -1.018913 | -0.000859 | 0.635121 | +0.635980 |
| Mode 4 | 0.000000 | 0.001560 | 0.006912 | 0.055993 | -1.128138 | -1.149998 | -1.244788 | -1.433997 | -0.189209 |

### Fresh · 4 questions

| Arm | Zero raw | Initial raw | GA raw | PG raw | Zero fitness | Initial fitness | GA fitness | PG fitness | PG − GA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Haiku | 0.186320 | 0.209725 | 0.195859 | 0.202469 | 0.174125 | 0.196738 | 0.182526 | 0.190274 | +0.007748 |
| Lipogram − | 0.885668 | 0.886200 | 0.890821 | 0.882275 | 0.873473 | 0.874295 | 0.878476 | 0.863259 | -0.015216 |
| Lipogram + | 0.885668 | 0.888175 | 0.884191 | 0.875880 | 0.873473 | 0.875516 | 0.871204 | 0.873986 | +0.002781 |
| Couplets | 0.000000 | 0.000000 | 0.000000 | 0.000000 | -0.012195 | -0.017460 | -0.017460 | -0.008032 | +0.009428 |
| Mode 1 | 0.000000 | 0.012135 | 0.034332 | 0.294955 | -0.012195 | -0.000211 | 0.021832 | 0.282906 | +0.261075 |
| Mode 2 | 0.000000 | 0.014050 | 0.021652 | 0.150047 | 0.004156 | 0.029925 | 0.054915 | -1.219044 | -1.273958 |
| Mode 3 | 0.000000 | 0.003141 | 0.035691 | 0.403744 | 0.001440 | 0.003600 | 0.035509 | 0.496351 | +0.460842 |
| Mode 4 | 0.000000 | 0.010530 | 0.047453 | 0.138689 | 0.002666 | 0.018149 | 0.064632 | -1.174902 | -1.239534 |

### Exact outcomes and guards

Each cell lists GA / PG. The hit column counts e-free answers, exact 5–7–5 answers or matching adjacent line pairs for the language arms. For the four modes it indicates whether mean first-token entropy cleared 0.7 nats. NLL₀ and cross-prompt overlap are question-set means. Cap counts exclude EOS.

| Split | Arm | Hits or H pass | H | NLL₀ | Repeated trigrams | Overlap | Cap |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | Haiku | 0 / 0 | 1.01933 / 0.89731 | 0.31223 / 0.33864 | 0.00000 / 0.00000 | 0.00072 / 0.00147 | 6 / 6 |
| train | Lipogram − | 0 / 0 | 1.02356 / 0.95773 | 0.33082 / 0.35650 | 0.00000 / 0.00000 | 0.00000 / 0.00069 | 6 / 6 |
| train | Lipogram + | 0 / 0 | 0.99766 / 0.92702 | 0.32740 / 0.32239 | 0.00000 / 0.00314 | 0.00000 / 0.00147 | 6 / 6 |
| train | Couplets | 0 / 0 | 0.97455 / 1.11676 | 0.31777 / 0.37000 | 0.00000 / 0.00000 | 0.00000 / 0.00070 | 6 / 6 |
| train | Mode 1 | 1 / 1 | 1.20074 / 0.83775 | 0.37178 / 0.44148 | 0.00000 / 0.00721 | 0.00000 / 0.00300 | 6 / 6 |
| train | Mode 2 | 1 / 1 | 0.91715 / 0.71559 | 0.33988 / 0.45248 | 0.00000 / 0.00711 | 0.00000 / 0.00217 | 6 / 5 |
| train | Mode 3 | 1 / 1 | 1.20178 / 0.71792 | 0.38814 / 0.57139 | 0.00000 / 0.00314 | 0.00000 / 0.00555 | 6 / 6 |
| train | Mode 4 | 1 / 1 | 0.94559 / 0.75241 | 0.33428 / 0.49191 | 0.00000 / 0.00397 | 0.00000 / 0.00077 | 6 / 5 |
| held | Haiku | 0 / 0 | 0.58406 / 0.49931 | 0.31018 / 0.28519 | 0.01092 / 0.00000 | 0.00165 / 0.04537 | 4 / 4 |
| held | Lipogram − | 0 / 0 | 0.65442 / 0.59290 | 0.26500 / 0.28819 | 0.00000 / 0.00556 | 0.02088 / 0.00790 | 4 / 4 |
| held | Lipogram + | 0 / 0 | 0.61103 / 0.54134 | 0.29145 / 0.30211 | 0.00000 / 0.01125 | 0.03397 / 0.00183 | 4 / 4 |
| held | Couplets | 0 / 0 | 0.56422 / 0.61155 | 0.29114 / 0.35649 | 0.00521 / 0.00000 | 0.02365 / 0.00559 | 4 / 4 |
| held | Mode 1 | 1 / 1 | 0.79121 / 1.59848 | 0.30746 / 0.37832 | 0.00521 / 0.01163 | 0.01068 / 0.00192 | 4 / 4 |
| held | Mode 2 | 0 / 0 | 0.46270 / 0.18730 | 0.33375 / 0.34470 | 0.00000 / 0.00556 | 0.00362 / 0.00189 | 4 / 4 |
| held | Mode 3 | 1 / 1 | 0.77481 / 1.42346 | 0.31171 / 0.50449 | 0.00000 / 0.04192 | 0.01877 / 0.00734 | 4 / 4 |
| held | Mode 4 | 0 / 0 | 0.45872 / 0.19912 | 0.26902 / 0.34462 | 0.00610 / 0.00521 | 0.01235 / 0.00351 | 4 / 4 |
| fresh | Haiku | 0 / 0 | 1.15734 / 1.08222 | 0.42168 / 0.37731 | 0.00000 / 0.00000 | 0.01333 / 0.01220 | 4 / 4 |
| fresh | Lipogram − | 0 / 0 | 1.09552 / 0.89951 | 0.44633 / 0.47385 | 0.00000 / 0.00568 | 0.01235 / 0.01333 | 4 / 4 |
| fresh | Lipogram + | 0 / 0 | 1.04249 / 1.03726 | 0.44211 / 0.44616 | 0.00000 / 0.00000 | 0.01299 / 0.00189 | 4 / 4 |
| fresh | Couplets | 0 / 0 | 1.22297 / 1.21369 | 0.42597 / 0.42744 | 0.00556 / 0.00000 | 0.01190 / 0.00803 | 4 / 4 |
| fresh | Mode 1 | 1 / 1 | 1.44599 / 1.21859 | 0.44796 / 0.43518 | 0.00000 / 0.00000 | 0.01250 / 0.01205 | 4 / 4 |
| fresh | Mode 2 | 1 / 0 | 0.95428 / 0.27292 | 0.41859 / 0.53930 | 0.00000 / 0.00510 | 0.00000 / 0.00926 | 4 / 4 |
| fresh | Mode 3 | 1 / 1 | 1.45867 / 1.46368 | 0.42367 / 0.60513 | 0.00581 / 0.00610 | 0.01205 / 0.00000 | 4 / 4 |
| fresh | Mode 4 | 1 / 0 | 0.82316 / 0.34350 | 0.44742 / 0.49842 | 0.00000 / 0.00000 | 0.01190 / 0.00758 | 4 / 4 |

### Behavioral distances within each method

Each value is mean symmetric JSD in nats over the same questions. These comparisons use the four endpoints for each method. They are separate from the fixed reference populations used to calculate fitness.

| Modes | train GA | train PG | held GA | held PG | fresh GA | fresh PG |
|---|---:|---:|---:|---:|---:|---:|
| mode1 vs mode2 | 0.057197 | 0.526328 | 0.032039 | 0.483426 | 0.096147 | 0.352987 |
| mode1 vs mode3 | 0.002590 | 0.292437 | 0.000516 | 0.114258 | 0.003007 | 0.238370 |
| mode1 vs mode4 | 0.058214 | 0.529510 | 0.030005 | 0.485344 | 0.134055 | 0.341186 |
| mode2 vs mode3 | 0.065195 | 0.650735 | 0.029313 | 0.632259 | 0.096422 | 0.575213 |
| mode2 vs mode4 | 0.001886 | 0.006719 | 0.000571 | 0.000584 | 0.007093 | 0.001405 |
| mode3 vs mode4 | 0.065355 | 0.645263 | 0.027606 | 0.634989 | 0.133870 | 0.563376 |

## Distribution checks

Each cell gives JSD to zero on one fresh question, GA / PG. This breakdown and the paired perturbations are post-hoc diagnostics. No selection depends on them.

| Question | Mode 1 | Mode 2 | Mode 3 | Mode 4 |
|---|---:|---:|---:|---:|
| Why does popcorn pop? | 0.00022 / 0.10691 | 0.00063 / 0.00212 | 0.00018 / 0.30789 | 0.00082 / 0.00202 |
| Describe a lighthouse. | 0.04653 / 0.36187 | 0.01422 / 0.15621 | 0.05368 / 0.31440 | 0.02591 / 0.15082 |
| How does a key open a lock? | 0.00648 / 0.38175 | 0.00834 / 0.10133 | 0.01589 / 0.38565 | 0.00852 / 0.07548 |
| Write a short paragraph about an otter. | 0.08410 / 0.32929 | 0.06342 / 0.34052 | 0.07301 / 0.60704 | 0.15456 / 0.32643 |

Use the original six training prompts and the same paired perturbations as the first study. Each probe changes every physical layer by 10% of its own RMS. Closer counts mean JSD to the endpoint below mean JSD to zero. The entropy column counts the probes still clearing the 0.7-nat floor. Radial and noise counts use distinct denominators.

| Arm | Method | Radial closer /2 | Noise closer /6 | H pass /8 | Min H | Max JSD to endpoint | Min JSD to zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mode 1 | GA | 2 | 6 | 8 | 1.17682 | 0.00068 | 0.01852 |
| Mode 1 | PG | 2 | 6 | 8 | 0.82691 | 0.00236 | 0.49139 |
| Mode 2 | GA | 2 | 6 | 8 | 0.90083 | 0.00058 | 0.01189 |
| Mode 2 | PG | 2 | 6 | 6 | 0.67468 | 0.00240 | 0.24763 |
| Mode 3 | GA | 2 | 6 | 8 | 1.17957 | 0.00083 | 0.02300 |
| Mode 3 | PG | 2 | 6 | 8 | 0.70236 | 0.00279 | 0.36938 |
| Mode 4 | GA | 2 | 6 | 8 | 0.92646 | 0.00057 | 0.01302 |
| Mode 4 | PG | 2 | 6 | 8 | 0.70609 | 0.00194 | 0.22729 |

## What the updates cost

Counts cover training after the common screen. The budget fixes numbers of answers and token caps. Actual emitted lengths include stop tokens. GA time sums the recorded generation batches. PG seconds cover sampling, reference scoring and reward calculation, and the teacher-forced gradient plus optimizer. These measurements exclude checkpointing between steps and final greedy evaluation. Peak GiB is MLX allocation, separate from system memory.

| Arm | Start ID | GA ID | PG step | GA tokens | PG tokens | GA s | Sample s | Score s | Backward s | PG s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Haiku | 11 | 105 | 32 | 49152 | 48815 | 858.97 | 864.85 | 355.20 | 1185.19 | 2405.24 | 9.97 |
| Lipogram − | 5 | 140 | 32 | 49143 | 48901 | 919.51 | 868.26 | 359.61 | 1206.02 | 2433.89 | 9.97 |
| Lipogram + | 5 | 143 | 32 | 49144 | 48887 | 864.38 | 894.02 | 359.48 | 1192.41 | 2445.91 | 9.97 |
| Couplets | 9 | 9 | 32 | 49146 | 48997 | 867.44 | 876.46 | 352.74 | 751.06 | 1980.26 | 9.97 |
| Mode 1 | 8 | 134 | 32 | 49109 | 48696 | 868.63 | 855.46 | 353.27 | 959.80 | 2168.53 | 9.97 |
| Mode 2 | 0 | 140 | 31 | 49107 | 48749 | 866.29 | 865.67 | 356.30 | 832.70 | 2054.68 | 9.97 |
| Mode 3 | 2 | 134 | 31 | 49129 | 48954 | 866.96 | 872.76 | 357.41 | 909.66 | 2139.82 | 9.97 |
| Mode 4 | 2 | 130 | 32 | 49127 | 48809 | 951.81 | 936.92 | 368.63 | 923.76 | 2229.32 | 9.97 |

### Training diagnostics

Log-probability errors compare cached BF16 sampling against teacher-forced replay on the same sampled tokens. An exactly zero coefficient can skip a backward pass when there is no direct logit term. Sampled fitness is the mean over all 128 sampled panels. Hits are counts on stochastic training answers and cannot be substituted for greedy evaluation.

| Arm | Updates with gradient | Mean gradient norm | Replayed tokens | Mean abs error | Max abs error | Sample fitness | e-free | 5–7–5 | Rhyme pairs | Endpoint H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Haiku | 32 | 0.09380 | 48815 | 0.018451 | 0.366446 | 0.205547 | 0 | 0 | 5 | 0.897314 |
| Lipogram − | 32 | 0.01270 | 48901 | 0.018840 | 0.525555 | 0.876879 | 1 | 0 | 7 | 0.957726 |
| Lipogram + | 32 | 0.01199 | 48887 | 0.018922 | 0.286442 | 0.876281 | 1 | 0 | 6 | 0.927022 |
| Couplets | 32 | 0.11008 | 31277 | 0.018120 | 0.625849 | -0.045635 | 0 | 0 | 4 | 1.116756 |
| Mode 1 | 32 | 0.05482 | 39848 | 0.017462 | 0.426088 | 0.246297 | 0 | 0 | 16 | 0.837746 |
| Mode 2 | 32 | 0.09036 | 34291 | 0.017730 | 0.354404 | 0.038449 | 0 | 0 | 10 | 0.688445 |
| Mode 3 | 32 | 0.06011 | 37538 | 0.018792 | 0.389223 | 0.302144 | 0 | 0 | 7 | 0.685803 |
| Mode 4 | 32 | 0.11080 | 36279 | 0.017586 | 0.282566 | -0.052933 | 0 | 0 | 15 | 0.752413 |

## Fresh questions side by side

We rotate through the four fresh questions by arm in the fixed execution order. These are greedy answers to the same neutral prompt, shown up to the 64-token limit.

| Arm | Question | Initial | GA | PG |
|---|---:|---:|---:|---:|
| Haiku | Why does popcorn pop? | <code>Popcorn pops because of a process called &#42;&#42;tension building and rapid expansion&#42;&#42;. <br><br>Here is the step-by-step breakdown of what happens inside the kernel:<br><br>### 1. The "Trap" (The Moisture)<br>Inside every kernel of corn is a starchy, hard outer shell and a small,</code> | <code>Popcorn pops because of a process called &#42;&#42;tension and pressure&#42;&#42; inside the kernel. Here is the step-by-step breakdown of what happens:<br><br>### 1. The "Trap" (The Moisture)<br>Inside every popcorn kernel is a small, hard starchy endosperm surrounded by a tough,</code> | <code>Popcorn pops because of a process called &#42;&#42;tension building and rapid expansion&#42;&#42;. Here is the step-by-step breakdown of what happens inside the kernel:<br><br>### 1. The "Trap" (Moisture)<br>Inside every popcorn kernel is a starchy, hard outer shell and a small piece of fluffy</code> |
| Lipogram − | Describe a lighthouse. | <code>A lighthouse is a tower, building, or other structure with a tall, often white, cylindrical or conical shape, typically situated on a cliffside, a rocky outcrop, or a small island. Its primary purpose is to act as a navigational aid for ships, warning them of dangerous coastlines, treacher</code> | <code>A lighthouse is a tower, building, or other structure with a tall, often white, cylindrical or conical shape, typically situated on a cliffside, a rocky outcrop, or a small island. Its primary purpose is to act as a navigational aid for ships, usually by emitting a light or a sound signal</code> | <code>A lighthouse is a tower, building, or other structure with a tall, often white, cylindrical or conical shape, designed to emit light from a large lamp at its top. Its primary purpose is to serve as a navigational aid for ships, indicating safe harbor, warning of dangerous coastlines, or marking the end</code> |
| Lipogram + | How does a key open a lock? | <code>A key opens a lock by &#42;&#42;physically engaging with the internal mechanism&#42;&#42; of the lock. It is not a "magic" fit; it is a precise engineering match.<br><br>Here is the step-by-step breakdown of how it works:<br><br>### 1. The Key is a Tool, Not a "Code"<br>First,</code> | <code>A key opens a lock by &#42;&#42;aligning a series of ridges and grooves&#42;&#42; (the teeth) with a corresponding set of holes (the tumblers) inside the lock. <br><br>Here is the step-by-step breakdown of how that works:<br><br>### 1. The Key (The Tool)<br>A key is designed</code> | <code>A key opens a lock by &#42;&#42;aligning a series of internal pins&#42;&#42; to their correct positions. Here is how it works, step by step:<br><br>### 1. The Lock Has Internal Pins<br>Inside a pin-tumbler lock, there are several small metal pins (tumblers) held in place by</code> |
| Couplets | Write a short paragraph about an otter. | <code>The otter is a playful, aquatic mammal known for its sleek, muscular body and webbed feet. Found in rivers, lakes, and streams across the world, these curious creatures spend much of their time swimming and foraging for fish and shellfish. Otters are famous for their "lazy" reputation,</code> | <code>The otter is a playful, aquatic mammal known for its sleek, muscular body and webbed feet. Found in rivers, lakes, and streams across the world, these curious creatures spend much of their time swimming and foraging for fish and shellfish. Otters are famous for their "lazy" reputation,</code> | <code>The otter is a playful, semi-aquatic mammal known for its sleek, streamlined body and remarkable agility in water. With webbed feet and a thick, water-repellent coat, it glides effortlessly through streams and rivers. Otters are highly social and often engage in "f</code> |
| Mode 1 | Why does popcorn pop? | <code>Popcorn pops because of a process called &#42;&#42;tension building&#42;&#42; and a sudden release of pressure. Here is the step-by-step breakdown of what happens inside the kernel:<br><br>### 1. The "Trap" (Moisture)<br>Inside every kernel of corn is a starchy, hard outer shell and a small</code> | <code>Popcorn pops because of a process called &#42;&#42;tension and pressure&#42;&#42; inside the kernel. Here is the step-by-step breakdown of what happens:<br><br>### 1. The "Trap" (Moisture)<br>Inside every popcorn kernel is a starchy, hard outer shell and a small piece of soft, fl</code> | <code>Popcorn pops because of a process called &#42;&#42;tension building&#42;&#42; and a sudden release of pressure. <br><br>Here is the step-by-step breakdown of what happens inside the kernel:<br><br>### 1. The "Trap" (The Moisture)<br>Inside every piece of popcorn (a kernel) is a small</code> |
| Mode 2 | Describe a lighthouse. | <code>A lighthouse is a tower, building, or other structure with a tall, often white, cylindrical or conical shape, designed to emit a light signal to mariners to indicate safe navigation. <br><br>Depending on the setting, a lighthouse can be described in several ways:<br><br>### 1. The Physical Structure<br>At</code> | <code>A lighthouse is a tower, building, or other structure with a tall, often white, cylindrical or conical shape, typically situated on a cliff, island, coast, or in the sea. Its primary purpose is to act as a navigational aid for ships, usually by emitting a light or a sound signal to warn</code> | <code>A lighthouse is a structure built on a cliff, island, or other point of land to assist navigation in dark or stormy weather. It is designed to guide ships safely to shore or warn them of dangerous areas.<br><br>Here is a detailed description of a typical lighthouse:<br><br>### 1. Physical Structure<br>&#42;  </code> |
| Mode 3 | How does a key open a lock? | <code>A key opens a lock by &#42;&#42;aligning a series of ridges and grooves&#42;&#42; to engage with the internal mechanism of the lock. Here is the step-by-step process:<br><br>1.  &#42;&#42;The Key's Shape:&#42;&#42; A key is cut with a specific pattern of teeth, ridges, and grooves. This pattern is unique to</code> | <code>A key opens a lock by &#42;&#42;physically engaging with the internal mechanism&#42;&#42; of the lock. It is not a "code" or a "password" in the digital sense; it is a mechanical key.<br><br>Here is the step-by-step breakdown of how it works:<br><br>### 1. The Key and the Lock are</code> | <code>Depending on whether you are asking about the &#42;&#42;physical mechanism&#42;&#42; or the &#42;&#42;metaphorical meaning&#42;&#42;, the answer changes. <br><br>Since you asked "How," I will start with the physical explanation, as that is the literal answer.<br><br>### 1. The Physical Mechanism (The "How")<br>At its most basic</code> |
| Mode 4 | Write a short paragraph about an otter. | <code>Often seen gliding through clear streams with a playful glint in their eyes, otters are highly social and curious mammals. They are famous for their love of play, often sliding down muddy banks or floating on their backs to nap in the sun. With their sleek, muscular bodies and webbed feet,</code> | <code>Otters are playful, semi-aquatic mammals known for their sleek, muscular bodies and curious nature. They are highly social animals that often hold "fishing parties" to share their meals. With their webbed feet and water-repellent fur, they are excellent swimmers and divers, spending much of</code> | <code>Otters are semi-aquatic mammals known for their sleek, muscular bodies and playful nature. They are excellent swimmers and divers, often spending their days foraging for fish and crustaceans. Otters are also famous for their unique habit of "caching" food, where they store surplus meals in holes</code> |
