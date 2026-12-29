# Paper B review controls on the RTX 4090 Laptop GPU

The comparisons below address Reviewer 0's questions on state learning rate, paired evidence, seed replication and training length. The Dory text check only extends the standalone D grid. All new fits used 64,000 targets.

**Revise the architecture claim.** On Qwen, raising the state rate in Joint from 3e-6 to 1e-5 produced 74/80 and 78/80 on LOGIC-V2. Both seeds scored above S0 (65) and D (50). D still leads on PTC, and only one new Joint seed clears the previous retention rule. A claim of graph complementarity unique to Dory would miss the higher-rate Qwen result.

| Reviewer item | Finding | Implication |
| --- | --- | --- |
| #4 · Paired evidence | Dory Joint vs S0 gives 8/0 and 7/2 item flips on LOGIC-V2, then 4/0 and 3/1 by family × hop. | Report item and grouped tests together. The weaker grouped evidence limits claims about new families. |
| #3 · Qwen state rate | Joint at 1e-5 scores 86 and 82 on PTC vs D's 92. No missing-space repair applies to either new seed. | Graph performance improves at the higher rate. D leads PTC, while A1 varies from 60 to 84 across Joint seeds. |
| #7 · Bare Figure 2 | Contiguous Qwen Joint minus D at 257–512 is −0.00052 [−0.00179, +0.00071]. | Use the new bare curves. There is little evidence for a late advantage over D on Qwen. |
| #1 · Dory rate bracket | D at 3e-3 worsens 5–64 NLL by 0.09921 vs 1e-3. | The upper extension stops here. The full Joint rate question remains open. |
| #5 · Second Dory D | D422 passes 47/80 on LOGIC-V2 and 58/172 on PTC versus 45 and 82 for D421. | Poor joins replicate. The PTC total varies substantially across initializations. |

## How to read the tables

* **J** means Joint (S0 + D). A suffix gives the initialization seed. Within each model, data order and validation rows stay fixed. Seeds vary LoRA initialization. S0 alone starts at zero, so matching S0 runs give a reproducibility check.
* **W/L (p)** favors the first arm. W and L count pass/fail and fail/pass on matched identities. For n = W + L, the exact two-sided McNemar p is twice the Binomial(n, ½) lower tail through min(W,L), capped at 1. Groups use the same exact sign test on the net change in passes within each group. Groups with equal totals drop out, including groups with offsetting flips. All ties give p = 1. Values are rounded for display and unadjusted for multiple comparisons. Same-item trials, repeated templates, shared worlds and inspected panels limit generalization.
* **NLL** is in nats per target. Differences are left minus right, so negative favors the first arm. Brackets are 95% percentile intervals from 20,000 paired bootstrap draws, restarting NumPy `default_rng(421)` per contrast. For three seeds, average matched deltas within each window or document first. Intervals condition on the fits and rate choices. They do not measure uncertainty across initializations.
* **LOGIC-V2** requires a passing program on both result orders of one world. There are 40 Reach and 40 Join worlds. **PTC** counts 48 development and 40 held-out lookup/workflow trials plus 84 Store trials. Store includes 20 PopQA-tail, 24 post-cutoff USGS and 20 counterfactual pairs evaluated in both worlds. Switch /20 requires both worlds to pass. It is a subset statistic. **A1** counts executable programs with the record supplied, out of 84.

## 0. Dory paired audit and second-seed comparisons

All eight archived PTC and LOGIC-V2 trial files were present. The CPU audit checked the published-run summary digests, exact trial keys, world pairs and complete strata before computing any differences. No archived program inference was repeated. The D422 rows below were added after step 3b. Every original contrast was identical after that addition.

| Dory | Logic /80 | Reach /40 | Join /40 | PTC /172 | Dev /48 | Held out /40 | Lookup | Workflow | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 71 | 40 | 31 | 48 | 12 | 2 | 2 | 0 | 34 | 12 |
| D421 | 45 | 40 | 5 | 82 | 20 | 8 | 6 | 2 | 54 | 18 |
| D422 | 47 | 40 | 7 | 58 | 20 | 3 | 3 | 0 | 35 | 12 |
| J421 | 79 | 40 | 39 | 85 | 22 | 6 | 2 | 4 | 57 | 19 |
| J422 | 76 | 40 | 36 | 83 | 27 | 1 | 1 | 0 | 55 | 18 |

Held out splits into 24 lookups and 16 workflows. Dory S0 is seed 421. All Dory rows here use K4 and the original 1e-4 program training rate.

### LOGIC-V2

| Contrast | LOGIC /80 | Reach /40 | Join /40 | Family × hop /8 | Join by hop /4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| J421 vs S0 | 8/0 (0.0078125) | 0/0 (1) | 8/0 (0.0078125) | 4/0 (0.125) | 4/0 (0.125) |
| J422 vs S0 | 7/2 (0.179688) | 0/0 (1) | 7/2 (0.179688) | 3/1 (0.625) | 3/1 (0.625) |
| J421 vs D421 | 34/0 (1.16415e-10) | 0/0 (1) | 34/0 (1.16415e-10) | 4/0 (0.125) | 4/0 (0.125) |
| J422 vs D421 | 32/1 (7.91624e-09) | 0/0 (1) | 32/1 (7.91624e-09) | 4/0 (0.125) | 4/0 (0.125) |
| S0 vs D421 | 27/1 (2.16067e-07) | 0/0 (1) | 27/1 (2.16067e-07) | 4/0 (0.125) | 4/0 (0.125) |
| J421 vs D422 | 32/0 (4.65661e-10) | 0/0 (1) | 32/0 (4.65661e-10) | 4/0 (0.125) | 4/0 (0.125) |
| J422 vs D422 | 29/0 (3.72529e-09) | 0/0 (1) | 29/0 (3.72529e-09) | 4/0 (0.125) | 4/0 (0.125) |
| S0 vs D422 | 25/1 (8.04663e-07) | 0/0 (1) | 25/1 (8.04663e-07) | 4/0 (0.125) | 4/0 (0.125) |

The eight groups are family × hop, ten worlds per group for hops 3–6. With four non-tied groups even four wins give p = 0.125. J421 gained eight worlds over S0 with no losses, while J422 gained seven and lost two. For J421 versus S0, p rises from 0.0078125 on items to 0.125 on groups. Every difference against either D seed is on a join. All Reach groups tie.

### Zero-shot PTC

| Contrast | PTC /172 | Held out /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| J421 vs S0 | 49/12 (1.96988e-06) | 6/2 (0.289062) | 26/3 (1.52364e-05) | 8/1 (0.0390625) |
| J422 vs S0 | 40/5 (7.87838e-08) | 1/2 (1) | 22/1 (5.72205e-06) | 6/0 (0.03125) |
| J421 vs D421 | 11/8 (0.647606) | 3/5 (0.726562) | 6/3 (0.507812) | 2/1 (1) |
| J422 vs D421 | 14/13 (1) | 0/7 (0.015625) | 6/5 (1) | 2/2 (1) |
| S0 vs D421 | 9/43 (2.03777e-06) | 0/6 (0.03125) | 1/21 (1.09673e-05) | 0/6 (0.03125) |
| J421 vs D422 | 31/4 (3.46545e-06) | 5/2 (0.453125) | 24/2 (1.04904e-05) | 8/1 (0.0390625) |
| J422 vs D422 | 29/4 (1.09286e-05) | 0/2 (0.5) | 21/1 (1.09673e-05) | 6/0 (0.03125) |
| S0 vs D422 | 24/34 (0.237047) | 2/3 (1) | 14/15 (1) | 4/4 (1) |

Against D421, Joint's 3- and 1-trial leads have many offsetting changes. Against S0 the item-level lead is large, but the held-out subset is weak and neither Joint seed clears 0.05 at the procedure-template or split level. A substantial share of the gain comes from repeated catalog operations.

**By procedure template** (12 total, 5 held out, 1 Store, 1 switch). The key is family and template. All Store scripts share a single catalog template.

| Contrast | PTC /172 | Held out /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| J421 vs S0 | 7/2 (0.179688) | 3/1 (0.625) | 1/0 (1) | 1/0 (1) |
| J422 vs S0 | 3/2 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| J421 vs D421 | 4/1 (0.375) | 2/1 (1) | 1/0 (1) | 1/0 (1) |
| J422 vs D421 | 3/2 (1) | 0/2 (0.5) | 1/0 (1) | 0/0 (1) |
| S0 vs D421 | 2/5 (0.453125) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) |
| J421 vs D422 | 4/1 (0.375) | 2/1 (1) | 1/0 (1) | 1/0 (1) |
| J422 vs D422 | 3/2 (1) | 0/2 (0.5) | 1/0 (1) | 1/0 (1) |
| S0 vs D422 | 2/4 (0.6875) | 0/1 (1) | 0/1 (1) | 0/0 (1) |

**By split** (5 total, 1 held out, 3 Store, 1 switch). The splits are development, held out, PopQA-tail, post-cutoff and counterfactual. A single group cannot resolve a two-sided sign test.

| Contrast | PTC /172 | Held out /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| J421 vs S0 | 4/0 (0.125) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| J422 vs S0 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| J421 vs D421 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| J422 vs D421 | 2/1 (1) | 0/1 (1) | 1/0 (1) | 0/0 (1) |
| S0 vs D421 | 0/4 (0.125) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| J421 vs D422 | 4/0 (0.125) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| J422 vs D422 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| S0 vs D422 | 0/3 (0.25) | 0/1 (1) | 0/1 (1) | 0/0 (1) |

<details>
<summary>Crossed groups and sensitivity to the catalog grouping</summary>

**Template × split** gives 14 groups overall and 5, 3, 1 in the subsets.

| Contrast | PTC /172 | Held out /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| J421 vs S0 | 8/2 (0.109375) | 3/1 (0.625) | 2/0 (0.5) | 1/0 (1) |
| J422 vs S0 | 4/2 (0.6875) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| J421 vs D421 | 5/1 (0.21875) | 2/1 (1) | 2/0 (0.5) | 1/0 (1) |
| J422 vs D421 | 3/2 (1) | 0/2 (0.5) | 1/0 (1) | 0/0 (1) |
| S0 vs D421 | 2/6 (0.289062) | 0/2 (0.5) | 0/2 (0.5) | 0/1 (1) |
| J421 vs D422 | 5/1 (0.21875) | 2/1 (1) | 2/0 (0.5) | 1/0 (1) |
| J422 vs D422 | 4/2 (0.6875) | 0/2 (0.5) | 2/0 (0.5) | 1/0 (1) |
| S0 vs D422 | 2/4 (0.6875) | 0/1 (1) | 0/1 (1) | 0/0 (1) |

**Procedure template or Store property** gives 21 groups overall and 5, 10, 9 in the subsets. Expanding one catalog procedure into properties can change the inference. Properties still share tooling and query syntax.

| Contrast | PTC /172 | Held out /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| J421 vs S0 | 13/2 (0.00738525) | 3/1 (0.625) | 7/0 (0.015625) | 5/1 (0.21875) |
| J422 vs S0 | 9/2 (0.0654297) | 0/1 (1) | 7/0 (0.015625) | 4/0 (0.125) |
| J421 vs D421 | 5/2 (0.453125) | 2/1 (1) | 2/1 (1) | 2/1 (1) |
| J422 vs D421 | 3/3 (1) | 0/2 (0.5) | 1/1 (1) | 1/1 (1) |
| S0 vs D421 | 2/11 (0.0224609) | 0/2 (0.5) | 0/7 (0.015625) | 0/5 (0.0625) |
| J421 vs D422 | 9/2 (0.0654297) | 2/1 (1) | 6/1 (0.125) | 5/1 (0.21875) |
| J422 vs D422 | 9/2 (0.0654297) | 0/2 (0.5) | 7/0 (0.015625) | 5/0 (0.0625) |
| S0 vs D422 | 5/6 (1) | 0/1 (1) | 3/3 (1) | 3/2 (1) |

</details>

## 1. Qwen B5.4b with a higher state rate

Single-pass Qwen3.5-4B. **J421/J422** use S0 at 1e-5 and D at 1e-4. **L421/L422** are the archived Joint fits at 3e-6 and 1e-4. D is 1e-4, S0 is 1e-5 and S0L is 3e-6, all seed 421. We held the masked native non-thinking chat stream fixed. Neither run has a synthetic EOT prefix. The archived seal, original greedy decoder, 1,024-token generation caps and dual CPU replay apply throughout.

| Qwen | Masked NLL | PTC /172 | Held out /40 | Store /84 | Switch /20 | Reach /40 | Join /40 | Logic /80 | A1 /84 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.68749922 | 0 | 0 | 0 | 0 | 31 | 32 | 63 | 84 |
| D | 0.00004742 | 92 | 2 | 60 | 20 | 40 | 10 | 50 | 61 |
| S0 | 0.00005788 | 48 | 0 | 32 | 10 | 40 | 25 | 65 | 73 |
| S0L | 0.00311673 | 18 | 1 | 3 | 1 | 29 | 19 | 48 | 84 |
| L421 | 0.00018955 | 31 | 0 | 4 | 2 | 40 | 14 | 54 | 84 |
| L422 | 0.00001265 | 86 | 0 | 55 | 18 | 31 | 0 | 31 | 60 |
| J421 | 0.00005305 | 86 | 0 | 59 | 20 | 40 | 34 | 74 | 60 |
| J422 | 0.00000861 | 82 | 0 | 57 | 19 | 40 | 38 | 78 | 84 |

**The state rate changes the graph conclusion.** Both new fits exceed both standalone scores. They each solve all Reach worlds, then 34 and 38 joins versus S0's 25 and D's 10. J422 gained 47 worlds and lost none against its low-rate counterpart. J421 gained 23 and lost three against its counterpart. Against S0, only J422 clears 0.05 at item level. Both give 4/0 by family × hop. This is evidence of a combined benefit on these graph worlds. Transfer to new graph families remains open.

**D still leads PTC.** Each new Joint pass is also a D pass. Neither new seed solves a held-out trial. The masked validation losses are small even where transfer is poor. They average over 7,167 supervised tokens in 78 programs.

### Retention

| Arm | Bare NLL | Δ bare [95%] | EOT NLL | Δ EOT [95%] |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 2.59321 | — | 2.93424 | — |
| D | 2.59790 | +0.00469 [+0.00308, +0.00638] | 2.93091 | -0.00333 [-0.00864, +0.00233] |
| S0 | 2.63158 | +0.03837 [+0.02683, +0.05550] | 3.11442 | +0.18018 [+0.10218, +0.25500] |
| S0L | 2.59517 | +0.00196 [+0.00022, +0.00362] | 3.17793 | +0.24368 [+0.19710, +0.29120] |
| L421 | 2.60378 | +0.01057 [+0.00788, +0.01324] | 2.88544 | -0.04881 [-0.08735, -0.01578] |
| L422 | 2.59899 | +0.00578 [+0.00354, +0.00810] | 2.86917 | -0.06508 [-0.10446, -0.02989] |
| J421 | 2.61459 | +0.02138 [+0.01695, +0.02627] | 3.04115 | +0.10690 [+0.06670, +0.14771] |
| J422 | 2.61078 | +0.01757 [+0.01295, +0.02239] | 2.76931 | -0.16494 [-0.22551, -0.10565] |

Each boundary uses its own Frozen on the same 32 documents, positions 1–512. The original B5.4b rule requires A1 ≥ 75 and both mean drifts ≤ +0.05. Only J422 passes among the new fits. J421 fails EOT and A1. Its 24 A1 losses against Frozen are exactly the 24 post-cutoff cases, concentrated in one property. The interpreter logged 22 execution failures and two parse errors on those programs. Both new seeds pass the bare-text threshold. The EOT result even changes sign across seeds.

### Paired execution results

| Contrast | PTC | LOGIC-V2 | A1 | Diagnostic PTC |
| --- | ---: | ---: | ---: | ---: |
| J421 vs Frozen | 86/0 (2.58494e-26) | 16/5 (0.0266037) | 0/24 (1.19209e-07) | 86/0 (2.58494e-26) |
| J421 vs D | 0/6 (0.03125) | 27/3 (8.43033e-06) | 0/1 (1) | 0/6 (0.03125) |
| J421 vs S0 | 41/3 (1.61833e-09) | 14/5 (0.0635681) | 8/21 (0.0241195) | 41/3 (1.61833e-09) |
| J421 vs L421 | 57/2 (6.14439e-15) | 23/3 (8.79765e-05) | 0/24 (1.19209e-07) | 7/3 (0.34375) |
| J421 vs L422 | 5/5 (1) | 43/0 (2.27374e-13) | 0/0 (1) | 5/5 (1) |
| J422 vs Frozen | 82/0 (4.1359e-25) | 17/2 (0.000728607) | 0/0 (1) | 82/0 (4.1359e-25) |
| J422 vs D | 0/10 (0.00195312) | 29/1 (5.7742e-08) | 23/0 (2.38419e-07) | 0/10 (0.00195312) |
| J422 vs S0 | 39/5 (1.40516e-07) | 15/2 (0.00234985) | 11/0 (0.000976562) | 39/5 (1.40516e-07) |
| J422 vs L421 | 54/3 (4.29018e-13) | 24/0 (1.19209e-07) | 0/0 (1) | 6/6 (1) |
| J422 vs L422 | 5/9 (0.42395) | 47/0 (1.42109e-14) | 24/0 (1.19209e-07) | 5/9 (0.42395) |

The last column is a separate diagnostic. Official tests use unedited outputs. Same-seed comparisons with L most directly measure the state-rate change.

### One-space diagnostic only

| Arm | Official | Scripts | Trials | Reached | Accepted | Gains | Losses | Diagnostic | Switch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| D | 92 | 0 | 0 | 0 | 0 | 0 | 0 | 92 | 20 |
| S0 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 10 |
| S0L | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 1 |
| L421 | 31 | 64 | 82 | 56 | 56 | 51 | 0 | 82 | 18 |
| L422 | 86 | 0 | 0 | 0 | 0 | 0 | 0 | 86 | 18 |
| J421 | 86 | 0 | 0 | 0 | 0 | 0 | 0 | 86 | 20 |
| J422 | 82 | 0 | 0 | 0 | 0 | 0 | 0 | 82 | 19 |

We applied [the uniform rule](RAZER-UPDATE-07-SPACING-UNIFORM.md) to every selected endpoint before grading, regardless of success. The replay inserted one ASCII space before `?value` after a literal `wdt:P<digits>` or the matching concatenated property ID. The Scripts column counts changed generations out of 136. The Trials column counts affected worlds out of 172. Reached and Accepted refer to the affected query. Original replay had to equal the official trials and two diagnostic replays had to agree. No score was replaced.

Neither new Joint seed needed the edit. It accounts for 51 of the 55 additional official PTC passes for seed 421 compared with L421. After uniform editing, the difference is four passes for seed 421 and minus four for 422. D still leads both.

<details>
<summary>Qwen subgroup tests, failure counts and paired drift contrasts</summary>

| Contrast | Store | Switch | Reach | Join |
| --- | ---: | ---: | ---: | ---: |
| J421 vs Frozen | 59/0 (3.46945e-18) | 20/0 (1.90735e-06) | 9/0 (0.00390625) | 7/5 (0.774414) |
| J421 vs D | 0/1 (1) | 0/0 (1) | 0/0 (1) | 27/3 (8.43033e-06) |
| J421 vs S0 | 27/0 (1.49012e-08) | 10/0 (0.00195312) | 0/0 (1) | 14/5 (0.0635681) |
| J421 vs L421 | 55/0 (5.55112e-17) | 18/0 (7.62939e-06) | 0/0 (1) | 23/3 (8.79765e-05) |
| J421 vs L422 | 5/1 (0.21875) | 2/0 (0.5) | 9/0 (0.00390625) | 34/0 (1.16415e-10) |
| J422 vs Frozen | 57/0 (1.38778e-17) | 19/0 (3.8147e-06) | 9/0 (0.00390625) | 8/2 (0.109375) |
| J422 vs D | 0/3 (0.25) | 0/1 (1) | 0/0 (1) | 29/1 (5.7742e-08) |
| J422 vs S0 | 25/0 (5.96046e-08) | 9/0 (0.00390625) | 0/0 (1) | 15/2 (0.00234985) |
| J422 vs L421 | 53/0 (2.22045e-16) | 17/0 (1.52588e-05) | 0/0 (1) | 24/0 (1.19209e-07) |
| J422 vs L422 | 5/3 (0.726562) | 2/1 (1) | 9/0 (0.00390625) | 38/0 (7.27596e-12) |

| Contrast | PTC template | Logic family × hop | A1 property |
| --- | ---: | ---: | ---: |
| J421 vs Frozen | 6/0 (0.03125) | 5/0 (0.0625) | 0/1 (1) |
| J421 vs D | 0/3 (0.25) | 4/0 (0.125) | 0/1 (1) |
| J421 vs S0 | 4/1 (0.375) | 4/0 (0.125) | 4/1 (0.375) |
| J421 vs L421 | 2/1 (1) | 4/0 (0.125) | 0/1 (1) |
| J421 vs L422 | 1/2 (1) | 7/0 (0.015625) | 0/0 (1) |
| J422 vs Frozen | 5/0 (0.0625) | 6/1 (0.125) | 0/0 (1) |
| J422 vs D | 0/4 (0.125) | 4/0 (0.125) | 1/0 (1) |
| J422 vs S0 | 4/2 (0.6875) | 4/0 (0.125) | 5/0 (0.0625) |
| J422 vs L421 | 1/2 (1) | 4/0 (0.125) | 0/0 (1) |
| J422 vs L422 | 1/3 (0.625) | 7/0 (0.015625) | 1/0 (1) |

The A1 grouped test uses property. The graph failure table uses normal order. No Qwen pass flag changed when we reversed the results. Caps overlap the exclusive outcome columns. Syntax includes extraction, runtime includes budget, schema includes grounding and state includes minefield violations.

| Arm | Panel | Caps | Syntax | Runtime | Schema | State | Wrong | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | PTC | 4 | 14 | 14 | 99 | 28 | 17 | 0 |
| Frozen | Graph | 0 | 0 | 0 | 9 | 0 | 8 | 63 |
| D | PTC | 0 | 9 | 38 | 19 | 4 | 10 | 92 |
| D | Graph | 0 | 3 | 27 | 0 | 0 | 0 | 50 |
| S0 | PTC | 0 | 6 | 57 | 25 | 14 | 22 | 48 |
| S0 | Graph | 0 | 1 | 5 | 3 | 0 | 6 | 65 |
| S0L | PTC | 0 | 5 | 19 | 69 | 24 | 37 | 18 |
| S0L | Graph | 5 | 1 | 6 | 1 | 0 | 24 | 48 |
| L421 | PTC | 0 | 4 | 38 | 80 | 8 | 11 | 31 |
| L421 | Graph | 0 | 21 | 5 | 0 | 0 | 0 | 54 |
| L422 | PTC | 0 | 9 | 30 | 32 | 4 | 11 | 86 |
| L422 | Graph | 0 | 6 | 31 | 7 | 0 | 5 | 31 |
| J421 | PTC | 0 | 10 | 22 | 40 | 8 | 6 | 86 |
| J421 | Graph | 0 | 2 | 2 | 1 | 0 | 1 | 74 |
| J422 | PTC | 0 | 10 | 39 | 28 | 4 | 9 | 82 |
| J422 | Graph | 0 | 0 | 2 | 0 | 0 | 0 | 78 |

**Paired changes in text NLL** versus the named endpoint, each under the indicated boundary.

| Contrast | Δ bare [95%] | Δ EOT [95%] |
| --- | ---: | ---: |
| J421 vs Frozen | +0.02138 [+0.01695, +0.02627] | +0.10690 [+0.06670, +0.14771] |
| J421 vs D | +0.01669 [+0.01303, +0.02104] | +0.11023 [+0.07202, +0.14857] |
| J421 vs S0 | -0.01699 [-0.03381, -0.00678] | -0.07327 [-0.14678, +0.00429] |
| J421 vs L421 | +0.01081 [+0.00764, +0.01440] | +0.15571 [+0.11139, +0.20139] |
| J421 vs L422 | +0.01560 [+0.01230, +0.01979] | +0.17198 [+0.13317, +0.21323] |
| J422 vs Frozen | +0.01757 [+0.01295, +0.02239] | -0.16494 [-0.22551, -0.10565] |
| J422 vs D | +0.01288 [+0.00901, +0.01689] | -0.16161 [-0.21891, -0.10512] |
| J422 vs S0 | -0.02079 [-0.03732, -0.01032] | -0.34512 [-0.42500, -0.27000] |
| J422 vs L421 | +0.00700 [+0.00419, +0.00997] | -0.11613 [-0.16582, -0.06842] |
| J422 vs L422 | +0.01180 [+0.00820, +0.01568] | -0.09986 [-0.14032, -0.06067] |

</details>

## 2. Bare Qwen text curve for Figure 2

We followed the contiguous and reset comparison in [B3](RAZER-UPDATE-05.md) and [B5.2](RAZER-UPDATE-06.md) with **no synthetic EOT** for training or evaluation. The text rates are 1e-5 for S0 and 3e-4 for D, including those same two rates within Joint. These came from B5.4a. They were fixed before this long-window test.

All 18 fits saw identical ordered targets. A contiguous step predicts 512 adjacent tokens. A reset step averages eight 64-target gradients before clipping and updating once. Chunks share the boundary input needed for the next label. Each step's input and label concatenations were checked. Both conditions use 125 updates and evaluate with full context on the same 32 previously inspected documents. The S0 weights were identical across seeds within each condition.

### Absolute NLL

| Training | 5–64 | 65–128 | 129–256 | 257–512 |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 2.90727 | 2.60206 | 2.50256 | 2.52432 |
| long S0 | 2.85280 | 2.56341 | 2.48790 | 2.50821 |
| long D | 2.85635 | 2.56153 | 2.48800 | 2.50527 |
| long Joint | 2.85311 | 2.56054 | 2.48778 | 2.50475 |
| reset S0 | 2.84462 | 2.56144 | 2.48672 | 2.51163 |
| reset D | 2.85069 | 2.55960 | 2.48678 | 2.50926 |
| reset Joint | 2.84445 | 2.55885 | 2.48613 | 2.50909 |

**Contiguous, left minus right.** Use these paired contrasts directly for Figure 2, including both middle bands.

| Contrast | 5–64 | 65–128 | 129–256 | 257–512 |
| --- | ---: | ---: | ---: | ---: |
| Joint − D | -0.00324 [-0.01272, +0.00602] | -0.00099 [-0.00447, +0.00253] | -0.00022 [-0.00252, +0.00213] | -0.00052 [-0.00179, +0.00071] |
| Joint − S0 | +0.00031 [-0.00536, +0.00628] | -0.00287 [-0.00719, +0.00146] | -0.00013 [-0.00263, +0.00229] | -0.00347 [-0.00587, -0.00113] |
| S0 − D | -0.00355 [-0.01709, +0.00866] | +0.00188 [-0.00370, +0.00755] | -0.00010 [-0.00320, +0.00298] | +0.00294 [+0.00050, +0.00535] |
| S0 − Frozen | -0.05447 [-0.07063, -0.03809] | -0.03865 [-0.04974, -0.02771] | -0.01466 [-0.01980, -0.00973] | -0.01611 [-0.02150, -0.01111] |
| D − Frozen | -0.05092 [-0.06369, -0.03782] | -0.04053 [-0.05211, -0.02925] | -0.01456 [-0.02063, -0.00876] | -0.01905 [-0.02537, -0.01303] |
| Joint − Frozen | -0.05416 [-0.07009, -0.03780] | -0.04152 [-0.05328, -0.03002] | -0.01479 [-0.02098, -0.00861] | -0.01957 [-0.02588, -0.01363] |

**Reset, left minus right.**

| Contrast | 5–64 | 65–128 | 129–256 | 257–512 |
| --- | ---: | ---: | ---: | ---: |
| Joint − D | -0.00624 [-0.01415, +0.00115] | -0.00075 [-0.00426, +0.00274] | -0.00065 [-0.00266, +0.00134] | -0.00017 [-0.00158, +0.00129] |
| Joint − S0 | -0.00017 [-0.00527, +0.00539] | -0.00259 [-0.00618, +0.00084] | -0.00059 [-0.00315, +0.00179] | -0.00254 [-0.00504, +0.00004] |
| S0 − D | -0.00607 [-0.01750, +0.00406] | +0.00185 [-0.00338, +0.00720] | -0.00006 [-0.00352, +0.00342] | +0.00237 [-0.00059, +0.00517] |
| S0 − Frozen | -0.06265 [-0.08080, -0.04423] | -0.04062 [-0.05162, -0.02997] | -0.01584 [-0.02073, -0.01116] | -0.01269 [-0.01800, -0.00764] |
| D − Frozen | -0.05658 [-0.07306, -0.04018] | -0.04247 [-0.05398, -0.03112] | -0.01578 [-0.02186, -0.00995] | -0.01506 [-0.02153, -0.00885] |
| Joint − Frozen | -0.06282 [-0.08102, -0.04440] | -0.04321 [-0.05521, -0.03131] | -0.01644 [-0.02227, -0.01084] | -0.01523 [-0.02159, -0.00925] |

**Contiguous minus reset.** First three rows give within-arm changes. The final three are differences of differences with the same document resampled for all four terms.

| Contrast | 5–64 | 65–128 | 129–256 | 257–512 |
| --- | ---: | ---: | ---: | ---: |
| S0 | +0.00818 [-0.000003, +0.01694] | +0.00197 [-0.00414, +0.00808] | +0.00119 [-0.00168, +0.00409] | -0.00342 [-0.00562, -0.00135] |
| D | +0.00566 [-0.00232, +0.01345] | +0.00194 [-0.00381, +0.00736] | +0.00122 [-0.00281, +0.00524] | -0.00399 [-0.00658, -0.00142] |
| Joint | +0.00866 [+0.00045, +0.01704] | +0.00170 [-0.00376, +0.00716] | +0.00165 [-0.00191, +0.00526] | -0.00435 [-0.00687, -0.00182] |
| Joint − D | +0.00300 [-0.00354, +0.00918] | -0.00024 [-0.00310, +0.00261] | +0.00043 [-0.00184, +0.00263] | -0.00036 [-0.00196, +0.00128] |
| Joint − S0 | +0.00048 [-0.00349, +0.00433] | -0.00027 [-0.00443, +0.00356] | +0.00046 [-0.00206, +0.00281] | -0.00093 [-0.00268, +0.00096] |
| S0 − D | +0.00252 [-0.00517, +0.00960] | +0.00003 [-0.00513, +0.00561] | -0.00003 [-0.00337, +0.00340] | +0.00057 [-0.00152, +0.00266] |

All three arms benefit late from longer training context. The early band goes the other way for Joint. At 257–512 the contiguous Joint fit improves on S0 by 0.00347 nats, but its advantage over D is only 0.00052 with an interval spanning zero. No Joint versus D interval excludes zero in either training condition. The late interaction is −0.00036 [−0.00196, +0.00128]. A claim that Joint uniquely benefits from long training is unsupported here.

<details>
<summary>Absolute intervals and seed-level NLLs</summary>

| Condition | 5–64 | 65–128 | 129–256 | 257–512 |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 2.90727 [2.75499, 3.06418] | 2.60206 [2.37498, 2.82559] | 2.50256 [2.31813, 2.69153] | 2.52432 [2.34914, 2.69780] |
| long S0 | 2.85280 [2.69685, 3.01331] | 2.56341 [2.33703, 2.78614] | 2.48790 [2.30350, 2.67661] | 2.50821 [2.33342, 2.68180] |
| long D | 2.85635 [2.70483, 3.01225] | 2.56153 [2.33646, 2.78238] | 2.48800 [2.30420, 2.67642] | 2.50527 [2.33194, 2.67791] |
| long Joint | 2.85311 [2.69890, 3.01207] | 2.56054 [2.33530, 2.78166] | 2.48778 [2.30465, 2.67581] | 2.50475 [2.33120, 2.67776] |
| reset S0 | 2.84462 [2.68883, 3.00671] | 2.56144 [2.33360, 2.78470] | 2.48672 [2.30342, 2.67522] | 2.51163 [2.33704, 2.68499] |
| reset D | 2.85069 [2.69934, 3.00857] | 2.55960 [2.33355, 2.78128] | 2.48678 [2.30407, 2.67415] | 2.50926 [2.33573, 2.68160] |
| reset Joint | 2.84445 [2.69039, 3.00469] | 2.55885 [2.33222, 2.78077] | 2.48613 [2.30338, 2.67365] | 2.50909 [2.33550, 2.68161] |

| Condition | Seed | 5–64 | 65–128 | 129–256 | 257–512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| long S0 | 421 | 2.85280 | 2.56341 | 2.48790 | 2.50821 |
| long S0 | 422 | 2.85280 | 2.56341 | 2.48790 | 2.50821 |
| long S0 | 423 | 2.85280 | 2.56341 | 2.48790 | 2.50821 |
| long D | 421 | 2.85621 | 2.56057 | 2.48871 | 2.50580 |
| long D | 422 | 2.85710 | 2.56220 | 2.48728 | 2.50475 |
| long D | 423 | 2.85574 | 2.56183 | 2.48802 | 2.50526 |
| long Joint | 421 | 2.85393 | 2.55952 | 2.48781 | 2.50509 |
| long Joint | 422 | 2.85238 | 2.56023 | 2.48725 | 2.50438 |
| long Joint | 423 | 2.85302 | 2.56188 | 2.48827 | 2.50477 |
| reset S0 | 421 | 2.84462 | 2.56144 | 2.48672 | 2.51163 |
| reset S0 | 422 | 2.84462 | 2.56144 | 2.48672 | 2.51163 |
| reset S0 | 423 | 2.84462 | 2.56144 | 2.48672 | 2.51163 |
| reset D | 421 | 2.84982 | 2.55900 | 2.48743 | 2.50902 |
| reset D | 422 | 2.85154 | 2.56065 | 2.48574 | 2.50910 |
| reset D | 423 | 2.85072 | 2.55913 | 2.48716 | 2.50966 |
| reset Joint | 421 | 2.84469 | 2.55870 | 2.48652 | 2.50962 |
| reset Joint | 422 | 2.84433 | 2.55994 | 2.48561 | 2.50881 |
| reset Joint | 423 | 2.84433 | 2.55790 | 2.48625 | 2.50884 |

</details>

## 3a. Extending the Dory B1 rate grid

Standalone D uses static rank-8 FFN and attention updates. We used the archived B1 trainer and fused GDP path on `curve-v1`, batch one, BOS, 1,000 cosine steps, 64 predictions per step. The two reference rows reuse six verified checkpoints. Seed columns give 5–64. The last two columns are three-seed means on 128 windows.

| Arm | 421 | 422 | 423 | 5–64 | 33–64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| D 1e-3 | 2.95830 | 2.95815 | 2.95978 | 2.95874 | 2.70916 |
| Joint 3e-4 | 2.95212 | 2.95205 | 2.95331 | 2.95249 | 2.70427 |
| D 3e-3 | 3.05696 | 3.05481 | 3.06210 | 3.05796 | 2.81173 |

| Contrast | 5–64 [95%] | 33–64 [95%] |
| --- | ---: | ---: |
| Joint 3e-4 − D 1e-3 | -0.00625 [-0.01253, +0.00016] | -0.00489 [-0.01277, +0.00329] |
| D 3e-3 − D 1e-3 | +0.09921 [+0.08762, +0.11114] | +0.10257 [+0.08491, +0.12074] |
| D 3e-3 − Joint 3e-4 | +0.10546 [+0.09302, +0.11803] | +0.10746 [+0.08856, +0.12680] |

Every seed worsened at 3e-3. The stopping rule compared the unrounded 5–64 means (3.05795595 versus 2.95874373 to eight decimals). We therefore **skipped 1e-2**. This brackets the high side of the earlier screen. Lower-rate selection originally used a 16k sweep. This check cannot locate the continuous optimum or resolve whether separate rates would help Dory Joint.

## 3b. Dory D-422 at the original B4 rate

D-422 uses the same static rank-8 FFN and attention adapters as D-421 (11,796,480 trainable parameters). The seed changes only LoRA initialization. We verified the full trainer configuration apart from the seed, 703 updates, 64,000 supervised tokens and the final zero rate. This fit uses **1e-4**, independent of the B1 grid. Program validation averages the 7,068 active targets on the same 78 examples. The separate text check uses K4, BOS and all 512 positions of 32 `paper-b-v1` validation documents for Frozen, D-422 and the four saved adapters.

| Dory | Masked NLL | Text 1–512 | Δ vs Frozen [95%] |
| --- | ---: | ---: | ---: |
| Frozen | — | 2.74575 | — |
| S0 | 0.00094390 | 3.08963 | +0.34388 [+0.30829, +0.38014] |
| D421 | 0.00142783 | 2.82955 | +0.08379 [+0.06940, +0.10022] |
| J421 | 0.00067999 | 3.01502 | +0.26926 [+0.23848, +0.30084] |
| J422 | 0.00160046 | 3.03589 | +0.29013 [+0.25232, +0.32969] |
| D422 | 0.00332288 | 2.83124 | +0.08549 [+0.06974, +0.10395] |

**D422 passed 84/84 A1 programs with zero caps, 58/172 PTC and 47/80 LOGIC-V2.** See section 0 for all paired results. Relative to D421, D422 gained four PTC passes and lost 28 (p = 0.0000193012, template 1/3, p = 0.625). The net drop of 24 consists of 5 fewer held-out passes, 7 fewer PopQA-tail passes and 12 fewer counterfactual world passes. Both seeds scored zero on autonomous USGS, despite D422's perfect supplied-record control. The two D seeds have similar text drift. Both are substantially below the drift of the S0 and Joint PTC fits, so the pointer and text retention measures should be shown separately.

### Diagnosing the join failures

| Arm | Joins | Parse errors | Programs | Sites | Faults N | Faults R | Grounded N | Grounded R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 31 | 0 | 7 | 7 | 4 | 4 | 40 | 40 |
| D421 | 5 | 0 | 35 | 35 | 35 | 35 | 40 | 40 |
| J421 | 39 | 0 | 0 | 0 | 0 | 0 | 40 | 40 |
| J422 | 36 | 0 | 4 | 4 | 4 | 4 | 40 | 40 |
| D422 | 7 | 0 | 33 | 33 | 29 | 29 | 40 | 40 |

D422 generated one `.equals()` call site in each of 33 join programs. In each order 29 programs failed there, and four failed first on the undefined identifier `sorted`. All seven programs without that call passed. D421 failed at the call on all 35 joins that contained it. Both seeds retrieved evidence on all 40. The scorer assigns the four `sorted` failures to the schema/grounding bucket. This separates the evidence retrieval result from the subsequent execution error.

N and R mean normal and reversed result order. The Programs column counts join programs with a parsed `.equals()` call. The Sites column counts syntactic call sites across the 40 programs, excluding comments and strings. The Faults columns count the unavailable-function VM error at a matching source line and column in each execution. Grounded reports evidence retrieval from the scorer. The same program runs in both orders, so the two fault columns must not be added to count programs.

<details>
<summary>Dory failure buckets by panel and execution order</summary>

Caps overlap the outcome buckets. All five D422 PTC caps count among its 65 runtime or budget failures.

| Arm | Panel | Caps | Syntax | Runtime | Schema | State | Wrong | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | PTC | 0 | 8 | 49 | 48 | 16 | 3 | 48 |
| S0 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 | Join normal | 0 | 0 | 7 | 0 | 0 | 2 | 31 |
| S0 | Join reversed | 0 | 0 | 7 | 0 | 0 | 2 | 31 |
| D421 | PTC | 2 | 12 | 38 | 27 | 8 | 5 | 82 |
| D421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D421 | Join normal | 0 | 0 | 35 | 0 | 0 | 0 | 5 |
| D421 | Join reversed | 0 | 0 | 35 | 0 | 0 | 0 | 5 |
| J421 | PTC | 3 | 5 | 44 | 28 | 8 | 2 | 85 |
| J421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J421 | Join normal | 0 | 0 | 0 | 0 | 0 | 1 | 39 |
| J421 | Join reversed | 0 | 0 | 0 | 0 | 0 | 1 | 39 |
| J422 | PTC | 3 | 10 | 49 | 19 | 6 | 5 | 83 |
| J422 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J422 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J422 | Join normal | 0 | 0 | 4 | 0 | 0 | 0 | 36 |
| J422 | Join reversed | 0 | 0 | 4 | 0 | 0 | 0 | 36 |
| D422 | PTC | 5 | 8 | 65 | 29 | 8 | 4 | 58 |
| D422 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D422 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D422 | Join normal | 0 | 0 | 29 | 4 | 0 | 0 | 7 |
| D422 | Join reversed | 0 | 0 | 29 | 4 | 0 | 0 | 7 |

</details>

### K4 pointer retention

The published B4 “/100” combines **50 three-hop and 50 four-hop** questions. The mixed rows preserve it, with each fit paired against the original Frozen K4. For a literal 100 four-hop questions, we retained the original 50 and generated a distinct 50 using the same demonstrations and balanced design with fixed seed 202612073. We pinned the supplemental tokens in the code before scoring. “Augmented” combines the two four-hop halves, with no duplicate prompt or solution chain. The two /100 panels overlap and must be kept separate.

| Panel | n | F forced | Fit | W/L (p) | F gen | Fit | W/L (p) | F margin | Fit | Δ [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 mixed | 100 | 64 | 76 | 12/0 (0.000488281) | 66 | 76 | 10/0 (0.00195312) | 1.8825 | 2.6737 | +0.7913 [+0.6450, +0.9350] |
| D421 mixed | 100 | 64 | 69 | 7/2 (0.179688) | 66 | 67 | 5/4 (1) | 1.8825 | 4.0975 | +2.2150 [+1.5838, +2.8525] |
| J421 mixed | 100 | 64 | 72 | 8/0 (0.0078125) | 66 | 71 | 6/1 (0.125) | 1.8825 | 3.3987 | +1.5163 [+1.0888, +1.9500] |
| J422 mixed | 100 | 64 | 71 | 8/1 (0.0390625) | 66 | 70 | 7/3 (0.34375) | 1.8825 | 2.8462 | +0.9638 [+0.6175, +1.3100] |
| D422 mixed | 100 | 64 | 70 | 7/1 (0.0703125) | 66 | 70 | 6/2 (0.289062) | 1.8825 | 3.7012 | +1.8188 [+1.1900, +2.4613] |
| D422 original | 50 | 16 | 21 | 6/1 (0.125) | 18 | 21 | 5/2 (0.453125) | -0.3650 | -0.7800 | -0.4150 [-1.1200, +0.2725] |
| D422 extra | 50 | 20 | 22 | 5/3 (0.726562) | 21 | 23 | 5/3 (0.726562) | 0.0025 | -0.1375 | -0.1400 [-0.7575, +0.4875] |
| D422 augmented | 100 | 36 | 43 | 11/4 (0.118469) | 39 | 44 | 10/5 (0.301758) | -0.1813 | -0.4588 | -0.2775 [-0.7537, +0.1913] |

F is Frozen K4. Forced uses the best of five choices. Generated scores the parsed answer. Margins are gold minus strongest other logit. W/L and margin differences favor the fit when positive. The intervals resample questions and the exact tests compare pass flags against Frozen.

D422 scores 70 forced and 70 generated on the original mixed panel. The positive mixed margin change hides a negative four-hop point estimate. On the augmented four-hop panel D422 gains seven forced and five generated answers net, with a margin interval that includes zero.

## Cost, provenance and reproduction

All CUDA work ran serially on one NVIDIA GeForce RTX 4090 **Laptop** GPU, 16,376 MiB, Windows WDDM driver 621.47, Python 3.11.8, PyTorch 2.14.1+cu130, CUDA 13.0, NumPy 2.4.6, tokenizers 0.21.4 and Node 26.15.1. Each CUDA row sums fresh-process wall times, including loading, final validation and checkpoint I/O where applicable. Device memory is the maximum sampled by `nvidia-smi` at 500 ms. CPU replay and validation are separate where indicated.

| Job | Processes | Seconds | Minutes | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Qwen J421 PTC training | 1 | 1070.0 | 17.8 | 13470 |
| J421 both text checks | 2 | 60.7 | 1.0 | 10370 |
| J421 programs and replay | 1 | 328.6 | 5.5 | 11184 |
| Qwen J422 PTC training | 1 | 1072.9 | 17.9 | 13470 |
| J422 both text checks | 2 | 60.7 | 1.0 | 10370 |
| J422 programs and replay | 1 | 304.2 | 5.1 | 11184 |
| Uniform CPU spacing audit | 1 | 305.9 | 5.1 | — |
| Qwen long S0 | 3 | 516.8 | 8.6 | 10606 |
| Qwen long D | 3 | 545.5 | 9.1 | 10706 |
| Qwen long Joint | 3 | 566.7 | 9.4 | 10746 |
| Qwen reset S0 | 3 | 878.8 | 14.6 | 10758 |
| Qwen reset D | 3 | 1023.3 | 17.1 | 10860 |
| Qwen reset Joint | 3 | 1067.9 | 17.8 | 10900 |
| Dory B1 D 3e-3 | 3 | 2103.1 | 35.1 | 8960 |
| Dory B4 D422 training | 1 | 1755.6 | 29.3 | 14348 |
| D422 decoding and text checks | 1 | 317.9 | 5.3 | 11446 |
| D422 CPU replay | 2 | 142.5 | 2.4 | — |
| D422 original pointers | 1 | 80.7 | 1.3 | 10084 |
| Supplement, Frozen and D422 | 1 | 90.5 | 1.5 | 9986 |

The 33 processes that used CUDA took 3.29 hours combined, including in-process grading. Spacing, D422 replay and the final CPU pairing audit added 7.5 minutes. These totals exclude orchestration, the initial archive audit, tests and writing. Peak sampled use was 14,348 MiB. The two D422 grading replays matched byte for byte after omitting wall time, and both Qwen endpoints passed the original replay checks. Independent recomputation reproduced the Qwen execution contrasts, all B3 document intervals and 18 checkpoint digests. Using the project environment plus the host pytest package with plugin autoload disabled, the full suite gave **392 passed, 6 skipped** in 136.34 s. The six skips are Mac Metal tests.

The `razer/paper-b-review` branch starts at `f014fe58941e91ed9a9f40983e79ec1e04def452`. The new evaluation code and tests are in `797ca91e305fc09c23bcfa1c9ae158701777a738`. We used the Figure 2 design from `764b46e`. Prior evidence and pins are in [Phase 2](RAZER-UPDATE-04.md) (`ec5136b`), [Dory controls](RAZER-UPDATE-05.md) (`c29c463`), [Qwen B5](RAZER-UPDATE-06.md) (`79421be`) and [B5.4](RAZER-UPDATE-07.md) (`4584afc`, trainer `9dafed1`). The archived trainer and panel files were left unchanged.

| Pin | Revision or SHA-256 |
| --- | --- |
| Dory 2.0 BF16 | `af684721c4ab7e71eb63fb60b70146f2faae8aa5` |
| Qwen/Qwen3.5-4B, BF16 text and original FP32 tensors | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Dory B1 trainer | `542e9f353bf452b2ca6181c346fde457d1a32d3c` |
| Dory curve manifest | `601dec52a1756a0304e2eba1f02a179469725ac4e972dc2eafb2cb83edec8c94` |
| Dory PTC manifest | `c13ecded56c6843e314a9f8c06bceac88e1463611d692c96d21acf26384b649d` |
| Qwen PTC manifest | `2dd89616630653659cf9bdda1d4382b4b8afebb5d664f35989354550652ad67e` |
| Qwen 512 manifest | `e97417d60fe7e1b3c3e1a3911d1ed33efd7b7450fde8a261e4b1344953f1863e` |
| Qwen evaluation seal | `4fbd5e80aeaf6846502c45147b81389af5864d3e7dbd966ee9d9dbaeb55bdcc3` |
| Qwen J421 | `c75f0d0d0dd0fe7906cc7cbba3e6d08497acce31897c4c6c09fe5ec6d857d883` |
| Qwen J422 | `4d04aba4ae12215aefee8b960edb91e80d35a465b361eda54a46525d91831fc4` |
| Dory D422 | `48d12c0bffddb343347bf3a5cb21f66e694e0b13f6d64cb68691578eaa97040f` |

<details>
<summary>Commands and local inputs</summary>

These commands assume the verified local packs, environments and archived runs from Updates 03–07, with the pinned Node on PATH. The archived Dory PTC and graph trials are in `runs/ptc04/panels` and `runs/b05/confirm` respectively. Qwen reuses `runs/b06/eval` and `runs/b07/eval-1e-5` and `eval-3e-6`. Use a fresh output tree with those archives in place. No weights, data, journals or per-item decisions accompany this report.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='37'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
python -B -m looplab.review_dory_pairs
$env:CUDA_VISIBLE_DEVICES='0'
$root='runs/b08'
$ep="$root/eval-1e-5"
New-Item -ItemType Directory -Path $ep
Copy-Item -LiteralPath 'runs/b06/eval/freeze.json','runs/b06/eval/references.json' -Destination $ep
function Invoke-QwenPtcModule {
  python -B -c "import sys,runpy,torch; torch.cuda.set_per_process_memory_fraction(0.84,0); sys.argv=sys.argv[1:]; runpy.run_module(sys.argv[0],run_name='__main__',alter_sys=True)" @args
  if ($LASTEXITCODE) { throw 'Qwen module failed' }
}
foreach ($s in 421,422) {
  $dir="$root/fits/ptc-s0-D-1e-5-$s-64000"
  $tag="s0-D-$s-1e-5"
  Invoke-QwenPtcModule looplab.qwen_train --task ptc --arm s0-D --seed $s --budget 64000 --out $dir --lr-s0 1e-5 --lr-d 1e-4
  Invoke-QwenPtcModule looplab.qwen_boundary --out "$root/$tag-bare.json" --fit $tag $dir
  Invoke-QwenPtcModule looplab.qwen_score --out "$root/$tag-eot.json" --no-timing --fit $tag $dir
  Invoke-QwenPtcModule looplab.qwen_eval run --out $ep --name "s0-D-$s" --updates "$dir/last.pt"
}
$env:CUDA_VISIBLE_DEVICES=''
python -B -m looplab.review_qwen
$env:CUDA_VISIBLE_DEVICES='0'
foreach ($mode in 'long','reset') {
  foreach ($arm in 's0','D','s0-D') {
    foreach ($s in 421,422,423) {
      python -B -m looplab.review_context $mode $arm $s --out "$root/fits/$mode-$arm-$s"
    }
  }
}
python -B -m looplab.review_nll context
```

The memory fraction limits the CUDA allocator during Qwen PTC. The new fits matched each low-rate counterpart's first loss and gradient norm, with the state rate the only training configuration change. Training uses 694 masked updates on Qwen. Both backbones use cosine decay to zero with global norm clipping at 1. We verified the archived B5.4 parity gate's source hashes and checked both Frozen text vectors against the originals. `review_context` calls the unchanged trainer with bare inputs for both matched lengths. Its pinned S0 and D overrides are the actual group rates.

For B1, `runs/s03/src` contains the verified `looplab` from `542e9f3` as in Update 05. The bracket reader uses the prior `runs/b05/b1.json` and a new rate-to-folder index in seed order.

```powershell
foreach ($s in 421,422,423) {
  python -B -c "import sys,runpy; sys.path.insert(0,'runs/s03/src'); runpy.run_module('looplab.train_gdp',run_name='__main__',alter_sys=True)" --data data/curve-v1 --seed $s --batch 1 --steps 1000 --eval-every 250 --lr 3e-3 --checkpoint --bos --schedule cosine --mode static --balance-mode none --attention-rank 8 --rank 8 --out "$root/fits/D-3e-3-$s-1000"
}
python -B -c "import json,pathlib; p=pathlib.Path('runs/b08'); (p/'bracket.json').write_text(json.dumps({'3e-3':[dict(folder=f'runs/b08/fits/D-3e-3-{s}-1000') for s in (421,422,423)]}))"
python -B -m looplab.review_nll bracket

$arm='D-64000-422'
python -B -m looplab.ptc_train --arm D --seed 422 --budget 64000 --bos --schedule cosine --out "$root/fits/$arm"
python -B -m looplab.review_d422 run --reference-fits runs/ptc04/fits
$env:CUDA_VISIBLE_DEVICES=''
python -B -m looplab.review_d422 grade 1
python -B -m looplab.review_d422 grade 2
python -B -m looplab.review_dory_pairs --new-ptc "$root/panels/$arm/baseline/trials.jsonl" --new-logic "$root/confirm/$arm/logic/trials.jsonl" --out "$root/dory_audit_422.json"
$env:CUDA_VISIBLE_DEVICES='0'
python -B -m looplab.pointers --backend cuda --fused --passes 4 --batch 5 --out "$root/gate/$arm" --updates "$root/fits/$arm/last.pt" --frozen runs/ptc04/gate/frozen
python -B -m looplab.review_pointers
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -B -c "import sys;sys.path.append(sys.base_prefix+'/Lib/site-packages');import pytest;sys.exit(pytest.main(['-q','tests']))"
```

Dory evaluation selects only greedy K4 zero-shot PTC (caps 256 Store, 384 lookup, 512 workflow), supplied programs (256) and LOGIC-V2 programs (192). The same programs face both result orders. Pointers use full-prefix choice scoring and up to four generated tokens. No K1 run, Dory rate resweep, HATEOAS/A3 benchmark or million-target fit was included.

</details>
