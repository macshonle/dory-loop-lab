# Aim 2 · Pilot 1 · B3 · Joint KL on Dory 2.0 4B K4

**Both joint fits retained text and lost joins relative to the corresponding B1 state-only fit.** OD_KL reached just **2/40** strict joins compared with **37/40** for O alone. J_KL reached **9/40** compared with **18/40** for S0 alone. Both passed all 40 reach items and all 84 A1 items. Both solved **0/40 Held**. Neither reproduced the combination of 39 joins and 85 PTC passes seen in Stage A J421, whose BOS drift was +0.26926 nats.

| K4 arm | Strict /40 | PTC /172 | Held /40 | Store /84 | Switch /20 | Δ bare 512 | Δ BOS 512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 8 | 2 | 0 | 2 | 1 | 0 | 0 |
| O KL 3e-6 | 37 | 54 | 4 | 41 | 15 | −0.00426 | −0.00458 |
| **OD_KL** | **2** | **60** | **0** | **48** | **17** | **−0.00588** | **−0.00607** |
| S0 KL 1e-4 | 18 | 68 | 1 | 57 | 18 | +0.00643 | +0.00818 |
| **J_KL** | **9** | **48** | **0** | **34** | **11** | **−0.00102** | **−0.00127** |

**Lower validation KL did not predict better execution.** OD_KL left 3.17% of Frozen's context KL and J_KL left 3.34%. Both were closer to the teacher than their independently trained state counterparts. Validation top-1 differed by less than 0.1 percentage point across those four models. Their strict join scores spanned 2 to 37. Near-perfect masked gold-token accuracy for the Stage A hard-label controls also coexisted with radically different execution results.

**The dominant errors differed.** Neither joint fit produced a `.equals()` fault, compared with 40/40 for Stage A OD421. In each order OD_KL supplied 31 invalid array arguments and gave seven wrong owner answers. J_KL supplied two invalid arrays and gave 28 wrong owner answers. J_KL succeeded on ten joins in each order, with only nine successes common to both.

## What did the two components learn?

**Removing D from J_KL raised strict joins from 9/40 to 33/40.** D alone passed eight. Activating D alongside S0 lost 25 joins and gained one (item p = 8.05e−7, hop p = 0.125). Only three of the 25 joins unique to S0 survived. This isolated S0 also beat the independently fitted B1 S0 on joins (17 wins, two losses), with almost no mean BOS drift (−0.00003). That benefit came at a cost of 37 fewer PTC passes. It is an inference-only diagnostic from the selected parent.

**OD_KL showed a different failure.** Even with D disabled, its O component solved only eight joins, losing 29 and gaining none against B1 O. D alone solved seven. The full model retained one of the four joins solved by both halves and gained none of the 29 missed by both. Disabling D therefore accounts for only part of the difference from B1 O.

**The components complemented each other on some PTC items.** OD_KL reached 60 passes versus 41 with O and 37 with D alone. It added 13 passes where neither half succeeded, including 11 Store cases, and kept all 24 shared successes. J_KL reached 48 versus 31 with S0 and 37 with D. It added 19 new passes including 16 Store cases but lost eight of the 27 shared successes. Neither arm gained a new Held pass. The D halves alone matched the teacher more closely than the state halves on masked validation KL. The two joint fits further lowered KL. The item overlaps show why that ordering alone cannot identify which component supplies a given skill.

## What changed on paired items?

* **OD_KL against O KL** lost 35 joins and gained none. Exact McNemar p = 5.82e−11, with losses in all four hop groups (sign p = 0.125). On PTC it gained 12 and lost six (p = 0.238, template p = 1). Its net increase came with seven additional Store passes and the loss of all four Held passes.
* **J_KL against S0 KL** gained five joins and lost 14 (p = 0.0636, hop p = 0.25). Its eight PTC gains and 28 losses give p = 0.00119. Across templates two groups improved and two worsened (p = 1). Store fell from 57 to 34 and Switch from 18 to 11.
* **Joint versus sequential training** produced no clear win over B2. O → D and its post-hoc D + S0 KL stack both passed five joins, with 65 and 52 PTC respectively. Against the stack, OD_KL gained one join and lost four (p = 0.375), while J_KL gained six and lost two (p = 0.289). The PTC item p-values were 0.256 and 0.659. The two joint fits also traded off directly. OD_KL had seven fewer joins and 12 more PTC passes than J_KL (item p = 0.0156 and 0.0357, grouped p = 0.25 and 1).

The comparisons are exploratory and conditional on **one seed**. Items share templates, and four join hop groups give a minimum two-sided sign p of 0.125. Interpret the item and group results together. These data favor keeping the B1 O adapter for joins and B1 S0 for Store among the retention-passing fits tested here.

[Training](#training-and-selection) · [Calibration](#masked-validation-and-calibration) · [Execution](#execution-and-ablations) · [Short retention](#text-retention-at-512-labels) · [Failures](#join-failure-modes) · [Paired tests](#paired-tests) · [Long retention](#retention-through-2048-labels) · [Runtime](#runtime-and-verification)

## Training and selection

We started from `445b32bb26a83ae65feae6350d3671471c7cd9f8` and used the frozen BF16 Dory 2.0 4B revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5` at four passes. Each arm trained 13,959,168 FP32 parameters. The state surface contributes 2,162,688 values at 11 GDP sites. O adds a readout offset on every visit without changing the carried GDP state directly. S0 initializes the recurrent slots. The other state surface is absent in each fit. D contributes 11,796,480 parameters as rank-eight, visit-specific attention and feed-forward adapters. Both state surfaces start at zero in their respective fits. D uses seeded input factors A and zero output factors B, so its initial update is exactly zero.

The [B1](AIM2-STAGE-B1-CTX-TO-STATE.md) context cache matched SHA-256 `5b61ab69fe4812ec98081da1c5e5a94f754ad89d3ea55edd28a06e09721cc71f` and 36,674,845 bytes. It preserves the teacher's raw top-64 logits and one residual log-sum-exp for all other tokens. [Forward KL](../looplab/ctx_loss.py) at temperature one uses that same partition for the student, with the original B4 assistant mask. The teacher's 327-token system prefix includes the 105-token Willow insertion. The students have **zero added owner-example tokens**. Each fit used seed 421 and one pass over 703 rows with 64,000 supervised targets, batch one. The optimizer took the mean loss over each row's supervised positions. Validation weights all 7,068 targets in 78 rows equally.

AdamW used separate state and D groups even at equal rates, β₁ 0.9, β₂ 0.95, ε 1e-8, weight decay 0.1 and one global gradient norm clip at 1.0. The multiplier at step *i* was `(1 + cos(π(i − 1)/702))/2`, starting at one and ending at zero. The traces match this rule for both groups on every step.

Before either full fit, the [CPU fixture and real CUDA tests](../tests/test_b3_fit.py) passed all three tests in 28.44 s. On the first 272-token B4 input, both real adapters matched Frozen bit for bit across all vocabulary logits at every position. The initial masked KL was 0.064011693 in both fits. All 11 state tensors and all 128 LoRA output factors had finite, nonzero gradient norms. The 128 input factors had zero gradients as expected with B zero. The minima below are pre-clip norms from the real fits.

| Joint fit | State peak | D peak | Initial norm | Min site norm | Min output norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| OD_KL | 3e-06 | 1e-04 | 11.4431 | 2.49391 | 0.00245531 |
| J_KL | 1e-04 | 1e-04 | 1.6333 | 0.0524226 | 0.00245531 |

### Prespecified rate decisions

The gate requires mean bare and BOS 512-label drift each ≤ +0.05 nats and A1 ≥ 75/84. A failure triggers the lower-rate pair. A pass with masked KL above half of Frozen's 0.1439093345 triggers the higher-rate pair. Otherwise the primary stands. At most one extension per family was allowed, with minimum validation KL among passing fits and the primary preferred on ties. The [selection function](../looplab/b3_stage.py) accepted only rates, masked validation KL, the two drifts, A1 and the derived gate. LOGIC-V2, PTC, calibration and the long screen played no role.

| State + D | Primary rates | If gate fails | If pass and KL > 50% | KL left | A1 | Decision |
| --- | --- | --- | --- | ---: | ---: | --- |
| O + D | 3e-6, 1e-4 | 3e-6, 3e-5 | 1e-5, 1e-4 | 3.17% | 84/84 | Keep primary |
| S0 + D | 1e-4, 1e-4 | 3e-5, 3e-5 | 1e-4, 3e-4 | 3.34% | 84/84 | Keep primary |

No extension ran. The two checkpoints below were also the sole sources of the four inference-only ablations. For each parent we checked that the isolated 11 state tensors and 256 D factors partition the saved tensors exactly. We checked the same parent digest and active tensor fingerprints at generation, text scoring, validation and replay.

| Joint fit | SHA-256 of local checkpoint |
| --- | ---: |
| OD_KL | `e83fe5264a088d79e31427e2e079348b809bea9be885409f8a66017d8f095ce5` |
| J_KL | `84c969aa5c9855c206b70f14f42435a5e149e8e4c17446c8883f2f9cfe9efa48` |

### Evaluation protocol

The [Stage A](AIM2-PILOT-STATE-OFFSET.md) K4 prompts, greedy decoder, caps and execution graders were unchanged. Every new endpoint used the same 119,416 input tokens and generated 300 scripts once. The 136 PTC prompts yield 172 scored executions across worlds. Two CPU passes independently graded each journal, including both result orders for each graph script. The stored grades, flags and hashes agreed. We reused the verified dual grades and short text losses of archived controls, then measured all controls on the common B1 validation distribution. We added [B2](AIM2-STAGE-B2-STATE-TO-WEIGHT.md)'s direct Ctx → D fit as a same-teacher, same-D-rate reference for the isolated weight components.

The 32-document short screen uses 512 adjacent labels per document. The [long panel](AIM2-STAGE-B2B-HORIZON.md#which-documents-qualified) has SHA-256 `f7faf9e1314dd8242e0526a864f61714620915847599e7ba841ac25df555f733`. Eight of the original documents supplied 2,049 IDs. Five kept their original start and three shifted left just enough to fit. Checks found zero shared eight-token spans with B4 train or validation. We reused B2b's Frozen, O, S0 and O → D losses and verified all their estimates. We scored the four remaining controls and two joint fits on the identical panel. The four ablations used the short screen only.

Each long prefill used a fresh cache with no truncation or resets between bands. BOS adds ID 1 and drops the first logit, preserving all 2,048 scored labels. Cross-entropy uses FP32, and aggregation uses FP64. All 96 new short replays reproduced the original band means exactly. At the five unchanged starts, the largest absolute gap between a short mean and the first 512 labels of its long prefill was 0.023741 nats for Stage A J421 with BOS. The corresponding maxima across both boundaries for OD_KL and J_KL were 0.004710 and 0.003353. BF16 computation can vary with prefill shape. All long comparisons use the full prefills on both sides.

## Masked validation and calibration

All KL values use the same B1 context teacher and 7,068 validation targets. Top-1 and confidence are percentages against the gold tokens. ECE uses ten equal-width confidence bins and is in percentage points. The teacher row uses the archived B2 top-token measurements. Its residual bucket contributes to normalization and cannot be chosen as a token. Gold CE needs full logits.

| Arm | Masked KL | Frozen KL left | Gold CE | Top-1 % | Confidence % | ECE pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Context teacher | 0 | 0% | — | 86.460 | 91.953 | 5.493 |
| Frozen | 0.1439093 | 100.00% | 0.6850920 | 84.748 | 89.997 | 5.249 |
| O KL 3e-6 | 0.0076569 | 5.32% | 0.6164675 | 86.418 | 91.847 | 5.429 |
| S0 KL 1e-4 | 0.0061407 | 4.27% | 0.6164162 | 86.333 | 91.883 | 5.550 |
| O → D 1e-4 | 0.0080465 | 5.59% | 0.6139459 | 86.319 | 91.827 | 5.508 |
| D + S0 KL | 0.0296945 | 20.63% | 0.6379912 | 85.257 | 91.933 | 6.676 |
| Stage A J421 | 2.4202172 | 1681.77% | 0.0006800 | 99.986 | 99.987 | 0.008 |
| Stage A OD421 | 2.7551934 | 1914.53% | 0.0000363 | 100.000 | 99.996 | 0.004 |
| Ctx → D 1e-4 | 0.0048057 | 3.34% | 0.6162214 | 86.347 | 91.896 | 5.549 |
| OD_KL | 0.0045638 | 3.17% | 0.6158829 | 86.389 | 91.921 | 5.532 |
| O from OD_KL | 0.0473954 | 32.93% | 0.6262888 | 85.781 | 90.668 | 4.887 |
| D from OD_KL | 0.0104269 | 7.25% | 0.6202202 | 86.460 | 91.764 | 5.304 |
| J_KL | 0.0048114 | 3.34% | 0.6128660 | 86.347 | 91.861 | 5.514 |
| S0 from J_KL | 0.0384258 | 26.70% | 0.6153229 | 86.220 | 91.033 | 4.813 |
| D from J_KL | 0.0159816 | 11.11% | 0.6228632 | 86.446 | 91.336 | 4.890 |

## Execution and ablations

The ablations use **OD_KL** and **J_KL** with one component active at a time. The O and S0 standalone fits and Frozen come from B1. The O → D and Ctx → D students and post-hoc D + S0 KL stack come from B2. All results use the original K4 prompts and two CPU replays. LOGIC-V2 requires the same program to pass in both result orders. Strict joins additionally require a successful root owner call in both. Eval combines Held and Store. Switch counts pairs with both Store worlds correct. A1 supplies the record.

| Arm | Normal /80 | Reversed /80 | Both /80 | Reach /40 | Join /40 | Strict joins /40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 48 | 48 | 48 | 40 | 8 | 8 |
| O KL 3e-6 | 77 | 77 | 77 | 40 | 37 | 37 |
| S0 KL 1e-4 | 58 | 58 | 58 | 40 | 18 | 18 |
| O → D 1e-4 | 46 | 45 | 45 | 40 | 5 | 5 |
| D + S0 KL | 45 | 45 | 45 | 40 | 5 | 5 |
| Stage A J421 | 79 | 79 | 79 | 40 | 39 | 39 |
| Stage A OD421 | 40 | 40 | 40 | 40 | 0 | 0 |
| Ctx → D 1e-4 | 40 | 40 | 40 | 40 | 0 | 0 |
| OD_KL | 42 | 42 | 42 | 40 | 2 | 2 |
| O from OD_KL | 48 | 48 | 48 | 40 | 8 | 8 |
| D from OD_KL | 47 | 47 | 47 | 40 | 7 | 7 |
| J_KL | 50 | 50 | 49 | 40 | 9 | 9 |
| S0 from J_KL | 73 | 73 | 73 | 40 | 33 | 33 |
| D from J_KL | 48 | 48 | 48 | 40 | 8 | 8 |

| Arm | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 | A1 /84 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2 | 0 | 2 | 0 | 2 | 1 | 84 |
| O KL 3e-6 | 54 | 9 | 45 | 4 | 41 | 15 | 84 |
| S0 KL 1e-4 | 68 | 10 | 58 | 1 | 57 | 18 | 84 |
| O → D 1e-4 | 65 | 9 | 56 | 1 | 55 | 14 | 84 |
| D + S0 KL | 52 | 18 | 34 | 5 | 29 | 9 | 84 |
| Stage A J421 | 85 | 22 | 63 | 6 | 57 | 19 | 84 |
| Stage A OD421 | 75 | 23 | 52 | 1 | 51 | 17 | 84 |
| Ctx → D 1e-4 | 53 | 12 | 41 | 2 | 39 | 13 | 84 |
| OD_KL | 60 | 12 | 48 | 0 | 48 | 17 | 84 |
| O from OD_KL | 41 | 4 | 37 | 2 | 35 | 13 | 84 |
| D from OD_KL | 37 | 11 | 26 | 0 | 26 | 11 | 84 |
| J_KL | 48 | 14 | 34 | 0 | 34 | 11 | 84 |
| S0 from J_KL | 31 | 3 | 28 | 0 | 28 | 11 | 84 |
| D from J_KL | 37 | 11 | 26 | 1 | 25 | 9 | 84 |

### What requires both components?

Each cell gives joint passes / items in one disjoint group defined by the two ablations. State means O in OD_KL and S0 in J_KL. The final column counts new passes where both ablations failed. Losses in the first three columns show interference. A dash marks an empty group.

| Joint fit | Panel | Both halves pass | Only state passes | Only D passes | Neither passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| OD_KL | Strict joins | 1/4 | 0/4 | 1/3 | 0/29 |
| OD_KL | PTC | 24/24 | 12/17 | 11/13 | 13/118 |
| OD_KL | Held | — | 0/2 | — | 0/38 |
| OD_KL | Store | 21/21 | 11/14 | 5/5 | 11/44 |
| OD_KL | Switch | 9/9 | 4/4 | 2/2 | 2/5 |
| J_KL | Strict joins | 5/8 | 3/25 | — | 1/7 |
| J_KL | PTC | 19/27 | 2/4 | 8/10 | 19/131 |
| J_KL | Held | — | — | 0/1 | 0/39 |
| J_KL | Store | 16/24 | 2/4 | 0/1 | 16/55 |
| J_KL | Switch | 6/9 | 1/2 | — | 4/9 |

## Text retention at 512 labels

**Both primaries cleared the gate without a rate change.** OD_KL lowered BOS NLL by 0.00607 nats versus Frozen and by 0.00149 versus B1 O. Both paired intervals exclude zero. The J_KL point estimates were also below Frozen, with both intervals spanning zero. All four isolated components passed the same screen. Only the two hard-label Stage A controls failed it.

NLL is in nats per label. Δ subtracts Frozen. Brackets show percentile 95% intervals from 20,000 draws of 32 documents with replacement using NumPy `default_rng(421)`. Each draw uses the same document indices across arms and boundaries. The gate requires both mean changes ≤ +0.05 and A1 ≥ 75/84.

| Arm | Bare NLL [95%] | Δ bare [95%] | BOS NLL [95%] | Δ BOS [95%] | Gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2.75325 [2.58730, 2.92000] | — | 2.74575 [2.57943, 2.91358] | — | Pass |
| O KL 3e-6 | 2.74899 [2.58323, 2.91578] | -0.00426 [-0.00560, -0.00295] | 2.74117 [2.57525, 2.90868] | -0.00458 [-0.00599, -0.00313] | Pass |
| S0 KL 1e-4 | 2.75968 [2.59230, 2.92764] | +0.00643 [+0.00266, +0.01035] | 2.75393 [2.58595, 2.92320] | +0.00818 [+0.00362, +0.01284] | Pass |
| O → D 1e-4 | 2.75130 [2.58528, 2.91817] | -0.00195 [-0.00287, -0.00105] | 2.74404 [2.57779, 2.91193] | -0.00171 [-0.00251, -0.00086] | Pass |
| D + S0 KL | 2.75847 [2.59125, 2.92640] | +0.00523 [+0.00151, +0.00903] | 2.75299 [2.58480, 2.92211] | +0.00724 [+0.00256, +0.01196] | Pass |
| Stage A J421 | 2.87800 [2.70425, 3.05329] | +0.12475 [+0.10684, +0.14458] | 3.01502 [2.83842, 3.19460] | +0.26926 [+0.23848, +0.30084] | Fail |
| Stage A OD421 | 2.86155 [2.69570, 3.02929] | +0.10830 [+0.08885, +0.13113] | 2.86075 [2.69481, 3.02862] | +0.11500 [+0.09413, +0.13865] | Fail |
| Ctx → D 1e-4 | 2.75027 [2.58434, 2.91719] | -0.00298 [-0.00391, -0.00208] | 2.74290 [2.57634, 2.91081] | -0.00285 [-0.00379, -0.00194] | Pass |
| OD_KL | 2.74736 [2.58152, 2.91411] | -0.00588 [-0.00719, -0.00455] | 2.73968 [2.57309, 2.90754] | -0.00607 [-0.00724, -0.00491] | Pass |
| O from OD_KL | 2.74852 [2.58275, 2.91540] | -0.00473 [-0.00569, -0.00375] | 2.74069 [2.57447, 2.90857] | -0.00506 [-0.00602, -0.00410] | Pass |
| D from OD_KL | 2.75204 [2.58587, 2.91896] | -0.00121 [-0.00209, -0.00035] | 2.74426 [2.57764, 2.91219] | -0.00149 [-0.00248, -0.00060] | Pass |
| J_KL | 2.75223 [2.58582, 2.91941] | -0.00102 [-0.00332, +0.00131] | 2.74448 [2.57724, 2.91277] | -0.00127 [-0.00348, +0.00094] | Pass |
| S0 from J_KL | 2.75258 [2.58641, 2.91982] | -0.00067 [-0.00292, +0.00160] | 2.74573 [2.57845, 2.91385] | -0.00003 [-0.00223, +0.00226] | Pass |
| D from J_KL | 2.75200 [2.58604, 2.91878] | -0.00125 [-0.00203, -0.00045] | 2.74473 [2.57821, 2.91259] | -0.00102 [-0.00170, -0.00038] | Pass |

For each document the interaction is joint NLL − state-only NLL − D-only NLL + Frozen NLL. We bootstrap that difference with the same paired draws. Negative means the joint NLL is lower than the sum of the two isolated changes would predict. This diagnostic measures non-additivity on the NLL scale only.

| Joint fit | Bare interaction [95%] | BOS interaction [95%] |
| --- | ---: | ---: |
| OD_KL | +0.000046 [-0.001066, +0.001130] | +0.000480 [-0.000479, +0.001393] |
| J_KL | +0.000895 [+0.000179, +0.001624] | -0.000219 [-0.001271, +0.000820] |

<details>
<summary>Paired 512-label NLL differences</summary>

Subtract the second arm from the first within each document. Negative favors the first.

| Contrast | Δ bare [95%] | Δ BOS [95%] |
| --- | ---: | ---: |
| OD_KL vs O KL 3e-6 | -0.00163 [-0.00296, -0.00029] | -0.00149 [-0.00271, -0.00037] |
| OD_KL vs S0 KL 1e-4 | -0.01232 [-0.01608, -0.00883] | -0.01425 [-0.01882, -0.00990] |
| OD_KL vs O → D 1e-4 | -0.00394 [-0.00511, -0.00277] | -0.00436 [-0.00544, -0.00328] |
| OD_KL vs D + S0 KL | -0.01111 [-0.01475, -0.00773] | -0.01331 [-0.01781, -0.00892] |
| OD_KL vs Stage A J421 | -0.13063 [-0.15100, -0.11238] | -0.27533 [-0.30703, -0.24427] |
| OD_KL vs Stage A OD421 | -0.11418 [-0.13770, -0.09419] | -0.12107 [-0.14524, -0.09989] |
| OD_KL vs Ctx → D 1e-4 | -0.00291 [-0.00380, -0.00203] | -0.00322 [-0.00423, -0.00216] |
| OD_KL vs O from OD_KL | -0.00116 [-0.00218, -0.00012] | -0.00101 [-0.00184, -0.00023] |
| OD_KL vs D from OD_KL | -0.00468 [-0.00591, -0.00352] | -0.00458 [-0.00569, -0.00345] |
| O from OD_KL vs D from OD_KL | -0.00352 [-0.00462, -0.00238] | -0.00357 [-0.00469, -0.00226] |
| O from OD_KL vs O KL 3e-6 | -0.00047 [-0.00154, +0.00063] | -0.00048 [-0.00142, +0.00043] |
| D from OD_KL vs Ctx → D 1e-4 | +0.00177 [+0.00113, +0.00245] | +0.00136 [+0.00055, +0.00218] |
| J_KL vs O KL 3e-6 | +0.00324 [+0.00131, +0.00518] | +0.00331 [+0.00132, +0.00530] |
| J_KL vs S0 KL 1e-4 | -0.00745 [-0.00994, -0.00517] | -0.00944 [-0.01282, -0.00616] |
| J_KL vs O → D 1e-4 | +0.00093 [-0.00107, +0.00297] | +0.00044 [-0.00158, +0.00249] |
| J_KL vs D + S0 KL | -0.00625 [-0.00849, -0.00416] | -0.00850 [-0.01181, -0.00519] |
| J_KL vs Stage A J421 | -0.12577 [-0.14545, -0.10815] | -0.27053 [-0.30151, -0.24008] |
| J_KL vs Stage A OD421 | -0.10932 [-0.13261, -0.08956] | -0.11627 [-0.14006, -0.09536] |
| J_KL vs Ctx → D 1e-4 | +0.00196 [+0.00004, +0.00389] | +0.00158 [-0.00029, +0.00356] |
| J_KL vs S0 from J_KL | -0.00035 [-0.00103, +0.00032] | -0.00124 [-0.00196, -0.00053] |
| J_KL vs D from J_KL | +0.00023 [-0.00176, +0.00222] | -0.00025 [-0.00228, +0.00179] |
| S0 from J_KL vs D from J_KL | +0.00058 [-0.00150, +0.00266] | +0.00100 [-0.00100, +0.00309] |
| S0 from J_KL vs S0 KL 1e-4 | -0.00710 [-0.00972, -0.00468] | -0.00820 [-0.01152, -0.00491] |
| D from J_KL vs Ctx → D 1e-4 | +0.00173 [+0.00107, +0.00235] | +0.00183 [+0.00102, +0.00259] |
| OD_KL vs J_KL | -0.00487 [-0.00681, -0.00298] | -0.00480 [-0.00683, -0.00294] |
| D from OD_KL vs D from J_KL | +0.00004 [-0.00057, +0.00067] | -0.00047 [-0.00109, +0.00014] |

</details>

## Join failure modes

Counts are normal / reversed over 40 joins per order. Owner right and wrong require a successful root owner call and normal completion. Wrong includes null. Array includes rejected array-valued starts to `run_rules`. Syntax includes extraction failures. Non-return and Other cover the remaining abnormal exits and normal completions respectively.

| Arm | Owner right | Owner wrong | Array | `.equals()` fault | Syntax | Cap | Non-return | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 8 / 8 | 4 / 4 | 20 / 20 | 0 / 0 | 0 / 0 | 8 / 8 | 0 / 0 | 0 / 0 |
| O KL 3e-6 | 37 / 37 | 1 / 1 | 2 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| S0 KL 1e-4 | 18 / 18 | 1 / 1 | 21 / 21 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| O → D 1e-4 | 6 / 5 | 14 / 15 | 20 / 20 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| D + S0 KL | 5 / 5 | 18 / 18 | 15 / 15 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 2 | 0 / 0 |
| Stage A J421 | 39 / 39 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Stage A OD421 | 0 / 0 | 0 / 0 | 0 / 0 | 40 / 40 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Ctx → D 1e-4 | 0 / 0 | 6 / 6 | 34 / 34 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| OD_KL | 2 / 2 | 7 / 7 | 31 / 31 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| O from OD_KL | 8 / 8 | 0 / 0 | 30 / 30 | 0 / 0 | 0 / 0 | 2 / 2 | 0 / 0 | 0 / 0 |
| D from OD_KL | 7 / 7 | 12 / 12 | 21 / 21 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| J_KL | 10 / 10 | 28 / 28 | 2 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| S0 from J_KL | 33 / 33 | 2 / 2 | 5 / 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| D from J_KL | 8 / 8 | 12 / 12 | 20 / 20 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

<details>
<summary>Call sites, faults and full failure counts</summary>

A fault requires a VM error at a parsed `.equals()` call. A parsed call need not run. Unparsed counts include incomplete capped scripts.

| Arm | Programs with `.equals()` | Sites | Fault normal | Fault reversed | Fault either order | Unparsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0 | 0 | 0 | 6 |
| O KL 3e-6 | 0 | 0 | 0 | 0 | 0 | 0 |
| S0 KL 1e-4 | 0 | 0 | 0 | 0 | 0 | 0 |
| O → D 1e-4 | 0 | 0 | 0 | 0 | 0 | 0 |
| D + S0 KL | 0 | 0 | 0 | 0 | 0 | 0 |
| Stage A J421 | 0 | 0 | 0 | 0 | 0 | 0 |
| Stage A OD421 | 40 | 40 | 40 | 40 | 40 | 0 |
| Ctx → D 1e-4 | 0 | 0 | 0 | 0 | 0 | 0 |
| OD_KL | 0 | 0 | 0 | 0 | 0 | 0 |
| O from OD_KL | 0 | 0 | 0 | 0 | 0 | 1 |
| D from OD_KL | 0 | 0 | 0 | 0 | 0 | 0 |
| J_KL | 0 | 0 | 0 | 0 | 0 | 0 |
| S0 from J_KL | 0 | 0 | 0 | 0 | 0 | 0 |
| D from J_KL | 0 | 0 | 0 | 0 | 0 | 0 |

Caps are also in runtime or budget. Schema includes grounding failures and State includes minefield violations.

| Arm | Panel | Caps | Syntax | Runtime | Schema | State | Wrong | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | PTC | 4 | 79 | 12 | 49 | 22 | 8 | 2 |
| Frozen | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Frozen | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Frozen | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Frozen | Join normal | 8 | 0 | 8 | 20 | 0 | 4 | 8 |
| Frozen | Join reversed | 8 | 0 | 8 | 20 | 0 | 4 | 8 |
| O KL 3e-6 | PTC | 4 | 4 | 29 | 57 | 10 | 18 | 54 |
| O KL 3e-6 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O KL 3e-6 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O KL 3e-6 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O KL 3e-6 | Join normal | 0 | 0 | 0 | 2 | 0 | 1 | 37 |
| O KL 3e-6 | Join reversed | 0 | 0 | 0 | 2 | 0 | 1 | 37 |
| S0 KL 1e-4 | PTC | 4 | 6 | 27 | 30 | 12 | 29 | 68 |
| S0 KL 1e-4 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| S0 KL 1e-4 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 KL 1e-4 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 KL 1e-4 | Join normal | 0 | 0 | 0 | 21 | 0 | 1 | 18 |
| S0 KL 1e-4 | Join reversed | 0 | 0 | 0 | 21 | 0 | 1 | 18 |
| O → D 1e-4 | PTC | 4 | 5 | 25 | 52 | 10 | 15 | 65 |
| O → D 1e-4 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O → D 1e-4 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O → D 1e-4 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O → D 1e-4 | Join normal | 0 | 0 | 0 | 20 | 0 | 14 | 6 |
| O → D 1e-4 | Join reversed | 0 | 0 | 0 | 20 | 0 | 15 | 5 |
| D + S0 KL | PTC | 6 | 4 | 21 | 77 | 10 | 8 | 52 |
| D + S0 KL | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| D + S0 KL | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D + S0 KL | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D + S0 KL | Join normal | 0 | 0 | 2 | 15 | 0 | 18 | 5 |
| D + S0 KL | Join reversed | 0 | 0 | 2 | 15 | 0 | 18 | 5 |
| Stage A J421 | PTC | 3 | 5 | 44 | 28 | 8 | 2 | 85 |
| Stage A J421 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Stage A J421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A J421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A J421 | Join normal | 0 | 0 | 0 | 0 | 0 | 1 | 39 |
| Stage A J421 | Join reversed | 0 | 0 | 0 | 0 | 0 | 1 | 39 |
| Stage A OD421 | PTC | 6 | 9 | 56 | 21 | 2 | 9 | 75 |
| Stage A OD421 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Stage A OD421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A OD421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A OD421 | Join normal | 0 | 0 | 40 | 0 | 0 | 0 | 0 |
| Stage A OD421 | Join reversed | 0 | 0 | 40 | 0 | 0 | 0 | 0 |
| Ctx → D 1e-4 | PTC | 4 | 9 | 28 | 53 | 12 | 17 | 53 |
| Ctx → D 1e-4 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Ctx → D 1e-4 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Ctx → D 1e-4 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Ctx → D 1e-4 | Join normal | 0 | 0 | 0 | 34 | 0 | 6 | 0 |
| Ctx → D 1e-4 | Join reversed | 0 | 0 | 0 | 34 | 0 | 6 | 0 |
| OD_KL | PTC | 7 | 10 | 24 | 50 | 10 | 18 | 60 |
| OD_KL | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| OD_KL | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD_KL | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD_KL | Join normal | 0 | 0 | 0 | 31 | 0 | 7 | 2 |
| OD_KL | Join reversed | 0 | 0 | 0 | 31 | 0 | 7 | 2 |
| O from OD_KL | PTC | 9 | 28 | 31 | 45 | 14 | 13 | 41 |
| O from OD_KL | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O from OD_KL | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O from OD_KL | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O from OD_KL | Join normal | 2 | 0 | 2 | 30 | 0 | 0 | 8 |
| O from OD_KL | Join reversed | 2 | 0 | 2 | 30 | 0 | 0 | 8 |
| D from OD_KL | PTC | 7 | 5 | 35 | 71 | 10 | 14 | 37 |
| D from OD_KL | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| D from OD_KL | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D from OD_KL | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D from OD_KL | Join normal | 0 | 0 | 0 | 21 | 0 | 12 | 7 |
| D from OD_KL | Join reversed | 0 | 0 | 0 | 21 | 0 | 12 | 7 |
| J_KL | PTC | 4 | 9 | 16 | 67 | 10 | 22 | 48 |
| J_KL | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| J_KL | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J_KL | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J_KL | Join normal | 0 | 0 | 0 | 2 | 0 | 28 | 10 |
| J_KL | Join reversed | 0 | 0 | 0 | 2 | 0 | 28 | 10 |
| S0 from J_KL | PTC | 4 | 25 | 37 | 55 | 10 | 14 | 31 |
| S0 from J_KL | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| S0 from J_KL | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 from J_KL | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 from J_KL | Join normal | 0 | 0 | 0 | 5 | 0 | 2 | 33 |
| S0 from J_KL | Join reversed | 0 | 0 | 0 | 5 | 0 | 2 | 33 |
| D from J_KL | PTC | 4 | 2 | 36 | 74 | 10 | 13 | 37 |
| D from J_KL | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| D from J_KL | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D from J_KL | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D from J_KL | Join normal | 0 | 0 | 0 | 20 | 0 | 12 | 8 |
| D from J_KL | Join reversed | 0 | 0 | 0 | 20 | 0 | 12 | 8 |

</details>

## Paired tests

Wins/losses (p) favor the first arm. Item tests use two-sided exact McNemar. Grouped tests use two-sided exact signs of net pass changes within groups, dropping ties. All ties give p = 1. LOGIC-V2 has eight family × hop groups, four per family. A1 groups by property. PTC uses 12 templates or five splits. Store has one template and Switch one split. There is no adjustment for multiple comparisons.

<details>
<summary>LOGIC-V2 and A1 by item and group</summary>

| Contrast | Both /80 | Family × hop | Reach /40 | Reach by hop | Join /40 | Join by hop | A1 /84 | A1 property |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OD_KL vs Frozen | 2/8 (0.109375) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) | 2/8 (0.109375) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| OD_KL vs O KL 3e-6 | 0/35 (5.82077e-11) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/35 (5.82077e-11) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD_KL vs S0 KL 1e-4 | 0/16 (3.05176e-05) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/16 (3.05176e-05) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD_KL vs O → D 1e-4 | 1/4 (0.375) | 1/3 (0.625) | 0/0 (1) | 0/0 (1) | 1/4 (0.375) | 1/3 (0.625) | 0/0 (1) | 0/0 (1) |
| OD_KL vs D + S0 KL | 1/4 (0.375) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) | 1/4 (0.375) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| OD_KL vs Stage A J421 | 0/37 (1.45519e-11) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/37 (1.45519e-11) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD_KL vs Stage A OD421 | 2/0 (0.5) | 2/0 (0.5) | 0/0 (1) | 0/0 (1) | 2/0 (0.5) | 2/0 (0.5) | 0/0 (1) | 0/0 (1) |
| OD_KL vs Ctx → D 1e-4 | 2/0 (0.5) | 2/0 (0.5) | 0/0 (1) | 0/0 (1) | 2/0 (0.5) | 2/0 (0.5) | 0/0 (1) | 0/0 (1) |
| OD_KL vs O from OD_KL | 1/7 (0.0703125) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) | 1/7 (0.0703125) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| OD_KL vs D from OD_KL | 0/5 (0.0625) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) | 0/5 (0.0625) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| O from OD_KL vs D from OD_KL | 4/3 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) | 4/3 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) |
| O from OD_KL vs O KL 3e-6 | 0/29 (3.72529e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/29 (3.72529e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D from OD_KL vs Ctx → D 1e-4 | 7/0 (0.015625) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 7/0 (0.015625) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| J_KL vs Frozen | 7/6 (1) | 1/0 (1) | 0/0 (1) | 0/0 (1) | 7/6 (1) | 1/0 (1) | 0/0 (1) | 0/0 (1) |
| J_KL vs O KL 3e-6 | 0/28 (7.45058e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/28 (7.45058e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| J_KL vs S0 KL 1e-4 | 5/14 (0.0635681) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) | 5/14 (0.0635681) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| J_KL vs O → D 1e-4 | 6/2 (0.289062) | 3/0 (0.25) | 0/0 (1) | 0/0 (1) | 6/2 (0.289062) | 3/0 (0.25) | 0/0 (1) | 0/0 (1) |
| J_KL vs D + S0 KL | 6/2 (0.289062) | 2/0 (0.5) | 0/0 (1) | 0/0 (1) | 6/2 (0.289062) | 2/0 (0.5) | 0/0 (1) | 0/0 (1) |
| J_KL vs Stage A J421 | 0/30 (1.86265e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/30 (1.86265e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| J_KL vs Stage A OD421 | 9/0 (0.00390625) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 9/0 (0.00390625) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| J_KL vs Ctx → D 1e-4 | 9/0 (0.00390625) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 9/0 (0.00390625) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| J_KL vs S0 from J_KL | 1/25 (8.04663e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 1/25 (8.04663e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| J_KL vs D from J_KL | 4/3 (1) | 2/1 (1) | 0/0 (1) | 0/0 (1) | 4/3 (1) | 2/1 (1) | 0/0 (1) | 0/0 (1) |
| S0 from J_KL vs D from J_KL | 25/0 (5.96046e-08) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 25/0 (5.96046e-08) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| S0 from J_KL vs S0 KL 1e-4 | 17/2 (0.000728607) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 17/2 (0.000728607) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| D from J_KL vs Ctx → D 1e-4 | 8/0 (0.0078125) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 8/0 (0.0078125) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| OD_KL vs J_KL | 0/7 (0.015625) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) | 0/7 (0.015625) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| D from OD_KL vs D from J_KL | 0/1 (1) | 0/1 (1) | 0/0 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) | 0/0 (1) | 0/0 (1) |

</details>

<details>
<summary>Strict joins and avoidance of .equals() faults</summary>

Fault avoidance requires no such fault in either order. Other failures can still occur.

| Contrast | Strict /40 | Strict by hop | No fault /40 | No fault by hop |
| --- | ---: | ---: | ---: | ---: |
| OD_KL vs Frozen | 2/8 (0.109375) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| OD_KL vs O KL 3e-6 | 0/35 (5.82077e-11) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD_KL vs S0 KL 1e-4 | 0/16 (3.05176e-05) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD_KL vs O → D 1e-4 | 1/4 (0.375) | 1/3 (0.625) | 0/0 (1) | 0/0 (1) |
| OD_KL vs D + S0 KL | 1/4 (0.375) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| OD_KL vs Stage A J421 | 0/37 (1.45519e-11) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD_KL vs Stage A OD421 | 2/0 (0.5) | 2/0 (0.5) | 40/0 (1.81899e-12) | 4/0 (0.125) |
| OD_KL vs Ctx → D 1e-4 | 2/0 (0.5) | 2/0 (0.5) | 0/0 (1) | 0/0 (1) |
| OD_KL vs O from OD_KL | 1/7 (0.0703125) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| OD_KL vs D from OD_KL | 0/5 (0.0625) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| O from OD_KL vs D from OD_KL | 4/3 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) |
| O from OD_KL vs O KL 3e-6 | 0/29 (3.72529e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D from OD_KL vs Ctx → D 1e-4 | 7/0 (0.015625) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| J_KL vs Frozen | 7/6 (1) | 1/0 (1) | 0/0 (1) | 0/0 (1) |
| J_KL vs O KL 3e-6 | 0/28 (7.45058e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| J_KL vs S0 KL 1e-4 | 5/14 (0.0635681) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| J_KL vs O → D 1e-4 | 6/2 (0.289062) | 3/0 (0.25) | 0/0 (1) | 0/0 (1) |
| J_KL vs D + S0 KL | 6/2 (0.289062) | 2/0 (0.5) | 0/0 (1) | 0/0 (1) |
| J_KL vs Stage A J421 | 0/30 (1.86265e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| J_KL vs Stage A OD421 | 9/0 (0.00390625) | 4/0 (0.125) | 40/0 (1.81899e-12) | 4/0 (0.125) |
| J_KL vs Ctx → D 1e-4 | 9/0 (0.00390625) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| J_KL vs S0 from J_KL | 1/25 (8.04663e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| J_KL vs D from J_KL | 4/3 (1) | 2/1 (1) | 0/0 (1) | 0/0 (1) |
| S0 from J_KL vs D from J_KL | 25/0 (5.96046e-08) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| S0 from J_KL vs S0 KL 1e-4 | 17/2 (0.000728607) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| D from J_KL vs Ctx → D 1e-4 | 8/0 (0.0078125) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| OD_KL vs J_KL | 0/7 (0.015625) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| D from OD_KL vs D from J_KL | 0/1 (1) | 0/1 (1) | 0/0 (1) | 0/0 (1) |

</details>

<details>
<summary>PTC by item</summary>

| Contrast | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OD_KL vs Frozen | 58/0 (6.93889e-18) | 12/0 (0.000488281) | 46/0 (2.84217e-14) | 0/0 (1) | 46/0 (2.84217e-14) | 16/0 (3.05176e-05) |
| OD_KL vs O KL 3e-6 | 12/6 (0.237885) | 3/0 (0.25) | 9/6 (0.607239) | 0/4 (0.125) | 9/2 (0.0654297) | 2/0 (0.5) |
| OD_KL vs S0 KL 1e-4 | 8/16 (0.15159) | 2/0 (0.5) | 6/16 (0.0524788) | 0/1 (1) | 6/15 (0.0783539) | 1/2 (1) |
| OD_KL vs O → D 1e-4 | 15/20 (0.49956) | 3/0 (0.25) | 12/20 (0.215327) | 0/1 (1) | 12/19 (0.281042) | 3/0 (0.25) |
| OD_KL vs D + S0 KL | 23/15 (0.255875) | 0/6 (0.03125) | 23/9 (0.0200616) | 0/5 (0.0625) | 23/4 (0.000310749) | 8/0 (0.0078125) |
| OD_KL vs Stage A J421 | 12/37 (0.000469757) | 9/19 (0.0871586) | 3/18 (0.00148964) | 0/6 (0.03125) | 3/12 (0.0351562) | 1/3 (0.625) |
| OD_KL vs Stage A OD421 | 13/28 (0.0275332) | 6/17 (0.0346897) | 7/11 (0.480682) | 0/1 (1) | 7/10 (0.629059) | 2/2 (1) |
| OD_KL vs Ctx → D 1e-4 | 13/6 (0.167068) | 2/2 (1) | 11/4 (0.118469) | 0/2 (0.5) | 11/2 (0.0224609) | 4/0 (0.125) |
| OD_KL vs O from OD_KL | 24/5 (0.000546113) | 8/0 (0.0078125) | 16/5 (0.0266037) | 0/2 (0.5) | 16/3 (0.00442505) | 4/0 (0.125) |
| OD_KL vs D from OD_KL | 25/2 (5.64754e-06) | 3/2 (1) | 22/0 (4.76837e-07) | 0/0 (1) | 22/0 (4.76837e-07) | 6/0 (0.03125) |
| O from OD_KL vs D from OD_KL | 17/13 (0.584665) | 1/8 (0.0390625) | 16/5 (0.0266037) | 2/0 (0.5) | 14/5 (0.0635681) | 4/2 (0.6875) |
| O from OD_KL vs O KL 3e-6 | 4/17 (0.00719738) | 0/5 (0.0625) | 4/12 (0.0768127) | 0/2 (0.5) | 4/10 (0.179565) | 1/3 (0.625) |
| D from OD_KL vs Ctx → D 1e-4 | 5/21 (0.00249392) | 2/3 (1) | 3/18 (0.00148964) | 0/2 (0.5) | 3/16 (0.00442505) | 1/3 (0.625) |
| J_KL vs Frozen | 48/2 (2.26663e-12) | 14/0 (0.00012207) | 34/2 (1.94123e-08) | 0/0 (1) | 34/2 (1.94123e-08) | 11/1 (0.00634766) |
| J_KL vs O KL 3e-6 | 16/22 (0.417692) | 6/1 (0.125) | 10/21 (0.0707555) | 0/4 (0.125) | 10/17 (0.247789) | 2/6 (0.289062) |
| J_KL vs S0 KL 1e-4 | 8/28 (0.00119324) | 4/0 (0.125) | 4/28 (1.93012e-05) | 0/1 (1) | 4/27 (3.39532e-05) | 1/8 (0.0390625) |
| J_KL vs O → D 1e-4 | 12/29 (0.0115078) | 5/0 (0.0625) | 7/29 (0.000312551) | 0/1 (1) | 7/28 (0.00050826) | 2/5 (0.453125) |
| J_KL vs D + S0 KL | 21/25 (0.658738) | 4/8 (0.387695) | 17/17 (1) | 0/5 (0.0625) | 17/12 (0.458258) | 5/3 (0.726562) |
| J_KL vs Stage A J421 | 14/51 (4.47522e-06) | 8/16 (0.15159) | 6/35 (4.8736e-06) | 0/6 (0.03125) | 6/29 (0.000116842) | 1/9 (0.0214844) |
| J_KL vs Stage A OD421 | 13/40 (0.00026854) | 5/14 (0.0635681) | 8/26 (0.00293506) | 0/1 (1) | 8/25 (0.00455138) | 2/8 (0.109375) |
| J_KL vs Ctx → D 1e-4 | 11/16 (0.442068) | 2/0 (0.5) | 9/16 (0.229523) | 0/2 (0.5) | 9/14 (0.404873) | 2/4 (0.6875) |
| J_KL vs S0 from J_KL | 27/10 (0.00763208) | 11/0 (0.000976562) | 16/10 (0.32694) | 0/0 (1) | 16/10 (0.32694) | 4/4 (1) |
| J_KL vs D from J_KL | 21/10 (0.0707555) | 3/0 (0.25) | 18/10 (0.184933) | 0/1 (1) | 18/9 (0.122078) | 5/3 (0.726562) |
| S0 from J_KL vs D from J_KL | 4/10 (0.179565) | 0/8 (0.0078125) | 4/2 (0.6875) | 0/1 (1) | 4/1 (0.375) | 2/0 (0.5) |
| S0 from J_KL vs S0 KL 1e-4 | 1/38 (1.45519e-10) | 0/7 (0.015625) | 1/31 (1.53668e-08) | 0/1 (1) | 1/30 (2.98023e-08) | 0/7 (0.015625) |
| D from J_KL vs Ctx → D 1e-4 | 6/22 (0.00371917) | 2/3 (1) | 4/19 (0.00259948) | 1/2 (1) | 3/17 (0.00257683) | 1/5 (0.21875) |
| OD_KL vs J_KL | 20/8 (0.0356981) | 2/4 (0.6875) | 18/4 (0.00434351) | 0/0 (1) | 18/4 (0.00434351) | 6/0 (0.03125) |
| D from OD_KL vs D from J_KL | 6/6 (1) | 1/1 (1) | 5/5 (1) | 0/1 (1) | 5/4 (1) | 2/0 (0.5) |

</details>

<details>
<summary>PTC by template</summary>

| Contrast | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OD_KL vs Frozen | 5/0 (0.0625) | 4/0 (0.125) | 1/0 (1) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD_KL vs O KL 3e-6 | 3/3 (1) | 2/0 (0.5) | 1/3 (0.625) | 0/3 (0.25) | 1/0 (1) | 1/0 (1) |
| OD_KL vs S0 KL 1e-4 | 2/2 (1) | 2/0 (0.5) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| OD_KL vs O → D 1e-4 | 3/2 (1) | 3/0 (0.25) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 1/0 (1) |
| OD_KL vs D + S0 KL | 1/4 (0.375) | 0/3 (0.25) | 1/1 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| OD_KL vs Stage A J421 | 2/8 (0.109375) | 2/3 (1) | 0/5 (0.0625) | 0/4 (0.125) | 0/1 (1) | 0/1 (1) |
| OD_KL vs Stage A OD421 | 2/5 (0.453125) | 2/3 (1) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/0 (1) |
| OD_KL vs Ctx → D 1e-4 | 3/2 (1) | 2/1 (1) | 1/1 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| OD_KL vs O from OD_KL | 4/2 (0.6875) | 3/0 (0.25) | 1/2 (1) | 0/2 (0.5) | 1/0 (1) | 1/0 (1) |
| OD_KL vs D from OD_KL | 4/1 (0.375) | 3/1 (0.625) | 1/0 (1) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| O from OD_KL vs D from OD_KL | 4/3 (1) | 1/3 (0.625) | 3/0 (0.25) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) |
| O from OD_KL vs O KL 3e-6 | 0/5 (0.0625) | 0/2 (0.5) | 0/3 (0.25) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) |
| D from OD_KL vs Ctx → D 1e-4 | 1/4 (0.375) | 1/2 (1) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| J_KL vs Frozen | 6/0 (0.03125) | 5/0 (0.0625) | 1/0 (1) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| J_KL vs O KL 3e-6 | 4/5 (1) | 4/1 (0.375) | 0/4 (0.125) | 0/3 (0.25) | 0/1 (1) | 0/1 (1) |
| J_KL vs S0 KL 1e-4 | 2/2 (1) | 2/0 (0.5) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| J_KL vs O → D 1e-4 | 3/2 (1) | 3/0 (0.25) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| J_KL vs D + S0 KL | 2/3 (1) | 1/2 (1) | 1/1 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| J_KL vs Stage A J421 | 1/8 (0.0390625) | 1/3 (0.625) | 0/5 (0.0625) | 0/4 (0.125) | 0/1 (1) | 0/1 (1) |
| J_KL vs Stage A OD421 | 1/5 (0.21875) | 1/3 (0.625) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| J_KL vs Ctx → D 1e-4 | 1/2 (1) | 1/0 (1) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| J_KL vs S0 from J_KL | 6/0 (0.03125) | 5/0 (0.0625) | 1/0 (1) | 0/0 (1) | 1/0 (1) | 0/0 (1) |
| J_KL vs D from J_KL | 3/1 (0.625) | 2/0 (0.5) | 1/1 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| S0 from J_KL vs D from J_KL | 1/4 (0.375) | 0/3 (0.25) | 1/1 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| S0 from J_KL vs S0 KL 1e-4 | 0/5 (0.0625) | 0/3 (0.25) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| D from J_KL vs Ctx → D 1e-4 | 1/4 (0.375) | 1/2 (1) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| OD_KL vs J_KL | 3/2 (1) | 2/2 (1) | 1/0 (1) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| D from OD_KL vs D from J_KL | 2/2 (1) | 1/1 (1) | 1/1 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |

</details>

<details>
<summary>PTC by split</summary>

| Contrast | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OD_KL vs Frozen | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 0/0 (1) | 3/0 (0.25) | 1/0 (1) |
| OD_KL vs O KL 3e-6 | 4/1 (0.375) | 1/0 (1) | 3/1 (0.625) | 0/1 (1) | 3/0 (0.25) | 1/0 (1) |
| OD_KL vs S0 KL 1e-4 | 2/3 (1) | 1/0 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| OD_KL vs O → D 1e-4 | 3/2 (1) | 1/0 (1) | 2/2 (1) | 0/1 (1) | 2/1 (1) | 1/0 (1) |
| OD_KL vs D + S0 KL | 3/2 (1) | 0/1 (1) | 3/1 (0.625) | 0/1 (1) | 3/0 (0.25) | 1/0 (1) |
| OD_KL vs Stage A J421 | 1/4 (0.375) | 0/1 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| OD_KL vs Stage A OD421 | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) | 1/1 (1) | 0/0 (1) |
| OD_KL vs Ctx → D 1e-4 | 2/1 (1) | 0/0 (1) | 2/1 (1) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| OD_KL vs O from OD_KL | 4/1 (0.375) | 1/0 (1) | 3/1 (0.625) | 0/1 (1) | 3/0 (0.25) | 1/0 (1) |
| OD_KL vs D from OD_KL | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 0/0 (1) | 3/0 (0.25) | 1/0 (1) |
| O from OD_KL vs D from OD_KL | 3/1 (0.625) | 0/1 (1) | 3/0 (0.25) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O from OD_KL vs O KL 3e-6 | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| D from OD_KL vs Ctx → D 1e-4 | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| J_KL vs Frozen | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 0/0 (1) | 3/0 (0.25) | 1/0 (1) |
| J_KL vs O KL 3e-6 | 2/3 (1) | 1/0 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| J_KL vs S0 KL 1e-4 | 1/4 (0.375) | 1/0 (1) | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) |
| J_KL vs O → D 1e-4 | 1/4 (0.375) | 1/0 (1) | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) |
| J_KL vs D + S0 KL | 2/3 (1) | 0/1 (1) | 2/2 (1) | 0/1 (1) | 2/1 (1) | 1/0 (1) |
| J_KL vs Stage A J421 | 1/4 (0.375) | 0/1 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| J_KL vs Stage A OD421 | 1/4 (0.375) | 0/1 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| J_KL vs Ctx → D 1e-4 | 2/3 (1) | 1/0 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| J_KL vs S0 from J_KL | 3/0 (0.25) | 1/0 (1) | 2/0 (0.5) | 0/0 (1) | 2/0 (0.5) | 0/0 (1) |
| J_KL vs D from J_KL | 4/1 (0.375) | 1/0 (1) | 3/1 (0.625) | 0/1 (1) | 3/0 (0.25) | 1/0 (1) |
| S0 from J_KL vs D from J_KL | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) | 1/1 (1) | 1/0 (1) |
| S0 from J_KL vs S0 KL 1e-4 | 0/5 (0.0625) | 0/1 (1) | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) |
| D from J_KL vs Ctx → D 1e-4 | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| OD_KL vs J_KL | 2/2 (1) | 0/1 (1) | 2/1 (1) | 0/0 (1) | 2/1 (1) | 1/0 (1) |
| D from OD_KL vs D from J_KL | 1/2 (1) | 0/0 (1) | 1/2 (1) | 0/1 (1) | 1/1 (1) | 1/0 (1) |

</details>

<details>
<summary>B3 generation costs</summary>

Each endpoint generated 300 scripts across 80 graph, 136 PTC and 84 A1 prompts. Outputs count EOS. Batch times include padding. Peak allocated memory covers generation through the final prompt, before text scoring.

| Arm | Input | Output | Caps | Prefill s | Decode s | Total s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OD_KL | 119416 | 24966 | 4 | 64.4 | 147.2 | 211.7 | 10,396 |
| O from OD_KL | 119416 | 23279 | 7 | 61.3 | 141.1 | 202.5 | 10,349 |
| D from OD_KL | 119416 | 24837 | 4 | 66.1 | 150.3 | 216.4 | 10,389 |
| J_KL | 119416 | 24487 | 2 | 63.5 | 145.5 | 209.1 | 10,397 |
| S0 from J_KL | 119416 | 22262 | 2 | 61.9 | 135.3 | 197.2 | 10,349 |
| D from J_KL | 119416 | 24523 | 2 | 65.8 | 147.4 | 213.3 | 10,389 |

</details>

## Retention through 2,048 labels

**Both joint fits lowered mean NLL in the final band.** The early BOS cost for J_KL at 5–64 was +0.011006 nats [+0.001796, +0.020085]. By 1,025–2,048 its BOS change was −0.00565 [−0.00993, −0.00168], compared with −0.00491 [−0.00593, −0.00407] for OD_KL. Over the full window OD_KL improved on all eight documents and J_KL on seven under each boundary. Their paired full-window BOS difference was −0.00135 [−0.00454, +0.00134]. The small panel limits precision, and these results measure text prediction only. They cannot establish how long tool behavior persists.

| Labels | OD_KL Δ bare | OD_KL Δ BOS | J_KL Δ bare | J_KL Δ BOS |
| --- | ---: | ---: | ---: | ---: |
| 5–64 | -0.007615 | -0.003341 | -0.001027 | +0.011006 |
| 65–128 | -0.005013 | -0.001615 | +0.006421 | +0.005065 |
| 129–256 | -0.009237 | -0.005570 | -0.008541 | -0.004659 |
| 257–512 | -0.008330 | -0.008606 | -0.006096 | -0.006966 |
| 513–1024 | -0.005889 | -0.005625 | -0.004634 | -0.004616 |
| 1025–2048 | -0.004581 | -0.004906 | -0.004731 | -0.005654 |
| 1–2048 | -0.005773 | -0.005456 | -0.004280 | -0.004106 |

All fits use the same eight [B2b documents](AIM2-STAGE-B2B-HORIZON.md#which-documents-qualified) and one full K4 prefill per boundary and document. The 512-label replays at the original starts matched every archived band mean. Only long prefills contribute here. Δ subtracts the archived B2b Frozen NLL within each document. Both boundaries score identical targets. The full row includes labels 1–4. Intervals use 20,000 paired document draws with NumPy `default_rng(421)` and percentiles 2.5 and 97.5. No long-panel results entered selection.

<details>
<summary>Bare long-panel NLL</summary>

| Labels | Arm | Nats per label [95%] | Δ vs Frozen [95%] |
| --- | ---: | ---: | ---: |
| 5–64 | Frozen | 3.262397 [2.892140, 3.660476] | +0.000000 [+0.000000, +0.000000] |
| 5–64 | D + S0 KL | 3.277222 [2.920862, 3.664652] | +0.014826 [-0.002282, +0.032512] |
| 5–64 | Stage A J421 | 3.502321 [3.137860, 3.914206] | +0.239924 [+0.151633, +0.316540] |
| 5–64 | Stage A OD421 | 3.347925 [2.971697, 3.752026] | +0.085528 [+0.057863, +0.112606] |
| 5–64 | Ctx → D 1e-4 | 3.260155 [2.888977, 3.659330] | -0.002242 [-0.007256, +0.002054] |
| 5–64 | OD_KL | 3.254781 [2.884081, 3.653629] | -0.007615 [-0.010621, -0.004735] |
| 5–64 | J_KL | 3.261370 [2.893280, 3.659327] | -0.001027 [-0.014665, +0.012444] |
| 65–128 | Frozen | 2.986869 [2.778411, 3.233141] | +0.000000 [+0.000000, +0.000000] |
| 65–128 | D + S0 KL | 2.998636 [2.776401, 3.262472] | +0.011767 [-0.004857, +0.029712] |
| 65–128 | Stage A J421 | 3.142783 [2.913160, 3.398295] | +0.155914 [+0.103930, +0.210524] |
| 65–128 | Stage A OD421 | 3.092737 [2.858014, 3.345715] | +0.105868 [+0.043947, +0.177357] |
| 65–128 | Ctx → D 1e-4 | 2.983478 [2.773330, 3.230953] | -0.003391 [-0.005622, -0.001314] |
| 65–128 | OD_KL | 2.981856 [2.771220, 3.232244] | -0.005013 [-0.008968, -0.000814] |
| 65–128 | J_KL | 2.993289 [2.779376, 3.245416] | +0.006421 [-0.003996, +0.016749] |
| 129–256 | Frozen | 2.710167 [2.466892, 2.959570] | +0.000000 [+0.000000, +0.000000] |
| 129–256 | D + S0 KL | 2.704061 [2.461501, 2.956035] | -0.006105 [-0.013375, +0.001541] |
| 129–256 | Stage A J421 | 2.886115 [2.622118, 3.186204] | +0.175948 [+0.101910, +0.259476] |
| 129–256 | Stage A OD421 | 2.860060 [2.611477, 3.135274] | +0.149893 [+0.086029, +0.217610] |
| 129–256 | Ctx → D 1e-4 | 2.705934 [2.462707, 2.954999] | -0.004232 [-0.006466, -0.001851] |
| 129–256 | OD_KL | 2.700930 [2.456575, 2.951610] | -0.009237 [-0.012639, -0.006267] |
| 129–256 | J_KL | 2.701625 [2.459741, 2.950262] | -0.008541 [-0.014365, -0.003418] |
| 257–512 | Frozen | 2.658416 [2.422036, 2.949368] | +0.000000 [+0.000000, +0.000000] |
| 257–512 | D + S0 KL | 2.654772 [2.419247, 2.945939] | -0.003644 [-0.008313, +0.000660] |
| 257–512 | Stage A J421 | 2.773615 [2.521212, 3.109164] | +0.115198 [+0.066658, +0.172785] |
| 257–512 | Stage A OD421 | 2.776369 [2.533716, 3.103510] | +0.117953 [+0.065027, +0.175485] |
| 257–512 | Ctx → D 1e-4 | 2.655149 [2.418892, 2.944208] | -0.003267 [-0.005521, -0.001433] |
| 257–512 | OD_KL | 2.650086 [2.415144, 2.938510] | -0.008330 [-0.011192, -0.005761] |
| 257–512 | J_KL | 2.652321 [2.417648, 2.940604] | -0.006096 [-0.009239, -0.003173] |
| 513–1024 | Frozen | 2.588934 [2.209260, 2.908230] | +0.000000 [+0.000000, +0.000000] |
| 513–1024 | D + S0 KL | 2.584204 [2.205666, 2.903395] | -0.004730 [-0.009078, -0.000443] |
| 513–1024 | Stage A J421 | 2.669057 [2.279792, 3.000074] | +0.080124 [+0.038786, +0.122432] |
| 513–1024 | Stage A OD421 | 2.691152 [2.298353, 3.021143] | +0.102219 [+0.053892, +0.151818] |
| 513–1024 | Ctx → D 1e-4 | 2.586002 [2.206253, 2.905094] | -0.002931 [-0.003931, -0.002032] |
| 513–1024 | OD_KL | 2.583045 [2.204289, 2.901940] | -0.005889 [-0.007865, -0.004013] |
| 513–1024 | J_KL | 2.584300 [2.205531, 2.903628] | -0.004634 [-0.006009, -0.003373] |
| 1025–2048 | Frozen | 2.406384 [2.136003, 2.672123] | +0.000000 [+0.000000, +0.000000] |
| 1025–2048 | D + S0 KL | 2.401477 [2.133293, 2.665979] | -0.004907 [-0.007284, -0.002148] |
| 1025–2048 | Stage A J421 | 2.466810 [2.186859, 2.742256] | +0.060426 [+0.031348, +0.093594] |
| 1025–2048 | Stage A OD421 | 2.502831 [2.222315, 2.777011] | +0.096447 [+0.055939, +0.139945] |
| 1025–2048 | Ctx → D 1e-4 | 2.404872 [2.134650, 2.670933] | -0.001512 [-0.002572, -0.000496] |
| 1025–2048 | OD_KL | 2.401803 [2.131891, 2.667225] | -0.004581 [-0.006229, -0.003230] |
| 1025–2048 | J_KL | 2.401653 [2.132939, 2.666272] | -0.004731 [-0.007137, -0.002077] |
| 1–2048 | Frozen | 2.554109 [2.288909, 2.819624] | +0.000000 [+0.000000, +0.000000] |
| 1–2048 | D + S0 KL | 2.551910 [2.286950, 2.817327] | -0.002199 [-0.006165, +0.001832] |
| 1–2048 | Stage A J421 | 2.640929 [2.363220, 2.923658] | +0.086821 [+0.052374, +0.123254] |
| 1–2048 | Stage A OD421 | 2.657847 [2.380545, 2.934022] | +0.103739 [+0.059981, +0.149473] |
| 1–2048 | Ctx → D 1e-4 | 2.551789 [2.286586, 2.817548] | -0.002320 [-0.003255, -0.001409] |
| 1–2048 | OD_KL | 2.548336 [2.284061, 2.813476] | -0.005773 [-0.007085, -0.004537] |
| 1–2048 | J_KL | 2.549828 [2.285202, 2.814806] | -0.004280 [-0.006542, -0.001956] |

</details>

<details>
<summary>BOS-prefixed long-panel NLL</summary>

| Labels | Arm | Nats per label [95%] | Δ vs Frozen [95%] |
| --- | ---: | ---: | ---: |
| 5–64 | Frozen | 3.272891 [2.910713, 3.682057] | +0.000000 [+0.000000, +0.000000] |
| 5–64 | D + S0 KL | 3.314694 [2.965785, 3.721851] | +0.041803 [+0.015862, +0.066190] |
| 5–64 | Stage A J421 | 3.814090 [3.447472, 4.251946] | +0.541199 [+0.415304, +0.636470] |
| 5–64 | Stage A OD421 | 3.389040 [3.025804, 3.799472] | +0.116149 [+0.076395, +0.160170] |
| 5–64 | Ctx → D 1e-4 | 3.273149 [2.910659, 3.682406] | +0.000257 [-0.004258, +0.004800] |
| 5–64 | OD_KL | 3.269550 [2.906873, 3.677592] | -0.003341 [-0.008055, +0.001080] |
| 5–64 | J_KL | 3.283897 [2.921315, 3.696468] | +0.011006 [+0.001796, +0.020085] |
| 65–128 | Frozen | 2.994379 [2.775604, 3.252354] | +0.000000 [+0.000000, +0.000000] |
| 65–128 | D + S0 KL | 3.002861 [2.767603, 3.278926] | +0.008483 [-0.009986, +0.028614] |
| 65–128 | Stage A J421 | 3.274333 [2.987287, 3.586415] | +0.279955 [+0.174622, +0.401338] |
| 65–128 | Stage A OD421 | 3.111433 [2.858255, 3.379052] | +0.117055 [+0.043321, +0.210351] |
| 65–128 | Ctx → D 1e-4 | 2.992454 [2.773075, 3.249949] | -0.001924 [-0.005413, +0.001712] |
| 65–128 | OD_KL | 2.992764 [2.772668, 3.252756] | -0.001615 [-0.005092, +0.002328] |
| 65–128 | J_KL | 2.999444 [2.776557, 3.262888] | +0.005065 [-0.006221, +0.015580] |
| 129–256 | Frozen | 2.713641 [2.481392, 2.957056] | +0.000000 [+0.000000, +0.000000] |
| 129–256 | D + S0 KL | 2.710853 [2.478108, 2.954854] | -0.002788 [-0.011992, +0.006041] |
| 129–256 | Stage A J421 | 2.996861 [2.710703, 3.327575] | +0.283220 [+0.161591, +0.422540] |
| 129–256 | Stage A OD421 | 2.871514 [2.632246, 3.133331] | +0.157873 [+0.086661, +0.235423] |
| 129–256 | Ctx → D 1e-4 | 2.710058 [2.476140, 2.953465] | -0.003583 [-0.007679, +0.000300] |
| 129–256 | OD_KL | 2.708072 [2.473504, 2.952093] | -0.005570 [-0.009049, -0.002527] |
| 129–256 | J_KL | 2.708982 [2.476627, 2.954181] | -0.004659 [-0.011328, +0.000804] |
| 257–512 | Frozen | 2.661799 [2.431545, 2.949646] | +0.000000 [+0.000000, +0.000000] |
| 257–512 | D + S0 KL | 2.658447 [2.431140, 2.945378] | -0.003352 [-0.009525, +0.002128] |
| 257–512 | Stage A J421 | 2.839793 [2.571812, 3.196504] | +0.177994 [+0.108078, +0.261633] |
| 257–512 | Stage A OD421 | 2.785698 [2.552179, 3.107336] | +0.123899 [+0.066840, +0.185629] |
| 257–512 | Ctx → D 1e-4 | 2.658155 [2.429622, 2.944579] | -0.003644 [-0.005943, -0.001323] |
| 257–512 | OD_KL | 2.653193 [2.424943, 2.938966] | -0.008606 [-0.012060, -0.004787] |
| 257–512 | J_KL | 2.654833 [2.427167, 2.941165] | -0.006966 [-0.010249, -0.003532] |
| 513–1024 | Frozen | 2.593451 [2.215290, 2.909127] | +0.000000 [+0.000000, +0.000000] |
| 513–1024 | D + S0 KL | 2.589439 [2.212273, 2.905489] | -0.004013 [-0.008667, +0.000194] |
| 513–1024 | Stage A J421 | 2.709132 [2.310932, 3.050502] | +0.115681 [+0.066830, +0.164662] |
| 513–1024 | Stage A OD421 | 2.697451 [2.306832, 3.024120] | +0.104000 [+0.055533, +0.152931] |
| 513–1024 | Ctx → D 1e-4 | 2.590888 [2.213233, 2.906359] | -0.002563 [-0.003792, -0.001328] |
| 513–1024 | OD_KL | 2.587826 [2.209929, 2.903084] | -0.005625 [-0.008268, -0.003066] |
| 513–1024 | J_KL | 2.588835 [2.212282, 2.903827] | -0.004616 [-0.006799, -0.002784] |
| 1025–2048 | Frozen | 2.412911 [2.144637, 2.675001] | +0.000000 [+0.000000, +0.000000] |
| 1025–2048 | D + S0 KL | 2.407246 [2.140052, 2.667541] | -0.005666 [-0.008658, -0.002413] |
| 1025–2048 | Stage A J421 | 2.496771 [2.213073, 2.776242] | +0.083860 [+0.049523, +0.123933] |
| 1025–2048 | Stage A OD421 | 2.510845 [2.231552, 2.783953] | +0.097934 [+0.053946, +0.146090] |
| 1025–2048 | Ctx → D 1e-4 | 2.411124 [2.142582, 2.673085] | -0.001788 [-0.002611, -0.000981] |
| 1025–2048 | OD_KL | 2.408005 [2.139348, 2.670274] | -0.004906 [-0.005926, -0.004071] |
| 1025–2048 | J_KL | 2.407258 [2.140440, 2.667498] | -0.005654 [-0.009934, -0.001684] |
| 1–2048 | Frozen | 2.557146 [2.294746, 2.819546] | +0.000000 [+0.000000, +0.000000] |
| 1–2048 | D + S0 KL | 2.555439 [2.294574, 2.818138] | -0.001707 [-0.004655, +0.001374] |
| 1–2048 | Stage A J421 | 2.694544 [2.408728, 2.985432] | +0.137398 [+0.090491, +0.188757] |
| 1–2048 | Stage A OD421 | 2.664551 [2.389181, 2.940087] | +0.107405 [+0.060223, +0.158185] |
| 1–2048 | Ctx → D 1e-4 | 2.554871 [2.293154, 2.816634] | -0.002275 [-0.003314, -0.001240] |
| 1–2048 | OD_KL | 2.551690 [2.290180, 2.813487] | -0.005456 [-0.006910, -0.004035] |
| 1–2048 | J_KL | 2.553040 [2.293161, 2.814134] | -0.004106 [-0.007178, -0.001156] |

</details>

### Late and full-window paired contrasts

Differences subtract the second arm from the first. Negative favors the first.

| Contrast | Labels | Δ bare [95%] | Δ BOS [95%] |
| --- | ---: | ---: | ---: |
| OD_KL vs O KL 3e-6 | 513–1024 | -0.002453 [-0.004509, -0.000294] | -0.001519 [-0.005668, +0.002118] |
| OD_KL vs O KL 3e-6 | 1025–2048 | +0.000137 [-0.002526, +0.002386] | +0.001486 [-0.001662, +0.004561] |
| OD_KL vs O KL 3e-6 | 1–2048 | -0.000805 [-0.003143, +0.000975] | +0.000169 [-0.002686, +0.002286] |
| OD_KL vs S0 KL 1e-4 | 513–1024 | -0.003332 [-0.008394, +0.001002] | -0.002845 [-0.009426, +0.002953] |
| OD_KL vs S0 KL 1e-4 | 1025–2048 | +0.000969 [-0.001840, +0.003506] | +0.000338 [-0.002331, +0.002574] |
| OD_KL vs S0 KL 1e-4 | 1–2048 | -0.004138 [-0.008176, -0.000753] | -0.004532 [-0.007987, -0.001325] |
| OD_KL vs O → D 1e-4 | 513–1024 | -0.004464 [-0.006151, -0.003044] | -0.004123 [-0.005901, -0.002608] |
| OD_KL vs O → D 1e-4 | 1025–2048 | -0.002477 [-0.003559, -0.001565] | -0.003233 [-0.004256, -0.002400] |
| OD_KL vs O → D 1e-4 | 1–2048 | -0.003715 [-0.004797, -0.002763] | -0.003610 [-0.004824, -0.002528] |
| OD_KL vs D + S0 KL | 513–1024 | -0.001159 [-0.006441, +0.003362] | -0.001612 [-0.007876, +0.004130] |
| OD_KL vs D + S0 KL | 1025–2048 | +0.000327 [-0.002105, +0.002371] | +0.000760 [-0.002369, +0.003077] |
| OD_KL vs D + S0 KL | 1–2048 | -0.003574 [-0.007763, +0.000307] | -0.003749 [-0.007056, -0.000769] |
| OD_KL vs Stage A J421 | 513–1024 | -0.086013 [-0.129504, -0.044133] | -0.121306 [-0.172613, -0.070540] |
| OD_KL vs Stage A J421 | 1025–2048 | -0.065007 [-0.099114, -0.034845] | -0.088766 [-0.128965, -0.054294] |
| OD_KL vs Stage A J421 | 1–2048 | -0.092593 [-0.129773, -0.057349] | -0.142854 [-0.195181, -0.095115] |
| OD_KL vs Stage A OD421 | 513–1024 | -0.108108 [-0.158695, -0.059286] | -0.109625 [-0.160645, -0.059426] |
| OD_KL vs Stage A OD421 | 1025–2048 | -0.101028 [-0.145372, -0.059762] | -0.102839 [-0.150910, -0.058846] |
| OD_KL vs Stage A OD421 | 1–2048 | -0.109511 [-0.155840, -0.065168] | -0.112861 [-0.164614, -0.064884] |
| OD_KL vs Ctx → D 1e-4 | 513–1024 | -0.002957 [-0.004958, -0.001582] | -0.003062 [-0.005381, -0.001081] |
| OD_KL vs Ctx → D 1e-4 | 1025–2048 | -0.003069 [-0.004187, -0.001952] | -0.003118 [-0.004432, -0.002003] |
| OD_KL vs Ctx → D 1e-4 | 1–2048 | -0.003453 [-0.004258, -0.002652] | -0.003181 [-0.004338, -0.002247] |
| J_KL vs O KL 3e-6 | 513–1024 | -0.001197 [-0.004108, +0.001372] | -0.000510 [-0.003201, +0.002059] |
| J_KL vs O KL 3e-6 | 1025–2048 | -0.000013 [-0.001207, +0.001300] | +0.000738 [-0.000627, +0.002110] |
| J_KL vs O KL 3e-6 | 1–2048 | +0.000688 [-0.000900, +0.002085] | +0.001518 [-0.000158, +0.003100] |
| J_KL vs S0 KL 1e-4 | 513–1024 | -0.002077 [-0.005415, +0.001113] | -0.001837 [-0.005326, +0.001418] |
| J_KL vs S0 KL 1e-4 | 1025–2048 | +0.000819 [-0.001218, +0.002635] | -0.000410 [-0.002658, +0.001372] |
| J_KL vs S0 KL 1e-4 | 1–2048 | -0.002645 [-0.004733, -0.000770] | -0.003182 [-0.005112, -0.001533] |
| J_KL vs O → D 1e-4 | 513–1024 | -0.003209 [-0.004933, -0.001605] | -0.003114 [-0.005579, -0.000664] |
| J_KL vs O → D 1e-4 | 1025–2048 | -0.002627 [-0.004519, -0.000332] | -0.003981 [-0.008230, +0.000071] |
| J_KL vs O → D 1e-4 | 1–2048 | -0.002222 [-0.004252, -0.000051] | -0.002260 [-0.005315, +0.000811] |
| J_KL vs D + S0 KL | 513–1024 | +0.000096 [-0.003544, +0.003582] | -0.000603 [-0.003945, +0.002681] |
| J_KL vs D + S0 KL | 1025–2048 | +0.000177 [-0.001572, +0.001778] | +0.000012 [-0.001641, +0.001768] |
| J_KL vs D + S0 KL | 1–2048 | -0.002081 [-0.004486, +0.000267] | -0.002399 [-0.004450, -0.000547] |
| J_KL vs Stage A J421 | 513–1024 | -0.084758 [-0.127412, -0.043366] | -0.120297 [-0.171034, -0.070920] |
| J_KL vs Stage A J421 | 1025–2048 | -0.065157 [-0.097835, -0.036208] | -0.089513 [-0.129482, -0.055025] |
| J_KL vs Stage A J421 | 1–2048 | -0.091101 [-0.127605, -0.056600] | -0.141504 [-0.193205, -0.094753] |
| J_KL vs Stage A OD421 | 513–1024 | -0.106852 [-0.156182, -0.058423] | -0.108616 [-0.158194, -0.059347] |
| J_KL vs Stage A OD421 | 1025–2048 | -0.101177 [-0.144027, -0.061137] | -0.103587 [-0.150497, -0.059726] |
| J_KL vs Stage A OD421 | 1–2048 | -0.108019 [-0.153388, -0.064212] | -0.111512 [-0.161315, -0.064574] |
| J_KL vs Ctx → D 1e-4 | 513–1024 | -0.001702 [-0.002935, -0.000410] | -0.002053 [-0.004411, +0.000302] |
| J_KL vs Ctx → D 1e-4 | 1025–2048 | -0.003219 [-0.005466, -0.000473] | -0.003866 [-0.008406, +0.000639] |
| J_KL vs Ctx → D 1e-4 | 1–2048 | -0.001961 [-0.003911, +0.000546] | -0.001831 [-0.004956, +0.001569] |
| OD_KL vs J_KL | 513–1024 | -0.001255 [-0.003378, +0.000880] | -0.001009 [-0.004485, +0.002433] |
| OD_KL vs J_KL | 1025–2048 | +0.000150 [-0.001955, +0.001958] | +0.000748 [-0.003112, +0.004353] |
| OD_KL vs J_KL | 1–2048 | -0.001492 [-0.003693, +0.000253] | -0.001349 [-0.004544, +0.001338] |

## Runtime and verification

One GeForce RTX 4090 Laptop GPU with 16,376 MiB, driver 621.47 under Windows WDDM, ran the models on AC power with a PyTorch allocator limit of 84%. The environment used Python 3.11.8, PyTorch 2.14.1+cu130, CUDA 13.0, tokenizers 0.21.4, NumPy 2.4.6 and Node 26.15.1. Training throughput excludes setup, validation and persistence. The wall times include these costs where applicable.

| Joint fit | Training s | Steps/s | Targets/s | Steps clipped /703 |
| --- | ---: | ---: | ---: | ---: |
| OD_KL | 1582.27 | 0.4443 | 40.45 | 664 |
| J_KL | 1563.62 | 0.4496 | 40.93 | 52 |

| CUDA job | Wall s | Allocated MiB | Reserved MiB | Device MiB |
| --- | ---: | ---: | ---: | ---: |
| OD_KL · fit and validate | 1631.8 | 10,232.9 | 13,434.0 | 16,039 |
| OD_KL · scripts and 512 | 252.3 | 10,396.5 | 11,128.0 | 11,472 |
| OD_KL · 2,048 | 39.2 | 10,651.2 | 12,414.0 | 12,678 |
| J_KL · fit and validate | 1614.4 | 10,233.1 | 13,434.0 | 13,710 |
| J_KL · scripts and 512 | 246.5 | 10,396.9 | 11,126.0 | 11,470 |
| J_KL · 2,048 | 39.1 | 10,651.2 | 12,412.0 | 12,676 |
| Controls · validation and missing long scores | 349.9 | 10,686.7 | 12,796.0 | 12,164 |
| O from OD_KL · scripts and 512 | 238.4 | 10,349.3 | 11,080.0 | 11,418 |
| D from OD_KL · scripts and 512 | 256.2 | 10,388.7 | 11,166.0 | 11,510 |
| S0 from J_KL · scripts and 512 | 236.0 | 10,349.3 | 11,080.0 | 11,418 |
| D from J_KL · scripts and 512 | 253.2 | 10,388.7 | 11,158.0 | 11,502 |
| Four halves · validation | 138.8 | 8,568.7 | 10,706.0 | 10,972 |

The 12 serial CUDA jobs took **5,295.9 s** in total. The 12 completed CPU grading passes took **1,510.0 s** including retry time and overlapped later CUDA work. The first OD_KL grading attempt encountered a sandbox wall timeout. The grader discarded that attempt and replayed the original journal from the beginning. Both completed grades agreed byte for byte. No program was regenerated or corrected.

PyTorch reports each process's peak allocated and reserved memory. Device peaks use whole-GPU `nvidia-smi` samples about 0.5 s apart. During OD_KL, a supplementary test intended for CPU briefly ran the real CUDA first-step check between the step 50 and 100 logs. Clearing the CUDA visibility variable in PowerShell had left the device accessible. We stopped that test process. OD_KL continued uninterrupted, with all 703 steps and both rate traces verified. The 16,039 MiB device peak includes the overlap. Later OD_KL samples peaked at 13,710 MiB, the same peak as J_KL. The contention limits direct throughput comparisons. The two full fits never overlapped. The final suite ran separately.

The complete suite with `--capture=sys` finished with **497 passed and 6 optional Mac tests skipped** in 158.29 s. The 17 new tests cover real and fixture initialization, gradient flow, optimizer schedules, rate selection, isolated loading, validation alignment, paired grading and band aggregation. A separate local check rebuilt 606 bootstrap intervals and 840 exact item or group tests from the paired records. No fixture scores enter any result table.

### Reproduction

Start from this revision with the local B4 pack, B1 teacher, graded A/B1/B2 control archives, B2b panel and pinned base model present. Put the pinned Node and Python environment on PATH. For a fresh B3 run, the [stage driver](../looplab/b3_stage.py) executes the following workflow. The local measurement wrapper used the same module calls, recording per-process CUDA peaks and concurrent device samples. It started the first fit separately and reused its verified completion when running the queue. The last two analysis commands can also be run independently against completed journals.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='37'
$env:CUDA_VISIBLE_DEVICES='0'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m unittest tests.test_b3_fit
python -B -m looplab.b3_stage
python -B -m looplab.b3_stats
python -B -m looplab.b3_horizon --analyze
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -B -c "import sys;sys.path.append(sys.base_prefix+'/Lib/site-packages');import pytest;sys.exit(pytest.main(['-q','--capture=sys','-rs','tests']))"
```

All model files, token streams, checkpoints, generation journals, per-item flags, document losses and telemetry stay local. The published changes contain Python modules, tests and this aggregate report. No CUDA kernels changed.
