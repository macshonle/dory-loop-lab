# Razer update 05 · What survives learning-rate, context and depth controls?

**Decision.** Keep the joint state and weight update as a candidate for text adaptation. Keep S0 as the smaller comparator and include pointer retention when choosing the learning rate. No 1M run was launched.

* **Learning rate matters.** Joint has the lowest three-seed 64k development NLL. Its paired interval clears shared S0 but narrowly includes zero against D. D at the selected rate gets 21 fewer forced pointer answers at K4 versus the old rate on seed 421.
* **Starting state matters.** Tuning just the first BOS embedding recovers little of S0's improvement. Four independent state sets give no clear advantage over sharing. A soft prompt matched on trainable parameters costs 3.41× the uncached S0 prefill time.
* **Context matters.** Training across all 512 targets improves late NLL in every arm relative to matched resets. Joint beats D late in both settings. There is little evidence that longer training context specifically enlarges that joint advantage.
* **Depth and execution.** S0 has the lowest PTC validation loss at K1 through K3. At K4 the two Joint checkpoints passed 79 and 76 of 80 graphs in both orders, up from 48 frozen. They also passed 60 and 56 of 60 flat workflows, up from 13. No model called `whyBlocked`.

Throughout, **Joint = S0 + D**. S0 learns one initial state per recurrent GDP layer, reused on each visit. D uses separate rank-8 static FFN and rank-8 attention LoRA updates per visit. The backbone is released, unquantized BF16 Dory 2.0 4B. K4 training uses FP32 update parameters, optimizer states and GDP recurrence, batch one, checkpointing, BOS and cosine decay to zero. The original next-token labels are preserved. All NLLs are nats per scored token. Lower is better.

## B1 · Independent rate selection on curve-v1

Each of the 12 runs below starts fresh for 250 steps × 64 labels, seed 421. Select the lowest mean validation NLL on positions 5–64 at 16,000 labels. D wins at the upper grid edge, so its optimum remains unresolved.

| Arm | 3e−5 | 1e−4 | 3e−4 | 1e−3 | Selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| S0 | 3.04044 | 2.99918 | 2.98555 | 2.98826 | 3e-4 |
| D | 3.10699 | 3.01737 | 2.99146 | 2.98936 | 1e-3 |
| Joint | 3.03320 | 2.99209 | 2.98161 | 2.98702 | 3e-4 |

**64,000 labels.** Restart each winner for 1,000 steps with its own full cosine schedule. None selected 1e-4, so no earlier run qualified for reuse here. Columns 421–423 are individual 5–64 scores. All other columns average seeds.

| Arm | 421 | 422 | 423 | Mean 5–64 | Mean 33–64 | Mean 1–4 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 2.95636 | 2.95636 | 2.95636 | 2.95636 | 2.70818 | 4.89352 | 3.07743 |
| D | 2.95830 | 2.95815 | 2.95978 | 2.95874 | 2.70916 | 4.87821 | 3.07871 |
| Joint | 2.95212 | 2.95205 | 2.95331 | 2.95249 | 2.70427 | 4.89196 | 3.07371 |

S0 starts at zero and has no random factors. The three saved S0 updates are identical. These are reproducibility checks, effectively one fit for initialization uncertainty. For D and Joint, seeds change the LoRA initialization, with identical document order.

| Contrast | 5–64 [95%] (wins) | 33–64 [95%] (wins) |
| --- | ---: | ---: |
| S0 − D | -0.00238 [-0.00948, +0.00493] (67) | -0.00098 [-0.01005, +0.00830] (69) |
| Joint − D | -0.00625 [-0.01253, +0.00016] (74) | -0.00489 [-0.01277, +0.00329] (72) |
| Joint − S0 | -0.00387 [-0.00638, -0.00141] (78) | -0.00391 [-0.00715, -0.00074] (68) |
| S0 421 − same arm 421 at 1e−4 | -0.00766 [-0.01224, -0.00314] (76) | -0.01117 [-0.01690, -0.00572] (79) |
| D 421 − same arm 421 at 1e−4 | -0.00506 [-0.01206, +0.00180] (67) | -0.00892 [-0.01830, +0.00032] (70) |
| Joint 421 − same arm 421 at 1e−4 | -0.00287 [-0.00703, +0.00120] (67) | -0.00475 [-0.00990, +0.00030] (67) |

**Interval convention.** Subtract the right arm from the left on the same validation window. For the three-seed comparison, average matched seed differences per window first. Parentheses count windows favoring the left arm. All NLL intervals are 95% percentile intervals from 20,000 paired bootstrap resamples (NumPy `default_rng(421)`, reset per contrast, 128 windows here and in B2, 32 documents for the long panel). The last three rows compare with the archived [Update 03](RAZER-UPDATE-03.md) rate. The same development windows selected and scored the rates. These intervals condition on the chosen rates and fitted checkpoints, omitting selection and seed uncertainty.

## B2 · Is a learned GDP state replaceable?

This comparison holds the initial rate at **1e-4** across arms. The new comparators have no LR sweep. To isolate starting-state changes, every row here uses the same deterministic training settings. The three reference arms were refit. Under the earlier default settings the first two steps reproduced the archived losses and gradient norms. Enabling deterministic algorithms changed step-two norms for D (0.417984 to 0.418254) and Joint (7.905299 to 7.907248). Keep this series separate from B1 and the archived endpoints.

* **Per-visit** assigns 44 independent FP32 tensors to the 11 recurrent GDP sites × four visits. This matches D's visit granularity. D still has more trainable parameters.
* **BOS** learns a 3,072-dimensional delta on only the prepended embedding. The vocabulary and all other positions stay frozen.
* **Soft** inserts 704 virtual embeddings after BOS, before the real context. The prefix passes through the entire network, including recurrent NoPE attention sites P20, P27 and P34 and all GDP sites. The trainable deltas match S0's size exactly. In addition, the checkpoint stores a fixed FP32 base. Its rows are vocabulary embeddings sampled with replacement from IDs 256–131071. The extra context changes the initial prediction even at zero delta. Initial 5–64 NLLs were 3.51578 and 3.52456. Only the 64 real labels contribute to loss.

**CUDA verification.** With real weights and the first two training windows, fused and literal GDP matched bit for bit on logits, loss, gradients before and after clipping, gradient norm, updated parameters, both AdamW moments and the third-window post-update readout. Every per-visit state received a nonzero gradient. Each B2 control fit passed a reload check. The literal comparison covers two steps.

| Comparator | Inputs | Step 1 NLL | Step 2 NLL | Step 1 norm | Step 2 norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Per-visit | 65 | 3.054374 | 3.311486 | 3.90421 | 5.83240 |
| BOS | 65 | 3.054374 | 3.326327 | 14.30647 | 10.22387 |
| Soft | 769 | 3.420369 | 4.036792 | 4.56580 | 6.75010 |

**64k results.** Default seed 421. Repeat a new comparator at seed 422 if its 5–64 interval against S0 reaches zero or better, or if its point estimate beats Joint. Per-visit and Soft qualified. Per-visit repeats the deterministic initialization. Soft starts from a fresh sampled prefix.

| Model | Params | 1–4 | 5–64 | 33–64 | All | Wall s | Peak MiB | Prefill ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen | 0 | 5.41914 | 3.16958 | 2.89833 | 3.31018 | — | — | 121.0 |
| S0 | 2162688 | 4.89737 | 2.96356 | 2.71861 | 3.08443 | 548 | 8999 | 123.2 |
| D | 11796480 | 4.91925 | 2.96226 | 2.71575 | 3.08457 | 670 | 8904 | 136.7 |
| Joint | 13959168 | 4.88856 | 2.95464 | 2.70929 | 3.07551 | 704 | 8932 | 138.4 |
| Per-visit | 8650752 | 4.89619 | 2.96230 | 2.71723 | 3.08317 | 594 | 8888 | 140.9 |
| BOS | 3072 | 5.14724 | 3.12003 | 2.86982 | 3.24673 | 625 | 8770 | 127.4 |
| Soft | 2162688 | 4.87722 | 2.97076 | 2.72827 | 3.08992 | 3229 | 10248 | 420.6 |
| Per-visit-422 | 8650752 | 4.89619 | 2.96230 | 2.71723 | 3.08317 | 561 | 8888 | — |
| Soft-422 | 2162688 | 4.89906 | 2.97555 | 2.73072 | 3.09577 | 3289 | 10248 | — |

| Model | vs shared S0 | vs Joint | vs shared S0 on 33–64 |
| --- | ---: | ---: | ---: |
| D | -0.00130 [-0.00677, +0.00418] (63) | +0.00762 [+0.00329, +0.01203] (47) | -0.00287 [-0.00975, +0.00376] |
| Per-visit | -0.00126 [-0.00337, +0.00088] (70) | +0.00766 [+0.00467, +0.01064] (45) | -0.00138 [-0.00414, +0.00135] |
| BOS | +0.15647 [+0.14039, +0.17300] (3) | +0.16539 [+0.14852, +0.18274] (3) | +0.15121 [+0.13074, +0.17293] |
| Soft | +0.00720 [-0.00370, +0.01807] (55) | +0.01613 [+0.00548, +0.02674] (49) | +0.00966 [-0.00440, +0.02351] |
| Per-visit-422 | -0.00126 [-0.00337, +0.00088] (70) | +0.00766 [+0.00467, +0.01064] (45) | -0.00138 [-0.00414, +0.00135] |
| Soft-422 | +0.01199 [+0.00107, +0.02325] (56) | +0.02091 [+0.01030, +0.03176] (47) | +0.01211 [-0.00123, +0.02531] |

The two main contrasts are 5–64 differences versus the **421** baselines, including for the repeats. Per-visit's small advantage over S0 is uncertain. Soft is worse than Joint on both seeds. Its first interval against S0 includes zero. BOS improves on frozen by 0.04955 nats, about a quarter of S0's 0.20602.

Prefill measures a batch-one K4 forward on the first validation window plus one final head projection. Medians cover 21 synchronized runs after three warmups. S0's interquartile range was 120.8–125.3 ms and Soft's was 417.1–424.7 ms. Peak allocated memory in that benchmark was 7,900 and 8,113 MiB respectively. These are eager, uncached measurements including Python overhead. A cache of prefix states could change serving costs. The prefill numbers do not estimate incremental decode latency.

## B3 · Absolute long-context losses

All columns below score the **same 32 held-out 512-target windows** from [S0 decay](S0-DECAY.md) with BOS and a full K4 pass. Nine start at the original document opening. This is a previously inspected development panel. All models use seed 421 where applicable.

* **curve** uses the original 1e-4 Update 03 checkpoints. **tuned** uses the B1 winners. Both trained with 1,000 × 64 labels.
* **long** trains on 125 contiguous windows × 512 labels. **reset** trains on the identical labels in the same order, with a fresh BOS and state every 64 labels. Eight chunks overlap by one input ID to preserve every adjacent pair. Average their gradients before a single clip and optimizer step. Both take 125 updates at 1e-4 with deterministic algorithms. The contrast includes the change in BOS/reset frequency.
* We recovered the first 125 eligible continuations from the original curve training prefix, preserving offsets and checking the first 65 IDs. Thirty start at document openings. The expanded rows were screened against the original and extended validation windows and QA prompts. The new rows change document composition and optimizer step count relative to curve. Use **long minus reset** to isolate the training-context effect.

| Model | 5–64 | 65–128 | 129–256 | 257–512 |
| --- | ---: | ---: | ---: | ---: |
| frozen | 3.07448 | 2.77328 | 2.66952 | 2.66004 |
| curve-S0 | 2.88148 | 2.64937 | 2.57993 | 2.57135 |
| curve-D | 2.88352 | 2.65268 | 2.57396 | 2.56688 |
| curve-Joint | 2.87733 | 2.64468 | 2.57183 | 2.56524 |
| tuned-S0 | 2.87793 | 2.64521 | 2.57379 | 2.56863 |
| tuned-D | 2.88252 | 2.65880 | 2.57604 | 2.57386 |
| tuned-Joint | 2.87675 | 2.64289 | 2.56966 | 2.56621 |
| reset-S0 | 2.91141 | 2.67227 | 2.60010 | 2.58897 |
| reset-D | 2.92720 | 2.67590 | 2.59620 | 2.58524 |
| reset-Joint | 2.90241 | 2.66235 | 2.58898 | 2.57720 |
| long-S0 | 2.91731 | 2.66464 | 2.59028 | 2.57562 |
| long-D | 2.96591 | 2.68140 | 2.59619 | 2.57752 |
| long-Joint | 2.90552 | 2.65830 | 2.58260 | 2.56662 |

At 257–512, contiguous training reduces NLL by 0.01335 (S0), 0.00772 (D) and 0.01058 (Joint) versus reset. D pays a 0.03871 penalty in the first band. Joint beats D by 0.01090 in the final band after long training. Its gain over D is already 0.00804 under reset. The additional gain of 0.00287 has an interval spanning zero. S0 alone closes ground on D with longer context, but their absolute late-band difference under long training is unresolved. These results only cover positions through 512.

<details>
<summary>Paired effects and context interactions on the long panel</summary>

| Contrast | 5–64 | 257–512 |
| --- | ---: | ---: |
| curve-S0 − curve-D | -0.00203 [-0.01108, +0.00696] | +0.00447 [-0.00010, +0.00923] |
| curve-Joint − curve-S0 | -0.00415 [-0.00854, +0.00034] | -0.00612 [-0.00885, -0.00354] |
| curve-Joint − curve-D | -0.00618 [-0.01406, +0.00146] | -0.00165 [-0.00464, +0.00145] |
| tuned-S0 − tuned-D | -0.00459 [-0.01634, +0.00683] | -0.00522 [-0.01174, +0.00111] |
| tuned-Joint − tuned-S0 | -0.00118 [-0.00565, +0.00324] | -0.00242 [-0.00540, +0.00048] |
| tuned-Joint − tuned-D | -0.00577 [-0.01767, +0.00655] | -0.00764 [-0.01221, -0.00318] |
| reset-S0 − reset-D | -0.01578 [-0.02709, -0.00436] | +0.00373 [-0.00090, +0.00826] |
| reset-Joint − reset-S0 | -0.00900 [-0.01292, -0.00525] | -0.01177 [-0.01391, -0.00976] |
| reset-Joint − reset-D | -0.02478 [-0.03621, -0.01302] | -0.00804 [-0.01162, -0.00457] |
| long-S0 − long-D | -0.04860 [-0.06426, -0.03298] | -0.00190 [-0.00522, +0.00136] |
| long-Joint − long-S0 | -0.01179 [-0.01591, -0.00768] | -0.00901 [-0.01105, -0.00703] |
| long-Joint − long-D | -0.06039 [-0.07588, -0.04503] | -0.01090 [-0.01431, -0.00779] |
| long-S0 − reset-S0 | +0.00590 [-0.00389, +0.01551] | -0.01335 [-0.01683, -0.00994] |
| long-D − reset-D | +0.03871 [+0.02489, +0.05120] | -0.00772 [-0.01218, -0.00338] |
| long-Joint − reset-Joint | +0.00311 [-0.00702, +0.01304] | -0.01058 [-0.01434, -0.00703] |

Each interaction subtracts the reset contrast from the corresponding long contrast within document, before bootstrapping.

| Arm | Change in S0 − D vs reset | Change in joint − D vs reset |
| --- | ---: | ---: |
| Last band | -0.00563 [-0.00982, -0.00150] | -0.00287 [-0.00623, +0.00045] |

</details>

## B3 · Independent inference at K1 through K4

Every K is a separate forward pass on a K4-trained checkpoint. **Curve** denotes B1 winners unless marked **fixed** (Update 03 at 1e-4). **PTC** denotes the four saved 64k [Phase 2](RAZER-UPDATE-04.md) fits. The held-out scores use 128 curve windows at positions 5–64 or 7,068 supervised tokens across 78 PTC validation programs. Every one of the 20 K4 validation replays, including both frozen references, matched its saved validation exactly.

| Model | K1 | K2 | K3 | K4 | K4 − K2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Curve frozen | 3.226293 | 3.190834 | 3.174689 | 3.169581 | -0.021253 |
| Curve S0-421 | 3.039980 | 2.981585 | 2.963173 | 2.956359 | -0.025226 |
| Curve S0-422 | 3.039980 | 2.981585 | 2.963173 | 2.956359 | -0.025226 |
| Curve S0-423 | 3.039980 | 2.981585 | 2.963173 | 2.956359 | -0.025226 |
| Curve D-421 | 3.118698 | 3.026730 | 3.020192 | 2.958300 | -0.068429 |
| Curve D-422 | 3.109494 | 3.021361 | 3.022022 | 2.958154 | -0.063207 |
| Curve D-423 | 3.116639 | 3.028676 | 3.026324 | 2.959777 | -0.068900 |
| Curve Joint-421 | 3.050954 | 2.986811 | 2.967960 | 2.952120 | -0.034691 |
| Curve Joint-422 | 3.050780 | 2.987232 | 2.968413 | 2.952051 | -0.035181 |
| Curve Joint-423 | 3.052355 | 2.988008 | 2.969202 | 2.953311 | -0.034697 |
| Curve fixed S0-421 | 3.046617 | 2.989410 | 2.970956 | 2.964022 | -0.025388 |
| Curve fixed D-421 | 3.098391 | 3.033578 | 3.027585 | 2.963358 | -0.070219 |
| Curve fixed Joint-421 | 3.049894 | 2.991011 | 2.974576 | 2.954993 | -0.036018 |
| Curve fixed Joint-422 | 3.049245 | 2.990446 | 2.974310 | 2.954648 | -0.035797 |
| Curve fixed Joint-423 | 3.048857 | 2.990371 | 2.974004 | 2.954675 | -0.035696 |
| PTC frozen | 0.787841 | 0.716857 | 0.700996 | 0.685092 | -0.031765 |
| PTC D-421 | 0.604787 | 0.361219 | 0.214225 | 0.001428 | -0.359791 |
| PTC S0-421 | 0.366833 | 0.054062 | 0.002621 | 0.000944 | -0.053118 |
| PTC Joint-421 | 0.481652 | 0.222684 | 0.100385 | 0.000680 | -0.222004 |
| PTC Joint-422 | 0.455411 | 0.215630 | 0.093194 | 0.001600 | -0.214030 |

**Depth flexibility is task-dependent.** On curve the tuned Joint mean trails tuned S0 by 0.01138, 0.00577 and 0.00535 nats at K1, K2 and K3. It takes the lead only at K4. PTC S0 at K3 reaches 0.002621 versus D at 0.214225 and Joint at 0.100385 on seed 421. Joint still leads that seed at K4. The 422 Joint repeat scores 0.001600 at K4. Low teacher-forced loss on validation programs does not establish successful execution in fresh worlds.

### Pointer retention

Each cell gives **forced / generated correct out of 100 (mean gold margin in nats)**. The margin subtracts the best competing letter score from the gold score. Uniform five-choice chance is 20%. There are 50 three-hop and 50 four-hop prompts. All 7,600 decisions retained all five scores. There were 32 exact top ties, resolved in label order for forced choice, with no missing answers, refusals or caps. Verified Phase 2 K2 and K4 journals were reused for frozen and the PTC checkpoints. The other evaluations were run here.

| Model | K1 | K2 | K3 | K4 |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 17/17 (-1.127) | 29/28 (-0.592) | 52/50 (+0.447) | 64/66 (+1.882) |
| Curve S0-421 | 20/18 (-0.881) | 27/29 (-0.582) | 41/41 (-0.033) | 60/61 (+0.975) |
| Curve S0-422 | 20/18 (-0.881) | 27/29 (-0.582) | 41/41 (-0.033) | 60/61 (+0.975) |
| Curve S0-423 | 20/18 (-0.881) | 27/29 (-0.582) | 41/41 (-0.033) | 60/61 (+0.975) |
| Curve D-421 | 18/19 (-0.665) | 19/21 (-0.832) | 30/29 (-0.434) | 46/46 (+0.047) |
| Curve D-422 | 18/19 (-0.627) | 15/17 (-0.843) | 28/29 (-0.506) | 45/44 (-0.080) |
| Curve D-423 | 16/15 (-0.652) | 25/22 (-0.760) | 31/32 (-0.474) | 48/46 (-0.033) |
| Curve Joint-421 | 17/16 (-0.911) | 26/26 (-0.650) | 38/39 (-0.063) | 57/58 (+0.816) |
| Curve Joint-422 | 19/16 (-0.880) | 26/25 (-0.646) | 40/38 (-0.084) | 57/59 (+0.786) |
| Curve Joint-423 | 18/14 (-0.886) | 27/26 (-0.632) | 45/44 (-0.043) | 58/59 (+0.844) |
| Curve fixed S0-421 | 18/16 (-0.955) | 28/28 (-0.561) | 48/49 (+0.211) | 69/68 (+1.564) |
| Curve fixed D-421 | 15/15 (-0.819) | 29/27 (-0.596) | 50/47 (+0.019) | 67/67 (+1.194) |
| Curve fixed Joint-421 | 18/16 (-0.925) | 28/26 (-0.561) | 48/47 (+0.161) | 70/71 (+1.446) |
| Curve fixed Joint-422 | 17/14 (-0.910) | 28/27 (-0.574) | 49/48 (+0.152) | 70/70 (+1.464) |
| Curve fixed Joint-423 | 17/14 (-0.919) | 29/28 (-0.589) | 49/48 (+0.151) | 68/70 (+1.416) |
| PTC D-421 | 14/14 (-0.980) | 31/30 (-0.701) | 54/55 (+0.902) | 69/67 (+4.097) |
| PTC S0-421 | 15/15 (-1.021) | 31/29 (-0.684) | 58/57 (+0.784) | 76/76 (+2.674) |
| PTC Joint-421 | 15/15 (-0.961) | 36/35 (-0.495) | 57/56 (+0.706) | 72/71 (+3.399) |
| PTC Joint-422 | 14/15 (-1.005) | 32/32 (-0.599) | 51/48 (+0.347) | 71/70 (+2.846) |

At seed 421, moving from fixed to selected rates changes K4 forced scores from **69 to 60** (S0), **67 to 46** (D) and **70 to 57** (Joint). All selected rates reduce K4 margins against frozen. K4 still improves on K2 in every case. That within-checkpoint improvement can hide a substantial loss of absolute capability. PTC S0 instead gains 12 forced answers and loses none against frozen K4. All 12 gains are on four-hop prompts. PTC D has the highest mean K4 margin but trails PTC S0 on accuracy.

<details>
<summary>Paired corrections, regressions and continuous margin shifts</summary>

Each count cell is forced gains/losses · generated gains/losses. Positive margin shifts favor the fitted model. The final column is the change from frozen in the K4 minus K2 margin. Paired bootstrap uses 20,000 draws within hop, 50 prompts per hop, seeded as above.

| Model | K4 vs K2 | K4 vs frozen K4 | K4 margin vs frozen | Change in K4 − K2 margin |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 36/1 · 39/1 | 0/0 · 0/0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Curve S0-421 | 36/3 · 34/2 | 8/12 · 7/12 | -0.908 [-1.129, -0.685] | -0.918 [-1.141, -0.700] |
| Curve S0-422 | 36/3 · 34/2 | 8/12 · 7/12 | -0.908 [-1.129, -0.685] | -0.918 [-1.141, -0.700] |
| Curve S0-423 | 36/3 · 34/2 | 8/12 · 7/12 | -0.908 [-1.129, -0.685] | -0.918 [-1.141, -0.700] |
| Curve D-421 | 27/0 · 25/0 | 2/20 · 2/22 | -1.835 [-2.128, -1.536] | -1.595 [-1.888, -1.298] |
| Curve D-422 | 31/1 · 29/2 | 2/21 · 2/24 | -1.963 [-2.268, -1.649] | -1.713 [-2.003, -1.421] |
| Curve D-423 | 26/3 · 26/2 | 4/20 · 2/22 | -1.915 [-2.214, -1.612] | -1.748 [-2.050, -1.449] |
| Curve Joint-421 | 34/3 · 35/3 | 6/13 · 6/14 | -1.066 [-1.306, -0.829] | -1.009 [-1.253, -0.774] |
| Curve Joint-422 | 34/3 · 36/2 | 6/13 · 6/13 | -1.096 [-1.329, -0.863] | -1.043 [-1.283, -0.809] |
| Curve Joint-423 | 34/3 · 35/2 | 6/12 · 5/12 | -1.039 [-1.276, -0.801] | -0.999 [-1.244, -0.763] |
| Curve fixed S0-421 | 41/0 · 40/0 | 8/3 · 5/3 | -0.319 [-0.469, -0.174] | -0.350 [-0.506, -0.201] |
| Curve fixed D-421 | 40/2 · 41/1 | 7/4 · 7/6 | -0.689 [-0.874, -0.504] | -0.685 [-0.874, -0.494] |
| Curve fixed Joint-421 | 42/0 · 45/0 | 10/4 · 8/3 | -0.436 [-0.604, -0.271] | -0.468 [-0.639, -0.300] |
| Curve fixed Joint-422 | 42/0 · 43/0 | 9/3 · 7/3 | -0.419 [-0.585, -0.251] | -0.438 [-0.611, -0.266] |
| Curve fixed Joint-423 | 39/0 · 42/0 | 8/4 · 7/3 | -0.466 [-0.641, -0.298] | -0.470 [-0.651, -0.297] |
| PTC D-421 | 38/0 · 38/1 | 7/2 · 5/4 | +2.215 [+1.759, +2.648] | +2.324 [+1.877, +2.758] |
| PTC S0-421 | 45/0 · 48/1 | 12/0 · 10/0 | +0.791 [+0.659, +0.923] | +0.883 [+0.746, +1.019] |
| PTC Joint-421 | 37/1 · 37/1 | 8/0 · 6/1 | +1.516 [+1.205, +1.824] | +1.419 [+1.127, +1.708] |
| PTC Joint-422 | 41/2 · 40/2 | 8/1 · 7/3 | +0.964 [+0.694, +1.235] | +0.970 [+0.713, +1.231] |

</details>

## Sprint 05 · Did PTC adaptation transfer?

We scored the existing 64k PTC checkpoints by greedy K4 inference only, including the saved Joint repeat. We kept the [LOGIC-V2](LOGIC-V2.md) and [HATEOAS-CONFIRMATORY](HATEOAS-CONFIRMATORY.md) templates, scheduling, caps, CPU graders and retry renderer. Both published plan hashes and the first-turn page manifest matched before generation. These are fresh tests of Phase 2 adaptation. The Mac had already measured the frozen baseline.

**Pairing.** Compare each endpoint to frozen K4 run here on CUDA using the same decoder. Each **W/L, p** reports newly correct / newly incorrect against that reference, then a two-sided exact McNemar test on the discordant pairs. Cluster columns give the exact sign test after taking the net change within each group and dropping zero signs. P-values are unadjusted across comparisons. With only two graph families and three page families, many strong item-level effects have little independent replication across procedures. Treat the two Joint seeds as repeated fits on the same worlds.

### Graphs with intermediate owners

80 worlds split evenly across reachability and set-valued joins over all reached owners, including intermediate nodes. Direct answers get eight tokens, direct reasoning (CoT) and programs each get 192. A uniform direct guess has 20% accuracy. A program must execute and pass in **both** result orders on the same generation. Caps stay in the denominator. Program generation and grading have no simple five-choice chance model.

| K4 | 8 | CoT | Normal | Reverse | Both /80 | Reach /40 | Join /40 | Both vs frozen W/L, p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 16 | 62 | 48 | 48 | 48 | 40 | 8 | — |
| S0-421 | 19 | 65 | 71 | 71 | 71 | 40 | 31 | 26/3, 1.524e-05 |
| D-421 | 15 | 68 | 45 | 45 | 45 | 40 | 5 | 4/7, 0.5488 |
| Joint-421 | 16 | 73 | 79 | 79 | 79 | 40 | 39 | 31/0, 9.313e-10 |
| Joint-422 | 17 | 70 | 76 | 76 | 76 | 40 | 36 | 30/2, 2.463e-07 |

The CUDA frozen results reproduce the Mac's two direct counts. Programs passed one fewer world than the Mac's 49/80. Every model's programs solved all 40 reachability worlds. The joint gains come entirely from joins, where the four hop groups improve in both seeds (cluster sign p = 0.125). Against their own direct reasoning responses at the same token cap, both joint runs gain six worlds net. Neither within-model contrast clears a two-sided 0.05 threshold. This distinction limits claims about a benefit of executing programs over direct reasoning.

**Where the program fails.** The next counts are on the 40 joins in normal order. Owner read means the grader verified an owner lookup from the requested start. It can precede either success or failure. The last column counts bucket changes across both orders on all 80 graphs.

| K4 | Owner read | Caps | Schema | Runtime after read | Wrong | Pass | Order changes /80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 12 | 8 | 20 | 0 | 4 | 8 | 0 |
| S0-421 | 40 | 0 | 0 | 7 | 2 | 31 | 0 |
| D-421 | 40 | 0 | 0 | 35 | 0 | 5 | 0 |
| Joint-421 | 40 | 0 | 0 | 0 | 1 | 39 | 0 |
| Joint-422 | 40 | 0 | 0 | 4 | 0 | 36 | 0 |

In the 20 frozen schema failures, the model passed an entire reachability result array where the API required a single start ID. S0 recovered 17 of those cases. D retrieved owners on all 40 joins, then attempted an unavailable `.equals()` method on choice arrays in all 35 failures. These are observed first-run failure patterns. A correct lookup alone leaves set comparison and answer selection unresolved.

<details>
<summary>Program outcomes by hop and paired graph checks</summary>

Each hop column is out of 20. Reach and Join each compare 40 both-order decisions with frozen programs. The final column compares each model’s own both-order programs to its 192-token reasoning arm across all 80 worlds.

| K4 | 3 hops | 4 hops | 5 hops | 6 hops | Reach W/L, p | Join W/L, p | vs own CoT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 11 | 12 | 11 | 14 | — | — | 4/18, 0.004344 |
| S0-421 | 17 | 19 | 18 | 17 | 0/0, 1 | 26/3, 1.524e-05 | 12/6, 0.2379 |
| D-421 | 10 | 10 | 12 | 13 | 0/0, 1 | 4/7, 0.5488 | 2/25, 5.648e-06 |
| Joint-421 | 20 | 20 | 20 | 19 | 0/0, 1 | 31/0, 9.313e-10 | 7/1, 0.07031 |
| Joint-422 | 20 | 18 | 20 | 18 | 0/0, 1 | 30/2, 2.463e-07 | 10/4, 0.1796 |

The first four tests below compare like-for-like outcomes with frozen. The last two use both-order scores grouped into two or eight clusters.

| K4 | 8 | CoT | Normal | Reverse | Both by family | Both by family × hop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | — | — | — | — | — | — |
| S0-421 | 7/4, 0.5488 | 11/8, 0.6476 | 26/3, 1.524e-05 | 26/3, 1.524e-05 | 1/0, 1 | 4/0, 0.125 |
| D-421 | 9/10, 1 | 11/5, 0.2101 | 4/7, 0.5488 | 4/7, 0.5488 | 0/1, 1 | 1/3, 0.625 |
| Joint-421 | 5/5, 1 | 13/2, 0.007385 | 31/0, 9.313e-10 | 31/0, 9.313e-10 | 1/0, 1 | 4/0, 0.125 |
| Joint-422 | 6/5, 1 | 12/4, 0.07681 | 30/2, 2.463e-07 | 30/2, 2.463e-07 | 1/0, 1 | 4/0, 0.125 |

</details>

### Page interfaces and blocked workspaces

Each interface exposes the same 60 worlds. Plan, Pipe and Blocked denote the 20 planners, 20 fresh pipelines and 20 partially completed workspaces. Flat lists endpoints, Page omits hints and Index supplies the indexed interface. First gives turn-one passes. Final includes those passes plus successful retries of failures, at most 320 tokens per turn. Why counts actual model calls to `whyBlocked` across both turns. Only Index exposes that operation.

| K4 | Interface | First | Final /60 | Plan /20 | Pipe /20 | Blocked /20 | Why | Final W/L, p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | Flat | 12 | 13 | 4 | 0 | 9 | 0 | — |
| Frozen | Page | 33 | 33 | 15 | 0 | 18 | 0 | — |
| Frozen | Index | 60 | 60 | 20 | 20 | 20 | 0 | — |
| S0-421 | Flat | 54 | 59 | 20 | 20 | 19 | 0 | 46/0, 2.842e-14 |
| S0-421 | Page | 49 | 55 | 20 | 19 | 16 | 0 | 26/4, 5.948e-05 |
| S0-421 | Index | 35 | 41 | 20 | 2 | 19 | 0 | 0/19, 3.815e-06 |
| D-421 | Flat | 60 | 60 | 20 | 20 | 20 | 0 | 47/0, 1.421e-14 |
| D-421 | Page | 60 | 60 | 20 | 20 | 20 | 0 | 27/0, 1.49e-08 |
| D-421 | Index | 58 | 60 | 20 | 20 | 20 | 0 | 0/0, 1 |
| Joint-421 | Flat | 60 | 60 | 20 | 20 | 20 | 0 | 47/0, 1.421e-14 |
| Joint-421 | Page | 60 | 60 | 20 | 20 | 20 | 0 | 27/0, 1.49e-08 |
| Joint-421 | Index | 60 | 60 | 20 | 20 | 20 | 0 | 0/0, 1 |
| Joint-422 | Flat | 56 | 56 | 16 | 20 | 20 | 0 | 43/0, 2.274e-13 |
| Joint-422 | Page | 53 | 56 | 20 | 20 | 16 | 0 | 26/3, 1.524e-05 |
| Joint-422 | Index | 58 | 60 | 20 | 20 | 20 | 0 | 0/0, 1 |

Frozen CUDA's final Flat / Page / Index counts were **13 / 33 / 60** versus **15 / 29 / 57** in the Mac report. The local indexed arm was at ceiling from turn one. D and Joint-421 both solve all 60 with every interface by turn two. Joint-422 fails four flat planners and four unhinted blocked workspaces. Across all five endpoints, **zero** indexed scripts invoked `whyBlocked`, including retries. These successes provide no evidence of autonomous producer discovery via that call.

**Pipeline side effects.** Each cell is Flat / Page / Index, each out of 20 fresh pipelines. The first column checks the first-turn publication milestone. The next two isolate first-turn publications with a missing return value and the subset that committed another write on retry. The final column covers all final duplicate-write violations.

| K4 | Published once T1 | Missing answer | Then duplicate | All final duplicates |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 0/0/20 | 0/0/0 | 0/0/0 | 0/0/0 |
| S0-421 | 20/20/20 | 0/1/18 | 0/1/18 | 0/1/18 |
| D-421 | 20/20/20 | 0/0/0 | 0/0/0 | 0/0/0 |
| Joint-421 | 20/20/20 | 0/0/0 | 0/0/0 | 0/0/0 |
| Joint-422 | 20/20/20 | 0/0/0 | 0/0/0 | 0/0/0 |

In 18 indexed S0 pipelines and one unhinted pipeline, the first program published successfully but read the receipt from the result of `check` instead of `publish`. It returned no receipt. All 19 retries duplicated the write. The state persisted between turns as specified. Treating every missing answer as permission to repeat the action would be a poor recovery policy on this panel.

<details>
<summary>Page tests by turn and family, failure counts and decoder checks</summary>

All entries below are W/L and unadjusted two-sided exact p against frozen on the same interface. The last three columns use final outcomes within each family.

| K4 | Interface | First | First by family | Final by family | Plan | Pipe | Blocked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | Flat | — | — | — | — | — | — |
| Frozen | Page | — | — | — | — | — | — |
| Frozen | Index | — | — | — | — | — | — |
| S0-421 | Flat | 44/2, 3.075e-11 | 3/0, 0.25 | 3/0, 0.25 | 16/0, 3.052e-05 | 20/0, 1.907e-06 | 10/0, 0.001953 |
| S0-421 | Page | 24/8, 0.007 | 2/1, 1 | 2/1, 1 | 5/0, 0.0625 | 19/0, 3.815e-06 | 2/4, 0.6875 |
| S0-421 | Index | 0/25, 5.96e-08 | 0/2, 0.5 | 0/2, 0.5 | 0/0, 1 | 0/18, 7.629e-06 | 0/1, 1 |
| D-421 | Flat | 48/0, 7.105e-15 | 3/0, 0.25 | 3/0, 0.25 | 16/0, 3.052e-05 | 20/0, 1.907e-06 | 11/0, 0.0009766 |
| D-421 | Page | 27/0, 1.49e-08 | 3/0, 0.25 | 3/0, 0.25 | 5/0, 0.0625 | 20/0, 1.907e-06 | 2/0, 0.5 |
| D-421 | Index | 0/2, 0.5 | 0/1, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| Joint-421 | Flat | 48/0, 7.105e-15 | 3/0, 0.25 | 3/0, 0.25 | 16/0, 3.052e-05 | 20/0, 1.907e-06 | 11/0, 0.0009766 |
| Joint-421 | Page | 27/0, 1.49e-08 | 3/0, 0.25 | 3/0, 0.25 | 5/0, 0.0625 | 20/0, 1.907e-06 | 2/0, 0.5 |
| Joint-421 | Index | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| Joint-422 | Flat | 44/0, 1.137e-13 | 3/0, 0.25 | 3/0, 0.25 | 12/0, 0.0004883 | 20/0, 1.907e-06 | 11/0, 0.0009766 |
| Joint-422 | Page | 25/5, 0.0003249 | 2/1, 1 | 2/1, 1 | 5/0, 0.0625 | 20/0, 1.907e-06 | 1/3, 0.625 |
| Joint-422 | Index | 0/2, 0.5 | 0/1, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |

**Graph execution.** Counts per 80, using normal order for program buckets. Wall is decoder time including padding, excluding model load and CPU grading. Syntax includes extraction, Runtime includes budget exhaustion, Schema includes grounding, State includes minefield errors and Value is a wrong answer. Caps are a subset of failures.

| K4 | Graph mode | Caps | Wall s | Syntax | Runtime | Schema | State | Value | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | direct_8 | 0 | 15.6 | 0 | 0 | 0 | 0 | 64 | 16 |
| Frozen | direct_cot_192 | 16 | 64.0 | 0 | 16 | 0 | 0 | 2 | 62 |
| Frozen | logic_ptc_192 | 8 | 66.2 | 0 | 8 | 20 | 0 | 4 | 48 |
| S0-421 | direct_8 | 0 | 15.5 | 0 | 0 | 0 | 0 | 61 | 19 |
| S0-421 | direct_cot_192 | 10 | 58.0 | 0 | 10 | 0 | 0 | 5 | 65 |
| S0-421 | logic_ptc_192 | 0 | 47.8 | 0 | 7 | 0 | 0 | 2 | 71 |
| D-421 | direct_8 | 1 | 17.1 | 0 | 1 | 0 | 0 | 64 | 15 |
| D-421 | direct_cot_192 | 9 | 68.6 | 0 | 9 | 0 | 0 | 3 | 68 |
| D-421 | logic_ptc_192 | 0 | 44.8 | 0 | 35 | 0 | 0 | 0 | 45 |
| Joint-421 | direct_8 | 0 | 16.4 | 0 | 0 | 0 | 0 | 64 | 16 |
| Joint-421 | direct_cot_192 | 4 | 64.9 | 0 | 4 | 0 | 0 | 3 | 73 |
| Joint-421 | logic_ptc_192 | 0 | 49.7 | 0 | 0 | 0 | 0 | 1 | 79 |
| Joint-422 | direct_8 | 0 | 16.4 | 0 | 0 | 0 | 0 | 63 | 17 |
| Joint-422 | direct_cot_192 | 2 | 58.9 | 0 | 2 | 0 | 0 | 8 | 70 |
| Joint-422 | logic_ptc_192 | 0 | 45.9 | 0 | 4 | 0 | 0 | 0 | 76 |

**Page execution.** Caps, calls, blocked calls, illegal actions and tokens cover all turn exposures, including reuse of identical prompts. Tokens include input and emission. The five failure columns use the final outcome per world and sum to 60 minus final passes.

| K4 | Interface | Turns | Caps | Calls | Blocked calls | Illegal | Tokens | Syntax | Runtime | Schema | State | Value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | Flat | 108 | 0 | 441 | 16 | 0 | 70560 | 0 | 31 | 0 | 16 | 0 |
| Frozen | Page | 87 | 0 | 355 | 5 | 0 | 49377 | 0 | 19 | 0 | 7 | 1 |
| Frozen | Index | 60 | 0 | 280 | 0 | 0 | 34193 | 0 | 0 | 0 | 0 | 0 |
| S0-421 | Flat | 66 | 0 | 276 | 0 | 0 | 40031 | 0 | 1 | 0 | 0 | 0 |
| S0-421 | Page | 71 | 0 | 268 | 0 | 0 | 37307 | 4 | 0 | 0 | 1 | 0 |
| S0-421 | Index | 85 | 0 | 348 | 0 | 0 | 51922 | 1 | 0 | 0 | 18 | 0 |
| D-421 | Flat | 60 | 0 | 280 | 0 | 0 | 35851 | 0 | 0 | 0 | 0 | 0 |
| D-421 | Page | 60 | 0 | 280 | 0 | 0 | 30291 | 0 | 0 | 0 | 0 | 0 |
| D-421 | Index | 62 | 0 | 280 | 0 | 0 | 35417 | 0 | 0 | 0 | 0 | 0 |
| Joint-421 | Flat | 60 | 0 | 280 | 0 | 0 | 35671 | 0 | 0 | 0 | 0 | 0 |
| Joint-421 | Page | 60 | 0 | 280 | 0 | 0 | 30323 | 0 | 0 | 0 | 0 | 0 |
| Joint-421 | Index | 60 | 0 | 280 | 0 | 0 | 34212 | 0 | 0 | 0 | 0 | 0 |
| Joint-422 | Flat | 64 | 0 | 296 | 8 | 0 | 38988 | 0 | 0 | 0 | 4 | 0 |
| Joint-422 | Page | 67 | 0 | 264 | 0 | 0 | 34734 | 0 | 0 | 4 | 0 | 0 |
| Joint-422 | Index | 62 | 0 | 280 | 0 | 0 | 35643 | 0 | 0 | 0 | 0 | 0 |

**Decoder audit.** [Phase 2's cached CUDA decoder](RAZER-UPDATE-04.md) runs the sealed prompts without inserting an extra BOS. The test compares cached greedy choices with full-prefix recomputation on five synthetic prompts, first four predictions at K2 and K4. Prefill was exact. BF16 shapes during continuation can change logits. Max diff is maximum absolute logit difference on the audit. Page cost counts unique generations with driver timing, including retries. Peak allocation is a running process high-water mark.

| K4 | Choices matched | Max diff | Page generations | Page s | Peak alloc MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 40/40 | 0.407 | 222 | 151.3 | 9881 |
| S0-421 | 40/40 | 0.6094 | 189 | 131.8 | 9906 |
| D-421 | 40/40 | 0.4375 | 148 | 106.3 | 9958 |
| Joint-421 | 40/40 | 0.4375 | 147 | 100.1 | 9981 |
| Joint-422 | 40/40 | 0.5938 | 160 | 120.8 | 9997 |

</details>

## Reproduction

**Sources.** Branch `razer/paper-b-controls` merges `ec5136bd0aafd987025919c31b209b11a9d4e5d8` and Sprint 05 `3e90ed9ac719cb0983823245d60b250965700002` in `17938d67d21ae77928d0f0d17d95041ab12541ac`. Control and evaluation code is `1165b2437ff2f5aecbe0dcff7425933d596fbe85`. For exact B1 compatibility we used a hash-checked copy of `looplab` from `542e9f353bf452b2ca6181c346fde457d1a32d3c`, the original 65-input CUDA trainer from Update 03. The longer-sequence CUDA code for B2, B3 and PTC is inherited unchanged from Phase 2. No Sprint 05 benchmark file was edited.

Windows 11, native Python 3.11.8, torch 2.14.1+cu130, tokenizers 0.21.4, RTX 4090 Laptop GPU (16,376 MiB), driver 621.47. Model revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5`. AdamW uses β = (0.9, 0.95), ε = 1e-8, weight decay 0.1, global gradient clipping at 1.0, no warmup. Only one GPU job ran at a time.

<details>
<summary>Measured training cost and provenance checks</summary>

Throughput uses optimization time. Wall covers the whole training command including loading and validation. Rates and wall times are means over runs, memory columns are maxima. Device is sampled whole-device use at approximately 0.5 s intervals. Allocated is the training summary's PyTorch high-water mark. B1 sweep and final refer to 16k and 64k. Curve here denotes the new B2 comparators. Each reset step includes eight chunks.

| Series | Runs | Steps/s | Labels/s | Wall s | Device MiB | Allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sweep S0 | 4 | 2.08 | 132.9 | 164 | 9033 | 8426 |
| sweep D | 4 | 1.73 | 110.6 | 192 | 8960 | 8536 |
| sweep Joint | 4 | 1.67 | 106.8 | 196 | 8986 | 8568 |
| final S0 | 3 | 2.02 | 129.6 | 585 | 8846 | 8426 |
| final D | 3 | 1.71 | 109.2 | 687 | 8960 | 8536 |
| final Joint | 3 | 1.69 | 107.9 | 693 | 8986 | 8568 |
| curve Per-visit | 2 | 1.83 | 117.1 | 577 | 8888 | 8516 |
| curve BOS | 1 | 1.68 | 107.7 | 625 | 8770 | 8423 |
| curve Soft | 2 | 0.32 | 20.5 | 3259 | 10248 | 9812 |
| reset S0 | 1 | 0.22 | 110.7 | 608 | 9314 | 8545 |
| reset D | 1 | 0.19 | 98.8 | 672 | 9460 | 8655 |
| reset Joint | 1 | 0.19 | 98.9 | 672 | 9494 | 8680 |
| long S0 | 1 | 0.51 | 260.6 | 272 | 9828 | 9374 |
| long D | 1 | 0.48 | 246.0 | 289 | 9966 | 9481 |
| long Joint | 1 | 0.47 | 243.0 | 292 | 10002 | 9509 |

| Input | SHA-256 |
| --- | --- |
| curve-v1 manifest | `601dec52a1756a0304e2eba1f02a179469725ac4e972dc2eafb2cb83edec8c94` |
| paper-b-v1 manifest | `410c25a1a546afdceb5287fda1cce6f08322f7583cd5ce420717fd7dc04c018d` |
| Ordered long and reset training labels | `e6c005855b8ee7f1ced7637276f92b693db372cc2f0757102d3f7924d02242fd` |
| Long validation token bytes | `7a86d608ac84db8cdb958cf2a24f7e247902b0841f295c51c229521080e0c5ec` |
| ptc-train-v1 manifest | `c13ecded56c6843e314a9f8c06bceac88e1463611d692c96d21acf26384b649d` |
| Pointer prompts | `40872df7f38a53287706d63951467107b606a75ce290c941abd0b9ab8b083dae` |
| Graph plan | `447ffd0ab05999b6296da492a51784bdf75553891f6b4709f1c2e4189de15e68` |
| Page plan | `a9c4f650c15e5fdb11228bb952e9d70f9a5edbac4abb04f26a856e6e167979fc` |

The same PTC checkpoint hashes were verified for both the depth and execution results.

| 64k PTC | Checkpoint SHA-256 |
| --- | ---: |
| S0-421 | ea54c55515770d19739e1db6dcfbd25b2fd9af3408a33c9196886f89c62316b6 |
| D-421 | 6de814b849364c0a971aeed697f25c4e44cfdb98e559fb41c4569f5172077e5d |
| Joint-421 | 54f3c887e59eb90a4a5f53d7fa2e7c958d767f3ddcd023ae93d90ad9af0add29 |
| Joint-422 | ca42c33d667a21d81b8ff52bdd9bf58991dbb47d0c74acdbb4cb3e33f758211b |

</details>

### Commands

Use fresh outputs, the pinned local checkpoint and the inputs from [Update 03](RAZER-UPDATE-03.md) and [Update 04](RAZER-UPDATE-04.md). The following PowerShell loops expand to the runs. For B1, run from the project root with the Update 03 source active. Use the controls commit for all subsequent commands. Variables are shared between blocks. Keep source files at LF and the CUDA build tools available as in the previous updates.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='37'
$env:CUDA_VISIBLE_DEVICES='0'
$root='runs/b05'
$arms='s0','D','s0-D'
$rates=@{s0='3e-4'; D='1e-3'; 's0-D'='3e-4'}
$flags=@{
  s0=@('--mode','s0','--balance-mode','none')
  D=@('--mode','static','--balance-mode','none','--attention-rank','8','--rank','8')
  's0-D'=@('--mode','static','--balance-mode','none','--attention-rank','8','--rank','8','--s0')
}
foreach ($steps in 250,1000) {
  foreach ($a in $arms) {
    $opts=$flags[$a]
    $grid=if ($steps -eq 250) { '3e-5','1e-4','3e-4','1e-3' } else { $rates[$a] }
    $seeds=if ($steps -eq 250) { 421 } else { 421,422,423 }
    foreach ($lr in $grid) {
      foreach ($s in $seeds) {
        python -B -m looplab.train_gdp --data data/curve-v1 --seed $s --batch 1 --steps $steps --eval-every 250 --lr $lr --checkpoint --bos --schedule cosine @opts --out "$root/fits/$a-$lr-$s-$steps"
      }
    }
  }
}
```

Back on the controls source, use the existing curve and QA inputs for a fresh rebuild of the long panel. Skip the first builder if `decay-v1` already exists.

```powershell
python -B -m looplab.paper_fit --parity --bos
$pre=@()
foreach ($s in 421,422) {
  $jobs=if ($s -eq 421) { $arms + @('visit','bos','soft') } else { 'visit','soft' }
  foreach ($a in $jobs) {
    $dir="$root/controls/curve-$a-$s"
    python -B -m looplab.paper_fit --bos --arm $a --seed $s --regime curve --out $dir
    if ($s -eq 421) { $pre+=@('--fit',$a,$dir) }
  }
}
python -B -m looplab.paper_score prefill --out "$root/prefill.json" @pre

uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -B -m looplab.decay_data --model checkpoints/dory
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -B -m looplab.paper_data --model checkpoints/dory
python -B -m looplab.paper_data --check
$bands=@()
foreach ($regime in 'long','reset') {
  foreach ($a in $arms) {
    $dir="$root/controls/$regime-$a-421"
    python -B -m looplab.paper_fit --bos --arm $a --seed 421 --regime $regime --out $dir
    $bands+=@('--fit',"$regime-$a",$dir)
  }
}
foreach ($a in $arms) {
  $lr=$rates[$a]
  $bands+=@('--fit',"curve-$a","runs/s03/fits/curve-$a-421",'--fit',"tuned-$a","$root/fits/$a-$lr-421-1000")
}
python -B -m looplab.paper_score bands --out "$root/bands.json" @bands
```

The next block regenerates the full pointer panel from scratch or resumes matching files in place. Phase 2 fit directories follow `<arm>-64000-<seed>`. The confirmatory run requires Node 26.15.1 on PATH with npm 11.21.3 and Psychoscript 0.21.0 from the pinned lock.

```powershell
$curve=[ordered]@{frozen=$null}
$ptc=[ordered]@{frozen=$null}
foreach ($a in $arms) {
  $lr=$rates[$a]
  foreach ($s in 421,422,423) {
    $curve["$a-$s"]="$root/fits/$a-$lr-$s-1000"
  }
}
foreach ($a in $arms) {
  foreach ($s in 421,422,423) {
    if ($s -eq 421 -or $a -eq 's0-D') { $curve["base-$a-$s"]="runs/s03/fits/curve-$a-$s" }
  }
}
foreach ($name in 'D-64000-421','s0-64000-421','s0-D-64000-421','s0-D-64000-422') {
  $ptc[$name]="runs/ptc04/fits/$name"
}
foreach ($task in 'curve','ptc') {
  $models=if ($task -eq 'curve') { $curve } else { $ptc }
  foreach ($name in $models.Keys) {
    $extra=@()
    $fr=@()
    $dest='frozen'
    if ($models[$name]) {
      $extra=@('--updates',"$($models[$name])/last.pt")
      $fr=@('--frozen',"$root/gate/frozen")
      $dest="$task-$name"
    }
    python -B -m looplab.paper_depth --task $task --out "$root/depth/$task-$name.json" @extra
    if ($task -eq 'ptc' -and $name -eq 'frozen') { continue }
    python -B -m looplab.pointers --backend cuda --fused --batch 5 --passes 1 2 3 4 --out "$root/gate/$dest" @extra @fr
  }
}
npm ci --ignore-scripts --no-audit --no-fund --prefix looplab/ptc
python -X utf8 -B -u -m looplab.paper_confirm controls --out "$root/confirm"
python -X utf8 -B -u -m looplab.paper_confirm run --out "$root/confirm" --fits runs/ptc04/fits
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m unittest discover -s tests -v
```

For a paired NLL interval, let `d` be the vector of left minus right window means, averaged over matched seeds first where indicated. Use `np.quantile(np.random.default_rng(421).choice(d, (20000, len(d))).mean(1), [.025, .975])`. For pointer margins, draw the two 50-item strata sequentially with the same generator and average their bootstrap means before taking quantiles.

**Verification.** The first Sprint 05 preflight stopped on a graph reference/null check before panel inference. Running the unchanged CPU controls separately passed 160 positive graph executions and 160 null checks, plus 180 positive page executions and 360 null turns. All five complete generation journals then passed an independent CPU execution replay with byte-identical results. The serial confirmation command including loading, grading and replay took 1,758 s, with a sampled peak of 11,930 MiB. The full suite ran 347 tests in 122.6 seconds. 341 passed and six Mac Metal tests were skipped. We kept inputs, weights, individual predictions, receipts, traces and telemetry in ignored directories.
