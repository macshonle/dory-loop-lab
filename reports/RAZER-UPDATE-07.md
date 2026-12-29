# Razer update 07 · Can separate learning rates rescue Qwen S0 + D?

**Outcome 2 for joint transfer, with a clear recovery in text retention.** Lowering the S0 rate fixed the large text-loss increases after PTC training for both Joint seeds. It did not produce a reliable Joint advantage on execution. On ordinary text, **S0 alone led**. Joint beat D numerically in all three seeds, with a paired window interval spanning zero.

| Main result | B5.3 or earlier text baseline | B5.4 |
| --- | ---: | ---: |
| Joint − D, 5–64, scored without EOT | +0.00770 | −0.00287 |
| Joint PTC /172, seeds 421 / 422 | 82 / 68 | 31 / 86 |
| Joint LOGIC-V2 /80, both orders | 54 / 75 | 54 / 31 |
| Joint supplied programs /84 | 56 / 60 | 84 / 60 |
| Joint 512-token drift without EOT | +1.60505 / +0.85951 | +0.01057 / +0.00578 |

The strongest inference for Paper B is that the shared-rate recipe understated Qwen's retention and the original boundary-sensitive result understated the potential of S0 alone. **The Dory advantage from combining S0 with D did not replicate consistently under the specified Qwen rates.** These runs address the rate-mismatch objection for the requested recipe. They cannot isolate architecture as the cause or rule out other rate pairs.

## What changed since [Update 06](RAZER-UPDATE-06.md)

Single-pass Qwen3.5-4B, the same frozen BF16 text weights with the 48 original FP32 tensors, no quantization, no MTP or vision. S0 updates all 24 initial GatedDeltaNet states (12,582,912 FP32 values). D adds unscaled rank-8 LoRA to gate, up and down projections in all 32 MLPs (9,043,968 FP32 values). Joint trains both (21,626,880). We retained one global gradient clip at norm 1, with one AdamW group per active component when using overrides. Each group multiplies its own peak LR by the same cosine factor. The last scheduled rate is zero.

- **B5.4a** removes the synthetic end-of-text (EOT) delimiter during both text training and scoring. We swept lower state rates, kept D at the requested 3e-4 and used the two component rates together in Joint.
- **B5.4b** changes only the state rate in the Joint vs B5.3 Joint comparisons. D stays at 1e-4. Native non-thinking chat, masking, data, seeds and decoding all stay fixed.
- No panels were added. LOGIC-V2 retains the same 80 worlds, unchanged from B5.3. These worlds remain disjoint from the training pack. Because B5.3 already measured them, this is a paired follow-up on a known panel. We used neither PTC nor graph performance to select a rate.

All 17 fits ran serially on one RTX 4090 Laptop GPU, including four 16k sweep runs and thirteen 64k fits. No 1M training and no HATEOAS or A3 evaluation.

## Gate before any fit

On two real 64-label no-EOT windows the CUDA recurrence matched the chronological PyTorch autograd path **bit for bit** for Joint at peaks 1e-5 and 3e-4, seed 421. Compared supervised logits, loss, raw and clipped gradients, global norm, updated tensors, both AdamW moments and a third-window readout. The zero-edit first logits also matched frozen. This tests the first two steps of the 1,000-step schedule. A fresh frozen run reproduced all 128 unprefixed B5.3 validation vectors exactly.

| Step | S0 LR | D LR | NLL | Pre-clip norm |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1e-5 | 3e-4 | 2.685607 | 60.83540 |
| 2 | 9.99997528e-6 | 2.99999258e-4 | 3.601991 | 110.24196 |

## B5.4a · Text without EOT

**S0 selected 1e-5 inside the sweep.** Four fresh 250-update fits, seed 421, ranked on 5–64 NLL. Lower is better. This removes the lower-edge ambiguity for this grid, boundary and budget.

| S0 LR | 5–64 | 33–64 | 1–4 |
| --- | ---: | ---: | ---: |
| 1e-6 | 2.97452 | 2.68434 | 5.04495 |
| 3e-6 | 2.94271 | 2.66349 | 4.94387 |
| 1e-5 | 2.92549 | 2.65554 | 4.87707 |
| 3e-5 | 2.93282 | 2.66315 | 4.87450 |

**64k restarts.** Seed cells give 5–64 / 33–64 NLL in nats per Qwen token. D uses 3e-4. S0 uses 1e-5. Joint uses both. Each restart consumes 1,000 windows of 64 adjacent predictions from the Qwen-tokenized curve-v1 prefix. Removing EOT takes 65 model inputs down to 64 and keeps all 64 original labels. S0's zero initialization and fixed example order again produce one distinct trajectory across three runs. The LoRA seeds change the A factors.

| Model | 421 | 422 | 423 | Mean 5–64 | Mean 33–64 | Mean 1–4 | Mean all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | — | — | — | 3.00772 | 2.70638 | 5.17857 | 3.14340 |
| S0 | 2.91435 / 2.64690 | 2.91435 / 2.64690 | 2.91435 / 2.64690 | 2.91435 | 2.64690 | 4.84481 | 3.03500 |
| D | 2.92155 / 2.65193 | 2.91994 / 2.64948 | 2.91944 / 2.64928 | 2.92031 | 2.65023 | 4.86525 | 3.04187 |
| Joint | 2.91862 / 2.64923 | 2.91623 / 2.64622 | 2.91746 / 2.64708 | 2.91744 | 2.64751 | 4.84338 | 3.03781 |

S0 led on the primary band. Joint improved over D on each of three seeds by 0.00293, 0.00371 and 0.00199 nats. It trailed S0 on the same seeds by 0.00427, 0.00188 and 0.00311. The paired intervals below resolve only S0 vs D among the fitted arms on 5–64, and no fitted-arm contrast on 33–64.

| Left minus right | 5–64 [95%] (wins) | 33–64 [95%] (wins) |
| --- | ---: | ---: |
| S0 − Frozen | -0.09337 [-0.10522, -0.08134] (118) | -0.05948 [-0.07582, -0.04370] (96) |
| D − Frozen | -0.08741 [-0.09850, -0.07654] (122) | -0.05615 [-0.07027, -0.04263] (97) |
| Joint − Frozen | -0.09028 [-0.10299, -0.07754] (121) | -0.05887 [-0.07587, -0.04260] (92) |
| S0 − D | -0.00596 [-0.01174, -0.00022] (71) | -0.00333 [-0.01074, +0.00359] (70) |
| Joint − S0 | +0.00309 [-0.00037, +0.00659] (61) | +0.00061 [-0.00403, +0.00532] (61) |
| Joint − D | -0.00287 [-0.00848, +0.00254] (61) | -0.00272 [-0.00936, +0.00338] (74) |

**Intervals.** Compute left minus right on each matched window. Average seeds within window before resampling. Parentheses count windows with negative differences. Percentile intervals use 20,000 draws of 128 windows with replacement, restarting NumPy `default_rng(421)` per contrast. Long-panel drift uses the same procedure on 32 documents. Intervals are conditional on the selected rates and trained models. They exclude seed and rate-selection uncertainty. The short panel was used for selection and reporting.

### Which change explains the reversal?

The next table compares B5.1 and B5.4a on the **same unprefixed validation inputs**. The first two numerical columns cover 5–64. Δ subtracts B5.1 from B5.4a. The last row is a paired difference of contrasts. These are distinct from the primary EOT-prefixed scores in Update 06.

| Model | B5.1 | B5.4a | Δ 5–64 [95%] | Δ 33–64 [95%] |
| --- | ---: | ---: | ---: | ---: |
| S0 | 2.96446 | 2.91435 | -0.05012 [-0.06002, -0.04029] | -0.03525 [-0.04747, -0.02346] |
| D | 2.94819 | 2.92031 | -0.02788 [-0.03404, -0.02185] | -0.00921 [-0.01573, -0.00273] |
| Joint | 2.95589 | 2.91744 | -0.03845 [-0.04626, -0.03094] | -0.02452 [-0.03387, -0.01532] |
| Joint − D | 0.00770 | -0.00287 | -0.01057 [-0.02029, -0.00096] | -0.01531 [-0.02670, -0.00402] |

D had identical rates and seeds here, so its 0.02788 gain isolates the effect of training without the delimiter for that arm. S0 and Joint changed both training boundary and learning rates. The sign of Joint − D flipped, but attributing the whole shift to decoupling would overstate this design. D's 3e-4 was selected under B5.1's EOT recipe. We did not re-sweep D under the new boundary or run an equal-rate no-EOT Joint. The results address the specific mismatch in the original comparison. They do not establish a globally optimal rate pair.

## B5.4b · Masked PTC adaptation

Exactly 64,000 supervised tokens on the original Qwen re-render of `ptc-train-v1`. One program per update for 694 steps from the 703-program pack (693 whole programs plus 33 labels). The final partial step has zero LR. The 78-program validation NLL weights 7,167 assistant labels equally. All host context, retrievals, prompts and distractors remain masked.

**Conditional decision.** I used the executable A1 program score because B5.3 showed that perfect free answers could coexist with program losses. The rule required at least 75/84 programs and at most +0.05 nats of mean 512-token drift under each boundary. No confidence bound enters the rule.

1. S0 at 1e-5 gave 73 programs and +0.18018 EOT drift. Either failure triggered Fit 2. Its unprefixed drift alone was +0.03837.
2. S0 at 3e-6 gave 84 programs and +0.00196 unprefixed drift, but +0.24368 EOT drift. Neither S0 fit passed the two-boundary rule. **3e-6 was the specified fallback.** Using just unprefixed drift and A1 programs gives the same choice as a pass.
3. Both Joint fits therefore used S0 3e-6 and D 1e-4. These are 33⅓ times apart. Frozen and D are the unchanged B5.3 controls. The gate is also shown for D and Joint as a diagnostic.

### Retention

Each raw NLL covers 1–512 including the first four positions. Δ is adapted minus frozen at the same boundary. Positive means worse. No EOT is the native contiguous-text condition. EOT prepends one `<|endoftext|>` and drops its logit.

| Endpoint | No EOT | Δ [95%] | EOT | Δ [95%] | Gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2.59321 | — | 2.93424 | — | — |
| D-421 | 2.59790 | +0.00469 [+0.00308, +0.00638] | 2.93091 | -0.00333 [-0.00864, +0.00233] | Fail |
| S0-421-1e-5 | 2.63158 | +0.03837 [+0.02683, +0.05550] | 3.11442 | +0.18018 [+0.10218, +0.25500] | Fail |
| S0-421-3e-6 | 2.59517 | +0.00196 [+0.00022, +0.00362] | 3.17793 | +0.24368 [+0.19710, +0.29120] | Fail |
| Joint-421-3e-6 | 2.60378 | +0.01057 [+0.00788, +0.01324] | 2.88544 | -0.04881 [-0.08735, -0.01578] | Pass |
| Joint-422-3e-6 | 2.59899 | +0.00578 [+0.00354, +0.00810] | 2.86917 | -0.06508 [-0.10446, -0.02989] | Fail |

In the following retention and execution tables, W/L, p denotes gains/losses against the column reference and the exact two-sided McNemar p-value. A1 has 64 original and 20 edited snapshots. Forced, Free and Program are separate scores out of 84. The three pair columns require success on **both** worlds of an edit pair out of 20 in the same format. The last column groups supplied program changes by property.

| Endpoint | Forced | Free | Program | F pairs | Free pairs | P pairs | Program vs Frozen | Program vs D | Properties vs Frozen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 80 | 84 | 84 | 16 | 20 | 20 | — | 23/0, 2.384e-07 | — |
| D-421 | 81 | 84 | 61 | 17 | 20 | 20 | 0/23, 2.384e-07 | — | 0/1, 1 |
| S0-421-1e-5 | 81 | 84 | 73 | 17 | 20 | 16 | 0/11, 0.0009766 | 20/8, 0.0357 | 0/5, 0.0625 |
| S0-421-3e-6 | 78 | 84 | 84 | 15 | 20 | 20 | 0/0, 1 | 23/0, 2.384e-07 | 0/0, 1 |
| Joint-421-3e-6 | 84 | 84 | 84 | 20 | 20 | 20 | 0/0, 1 | 23/0, 2.384e-07 | 0/0, 1 |
| Joint-422-3e-6 | 82 | 84 | 60 | 18 | 20 | 20 | 0/24, 1.192e-07 | 0/1, 1 | 0/1, 1 |

Both Joint seeds cleared the text threshold with either boundary. Only 421 passed the full gate. All 24 supplied program losses on seed 422 were on the post-cutoff USGS property. D lost 23 cases of that same property. All 24 supplied program failures on 422 involved unknown identifiers. This concentration explains how item-level exact tests against Frozen can look decisive while a property-level sign test has only one discordant cluster. No supplied generation hit the cap.

### Autonomous execution

Each endpoint uses the same native chat template with `enable_thinking=False`, greedy single-pass decoding, up to eight prompts per batch and a 1,024-token generation cap. Zero-shot PTC includes 48 development cases and 124 evaluation trials. Switch requires both worlds verified out of 20. Accuracy is counted on the original endpoints with no program repair.

**Statistical scope.** Exact tests use discordant trials without multiple-testing adjustment. Grouped tests use signs of net changes per cluster, dropping ties. Multiple trials share procedures, prompts and subjects.

| Endpoint | Masked NLL | Dev /48 | Eval /124 | All /172 | Switch /20 | vs Frozen | vs D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.687499 | 0 | 0 | 0 | 0 | — | 0/92, 4.039e-28 |
| D-421 | 0.000047 | 30 | 62 | 92 | 20 | 92/0, 4.039e-28 | — |
| S0-421-1e-5 | 0.000058 | 16 | 32 | 48 | 10 | 48/0, 7.105e-15 | 0/44, 1.137e-13 |
| S0-421-3e-6 | 0.003117 | 14 | 4 | 18 | 1 | 18/0, 7.629e-06 | 3/77, 1.413e-19 |
| Joint-421-3e-6 | 0.000190 | 27 | 4 | 31 | 2 | 31/0, 9.313e-10 | 0/61, 8.674e-19 |
| Joint-422-3e-6 | 0.000013 | 31 | 55 | 86 | 18 | 86/0, 2.585e-26 | 1/7, 0.07031 |

| Endpoint | PopQA /20 | USGS /24 | Edits /40 | Dev lookup /32 | Held lookup /24 | Dev workflow /16 | Held workflow /16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| D-421 | 20 | 0 | 40 | 14 | 0 | 16 | 2 |
| S0-421-1e-5 | 12 | 0 | 20 | 12 | 0 | 4 | 0 |
| S0-421-3e-6 | 1 | 0 | 2 | 13 | 1 | 1 | 0 |
| Joint-421-3e-6 | 0 | 0 | 4 | 11 | 0 | 16 | 0 |
| Joint-422-3e-6 | 19 | 0 | 36 | 15 | 0 | 16 | 0 |

**A recurring query-format error explains most of the seed gap.** Joint-421 issued 54 queries with the correct entity and property IDs but no space between the property ID and `?value`. The [fixture grammar](../looplab/ptc/lookups.py) requires that separator. These were 37 distinct scripts spanning 20 PopQA trials and 17 original/edited pairs. All 54 requests were rejected. Joint-422 had zero such failures. This is a diagnosis of the recorded tool calls. We did not edit or rescore any output.

Joint-422 gained 55 trials over 421 without losing any. It solved 51 of the 54 trials affected by the missing separator on 421. Against D, it gained one trial and lost seven. Joint-421 gained none and lost 61. Grouping by family and procedure template gives 1/2 (p = 1) and 0/4 (p = 0.125) respectively against D. Neither Joint fit passed any of the 40 held-out non-store fixtures. The tiny masked validation losses are poor guides to this transfer.

### LOGIC-V2

Normal and Reversed execute the same generated script in two orders. The primary score requires both orders per world. Reach and Join also require both. Flips count worlds whose pass/fail status changed between orders. The last two columns compare strict scores to both controls.

| Endpoint | Reach /40 | Join /40 | Normal | Reversed | Both /80 | Flips | vs Frozen | vs D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 31 | 32 | 63 | 63 | 63 | 0 | — | 24/11, 0.04096 |
| D-421 | 40 | 10 | 50 | 50 | 50 | 0 | 11/24, 0.04096 | — |
| S0-421-1e-5 | 40 | 25 | 65 | 65 | 65 | 0 | 13/11, 0.8388 | 19/4, 0.002599 |
| S0-421-3e-6 | 29 | 19 | 48 | 48 | 48 | 0 | 10/25, 0.01667 | 15/17, 0.8601 |
| Joint-421-3e-6 | 40 | 14 | 54 | 54 | 54 | 0 | 12/21, 0.1628 | 11/7, 0.4807 |
| Joint-422-3e-6 | 31 | 0 | 31 | 31 | 31 | 0 | 8/40, 3.305e-06 | 0/19, 3.815e-06 |

The final two columns below group by family × hop (eight clusters). The two families alone offer very little independent replication.

| Endpoint | Reach vs Frozen | Join vs Frozen | Reach vs D | Join vs D | Grouped vs Frozen | Grouped vs D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | — | — | 0/9, 0.003906 | 24/2, 1.049e-05 | — | 4/3, 1 |
| D-421 | 9/0, 0.003906 | 2/24, 1.049e-05 | — | — | 3/4, 1 | — |
| S0-421-1e-5 | 9/0, 0.003906 | 4/11, 0.1185 | 0/0, 1 | 19/4, 0.002599 | 3/3, 1 | 4/0, 0.125 |
| S0-421-3e-6 | 6/8, 0.7905 | 4/17, 0.007197 | 0/11, 0.0009766 | 15/6, 0.07835 | 3/5, 0.7266 | 3/2, 1 |
| Joint-421-3e-6 | 9/0, 0.003906 | 3/21, 0.0002772 | 0/0, 1 | 11/7, 0.4807 | 3/4, 1 | 2/2, 1 |
| Joint-422-3e-6 | 8/8, 1 | 0/32, 4.657e-10 | 0/9, 0.003906 | 0/10, 0.001953 | 1/7, 0.07031 | 0/7, 0.01562 |

S0 at 1e-5 led the new checkpoints with 65/80. It beat D on paired worlds (19 gains, four losses, p = 0.002599), with a weaker result by family and hop (p = 0.125). Against Frozen the difference was two net wins (p = 0.8388). It missed both the program and EOT criteria.

Joint-421 gained four net worlds over D. Its 26 join failures comprised 21 parse errors and five runtime failures. Joint-422 lost 19 worlds to D with no gains, including all ten joins solved by D. It passed **zero of 40 joins**. Of its 36 join execution failures, 30 referenced undefined identifiers A or B. Neither Joint seed hit the generation cap on these worlds. No model changed its pass/fail decision between orders.

### Same-seed changes from the 1e-4 state rate

Each arrow compares the prior B5.3 checkpoint to the new fit with the same arm and seed. For Joint, D's LR was held fixed. The two drift columns give 1–512 NLL change relative to the corresponding frozen baseline before and after lowering the S0 rate.

| Endpoint | PTC /172 | Graphs /80 | A1 programs /84 | Δ no EOT | Δ EOT |
| --- | ---: | ---: | ---: | ---: | ---: |
| S0-421-1e-5 | 78 → 48 | 44 → 65 | 2 → 73 | 1.62428 → 0.03837 | 1.60685 → 0.18018 |
| S0-421-3e-6 | 78 → 18 | 44 → 48 | 2 → 84 | 1.62428 → 0.00196 | 1.60685 → 0.24368 |
| Joint-421-3e-6 | 82 → 31 | 54 → 54 | 56 → 84 | 1.60505 → 0.01057 | 1.27518 → -0.04881 |
| Joint-422-3e-6 | 68 → 86 | 75 → 31 | 60 → 60 | 0.85951 → 0.00578 | 0.46769 → -0.06508 |

Joint-421 kept the same graph total with seven gains and seven losses against its old checkpoint. Joint-422 lost 44 worlds with no gains against its old 75/80 result, even as its PTC score grew by 18. This seed dependence matters for the cross-architecture claim. On Dory, [both Joint seeds](RAZER-UPDATE-05.md) beat frozen on these graphs (79 and 76 vs 48). On Qwen, neither decoupled seed beat frozen (54 and 31 vs 63). The models differ in pretraining, recurrence, LoRA placement, tokenizer, and generation budgets. The paper can describe this difference in observed transfer without assigning it to looping or to any one architectural feature.

<details>
<summary>Long-band scores and failure counts</summary>

Absolute NLLs at 512-token validation length. `bare` means no EOT.

| Endpoint | Boundary | 5–64 | 65–128 | 129–256 | 257–512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | bare | 2.90727 | 2.60206 | 2.50256 | 2.52432 |
| Frozen | eot | 3.57407 | 3.04295 | 2.82394 | 2.75790 |
| D-421 | bare | 2.91513 | 2.60540 | 2.50794 | 2.52838 |
| D-421 | eot | 3.55894 | 3.02872 | 2.82174 | 2.75927 |
| S0-421-1e-5 | bare | 2.98086 | 2.64900 | 2.52860 | 2.54680 |
| S0-421-1e-5 | eot | 3.98341 | 3.27324 | 2.98608 | 2.86957 |
| S0-421-3e-6 | bare | 2.90816 | 2.60559 | 2.50371 | 2.52498 |
| S0-421-3e-6 | eot | 3.99031 | 3.35973 | 3.06055 | 2.93885 |
| Joint-421-3e-6 | bare | 2.92170 | 2.61417 | 2.51405 | 2.53344 |
| Joint-421-3e-6 | eot | 3.46752 | 2.95927 | 2.77825 | 2.73259 |
| Joint-422-3e-6 | bare | 2.91210 | 2.61004 | 2.51026 | 2.52910 |
| Joint-422-3e-6 | eot | 3.45107 | 2.95572 | 2.76495 | 2.71604 |

Syntax includes extraction, Runtime includes budgets, Schema includes grounding and State includes minefields. These are mutually exclusive diagnoses. Caps are a separate count included in failures. Graph diagnoses use normal result order.

| Endpoint | Panel | Caps | Syntax | Runtime | Schema | State | Wrong | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | PTC | 4 | 14 | 14 | 99 | 28 | 17 | 0 |
| Frozen | Graph | 0 | 0 | 0 | 9 | 0 | 8 | 63 |
| D-421 | PTC | 0 | 9 | 38 | 19 | 4 | 10 | 92 |
| D-421 | Graph | 0 | 3 | 27 | 0 | 0 | 0 | 50 |
| S0-421-1e-5 | PTC | 0 | 6 | 57 | 25 | 14 | 22 | 48 |
| S0-421-1e-5 | Graph | 0 | 1 | 5 | 3 | 0 | 6 | 65 |
| S0-421-3e-6 | PTC | 0 | 5 | 19 | 69 | 24 | 37 | 18 |
| S0-421-3e-6 | Graph | 5 | 1 | 6 | 1 | 0 | 24 | 48 |
| Joint-421-3e-6 | PTC | 0 | 4 | 38 | 80 | 8 | 11 | 31 |
| Joint-421-3e-6 | Graph | 0 | 21 | 5 | 0 | 0 | 0 | 54 |
| Joint-422-3e-6 | PTC | 0 | 9 | 30 | 32 | 4 | 11 | 86 |
| Joint-422-3e-6 | Graph | 0 | 6 | 31 | 7 | 0 | 5 | 31 |

</details>

## Reproduction

Base `79421be2a6f7f4ff3f281a59ab7f9d317231c953` on `razer/paper-b-qwen`. Implementation and tests at `9dafed127ab3ef9f762e405f2161e25526e5511e`. The controls branch stays at `c29c463`. Same Windows CUDA environment and [model files, hashes, datasets and build steps](RAZER-UPDATE-06.md#reproduction-and-cost) as B5.3. PyTorch 2.14.1+cu130, driver 621.47, 16,376 MiB, Python 3.11.8, tokenizers 0.21.4, NumPy 2.4.6. Single GPU and deterministic algorithms. The exact B5 trainer digest is accepted for loading older checkpoints only when the remaining source hashes match.

| Artifact | Revision or SHA-256 |
| --- | --- |
| [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Tokenizer | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| Qwen curve manifest | `2c248e19464ae425dafff3fdc4941b5d45853616b6cc213d386277f12bee7c9c` |
| Qwen long manifest | `e97417d60fe7e1b3c3e1a3911d1ed33efd7b7450fde8a261e4b1344953f1863e` |
| Qwen PTC manifest | `2dd89616630653659cf9bdda1d4382b4b8afebb5d664f35989354550652ad67e` |
| B5.3 D checkpoint | `9bbf8ca287ef70fff452a3386fa2a214b97072b9901fda0fc2ce37a2840b93de` |
| Unchanged evaluation seal | `4fbd5e80aeaf6846502c45147b81389af5864d3e7dbd966ee9d9dbaeb55bdcc3` |

All runs use global norm clipping before AdamW (0.9, 0.95), epsilon 1e-8, weight decay 0.1, no warmup, no dropout and a cosine schedule through zero. The `lr` field describes the fallback schedule. `lr_s0` and `lr_d` give actual group rates on each step with overrides. I checked the recorded rates at every step, the budget, the nonzero gradient norms, finite losses, the source pins, adapter fingerprints and reloads.

<details>
<summary>Command sequence and statistics</summary>

Use the existing B5 environment with Node on PATH and the verified B5.3 run directory, including the original `freeze.json` and `references.json`. The commands below reproduce the executed path with fresh outputs. The two-step gate must succeed before the sweep. Training rates shown are the measured choices. For the S0 decision, check the first program count and both text deltas before invoking Fit 2.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='37'
$env:CUDA_VISIBLE_DEVICES='0'
$r='runs/b07'
function Invoke-B54Module {
  python -B -m @args
  if ($LASTEXITCODE -ne 0) { throw "Failed module $($args[0])" }
}
Invoke-B54Module looplab.qwen_data --check
Invoke-B54Module looplab.qwen_ptc --check
Invoke-B54Module looplab.qwen_parity --decoupled --out "$r/parity.json"
Invoke-B54Module looplab.qwen_frozen --no-eot-boundary --out "$r/frozen.json"
foreach ($rate in '1e-6','3e-6','1e-5','3e-5') {
  Invoke-B54Module looplab.qwen_train --task curve --arm s0 --seed 421 --budget 16000 --out "$r/fits/curve-s0-$rate-421-16000" --no-eot-boundary --lr-s0 $rate
}
# Minimize the 128-window mean of valid.rest
foreach ($arm in 's0','D','s0-D') {
  $rates=@()
  $rate='1e-5'
  if ($arm -ne 'D') { $rates+=@('--lr-s0','1e-5') } else { $rate='3e-4' }
  if ($arm -ne 's0') { $rates+=@('--lr-d','3e-4') }
  foreach ($seed in 421,422,423) {
    Invoke-B54Module looplab.qwen_train --task curve --arm $arm --seed $seed --budget 64000 --out "$r/fits/curve-$arm-$rate-$seed-64000" --no-eot-boundary @rates
  }
}
function Measure-B54Drift($tag,$dir) {
  Invoke-B54Module looplab.qwen_boundary --out "$r/$tag-bare.json" --fit $tag $dir
  Invoke-B54Module looplab.qwen_score --out "$r/$tag-eot.json" --no-timing --fit $tag $dir
}
Measure-B54Drift D-421 'runs/b06/fits/ptc-D-1e-4-421-64000'
function Invoke-B54ProgramFit($arm,$rate,$seed) {
  $dir="$r/fits/ptc-$arm-$rate-$seed-64000"
  $extra=@()
  if ($arm -eq 's0-D') { $extra=@('--lr-d','1e-4') }
  Invoke-B54Module looplab.qwen_train --task ptc --arm $arm --seed $seed --budget 64000 --out $dir --lr-s0 $rate @extra
  $name="$arm-$seed"
  $tag="$name-$rate"
  Measure-B54Drift $tag $dir
  $eval="$r/eval-$rate"
  if (-not (Test-Path -LiteralPath $eval)) {
    New-Item -ItemType Directory -Path $eval | Out-Null
    Copy-Item -LiteralPath 'runs/b06/eval/freeze.json','runs/b06/eval/references.json' -Destination $eval
  }
  Invoke-B54Module looplab.qwen_eval run --out $eval --name $name --updates "$dir/last.pt"
}
Invoke-B54ProgramFit s0 '1e-5' 421
# Triggered by 73/84 and EOT drift +0.18018
Invoke-B54ProgramFit s0 '3e-6' 421
foreach ($seed in 421,422) { Invoke-B54ProgramFit s0-D '3e-6' $seed }
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m unittest discover -s tests -v
```

The original Frozen and D execution journals were verified and reused, including both CPU passes. Fresh text inference reproduced both controls exactly under both boundaries. Each new endpoint used the same sealed batch plan, decoder hashes and runtime. Each new endpoint was graded twice in fresh environments and only host latency was excluded from receipt equality. The graph order check is separate from the two CPU replays.

For the intervals use `np.quantile(np.random.default_rng(421).choice(d, (20000, len(d))).mean(1), [.025, .975])` on paired window differences `d` from `valid.rest` and `valid.last32`. For 512-token drift use `results[name].long.all` without EOT and `results[name].metrics.all` with EOT. Use the matching `frozen` entry in the same file. This CPU snippet compares execution journals without any generation.

```python
from pathlib import Path
from looplab import qwen_eval as ev, qwen_metrics as metrics

plan = ev.Plan(Path("checkpoints/qwen"), Path("data/store-v1"), 8)
old = Path("runs/b06/eval")
seal = plan.seal(old, False)
decoder, frozen = ev._verified(plan, old / "frozen", seal)
d_decoder, d = ev._verified(plan, old / "D-421", seal)
assert d_decoder == decoder
for rate, names in [("1e-5", ["s0-421"]), ("3e-6", ["s0-421", "s0-D-421", "s0-D-422"])]:
    folder = Path("runs/b07") / ("eval-" + rate)
    assert plan.seal(folder, False) == seal
    for name in names:
        current, trials = ev._verified(plan, folder / name, seal)
        assert current == decoder
        for tag, ref in [("Frozen", frozen), ("D", d)]:
            p = metrics.paired(ref, trials)
            print(rate, name, tag, p["ptc"]["all"], p["logic"]["all"]["both"], p["a1"]["all"])
```

</details>

<details>
<summary>Performance and trainable tensor fingerprints</summary>

Training commands totaled 5.44 hours. All metered commands including the gate, validation, inference and grading totaled 5.85 hours, above the 4–5 hour estimate. The Joint PTC fits took 83 and 92 minutes versus about 52 and 49 minutes in B5.3. We have no controlled attribution for the slowdown. Rates average training-only throughput. Wall is mean seconds per command including loading, validation and reload. Device is peak sampled whole-device usage every 500 ms. Torch is peak live allocation through validation. The largest sampled use reached 16,042 MiB, leaving as little as 7 MiB free. Peak reservation can exceed physical VRAM under WDDM. The two Joint fits use the same schedule regardless of wall time.

| Series | Fits | Steps/s | Labels/s | Wall s | Device MiB | Torch MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sweep | 4 | 4.02 | 257.3 | 81 | 9056 | 8753 |
| S0 | 3 | 4.01 | 256.4 | 268 | 9056 | 8753 |
| D | 3 | 3.23 | 206.6 | 332 | 9146 | 8702 |
| Joint | 3 | 3.30 | 211.2 | 323 | 9195 | 8890 |
| PTC S0-421-1e-5 | 1 | 0.23 | 21.3 | 3028 | 16030 | 10804 |
| PTC S0-421-3e-6 | 1 | 0.24 | 21.7 | 2976 | 16030 | 10804 |
| PTC Joint-421-3e-6 | 1 | 0.14 | 12.9 | 4969 | 16042 | 10906 |
| PTC Joint-422-3e-6 | 1 | 0.13 | 11.7 | 5500 | 16042 | 10906 |

Execution command totals include dual CPU grading and any failed attempt before a retry. Emitted counts include stop tokens. The 468 prompts include 84 forced decisions. Identical public prompts shared by multiple hidden worlds generate once.

| Endpoint | Prompts | Emitted | Wall s | Device MiB |
| --- | ---: | ---: | ---: | ---: |
| S0-421-1e-5 | 468 | 26607 | 282 | 10842 |
| S0-421-3e-6 | 468 | 34764 | 370 | 10842 |
| Joint-421-3e-6 | 468 | 26083 | 252 | 11184 |
| Joint-422-3e-6 | 468 | 28884 | 279 | 11184 |

Fingerprints use `ptc_parity.fingerprint` on trainable tensors in parameter order, including shape and dtype. Repeated S0 runs are retained to show determinism.

| Fit | Adapter tensor SHA-256 |
| --- | ---: |
| curve-s0-1e-6-421-16000 | a9ff71b58fd34da24229305f56e77e04a06c06091900a0a352c9f33a9cbb0ab6 |
| curve-s0-3e-6-421-16000 | 1afc3ce047c6c592882d179e484dab6ecd6aa1886ff7b2cafba6b54212caec41 |
| curve-s0-1e-5-421-16000 | 4b427cffac3bdd1e295867eade99a668e45ddd016e4e83ebd5eb578db4bdf907 |
| curve-s0-3e-5-421-16000 | 88a9527f647605582c3633fe83c91cd416d27ed5b3080d950be3b2e554c70af2 |
| curve-s0-1e-5-421-64000 | c80fa557cb7c62a30ea51acadd6bbed64d326556e748a73f92d6ba7bbafd3652 |
| curve-s0-1e-5-422-64000 | c80fa557cb7c62a30ea51acadd6bbed64d326556e748a73f92d6ba7bbafd3652 |
| curve-s0-1e-5-423-64000 | c80fa557cb7c62a30ea51acadd6bbed64d326556e748a73f92d6ba7bbafd3652 |
| curve-D-3e-4-421-64000 | 1c9509bf9dfaba2b04172f74943ef9c07c97c5d6747d8abb854bb47ff00d920d |
| curve-D-3e-4-422-64000 | 92102ee6a770cc1273b3f39e44cd9e1181bb56814d5a18281ca10a075ea6a551 |
| curve-D-3e-4-423-64000 | b63af2a3af447697f21b0a67446a690fc0dbdbd413179ec8c2b9933ad9634748 |
| curve-s0-D-1e-5-421-64000 | 84d99b7401c71ebe57daecd2d76cdc1d4b21bbbfd3afd12204aad8e3d8d704a6 |
| curve-s0-D-1e-5-422-64000 | 0f4b44dd1200fce55c29e706fa37abae27d0c57450f9e21578d0bede73b0f7f4 |
| curve-s0-D-1e-5-423-64000 | d0f95c98ef678caa1999941fa5eda04212289c2ba82d48bbed292e629de876b3 |
| ptc-s0-1e-5-421-64000 | 304f94c3f3a933166fa85183280b34eae226559f8313cd44eb36dd968bd95d91 |
| ptc-s0-3e-6-421-64000 | 4355a33da012c854efdfeff59803d0d1bad01bd3800db7e1045388e3c16e8335 |
| ptc-s0-D-3e-6-421-64000 | 08a45efa9482ac505090ce64e12b3c3619fd0cc654fa9db1b72dd578cc9a802f |
| ptc-s0-D-3e-6-422-64000 | 13fc75c259f1f520992c32ee3757b80866ab339a7f9682d6ba06c2c284418c2c |

</details>

**Verification.** The first S0 endpoint hit a host watchdog timeout during CPU grading after all 60 generation batches had been saved. The retry read those same batches under unchanged limits. Both full grading passes then agreed, as they did for every other endpoint. All nine old and new journals passed integrity checks. The full suite ran 384 tests in 129.3 seconds, with 378 passes and six Mac Metal skips. We kept all model files, raw inputs, receipts, outputs, arrays and telemetry local and ignored.
