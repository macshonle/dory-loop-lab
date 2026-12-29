# Razer update 06 · Does the Dory adaptation result carry over to Qwen3.5-4B?

**D overtook Joint on short text.** After separate rate selection and 64k labels, D led on single-pass Qwen. Joint scored 0.00700 nats worse on positions 5–64, with a paired 95% window interval of +0.00094 to +0.01318. On Dory K4, Joint had led by 0.00625, with the interval narrowly crossing zero. Qwen's last 32 positions alone do not resolve the difference. Removing the text delimiter at scoring time preserved the point ranking but widened the Joint − D interval to include zero. It also eliminated most of the apparent gain over frozen. See [the boundary check](#sensitivity-to-the-text-boundary).

**Retention depends on the task.** Use D as the Qwen baseline for the next comparison. It had the best autonomous PTC count (92/172) and the smallest text drift at the common SFT rate of 1e-4. It still lost 23 of 84 supplied programs and 13 net graph worlds. **No arm preserved every control.** Joint reached 54 and 75 of 80 graph worlds across two seeds, straddling frozen's 63. The better graph seed had the worst adapted PTC result. Neither masked validation loss nor forced answers alone captured these tradeoffs.

We ran 34 fits serially on the RTX 4090 Laptop GPU. Each used 16,000 or 64,000 supervised labels. There was no 1M run and no HATEOAS or A3 panel evaluation.

## Cross-architecture synthesis

Dory numbers are from the existing CUDA [Phase 2](RAZER-UPDATE-04.md) and [Paper B controls](RAZER-UPDATE-05.md). Joint means S0 + D. Triples are **S0 / D / Joint**, with seed 421 for single runs. The selected text comparison averages seeds 421–423. PTC results use 1e-4 on both models. Negative NLL differences favor the left arm.

| Measurement | Dory 2.0 K4 | Qwen3.5-4B single pass |
| --- | ---: | ---: |
| Trainable values, millions | 2.16 / 11.80 / 13.96 | 12.58 / 9.04 / 21.63 |
| Selected LR | 3e-4 / 1e-3 / 3e-4 | 3e-5 / 3e-4 / 3e-5 |
| 64k mean NLL, 5–64 | 2.95636 / 2.95874 / 2.95249 | 2.92537 / 2.91817 / 2.92517 |
| Joint − D, 5–64 [95%] | −0.00625 [−0.01253, +0.00016] | +0.00700 [+0.00094, +0.01318] |
| Joint − S0, 5–64 [95%] | −0.00387 [−0.00638, −0.00141] | −0.00020 [−0.00557, +0.00506] |
| Joint − D after 512 training, 257–512 | −0.01090 [−0.01431, −0.00779] | −0.00182 [−0.00591, +0.00228] |
| Zero-shot PTC /172, frozen then fitted | 2 → 48 / 82 / 85 | 0 → 78 / 92 / 82 |
| LOGIC-V2 both orders /80, frozen then fitted | 48 → 71 / 45 / 79 | 63 → 44 / 50 / 54 |

The second Joint seed gives **83/172 and 76/80** on Dory versus **68/172 and 75/80** on Qwen. The Dory graph gain over frozen repeated across seeds. On Qwen its direction depended on LoRA initialization.

**Scope.** Compare within-model effects. Tokenizers, effective text spans, base training, adaptation sites, parameter budgets and layer geometry differ. Dory's D updates recurrent FFNs and attention per visit. Qwen's D updates all MLPs only. Dory's zero-shot limits were 256/384/512 tokens for store/knowledge/workflows and 192 for graphs. Qwen gets up to 1,024 generated tokens per task. These are descriptive replications. Architecture and looping are not separately identified.

## Model and numerical checks

The [official weights and configuration](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) were pinned to `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Only the 426 language tensors were loaded, with 4,205,751,296 values counting the tied embedding once. All 378 BF16 tensors stayed BF16. The 24 `A_log` and 24 gated norm weights stayed FP32. No quantization, vision or MTP. The frozen backbone never received optimizer updates.

| Arm | Configuration from the text config | Trainable FP32 values |
| --- | --- | ---: |
| S0 | 24 GatedDeltaNet layers × 32 value heads × 128 values × 128 keys | 12,582,912 |
| D | 32 MLPs × 3 projections × rank 8 × (2,560 + 9,216) | 9,043,968 |
| Joint | State and weight factors learned together | 21,626,880 |

S0 initializes each recurrent matrix at zero, then learns its starting value. At inference this changes initialization with no additional recurrence FLOPs. D uses `gate_proj`, `up_proj` and `down_proj` with independent A factors sampled at standard deviation 1/√fan-in and zero B factors. Scale is 1 as in Dory's static baseline. The unmerged path computes deltas in FP32 and casts each to BF16 for addition.

**Mandatory gate, before sweeps.** The clean reference is a chronological PyTorch scan using ordinary autograd, with state stored value-major. The optimized path replaces the scan with a CUDA forward and reverse pass. It retains the reference's FP32 reduction order and propagates the state adjoint across 32-token scratch boundaries. A separate 65-token CUDA tensor test compared all six input gradients, including nonzero initial state.

Frozen logits matched exactly with zero S0 and with each zero edit. On the first two real text windows, using the first two updates of a 1,000-step cosine schedule at 1e-4, **all three arms passed bitwise comparison** of supervised logits, NLL, raw and clipped gradients, norm, parameters, both AdamW moments and the third-window readout. No full-budget unfused replication was attempted.

| Model | Loss / norm 1 | Loss / norm 2 | Choices | Max Δ | Mean abs Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | — | — | 90/90 | 0.42188 | 0.02471 |
| S0 | 2.931696 / 593.5573 | 3.385932 / 353.3876 | 90/90 | 9.92188 | 0.03612 |
| D | 2.931696 / 4.7016 | 4.731867 / 17.5163 | 90/90 | 0.70312 | 0.02482 |
| Joint | 2.931696 / 593.5760 | 3.380913 / 318.7957 | 90/90 | 3.06250 | 0.02674 |

The gate took 47 seconds and peaked at 9,490 MiB on the device. The greedy check compares cached against full-prefix predictions on identical histories, five mixed-length synthetic chat prompts × 18 fixed steps × frozen and three two-step fits. All **360/360** choices agreed. All prefill logits were exact, as were cached eager and CUDA graph logits. The last columns compare cached and recomputed logits across the full vocabulary. Continuation can change BF16 matrix shapes. The largest S0 discrepancy occurred on prediction eight. This short check cannot guarantee identical long rollouts.

**Independent forward check.** With [Transformers 5.5.0](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py) using the same text tensors and SDPA, a 26-token native chat prompt gave the same top choice at every position for the chunked and recurrent PyTorch implementations. Their max / mean absolute logit differences from our literal scan were 0.328125 / 0.02281 and 0.359375 / 0.02051. Substituting only the aligned chronological scan into the Transformers model matched all 6,456,320 logits bitwise. The training parity claim is specific to the clean reference above.

## B5.1 · Rate selection and text adaptation

Two independent source replays recovered the same 1,000 training and 128 validation FineWeb-Edu documents with original hashes. We located each Dory window's starting character and used the nearest Qwen token start that leaves enough text. Short starts matched exactly for 969/1,000 train and 127/128 validation. Long starts matched for 121/125 and 32/32. Largest displacement was 14 characters. The exclusion checks found no screened overlaps. Targets are adjacent Qwen tokens in the original order.

Qwen defines no BOS. For the Dory-style text boundary we deliberately prepend one `<|endoftext|>` (248044), drop its logit and score only the original labels. The first original token predicts the second. This yields 65 or 513 inputs, including the delimiter. Native chat uses no added delimiter. See the separate boundary check below.

**16k selection.** Seed 421, four fresh 250-step fits per arm. Each cell is **5–64 / 33–64** NLL in nats per token. Lower is better. Ranking uses 5–64 only.

| Arm | 3e−5 | 1e−4 | 3e−4 | 1e−3 | Choice |
| --- | ---: | ---: | ---: | ---: | ---: |
| S0 | 2.93486 / 2.65454 | 2.96086 / 2.67744 | 3.00115 / 2.70796 | 3.14105 / 2.84034 | 3e-5 |
| D | 2.95259 / 2.67197 | 2.92704 / 2.65722 | 2.92300 / 2.65465 | 2.96215 / 2.68634 | 3e-4 |
| Joint | 2.93580 / 2.65937 | 2.94888 / 2.66862 | 2.99619 / 2.70907 | 3.14034 / 2.84650 | 3e-5 |

No arm selected 1e-3. S0 and Joint both selected the lower edge, so their optima may lie below the grid. No extra rate was tried.

**64k restarts.** Each winning rate gets three fresh 1,000-step runs. The seed columns again give 5–64 / 33–64. S0's three parameter fingerprints and validation vectors are identical. Zero initialization and fixed row order give only one distinct S0 trajectory. The other seeds vary the low-rank initialization.

| Arm | 421 | 422 | 423 | Mean 5–64 | Mean 33–64 | Mean 1–4 | Mean all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 2.92537 / 2.65000 | 2.92537 / 2.65000 | 2.92537 / 2.65000 | 2.92537 | 2.65000 | 4.83852 | 3.04494 |
| D | 2.91938 / 2.64962 | 2.91810 / 2.64718 | 2.91704 / 2.64647 | 2.91817 | 2.64776 | 4.85752 | 3.03938 |
| Joint | 2.92355 / 2.64856 | 2.92545 / 2.64830 | 2.92651 / 2.64733 | 2.92517 | 2.64806 | 4.86855 | 3.04663 |

**Common rate.** The single-seed 1e-4 controls are separate from selection. At 64k, D at 1e-4 actually improves over its selected 3e-4 on seed 421. We retained the pre-specified 16k selection rule for the primary comparison.

| Model | 5–64 | 33–64 | 1–4 | All |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 3.73950 | 3.34424 | 6.64375 | 3.92102 |
| S0 | 2.94131 | 2.65954 | 4.89907 | 3.06367 |
| D | 2.91374 | 2.64698 | 4.84158 | 3.03423 |
| Joint | 2.94650 | 2.66589 | 4.90842 | 3.06912 |

<details>
<summary>Paired window differences, rate sensitivity and counts</summary>

For each contrast, subtract right from left within window, averaging the matched seeds per window first for the selected series. Wins count strictly negative differences. All NLL intervals use the 2.5th and 97.5th percentiles of 20,000 paired bootstrap means, resampling 128 windows here or 32 documents on the long panel. Each contrast starts with NumPy `default_rng(421)`. Same development windows for rate selection and scoring. Intervals condition on fitted weights and selected rates, excluding seed, training-corpus and selection uncertainty.

| Contrast | 5–64 [95%] (wins) | 33–64 [95%] (wins) |
| --- | ---: | ---: |
| Selected S0 − D | +0.00719 [+0.00004, +0.01468] (65) | +0.00224 [-0.00523, +0.00968] (67) |
| Selected Joint − D | +0.00700 [+0.00094, +0.01318] (55) | +0.00031 [-0.00640, +0.00720] (69) |
| Selected Joint − S0 | -0.00020 [-0.00557, +0.00506] (72) | -0.00193 [-0.00645, +0.00249] (63) |
| Selected S0 − frozen | -0.81413 [-0.90165, -0.72853] (126) | -0.69424 [-0.78367, -0.60888] (126) |
| Selected D − frozen | -0.82133 [-0.90811, -0.73736] (128) | -0.69648 [-0.78545, -0.61214] (126) |
| Selected Joint − frozen | -0.81433 [-0.90149, -0.72994] (128) | -0.69618 [-0.78616, -0.61087] (125) |
| Common S0 − D | +0.02757 [+0.01752, +0.03793] (41) | +0.01257 [+0.00127, +0.02371] (47) |
| Common Joint − D | +0.03276 [+0.02157, +0.04424] (44) | +0.01891 [+0.00706, +0.03156] (50) |
| Common Joint − S0 | +0.00519 [-0.00217, +0.01256] (63) | +0.00634 [-0.00174, +0.01471] (63) |
| Common S0 − frozen | -0.79819 [-0.88576, -0.71372] (127) | -0.68470 [-0.77391, -0.59936] (122) |
| Common D − frozen | -0.82576 [-0.91258, -0.74149] (128) | -0.69727 [-0.78633, -0.61271] (126) |
| Common Joint − frozen | -0.79300 [-0.88064, -0.70849] (127) | -0.67836 [-0.76822, -0.59235] (123) |
| S0 421 selected − common | -0.01594 [-0.02406, -0.00809] (79) | -0.00955 [-0.01786, -0.00128] (78) |
| D 421 selected − common | +0.00563 [+0.00102, +0.00996] (49) | +0.00264 [-0.00376, +0.00823] (55) |
| Joint 421 selected − common | -0.02295 [-0.03214, -0.01426] (88) | -0.01733 [-0.02734, -0.00794] (82) |

</details>

## B5.2 · Matched training context

Seed 421, common rate 1e-4, full 512-target validation on the same 32 documents. The long arm uses 125 steps of 512 contiguous labels. The reset arm uses the same 64,000 labels in the same order. Within each step it accumulates eight equally weighted 64-label chunks, restarting state and delimiter each time, with one overlapping input ID to preserve adjacent pairs. Both clip once and take one optimizer step per 512 labels. Different reset frequency also changes the number of visible delimiters.

**Fixed** and **tuned** are the B5.1 common-rate and selected-rate fits from 1,000 distinct 64-label windows. Their document mix and update count differ from the paired long and reset arms. Use long minus reset for the training-context effect.

| Endpoint | 5–64 | 65–128 | 129–256 | 257–512 |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 3.57407 | 3.04295 | 2.82394 | 2.75790 |
| fixed-S0 | 2.87050 | 2.57343 | 2.49775 | 2.50953 |
| fixed-D | 2.84501 | 2.56187 | 2.48852 | 2.50690 |
| fixed-Joint | 2.86929 | 2.57366 | 2.49835 | 2.51164 |
| tuned-S0 | 2.85892 | 2.56500 | 2.49223 | 2.50797 |
| tuned-D | 2.84903 | 2.56813 | 2.49439 | 2.51290 |
| tuned-Joint | 2.85028 | 2.56077 | 2.48887 | 2.50731 |
| reset-S0 | 2.86394 | 2.56827 | 2.49139 | 2.51291 |
| reset-D | 2.86291 | 2.56788 | 2.48720 | 2.50829 |
| reset-Joint | 2.86059 | 2.56635 | 2.49222 | 2.50838 |
| long-S0 | 2.90678 | 2.57847 | 2.49402 | 2.50658 |
| long-D | 2.86739 | 2.56484 | 2.48712 | 2.50660 |
| long-Joint | 2.87748 | 2.57463 | 2.48964 | 2.50479 |

At positions 257–512, contiguous training reduced loss relative to reset by 0.00634 nats for S0 and 0.00359 for Joint. D's 0.00168 reduction is uncertain. The first band worsened by 0.04284 for S0 and 0.01689 for Joint. Joint's late advantage over D after long training was 0.00182 nats. The interval spans zero, as does the interaction with context length.

<details>
<summary>Paired effects and context interactions</summary>

For the interactions we subtract each document's reset contrast from its long contrast before resampling.

| Contrast | 5–64 [95%] | 257–512 [95%] |
| --- | ---: | ---: |
| fixed S0 − D | +0.02549 [+0.00527, +0.04541] | +0.00263 [-0.00259, +0.00750] |
| fixed Joint − S0 | -0.00121 [-0.01538, +0.01295] | +0.00211 [-0.00172, +0.00653] |
| fixed Joint − D | +0.02429 [+0.00480, +0.04373] | +0.00474 [+0.00096, +0.00855] |
| tuned S0 − D | +0.00989 [-0.00587, +0.02767] | -0.00492 [-0.00890, -0.00087] |
| tuned Joint − S0 | -0.00864 [-0.01990, +0.00239] | -0.00066 [-0.00221, +0.00084] |
| tuned Joint − D | +0.00125 [-0.01329, +0.01651] | -0.00558 [-0.00950, -0.00172] |
| reset S0 − D | +0.00103 [-0.01493, +0.01643] | +0.00463 [+0.00026, +0.00902] |
| reset Joint − S0 | -0.00335 [-0.01817, +0.01137] | -0.00454 [-0.00724, -0.00181] |
| reset Joint − D | -0.00232 [-0.02056, +0.01630] | +0.00009 [-0.00377, +0.00401] |
| long S0 − D | +0.03939 [+0.01674, +0.06163] | -0.00003 [-0.00458, +0.00463] |
| long Joint − S0 | -0.02930 [-0.04588, -0.01279] | -0.00179 [-0.00456, +0.00101] |
| long Joint − D | +0.01009 [-0.00877, +0.02923] | -0.00182 [-0.00591, +0.00228] |
| S0 long − reset | +0.04284 [+0.02295, +0.06432] | -0.00634 [-0.01108, -0.00179] |
| D long − reset | +0.00448 [-0.00481, +0.01433] | -0.00168 [-0.00413, +0.00074] |
| Joint long − reset | +0.01689 [+0.00397, +0.03030] | -0.00359 [-0.00690, -0.00025] |
| S0 − D, long minus reset | +0.03836 [+0.01834, +0.05912] | -0.00465 [-0.00994, +0.00041] |
| Joint − D, long minus reset | +0.01241 [-0.00197, +0.02744] | -0.00191 [-0.00628, +0.00264] |

</details>

**Prefill.** Median milliseconds, batch one, first validation example of each length, three warmups and 21 synchronized full forwards with one final vocabulary projection. Raw uses unmerged adapters. Folded adds each FP32 product to the base matrix and rounds to BF16 once, outside the timing loop. S0 stays active in folded Joint. These are uncached eager prefill timings including Python overhead. A small observed speed difference between S0 and frozen is not an algorithmic speedup.

| Model | 65 raw | 65 folded | 513 raw | 513 folded | Max Δ65 | Max Δ513 | Argmax same |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 51.0 | — | 131.0 | — | — | — | — |
| fixed-S0 | 45.3 | — | 132.0 | — | — | — | — |
| fixed-D | 56.3 | 52.9 | 145.2 | 132.4 | 0.500 | 0.094 | 2 / 2 |
| fixed-Joint | 61.6 | 47.4 | 145.5 | 136.0 | 0.156 | 0.125 | 2 / 2 |
| tuned-S0 | 46.1 | — | 132.4 | — | — | — | — |
| tuned-D | 54.0 | 45.6 | 143.0 | 132.1 | 0.438 | 0.125 | 2 / 2 |
| tuned-Joint | 57.9 | 46.6 | 143.1 | 133.9 | 0.164 | 0.133 | 2 / 2 |
| reset-S0 | 47.3 | — | 131.8 | — | — | — | — |
| reset-D | 52.9 | 46.5 | 142.2 | 131.7 | 0.250 | 0.125 | 2 / 2 |
| reset-Joint | 58.3 | 47.4 | 144.1 | 134.1 | 0.172 | 0.125 | 2 / 2 |
| long-S0 | 48.9 | — | 130.8 | — | — | — | — |
| long-D | 52.6 | 44.1 | 141.8 | 131.6 | 0.156 | 0.125 | 2 / 2 |
| long-Joint | 53.1 | 49.1 | 142.2 | 132.4 | 0.125 | 0.125 | 2 / 2 |

Folding agreed on the top choice on both probes for every LoRA fit. Logits changed by up to 0.500. All accuracy and NLL results use unmerged updates. At 513 inputs, the long-trained endpoints took 130.8 ms for S0, 141.8 for D and 142.2 for Joint, versus 131.0 frozen. Folding D brought it to 131.6 ms. Peak whole-device usage in the timing and merge process reached 13,306 MiB.

## B5.3 · Masked program training and execution

We re-rendered the [Phase 2 pack](PTC-PACK.md) in order with Qwen's native template and `enable_thinking=False`. All 703 training and 78 validation items retain their original programs and history. Search-R1-style masking supervises the current assistant program and its stop token, with no loss on the prompt, retrieved context, host results, distractors or trailing newline. The re-tokenized masks have zero supervised overlap with 206,357 training and 23,458 validation retrieved tokens.

The complete training pack contains 64,975 labels. We use exactly 64,000, comprising 693 full programs plus 33 labels from item 694, with no artificial stop on the clipped item. The training pass processes 406,095 inputs. Matching label budgets across tokenizers yields 694 Qwen steps versus 703 on Dory. Both final clipped steps have zero LR, leaving 63,967 and 63,898 labels respectively in positive-LR updates. Throughout this report, budgets count all processed labels, including the last step. Validation uses 7,167 labels in 78 programs. Maximum input lengths are 901 and 920 respectively. All four SFT fits use the requested common 1e-4 fallback. We did not select a rate on the execution panels.

Greedy single-pass inference uses the unmodified public task bodies in native non-thinking chat. The reference is frozen Qwen on this GPU. Each generated response has a 1,024-token cap. The panel was sealed before inference. We retained the same world and template identities, reusing identical public prompts across hidden worlds. We used batches of up to eight prompts with right padding for the single GPU decoder. Each endpoint has 468 unique prompts including 84 forced decisions. All other prompts use greedy generation. Each program is graded twice on CPU in fresh environments with matching receipts apart from excluded host timings. Raw journals stay local.

**Tests.** W/L counts gains/losses against frozen on matched items. The p-values are two-sided exact McNemar tests on discordant pairs, without multiple-test correction. Grouped tests sign the net change per cluster, drop ties and apply the same exact two-sided binomial calculation. The two joint seeds use the same panel. They do not double its sample size.

### Zero-shot PTC

| Model | Masked NLL | Knowledge /56 | Workflow /32 | Store /84 | Dev /48 | Eval /124 | All /172 | Switch /20 | W/L, p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.687499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| S0-421 | 0.000026 | 8 | 16 | 54 | 24 | 54 | 78 | 17 | 78/0, 6.617e-24 |
| D-421 | 0.000047 | 14 | 18 | 60 | 30 | 62 | 92 | 20 | 92/0, 4.039e-28 |
| Joint-421 | 0.000012 | 13 | 16 | 53 | 29 | 53 | 82 | 17 | 82/0, 4.136e-25 |
| Joint-422 | 0.000011 | 8 | 14 | 46 | 22 | 46 | 68 | 17 | 68/0, 6.776e-21 |

Masked NLL is token-weighted. Switch requires verified answers in both worlds on the 20 counterfactual pairs. Dev and Eval partition the 172 trials by original experimental split. The headline denominator contains development cases and repeated subjects. Interpret it alongside the 124-case evaluation slice.

**Where D gained.** It passed all 20 PopQA-tail cases and both worlds of all 20 edit pairs. These 60 store successes and 30 development successes account for 90 of its 92 passes. Only D passed any held-out workflows (2/16, both original spelling). All models scored zero on held-out lookups (24) and USGS (24). Frozen's zero includes 99 schema or grounding failures, of which 66 came from the store. D reduced that combined bucket to 19, while runtime or budget failures rose from 14 to 38. The scores show learned procedures with limited transfer beyond the training templates.

Both Joint fits had lower masked validation NLL than D. In a descriptive pairing against D they gained/lost 1/11 and 0/24 PTC trials respectively. Grouping by family and procedure template reduces these to 1/3 and 0/5 net wins/losses (p = 0.625 and 0.0625). A single recurring procedure can drive many item-level outcomes.

**USGS failure reproduced in one seed.** Joint-421 matched the [Dory error](RAZER-UPDATE-04.md) on all 24 events. Its first search by ID returned the correct single entity with a different display label. The script filtered on exact label equality to the ID and failed before listing properties. Joint-422 made that error on zero events and reached the right property on 16, yet still failed at runtime. Frozen returned the search list itself on 23. Successful entity search does not imply a grounded answer.

<details>
<summary>Execution counts by task and original split</summary>

| PTC slice | N | Frozen | S0-421 | D-421 | Joint-421 | Joint-422 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| counterfactual/edited | 20 | 0 | 17 | 20 | 17 | 17 |
| counterfactual/original | 20 | 0 | 17 | 20 | 17 | 17 |
| knowledge/heldout/original | 12 | 0 | 0 | 0 | 0 | 0 |
| knowledge/heldout/renamed | 12 | 0 | 0 | 0 | 0 | 0 |
| knowledge/train/original | 16 | 0 | 4 | 7 | 6 | 4 |
| knowledge/train/renamed | 16 | 0 | 4 | 7 | 7 | 4 |
| store/counterfactual | 40 | 0 | 34 | 40 | 34 | 34 |
| store/popqa_tail | 20 | 0 | 20 | 20 | 19 | 12 |
| store/post_cutoff | 24 | 0 | 0 | 0 | 0 | 0 |
| workflow/heldout/original | 8 | 0 | 0 | 2 | 0 | 0 |
| workflow/heldout/renamed | 8 | 0 | 0 | 0 | 0 | 0 |
| workflow/train/original | 8 | 0 | 8 | 8 | 8 | 8 |
| workflow/train/renamed | 8 | 0 | 8 | 8 | 8 | 6 |

</details>

### LOGIC-V2

The same generated script must pass under normal and reversed result order. Reach and Join count strict passes. Joins require the complete owner set, including intermediate nodes. The program template retains its original registry name, with the generation budget set to 1,024. All 160 reference executions passed the preflight, no null execution passed and all 180 suffix checks passed. The 80 worlds were verified disjoint in seeds and graph vocabulary from training. The two families limit claims of transfer to other procedures.

| Model | Normal | Reversed | Both /80 | Reach /40 | Join /40 | Flips | Both W/L, p | Family × hop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 63 | 63 | 63 | 31 | 32 | 0 | — | — |
| S0-421 | 44 | 44 | 44 | 40 | 4 | 0 | 11/30, 0.004324 | 3/4, 1 |
| D-421 | 50 | 50 | 50 | 40 | 10 | 0 | 11/24, 0.04096 | 3/4, 1 |
| Joint-421 | 54 | 54 | 54 | 40 | 14 | 0 | 11/20, 0.1496 | 3/4, 1 |
| Joint-422 | 75 | 75 | 75 | 40 | 35 | 0 | 16/4, 0.01182 | 6/1, 0.125 |

Each hop count below is out of 20. The family × hop test groups into eight clusters.

| Model | 3 | 4 | 5 | 6 | Reach W/L, p | Join W/L, p | By family |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 18 | 17 | 11 | 17 | — | — | — |
| S0-421 | 11 | 12 | 11 | 10 | 9/0, 0.003906 | 2/30, 2.463e-07 | 1/1, 1 |
| D-421 | 13 | 14 | 11 | 12 | 9/0, 0.003906 | 2/24, 1.049e-05 | 1/1, 1 |
| Joint-421 | 12 | 11 | 17 | 14 | 9/0, 0.003906 | 2/20, 0.0001211 | 1/1, 1 |
| Joint-422 | 18 | 20 | 19 | 18 | 9/0, 0.003906 | 7/4, 0.5488 | 2/0, 0.5 |

All four fits corrected all nine frozen reach misses. Joins determined the ranking. In normal order, S0's 36 failures were the same generated-code bug, reading `matches` before initialization. Joint-421 repeated it 14 times and returned 12 wrong answers. Joint-422 avoided it, with three runtime errors and two wrong answers. No pass/fail decision changed when result order reversed.

Compared directly with Joint-421, Joint-422 gained 24 graph worlds and lost three while gaining seven PTC trials and losing 21. Its paired graph result against frozen (p = 0.01182) weakens when grouping by family and hop (p = 0.125). Even for that seed the join-only change against frozen is unresolved. Treat the graph improvement as seed-sensitive.

### Retention

A1 uses 84 supplied snapshots, including the 20 edited records. Forced aggregates the bare and space-prefixed letter scores for each choice. Uniform chance is 20%. Free and Program use direct answer matching and executable programs, respectively. The three Δ columns below count successes on **both** worlds of each edit pair out of 20.

| Model | Forced | Free | Program | Forced Δ | Free Δ | Program Δ | Forced W/L, p | Free W/L, p | Program W/L, p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 80 | 84 | 84 | 16 | 20 | 20 | — | — | — |
| S0-421 | 84 | 62 | 2 | 20 | 20 | 0 | 4/0, 0.125 | 0/22, 4.768e-07 | 0/82, 4.136e-25 |
| D-421 | 81 | 84 | 61 | 17 | 20 | 20 | 1/0, 1 | 0/0, 1 | 0/23, 2.384e-07 |
| Joint-421 | 84 | 84 | 56 | 20 | 20 | 18 | 4/0, 0.125 | 0/0, 1 | 0/28, 7.451e-09 |
| Joint-422 | 83 | 84 | 60 | 19 | 20 | 20 | 4/1, 0.375 | 0/0, 1 | 0/24, 1.192e-07 |

**Text drift.** All PTC checkpoints were evaluated on the same 32 extended windows as B5.2. The full-sequence column includes positions 1–4. Positive Δ means worse than frozen, with paired document intervals.

| Model | 5–64 | 65–128 | 129–256 | 257–512 | 1–512 | Δ all [95%] | Δ last [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 3.57407 | 3.04295 | 2.82394 | 2.75790 | 2.93424 | — | — |
| S0-421 | 6.69154 | 5.02898 | 4.48323 | 3.83933 | 4.54110 | +1.60685 [+1.44809, +1.75775] | +1.08143 [+0.94154, +1.21908] |
| D-421 | 3.55894 | 3.02872 | 2.82174 | 2.75927 | 2.93091 | -0.00333 [-0.00864, +0.00233] | +0.00137 [-0.00303, +0.00625] |
| Joint-421 | 5.74186 | 4.39114 | 4.04880 | 3.80037 | 4.20942 | +1.27518 [+1.13508, +1.40723] | +1.04247 [+0.89285, +1.18671] |
| Joint-422 | 5.03656 | 3.59747 | 3.19827 | 2.97835 | 3.40194 | +0.46769 [+0.35866, +0.57288] | +0.22045 [+0.13067, +0.31079] |

**The common rate did not preserve all capabilities.** D was the only fit whose full and late text intervals both included zero. Both Joint seeds retained perfect free responses while losing 28 and 24 supplied programs. Unknown identifiers accounted for 28 and 20 of those losses respectively. S0 alone made every forced choice correctly while losing 82 programs, including 66 unknown-identifier failures. The gap between free answers and generated programs indicates that the response format matters even with the evidence supplied. It does not establish a single cause for text drift.

For a follow-up, I would test a lower S0 rate separately from the LoRA rate, with text and executable retention checks on **development** items and more initialization seeds. That hypothesis comes from the lower-edge text optima and the observed SFT drift. It was not tested here. Any new confirmation after these results should use fresh worlds.

<details>
<summary>Additional failure counts, clustered tests and timing</summary>

Syntax includes extraction. Runtime includes budget exhaustion. Schema includes grounding. State includes minefield errors. Caps are included in failures. Graph buckets use normal order.

| Model | Panel | Caps | Syntax | Runtime | Schema | State | Wrong | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | PTC | 4 | 14 | 14 | 99 | 28 | 17 | 0 |
| Frozen | Graph | 0 | 0 | 0 | 9 | 0 | 8 | 63 |
| S0-421 | PTC | 0 | 19 | 28 | 35 | 6 | 6 | 78 |
| S0-421 | Graph | 0 | 0 | 36 | 0 | 0 | 0 | 44 |
| D-421 | PTC | 0 | 9 | 38 | 19 | 4 | 10 | 92 |
| D-421 | Graph | 0 | 3 | 27 | 0 | 0 | 0 | 50 |
| Joint-421 | PTC | 0 | 2 | 59 | 13 | 12 | 4 | 82 |
| Joint-421 | Graph | 0 | 0 | 14 | 0 | 0 | 12 | 54 |
| Joint-422 | PTC | 0 | 9 | 55 | 27 | 10 | 3 | 68 |
| Joint-422 | Graph | 0 | 0 | 3 | 0 | 0 | 2 | 75 |

PTC groups by family and procedure template. A1 groups by subject and property for forced answers. The last two columns use world-level exact tests for the two graph orders separately.

| Model | PTC template | Forced by subject | Forced by property | Normal | Reverse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | — | — | — | — | — |
| S0-421 | 4/0, 0.125 | 4/0, 0.125 | 3/0, 0.25 | 11/30, 0.004324 | 11/30, 0.004324 |
| D-421 | 7/0, 0.01562 | 1/0, 1 | 1/0, 1 | 11/24, 0.04096 | 11/24, 0.04096 |
| Joint-421 | 7/0, 0.01562 | 4/0, 0.125 | 3/0, 0.25 | 11/20, 0.1496 | 11/20, 0.1496 |
| Joint-422 | 4/0, 0.125 | 4/1, 0.375 | 3/1, 0.625 | 16/4, 0.01182 | 16/4, 0.01182 |

Free and Program caps are for A1. The five endpoint commands took 1,330 seconds combined including loading and dual replay. Cost totals include the forced prompts and count repeated public requests once. Emitted tokens include stop tokens. Model seconds cover padded inference, excluding CPU grading. Peak is allocated MiB during decoding.

| Model | Free caps | Program caps | Prompts | Emitted | Model s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 468 | 15397 | 135.4 | 9911 |
| S0-421 | 0 | 0 | 468 | 30022 | 150.0 | 9959 |
| D-421 | 0 | 0 | 468 | 28466 | 163.8 | 9944 |
| Joint-421 | 0 | 0 | 468 | 25492 | 142.7 | 9992 |
| Joint-422 | 0 | 0 | 468 | 28668 | 164.2 | 9992 |

</details>

### Sensitivity to the text boundary

After seeing the text drift, we ran an additional inference-only check with the original Qwen windows and **no** leading delimiter. This preserves all labels, changing input length and absolute positions by one. The short 5–64 scores use 128 short windows and the 512-target scores use 32 long windows. All frozen contrasts in this check use the unprefixed reference. No re-selection or training followed the check.

| Model | 5–64 | vs frozen [95%] | 1–512 | vs frozen [95%] | 257–512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 3.00772 | — | 2.59321 | — | 2.52432 |
| tuned-S0 | 2.96446 | -0.04326 [-0.05859, -0.02799] | 2.58172 | -0.01149 [-0.01844, -0.00425] | 2.51156 |
| fixed-S0 | 3.00451 | -0.00321 [-0.02306, +0.01676] | 2.60181 | +0.00860 [-0.00156, +0.01894] | 2.52651 |
| tuned-D | 2.94980 | -0.05792 [-0.06566, -0.05018] | 2.57752 | -0.01569 [-0.02013, -0.01138] | 2.51465 |
| fixed-D | 2.94724 | -0.06048 [-0.06681, -0.05415] | 2.57387 | -0.01934 [-0.02262, -0.01602] | 2.51073 |
| tuned-Joint | 2.95092 | -0.05680 [-0.07186, -0.04154] | 2.58140 | -0.01180 [-0.01887, -0.00455] | 2.51225 |
| fixed-Joint | 3.00562 | -0.00210 [-0.02304, +0.01992] | 2.59835 | +0.00514 [-0.00501, +0.01582] | 2.52267 |
| ptc-S0-421 | 6.59555 | +3.58783 [+3.45150, +3.72519] | 4.21749 | +1.62428 [+1.50748, +1.73836] | 3.60355 |
| ptc-D-421 | 3.01258 | +0.00485 [+0.00284, +0.00690] | 2.59790 | +0.00469 [+0.00308, +0.00638] | 2.52838 |
| ptc-Joint-421 | 5.90082 | +2.89310 [+2.77362, +3.01116] | 4.19826 | +1.60505 [+1.48426, +1.71963] | 3.78543 |
| ptc-Joint-422 | 5.34119 | +2.33347 [+2.24948, +2.41891] | 3.45272 | +0.85951 [+0.80288, +0.91824] | 3.01551 |

The first table gives 421 for the text fits and all PTC checkpoints. Here are the three-seed means for the original winning rates. We kept the EOT-trained weights fixed.

| Selected, 421–423 | 5–64 | 33–64 | 5–64 vs D [95%] | 33–64 vs D [95%] |
| --- | ---: | ---: | ---: | ---: |
| S0 | 2.96446 | 2.68215 | +0.01627 [+0.00392, +0.02873] | +0.02271 [+0.00881, +0.03703] |
| D | 2.94819 | 2.65944 | — | — |
| Joint | 2.95589 | 2.67203 | +0.00770 [-0.00375, +0.01908] | +0.01259 [-0.00054, +0.02612] |

The matched long and reset fits also use unchanged weights. The final column uses paired differences at positions 257–512.

| Window | 5–64 | 65–128 | 129–256 | 257–512 | Last vs reset [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2.90727 | 2.60206 | 2.50256 | 2.52432 | — |
| reset-S0 | 2.89507 | 2.57645 | 2.50734 | 2.51955 | — |
| reset-D | 2.87366 | 2.57773 | 2.49349 | 2.51362 | — |
| reset-Joint | 2.86681 | 2.56819 | 2.50126 | 2.51199 | — |
| long-S0 | 2.90534 | 2.58326 | 2.49564 | 2.50793 | -0.01162 [-0.01738, -0.00614] |
| long-D | 2.88080 | 2.57681 | 2.49219 | 2.51117 | -0.00245 [-0.00410, -0.00090] |
| long-Joint | 2.89490 | 2.57834 | 2.49179 | 2.50657 | -0.00542 [-0.00936, -0.00170] |

**The frozen comparison depends strongly on the boundary.** Adding EOT raised frozen loss by 0.73178 [0.65003, 0.81629] on short positions 5–64 and 0.34104 [0.25646, 0.43080] over 512. The three-seed D gain over frozen shrank from 0.82133 to 0.05953 [0.05192, 0.06724] on short text when EOT was removed. This makes the large headline gain over the prefixed frozen model a poor estimate of ordinary text improvement.

D still led on average. The Joint − D difference changed from +0.00700 to +0.00770. The paired change (prefixed minus unprefixed) was −0.00070 [−0.01167, +0.01044]. For long training, Joint − D at 257–512 was −0.00460 [−0.00914, +0.00042] without EOT. All three long fits beat their matched resets in that band without EOT.

The PTC retention damage survived this check. Against unprefixed frozen, the long-text penalty was 1.62428 nats for S0 and 1.60505 / 0.85951 for Joint. D had a much smaller but measurable +0.00469 [0.00308, 0.00638] penalty. Training without EOT remains untested.

## Reproduction and cost

Start from `razer/paper-b-controls` at `c29c46317d596816557f8a3175d34817e06d81cd`. Implementation and tests are in `7f716538e27688e217aadea29fe29193fa354636` on `razer/paper-b-qwen`. Each checkpoint carries the file hashes of the adapter, model, kernel, trainer and data readers. All 34 matched the gate, passed finite loss and nonzero gradient checks, reached the exact label budget and reloaded with identical parameter and first-row logit fingerprints.

**Machine.** Native Windows 11, one NVIDIA GeForce RTX 4090 Laptop GPU, 16,376 MiB, driver 621.47, on AC. Python 3.11.8, PyTorch 2.14.1+cu130, CUDA 13.0, NumPy 2.4.6, safetensors 0.8.0, tokenizers 0.21.4, Jinja2 3.1.6, Node 26.15.1, npm 11.21.3 and Psychoscript 0.21.0. The fused recurrence uses PyTorch's runtime CUDA compiler with FMA contraction and flush-to-zero disabled. The bitwise checks apply to this setup.

**Schedule.** Each fresh fit uses deterministic PyTorch algorithms, no dropout, non-reentrant block checkpointing, batch one, chronological examples and no packing. AdamW uses betas (0.9, 0.95), epsilon 1e-8, weight decay 0.1, `foreach=False`, global norm clip 1 and cosine decay from the chosen LR on step one to zero on the last step, without warmup. PTC averages the supervised loss within each program per step. The validation mean weights each label equally.

**Compute.** The 34 training commands took 5.25 hours together, including loading, final validation and reload. Rates below are means of training-only rates. Wall is mean seconds per command. Peaks are maxima across the indicated fits. Device is whole-device memory sampled every 500 ms via `nvidia-smi`. Torch is peak live allocation through validation. PTC left as little as 7 MiB free in the device samples. PyTorch reported up to 25,338 MiB reserved under WDDM. Reserved memory is not a measurement of resident VRAM. Allow margin for other applications.

| Series | N | Steps/s | Targets/s | Wall s | Device MiB | Torch MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sweep S0 | 4 | 3.86 | 246.9 | 84 | 9070 | 8758 |
| Selected S0 | 3 | 3.88 | 248.5 | 277 | 9070 | 8758 |
| Common S0 | 1 | 3.93 | 251.6 | 274 | 9070 | 8758 |
| Sweep D | 4 | 3.29 | 210.4 | 96 | 9138 | 8705 |
| Selected D | 3 | 3.17 | 202.8 | 336 | 9138 | 8705 |
| Common D | 1 | 3.19 | 204.1 | 336 | 9138 | 8705 |
| Sweep Joint | 4 | 3.14 | 200.9 | 100 | 9198 | 8895 |
| Selected Joint | 3 | 3.08 | 197.1 | 346 | 9198 | 8895 |
| Common Joint | 1 | 3.05 | 195.1 | 350 | 9198 | 8895 |
| long-S0 | 1 | 0.76 | 388.2 | 185 | 10610 | 10063 |
| long-D | 1 | 0.73 | 374.3 | 192 | 10708 | 10024 |
| long-Joint | 1 | 0.71 | 362.4 | 198 | 10748 | 10167 |
| reset-S0 | 1 | 0.44 | 223.1 | 307 | 10772 | 9495 |
| reset-D | 1 | 0.40 | 206.4 | 330 | 10854 | 9453 |
| reset-Joint | 1 | 0.40 | 206.9 | 329 | 10914 | 9598 |
| PTC S0-421 | 1 | 0.21 | 19.5 | 3311 | 16030 | 10804 |
| PTC D-421 | 1 | 0.23 | 21.1 | 3058 | 16042 | 10763 |
| PTC Joint-421 | 1 | 0.23 | 20.9 | 3090 | 16042 | 10906 |
| PTC Joint-422 | 1 | 0.24 | 21.9 | 2950 | 16042 | 10906 |

<details>
<summary>Commands for a fresh checkout</summary>

Use an activated CUDA environment with the packages above and Node on PATH. Prepare the existing Dory tokenizer, QA, `curve-v1`, `paper-b-v1`, `store-v1` and `ptc-train-v1` files as in [Update 04](RAZER-UPDATE-04.md) and [Update 05](RAZER-UPDATE-05.md). Only the first 1,000 short training windows are needed for Qwen. The following PowerShell reproduces the module calls with fresh output paths, omitting the local telemetry wrapper. The fetcher verifies the pinned official downloads and accepts the same files placed directly in `checkpoints/qwen` with `--check`.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='37'
$env:CUDA_VISIBLE_DEVICES='0'
$root='runs/b06'
function Invoke-QwenModule {
  python -B -m @args
  if ($LASTEXITCODE -ne 0) { throw "Failed module $($args[0])" }
}
Invoke-QwenModule looplab.qwen_fetch
Invoke-QwenModule looplab.qwen_fetch --check
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -B -m looplab.qwen_data
Invoke-QwenModule looplab.qwen_data --check
Invoke-QwenModule looplab.qwen_ptc
Invoke-QwenModule looplab.qwen_ptc --check
Invoke-QwenModule looplab.qwen_parity --out "$root/parity.json"
Invoke-QwenModule looplab.qwen_frozen --out "$root/frozen.json"
npm ci --ignore-scripts --no-audit --no-fund --prefix looplab/ptc
Invoke-QwenModule looplab.qwen_eval seal --out "$root/eval"
```

The optional independent forward used a separate Transformers 5.5.0 overlay with tokenizers 0.22.2, the same CUDA PyTorch and no optional fused kernels. In that environment run `python -B -m looplab.qwen_frozen --transformers --out runs/b06/hf.json.compare`. The modeling source SHA-256 was `aee59d55ee4e8ce0e50bf0e279796b85c2c66a28dfae55c3fcbb62fa9bcba048`. Return to the original environment for all remaining commands.

```powershell
$arms='s0','D','s0-D'
function Invoke-QwenFit($task,$arm,$rate,$seed,$budget) {
  $dir="$root/fits/$task-$arm-$rate-$seed-$budget"
  Invoke-QwenModule looplab.qwen_train --task $task --arm $arm --seed $seed --lr $rate --budget $budget --out $dir
}
foreach ($a in $arms) {
  foreach ($lr in '3e-5','1e-4','3e-4','1e-3') {
    Invoke-QwenFit curve $a $lr 421 16000
  }
}
# Minimum mean of valid.rest in each arm's four summary.json files
$winner=@{s0='3e-5'; D='3e-4'; 's0-D'='3e-5'}
foreach ($a in $arms) {
  foreach ($s in 421,422,423) {
    Invoke-QwenFit curve $a $winner[$a] $s 64000
  }
  Invoke-QwenFit curve $a '1e-4' 421 64000
}
$bands=@()
foreach ($task in 'long','reset') {
  foreach ($a in $arms) {
    Invoke-QwenFit $task $a '1e-4' 421 64000
    $bands+=@('--fit',"$task-$a","$root/fits/$task-$a-1e-4-421-64000")
  }
}
$bare=@()
foreach ($a in $arms) {
  $fixed=@('--fit',"fixed-$a","$root/fits/curve-$a-1e-4-421-64000")
  $tuned=@('--fit',"tuned-$a","$root/fits/curve-$a-$($winner[$a])-421-64000")
  $bands+=$fixed+$tuned
  $bare+=$tuned+$fixed
}
Invoke-QwenModule looplab.qwen_score --out "$root/bands.json" @bands
$ptc=[ordered]@{}
$drift=@()
foreach ($a in $arms) {
  foreach ($s in 421,422) {
    if ($s -eq 422 -and $a -ne 's0-D') { continue }
    Invoke-QwenFit ptc $a '1e-4' $s 64000
    $name="$a-$s"
    $ptc[$name]="$root/fits/ptc-$a-1e-4-$s-64000"
    $drift+=@('--fit',$name,$ptc[$name])
    $bare+=@('--fit',"ptc-$name",$ptc[$name])
  }
}
Invoke-QwenModule looplab.qwen_score --out "$root/drift.json" --no-timing @drift
Invoke-QwenModule looplab.qwen_eval run --out "$root/eval" --name frozen
foreach ($name in $ptc.Keys) {
  Invoke-QwenModule looplab.qwen_eval run --out "$root/eval" --name $name --updates "$($ptc[$name])/last.pt"
}
Invoke-QwenModule looplab.qwen_eval aggregate --out "$root/eval"
Invoke-QwenModule looplab.qwen_boundary --out "$root/bare.json" @bare
$extended=@()
foreach ($a in $arms) {
  foreach ($s in 422,423) {
    $extended+=@('--fit',"tuned-$a-$s","$root/fits/curve-$a-$($winner[$a])-$s-64000")
  }
}
foreach ($task in 'long','reset') {
  foreach ($a in $arms) {
    $extended+=@('--fit',"$task-$a","$root/fits/$task-$a-1e-4-421-64000")
  }
}
Invoke-QwenModule looplab.qwen_boundary --out "$root/extended.json" @extended
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m unittest discover -s tests -v
```

For the paired intervals use `np.quantile(np.random.default_rng(421).choice(d, (20000, len(d))).mean(1), [.025, .975])` on the paired vector `d` described in B5.1. The 5–64 and 33–64 keys are `rest` and `last32`. Long scores are in `results[model].metrics` and execution counts and tests are in each endpoint's `summary.json` and the joint `paired.json`. The `run` action already performs dual grading. The `replay` action can repeat it offline on saved journals.

</details>

<details>
<summary>Source, data, panel and checkpoint SHA-256 values</summary>

The two official shards contain additional modalities. The loader selects only `model.language_model.*`. The panel seal binds public prompts, task worlds, the tokenized batch plan, evaluation code and runtime, so it is specific to this environment. Full checkpoint file hashes include optimizer state and timing metadata.

| Input or artifact | SHA-256 |
| --- | ---: |
| config.json | ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670 |
| chat_template.jinja | a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715 |
| tokenizer_config.json | 316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8 |
| model.safetensors.index.json | cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d |
| tokenizer.json | 5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42 |
| model.safetensors-00001-of-00002.safetensors | 26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61 |
| model.safetensors-00002-of-00002.safetensors | cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188 |
| curve-v1 manifest | 601dec52a1756a0304e2eba1f02a179469725ac4e972dc2eafb2cb83edec8c94 |
| paper-b-v1 manifest | 410c25a1a546afdceb5287fda1cce6f08322f7583cd5ce420717fd7dc04c018d |
| ptc-train-v1 manifest | c13ecded56c6843e314a9f8c06bceac88e1463611d692c96d21acf26384b649d |
| qwen-curve-v1 manifest | 2c248e19464ae425dafff3fdc4941b5d45853616b6cc213d386277f12bee7c9c |
| qwen-curve-v1 train labels | 628d25e003ad813f92e81aac4ff7946674027f192df41420e495bef50ee75d70 |
| qwen-curve-v1 valid labels | bb8c9623f2271d5361486b162d9dea906de63f7992054c8a66e9f2ed7ac4166d |
| qwen-long-v1 manifest | e97417d60fe7e1b3c3e1a3911d1ed33efd7b7450fde8a261e4b1344953f1863e |
| qwen-long-v1 train labels | ca4a17cec29f565ec6781164aa718ec78eabfe5e21e8435c27755dcb82bc3670 |
| qwen-long-v1 valid labels | 7fd142346a2f95557da942205a3ef89f04a100d8345e396dcc3d03fd110ba772 |
| qwen-ptc-v1 manifest | 2dd89616630653659cf9bdda1d4382b4b8afebb5d664f35989354550652ad67e |
| qwen-ptc-v1 train JSONL | e48776f25c53a295b18f151c429c91d8958f33531a1ea96c3cda1929ff0ac97a |
| qwen-ptc-v1 valid JSONL | a40f36f46b89339e3d06ad562f0124ad8ab513d6750ed7e64ff4855666d7d050 |
| Panel source | 6690323c2bfe2438623ea3f94e4755133e8eb7fc855e6eee04deb5437060d0ff |
| Panel native | cb13b1ed5f320e4ec00206d918c34b8dcf5648a9814aabb89dcca63ec822cd29 |
| Panel plan | 5aef3add229274e951f945ae8027088d337cb93cb00c8a2f1da4f83169403d24 |
| Complete panel seal | 4fbd5e80aeaf6846502c45147b81389af5864d3e7dbd966ee9d9dbaeb55bdcc3 |
| PTC S0-421 last.pt | 0d70810a236e13f65a7a9450e6d3deedfbf9fd2405fddcaf272c159b0281e056 |
| PTC D-421 last.pt | 9bbf8ca287ef70fff452a3386fa2a214b97072b9901fda0fc2ce37a2840b93de |
| PTC Joint-421 last.pt | ee458b9ab3b1d7139e4510ce55c07050d382f9692ef847e69edc9b8115af3295 |
| PTC Joint-422 last.pt | 54275e3765de5a01758c3445d14712b48da2be0a2306b58a5774ccefe236adec |

For reproducible adapter comparisons, hash the shape and dtype string followed by contiguous bytes for each FP32 parameter in module order, using `looplab.ptc_parity.fingerprint`. These are the 22 main fits.

| Endpoint | Adapter tensors SHA-256 |
| --- | ---: |
| curve-s0-3e-5-421-64000 | 35c7b2f0a64ccd6eed454b15c2392e8e9f677fc6409a7f7426041374d44c6763 |
| curve-s0-3e-5-422-64000 | 35c7b2f0a64ccd6eed454b15c2392e8e9f677fc6409a7f7426041374d44c6763 |
| curve-s0-3e-5-423-64000 | 35c7b2f0a64ccd6eed454b15c2392e8e9f677fc6409a7f7426041374d44c6763 |
| curve-s0-1e-4-421-64000 | 92775875ff3dde4ee6f23d7b2d2b5c5a07192d50cf34d8264d416321e0fc4bc6 |
| curve-D-3e-4-421-64000 | 95eca18517cf5175d6c9022db3edc53c34c542eb0b44831593244bc6b65a07ad |
| curve-D-3e-4-422-64000 | 2b896e2c0cdf44bcd97628f7803fe7c88812ef36dd87f97dcda42555b933b1ab |
| curve-D-3e-4-423-64000 | 50ce23a4e69f2bb46d9d042d4c03c7facb14454e8f316e94eb338133ebfdec34 |
| curve-D-1e-4-421-64000 | 233962905da82e4596e6881f87ad427ab27290bf6946b7bfbdc94e79c9502f91 |
| curve-s0-D-3e-5-421-64000 | 280ce316211241c2fc6fa184702c155fd8f4528e1676e24fcf559d5db3ba190b |
| curve-s0-D-3e-5-422-64000 | c9bc7af0180bcff25fc3ea42929a0e3e059ed4dc72caec63fd8eeece6d8507da |
| curve-s0-D-3e-5-423-64000 | 096b12bf3d4daa52bf4d899421e5d051b936dd1867bb98045d2dd5178b1cab5c |
| curve-s0-D-1e-4-421-64000 | b7dec6c049be47ac9fb3b958a355c295030a083468dae907fe7a0bf4754c843b |
| long-s0-1e-4-421-64000 | facbc191da18acb689a214a01c50f6d94fd8c5648274b475651bce488987a3cc |
| long-D-1e-4-421-64000 | 5af7269b2779c10dd14d12aa9f2fa6c461b7e2f6ddd4d5499d60c5ba32dcc842 |
| long-s0-D-1e-4-421-64000 | 30e5d95693a6264999876312842522928b17f2b52bd1af9f7fa51348d23ca67b |
| reset-s0-1e-4-421-64000 | 7a0ee4b29812ef60088c04e37493af27fdf6aa0f49bf9c52e28268b60c6736db |
| reset-D-1e-4-421-64000 | c4f86a69527412f9e4e196fb803693f96df5b65a08c5bad899d49aa6cf1d8d5f |
| reset-s0-D-1e-4-421-64000 | 6a3ffa999414b1655cfdfe157b47dcfa653a84bdd2bc7216adbf1d16c37ed2ec |
| ptc-s0-1e-4-421-64000 | 5de0ced3ea8627378cbda15aca7d9808d5d78fa3e7ce63d61a90b576464a59c9 |
| ptc-D-1e-4-421-64000 | b2d36fd083b131912fcadf5d5ae68f0fa9ffed96cda2a34ff887ab004f928a19 |
| ptc-s0-D-1e-4-421-64000 | 20dace25af061564a45983de99ad54007ec9c488a14e87a3202e26dd612db0b9 |
| ptc-s0-D-1e-4-422-64000 | 70931ecdfb4932f067e9d6efabb2f30c4f48e203ad45e9fad3dfd7c2744fd3ec |

</details>

**Verification.** The initial suite caught a missing keyword argument in the new boundary test's CPU mock. We fixed the mock and added direct checks on the input IDs. No change to model code or results. The full rerun took 121.9 seconds, with 371 passes and six Mac Metal skips (377 total). Raw data, model files, checkpoints, traces, receipts and per-item outputs stayed in ignored directories.
