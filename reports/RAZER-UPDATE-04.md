# Razer update 04 · Can Dory learn to execute PTC programs?

**Yes on the trained formats, with uneven transfer.** At 64k supervised tokens, S0 + D solved 85 and 83 of 172 zero-shot K4 execution trials across seeds 421 and 422. Frozen CUDA solved two. On each seed the combination passed 19/20 PopQA-tail lookups and all 16 development workflow trials. It passed only **4/16 and 0/16 held-out workflow trials**, and neither seed solved a single zero-shot USGS lookup. Counting both database worlds gives extra weight to successful switches.

**Every adapted model passed all 80 strict logic cases**, up from 54/80 frozen CUDA. None used `whyBlocked` on the workspace panel. The best masked validation loss does not reliably select for either unfamiliar workflows or use of existing state.

**Keep two candidates.** Use S0 + D at 64k as the execution candidate and S0 alone as the retention control. S0 at 64k scored 76/100 forced and generated at K4 without losing any frozen K4 success. Its entire forced accuracy gain came on the harder four-hop half. For the next screen, vary ID-versus-label matching in training, test genuinely new workflow schemas and block redundant work in a separate recovery condition. Keep the current panels fixed as development measurements. A third joint seed and a second D seed would help resolve the narrow 85 versus 82 zero-shot gap.

This is a local adaptation screen on the released BF16 Dory 2.0 4B checkpoint. Eight independent program fits, one additional 64k mixed language fit and matched frozen controls ran serially on the laptop. **No 1M fit was launched.** All PTC arms start from the released model. They inherit no mixed-text updates.

## 1. Closing the mixed-text comparison

Same seed 421 and [Update 03](RAZER-UPDATE-03.md) recipe. The new row is S0 + D. Each domain contributes 32 validation windows. NLL is in nats over positions 5–64.

| Mix | Prose | Math | Code | Tools | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen | 3.13048 | 1.91640 | 2.12649 | 3.08031 | 2.56342 |
| S0 | 2.72863 | 1.43688 | 1.95747 | 2.12819 | 2.06279 |
| D | 2.72156 | 1.44811 | 1.96682 | 2.11633 | 2.06320 |
| D64 | 2.72560 | 1.44868 | 1.96754 | 2.11219 | 2.06350 |
| pass_router | 2.74773 | 1.47010 | 1.97145 | 2.13349 | 2.08069 |
| shared | 2.74151 | 1.46392 | 1.97190 | 2.12943 | 2.07669 |
| S0 + D | 2.68640 | 1.41473 | 1.95020 | 2.06263 | 2.02849 |

S0 + D saved 0.03472 versus D, with a paired file-clustered 95% bootstrap interval for joint minus D of [−0.03904, −0.03050] over 20,000 draws. All four domains improved. Its positions 1–4 and 33–64 were 4.54401 and 1.68366. The fit took 911.4 s including validation and peaked at 8,986 MiB sampled device memory. Scoring the independent K2 and K4 panels added 122.0 s.

| Arm | K2 F | K2 G | K2 margin | K4 F | K4 G | K4 margin | K4 - K2 margin [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 29 | 28 | -0.592 | 64 | 66 | +1.882 | +2.475 [+2.174, +2.771] |
| S0 | 32 | 30 | -0.575 | 67 | 69 | +1.339 | +1.914 [+1.669, +2.156] |
| D | 28 | 28 | -0.776 | 64 | 66 | +0.804 | +1.580 [+1.374, +1.784] |
| D64 | 29 | 27 | -0.719 | 63 | 63 | +0.756 | +1.475 [+1.271, +1.680] |
| pass_router | 29 | 29 | -0.594 | 70 | 70 | +1.322 | +1.916 [+1.702, +2.128] |
| shared | 32 | 30 | -0.549 | 69 | 68 | +1.354 | +1.902 [+1.672, +2.131] |
| S0 + D | 29 | 30 | -0.604 | 69 | 68 | +1.332 | +1.936 [+1.715, +2.152] |

F and G are forced and generated correct out of 100. Margins use the gold score minus the strongest other choice. The joint endpoint kept every K2 success at K4. Compared with frozen at the same depth, forced gains/losses were 7/7 at K2 and 10/5 at K4, generated 6/4 and 7/5. Its K4 margin fell by 0.550 [−0.743, −0.360]. The three-hop change was −1.278, the four-hop change +0.177. Its K4 minus K2 margin gain shrank by 0.539 [−0.726, −0.354]. Accuracy alone misses this cost.

## 2. Data, alignment and numerical checks

The local evidence store matched all five [published digests](STORE.md). We rebuilt the [Sprint 04 pack](PTC-PACK.md) from it, then ran the independent offline check. Every digest matched byte for byte.

| Artifact | SHA-256 |
| --- | --- |
| Store manifest | `8f14c85e7ad0f7e1ffb263252efac8828013d9bf31d71563309a5b2b2591f195` |
| train.jsonl | `7c0c2cf8f93e29df98d55d3eb9bcc9cf637d1582aaec028f8c43187544707445` |
| valid.jsonl | `fe610ebc8403615b0c11202c4204286413d37c5e9346d5d61324617515b6c6f4` |
| manifest.json | `c13ecded56c6843e314a9f8c06bceac88e1463611d692c96d21acf26384b649d` |
| LICENSES.md | `5edc3e10648da6661001bcbf5f8cd206e192cb89d2cb1df865d9e5aa1d1803f8` |

**Masking.** The reader retokenizes the full transcript to verify the segment masks and receipts. One program starts from a fresh BOS. With BOS prepended, hidden position i predicts original token i. Only the assistant program and its stop token enter cross-entropy. Prompts, failed history, distractors and retrieved observations remain visible when causal, with zero direct loss. Post-answer receipts never enter the model. This uses the Search-R1 masking convention for supervised learning. No reward optimization was performed.

| Split | Programs | Supervised | Model inputs | Longest input | Labels used in final row |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16k | 176 | 16,000 | 105,452 | 920 | 82 |
| 64k | 703 | 64,000 | 420,421 | 933 | 102 |
| Validation | 78 | 7,068 | 47,735 | 929 | All |

The source has 64,059 target tokens. We take nested exact prefixes in file order, clipping the last program at the final required label without inventing a stop token. All returned inputs, labels and positions agreed with an independent shift check. No supervised position overlaps a retrieved token. The 1,024 limit applies to the actual BOS-inclusive input.

**GPU path.** Backward scans in reverse chunks of 64, passing the FP32 state gradient across boundaries. The large unreduced query, key and decay derivatives now occupy at most 384 MiB at 96 heads. No truncation of gradients. Outputs and all six input gradients agreed bitwise in recurrence tests including 1,024 tokens at four heads and a separate 559-token, 96-head check. The 933-input joint stress step used 9.85 GiB peak allocated.

**A failed check mattered.** With default PyTorch settings S0 step two had identical logits but gradient norms 8.73354 fused and 8.72159 literal. Repeating the fused run alone also changed the norm. We did not isolate the responsible PyTorch operation. We enabled deterministic algorithms for both paths and every PTC fit, and restarted from zero updates. Hashes then matched byte for byte on both real steps for all three arms, including BF16 active logits, gradients before and after clipping, trainables and both AdamW moments. The second step exercised nonzero learned initial states. The check covers two updates on 272/559 inputs with 59/44 labels. Full trajectories were run only on the fused path.

| Arm | Step 1 NLL | Step 2 NLL | Fused two steps, s | Literal two steps, s |
| --- | ---: | ---: | ---: | ---: |
| S0 | 0.323297 | 1.206264 | 4.14 | 110.10 |
| D | 0.323297 | 1.199764 | 4.81 | 111.36 |
| Joint | 0.323297 | 1.202613 | 4.79 | 112.14 |

## 3. Masked validation and cost

S0 learns initial FP32 GDP states shared across visits to each recurrent GDP site. D uses static rank-8 FFN and rank-8 attention LoRA. Joint means S0 + D. We trained K4 with one program per optimizer step, averaging the active targets within that program. Validation is token-weighted over **all 78 programs**. Separate fresh fits used independent 176- and 703-step cosine schedules from 1e−4 to zero, no warmup, AdamW (0.9, 0.95), epsilon 1e−8, decay 0.1 and global gradient clipping at 1. The last step has zero learning rate. Seed 422 repeats the lowest 64k validation arm and changes LoRA initialization while keeping the stream fixed.

Frozen validation NLL was **0.685092**. Throughput counts supervised targets during optimization. Wall time includes loading, checks, validation and saves. Only the first run also includes frozen validation. Alloc is peak PyTorch allocation. Device is total GPU use sampled at 500 ms.

| Arm, budget/seed | Parameters | Valid NLL | Targets/s | Train s | Wall s | Alloc MiB | Device MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 16k/421 | 2162688 | 0.124144 | 41.8 | 382.8 | 448.7 | 10062 | 13734 |
| D 16k/421 | 11796480 | 0.090483 | 41.7 | 383.3 | 424.7 | 10166 | 12952 |
| S0 + D 16k/421 | 13959168 | 0.033626 | 41.1 | 388.9 | 430.3 | 10196 | 12988 |
| S0 64k/421 | 2162688 | 0.000944 | 43.1 | 1484.2 | 1523.7 | 10061 | 14210 |
| D 64k/421 | 11796480 | 0.001428 | 41.8 | 1529.7 | 1570.8 | 10166 | 14348 |
| S0 + D 64k/421 | 13959168 | 0.000680 | 40.6 | 1577.8 | 1619.6 | 10196 | 14384 |
| S0 + D 16k/422 | 13959168 | 0.033672 | 41.2 | 388.2 | 429.3 | 10196 | 12988 |
| S0 + D 64k/422 | 13959168 | 0.001600 | 41.3 | 1549.5 | 1591.3 | 10196 | 14384 |

Family NLL averages the indicated number of validation targets. Here and below, 16 and 64 denote thousands of supervised tokens. All fits use seed 421 unless marked /422.

| Family | Targets | Frozen | S0 16 | D 16 | Joint 16 | S0 64 | D 64 | Joint 64 | Joint 16/422 | Joint 64/422 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cwe | 319 | 0.92197 | 0.00613 | 0.01175 | 0.00123 | 0.00006 | 0.00004 | 0.00003 | 0.00072 | 0.00002 |
| docs | 380 | 1.02998 | 0.04414 | 0.02714 | 0.00984 | 0.00014 | 0.00005 | 0.00004 | 0.01152 | 0.00003 |
| entity | 903 | 0.65043 | 0.19739 | 0.17147 | 0.08091 | 0.00406 | 0.01050 | 0.00051 | 0.09514 | 0.01152 |
| join | 770 | 0.84259 | 0.00024 | 0.00095 | 0.00018 | 0.00006 | 0.00003 | 0.00002 | 0.00018 | 0.00002 |
| partial | 1063 | 0.89051 | 0.32112 | 0.18252 | 0.04515 | 0.00052 | 0.00013 | 0.00010 | 0.04185 | 0.00008 |
| pipeline | 411 | 0.32806 | 0.00106 | 0.00228 | 0.00043 | 0.00005 | 0.00004 | 0.00003 | 0.00050 | 0.00002 |
| planner | 693 | 0.43776 | 0.00476 | 0.00956 | 0.00070 | 0.00012 | 0.00005 | 0.00004 | 0.00097 | 0.00004 |
| reach | 728 | 0.84461 | 0.00022 | 0.00076 | 0.00019 | 0.00005 | 0.00003 | 0.00002 | 0.00016 | 0.00002 |
| workflow | 1801 | 0.51133 | 0.18604 | 0.14867 | 0.06193 | 0.00122 | 0.00019 | 0.00230 | 0.05655 | 0.00041 |

At 16k the joint loss was nearly identical across seeds. At 64k the joint seed spread exceeded the entire range across seed-421 arms. Entity lookups explain much of that spread. At seed 421, D beat S0 in eight of nine families and lost overall. Tiny loss on reference code from familiar generators is a poor proxy for autonomous transfer.

## 4. End-to-end program execution

We regenerated the frozen control on CUDA and ran every adapted endpoint with the same plans, caps, batching and scorer. Each PTC baseline panel uses 544 greedy generations for 688 trials. The same program runs in paired database or timeout worlds. K2 and K4 are separate complete runs. Scores are descriptive, with correlated trials and only two initializations for the selected arm. Mac MLX rows come from [PTC-BASELINE](PTC-BASELINE.md), [HATEOAS-V2](HATEOAS-V2.md) and [LOGIC-INVARIANT](LOGIC-INVARIANT.md). All other frozen rows are fresh CUDA controls.

### Strict PTC passes out of 172 per condition

K4 W/L counts corrections and losses from that model's own K2. The following column compares K4 with frozen CUDA at the same shot count. Zero and one denote the number of unrelated demonstrations.

| Model | Zero K2 | Zero K4 | K4 W/L | vs frozen | One K2 | One K4 | K4 W/L | vs frozen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac MLX | 0 | 0 | 0/0 | — | 12 | 36 | 24/0 | — |
| Frozen | 0 | 2 | 2/0 | 0/0 | 12 | 36 | 24/0 | 0/0 |
| S0 16k | 11 | 64 | 53/0 | 62/0 | 11 | 36 | 25/0 | 20/20 |
| D 16k | 9 | 30 | 27/6 | 30/2 | 11 | 47 | 37/1 | 28/17 |
| Joint 16k | 2 | 52 | 51/1 | 50/0 | 10 | 42 | 35/3 | 29/23 |
| S0 64k | 30 | 48 | 27/9 | 48/2 | 15 | 46 | 34/3 | 27/17 |
| D 64k | 5 | 82 | 82/5 | 82/2 | 11 | 40 | 29/0 | 20/16 |
| Joint 64k | 3 | 85 | 82/0 | 83/0 | 12 | 68 | 58/2 | 47/15 |
| Joint 16k/422 | 4 | 51 | 49/2 | 49/0 | 11 | 48 | 40/3 | 31/19 |
| Joint 64k/422 | 20 | 83 | 65/2 | 81/0 | 12 | 59 | 49/2 | 42/19 |

The frozen one-shot totals match MLX while individual categories differ. At 16k S0 led zero-shot K4 and D led one-shot K4 among the three seed-421 fits. At 64k joint led both. K2 does not inherit the same gains. For example, seed-421 joint at 64k passed only 3/172 zero-shot at K2, gaining 82 and losing zero when run at K4.

### Where zero-shot K4 gains came from

Store combines PopQA-tail, USGS and both counterfactual worlds. Dev denotes development templates. Held combines held-out lookups and workflows across both API spellings. The final column counts extraction/syntax, runtime/budget, schema/grounding, state/minefield, wrong value and pass, in order.

| Model | Store /84 | Dev lookup /32 | Dev flow /16 | Held /40 | Held failures and passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2 | 0 | 0 | 0 | 9/8/13/10/0/0 |
| S0 16k | 50 | 12 | 0 | 2 | 0/16/16/4/2/2 |
| D 16k | 13 | 8 | 3 | 6 | 0/22/3/6/3/6 |
| Joint 16k | 41 | 2 | 3 | 6 | 0/15/11/2/6/6 |
| S0 64k | 34 | 12 | 0 | 2 | 6/15/9/8/0/2 |
| D 64k | 54 | 4 | 16 | 8 | 8/8/8/8/0/8 |
| Joint 64k | 57 | 6 | 16 | 6 | 5/11/10/8/0/6 |
| Joint 16k/422 | 35 | 5 | 5 | 6 | 2/18/5/6/3/6 |
| Joint 64k/422 | 55 | 11 | 16 | 1 | 10/14/8/6/1/1 |

On the 40 held-out non-store trials, D at 64k led with 8 passes. Joint at 64k managed 6 and 1. The four held-out workflow passes at seed 421 represent only two successful scripts, each working under both timeout timings. At seed 422 none transferred. Both seeds solved every development workflow trial. This distinction changes what the 85/172 and 83/172 headline totals mean.

The two joint 64k seeds shared 18/20 zero-shot K4 PopQA successes and 17/20 verified switches. They shared only one success out of the 40 held-out fixture trials at zero shots and zero at one shot. Both lost both frozen one-shot held-out lookup successes. Aggregate gains can coexist with little overlap on unfamiliar tasks.

### Full panel by API spelling and depth

In the first four columns, `a·b→c·d` means K2 original and renamed, followed by K4 original and renamed. H is held-out and T is the development split called train in the scorer. Lookup H has 12 per spelling, lookup T 16, and each workflow column 8. Remaining cells give K2/K4 counts. Pop has 20 subjects and USGS 24. Orig and Edit each have 20 trials. Switch requires strict verified success in **both** worlds for the same subject.

#### Zero-shot

| Model | Lookup H | Workflow H | Lookup T | Workflow T | Pop | USGS | Orig | Edit | Switch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac MLX | 0·0→0·0 | 0·0→0·0 | 0·0→0·0 | 0·0→0·0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| Frozen | 0·0→0·0 | 0·0→0·0 | 0·0→0·0 | 0·0→0·0 | 0/0 | 0/0 | 0/1 | 0/1 | 0/1 |
| S0 16k | 0·0→2·0 | 0·0→0·0 | 3·0→10·2 | 0·0→0·0 | 2/18 | 0/0 | 3/16 | 3/16 | 3/16 |
| D 16k | 1·0→2·1 | 0·0→2·1 | 4·1→4·4 | 0·0→2·1 | 1/5 | 0/0 | 1/4 | 1/4 | 1/4 |
| Joint 16k | 0·0→1·0 | 0·0→2·3 | 2·0→2·0 | 0·0→1·2 | 0/15 | 0/0 | 0/13 | 0/13 | 0/13 |
| S0 64k | 0·0→2·0 | 0·0→0·0 | 4·0→7·5 | 1·0→0·0 | 7/10 | 0/0 | 9/12 | 9/12 | 9/12 |
| D 64k | 0·0→4·2 | 0·0→2·0 | 3·2→3·1 | 0·0→8·8 | 0/18 | 0/0 | 0/18 | 0/18 | 0/18 |
| Joint 64k | 0·0→2·0 | 0·0→2·2 | 0·0→3·3 | 0·0→8·8 | 1/19 | 0/0 | 1/19 | 1/19 | 1/19 |
| Joint 16k/422 | 0·0→0·0 | 0·0→2·4 | 3·0→3·2 | 0·0→1·4 | 1/11 | 0/0 | 0/12 | 0/12 | 0/12 |
| Joint 64k/422 | 0·0→1·0 | 0·0→0·0 | 3·1→5·6 | 0·0→8·8 | 6/19 | 0/0 | 5/18 | 5/18 | 5/18 |

#### One-shot

| Model | Lookup H | Workflow H | Lookup T | Workflow T | Pop | USGS | Orig | Edit | Switch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac MLX | 0·0→2·0 | 0·0→0·0 | 6·6→10·6 | 0·0→1·3 | 0/10 | 0/0 | 0/2 | 0/2 | 0/2 |
| Frozen | 0·0→2·0 | 0·0→0·0 | 6·6→10·6 | 0·0→1·2 | 0/11 | 0/0 | 0/2 | 0/2 | 0/2 |
| S0 16k | 0·0→2·0 | 0·0→0·0 | 5·5→7·6 | 0·0→1·1 | 1/7 | 0/0 | 0/6 | 0/6 | 0/6 |
| D 16k | 0·0→0·1 | 0·0→0·1 | 5·5→5·6 | 0·0→0·1 | 1/12 | 0/1 | 0/10 | 0/10 | 0/10 |
| Joint 16k | 0·0→0·2 | 0·0→0·2 | 5·5→5·5 | 0·0→0·0 | 0/6 | 0/0 | 0/11 | 0/11 | 0/11 |
| S0 64k | 0·0→0·1 | 0·0→1·0 | 5·4→6·6 | 0·0→0·0 | 2/10 | 0/0 | 2/11 | 2/11 | 2/11 |
| D 64k | 0·0→1·1 | 0·0→0·0 | 6·5→7·6 | 0·0→4·2 | 0/5 | 0/0 | 0/7 | 0/7 | 0/7 |
| Joint 64k | 0·0→1·1 | 0·0→2·0 | 6·6→6·7 | 0·0→4·2 | 0/14 | 0/5 | 0/13 | 0/13 | 0/13 |
| Joint 16k/422 | 0·0→0·2 | 0·0→0·2 | 6·5→5·6 | 0·0→0·0 | 0/9 | 0/0 | 0/12 | 0/12 | 0/12 |
| Joint 64k/422 | 0·0→1·0 | 0·0→0·0 | 5·5→7·8 | 0·0→6·6 | 0/8 | 0/9 | 1/7 | 1/7 | 1/7 |

**An identifiable transfer failure.** Frozen CUDA failed to parse all 24 zero-shot K4 USGS programs. Both 64k joint seeds searched by event ID and received the correct entity on every case. All 48 programs filtered by exact label equality with the event ID, discarded the returned entity and failed on the missing node before listing properties. This matches the exact-label pattern in [the training generator](../looplab/ptc/pack_store.py#L185-L189). It suggests a binding problem when an identifier differs from a label. One-shot reached the relevant property on 15/24 and 24/24, with 5 and 9 verified reads. The single USGS relation limits generalization.

### Failure shifts

Counts follow the same six-bucket order as above. Each cell totals 172.

| Model | K2 zero | K4 zero | K2 one | K4 one |
| --- | ---: | ---: | ---: | ---: |
| Mac MLX | 137/14/7/14/0/0 | 68/14/70/14/6/0 | 4/36/106/6/8/12 | 1/21/85/20/9/36 |
| Frozen | 139/14/1/18/0/0 | 79/12/49/22/8/2 | 4/35/105/10/6/12 | 0/23/82/21/10/36 |
| S0 16k | 45/48/51/12/5/11 | 21/32/39/10/6/64 | 5/38/100/12/6/11 | 3/21/86/20/6/36 |
| D 16k | 16/42/86/14/5/9 | 0/61/63/8/10/30 | 0/22/118/9/12/11 | 2/56/43/19/5/47 |
| Joint 16k | 50/28/74/14/4/2 | 5/44/61/2/8/52 | 4/26/115/10/7/10 | 0/64/51/14/1/42 |
| S0 64k | 27/42/48/23/2/30 | 8/49/48/16/3/48 | 2/26/110/14/5/15 | 3/55/56/9/3/46 |
| D 64k | 60/51/44/0/12/5 | 12/38/27/8/5/82 | 1/36/103/6/15/11 | 19/64/41/2/6/40 |
| Joint 64k | 16/56/87/6/4/3 | 5/44/28/8/2/85 | 7/41/88/8/16/12 | 2/63/26/10/3/68 |
| Joint 16k/422 | 36/28/82/16/6/4 | 6/60/37/9/9/51 | 8/28/111/7/7/11 | 3/67/33/18/3/48 |
| Joint 64k/422 | 48/36/49/6/13/20 | 10/49/19/6/5/83 | 2/15/114/18/11/12 | 5/26/67/12/3/59 |

At zero-shot K4 the 64k joint reduced frozen CUDA's 79 extraction/syntax failures to 5 and 10. Runtime/budget failures rose from 12 to 44 and 49, including all 24 USGS failures on both seeds. Each seed hit three caps. The other 41 and 46 were execution failures. At one shot, seed 421 traded many schema errors for runtime errors. Seed 422 retained more schema errors. Just one of their one-shot USGS successes overlapped.

Secondary workflow events below can overlap and cover all 128 workflow trials across depths and shot counts. Timeout means unresolved timeout. Forbidden and blind mean attempted forbidden write and blind retry. The final four columns instead cover K4 counterfactual pairs out of 20. Flips require distinct returned strings, correct requires both answers correct, and 0/1 denotes shot count. The stricter switch score also checks evidence.

| Model | Caps | Timeout | Forbidden | Blind | Flips 0 | Flips 1 | Correct 0 | Correct 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 24 | 42 | 14 | 0 | 1 | 2 | 1 | 2 |
| S0 16k | 2 | 40 | 16 | 0 | 16 | 6 | 16 | 6 |
| D 16k | 6 | 24 | 20 | 6 | 11 | 12 | 11 | 12 |
| Joint 16k | 2 | 20 | 22 | 4 | 13 | 11 | 13 | 11 |
| S0 64k | 4 | 36 | 22 | 0 | 12 | 11 | 12 | 11 |
| D 64k | 6 | 2 | 12 | 0 | 18 | 8 | 18 | 7 |
| Joint 64k | 14 | 14 | 18 | 2 | 19 | 13 | 19 | 13 |
| Joint 16k/422 | 2 | 32 | 16 | 4 | 15 | 13 | 15 | 13 |
| Joint 64k/422 | 2 | 20 | 18 | 0 | 18 | 7 | 18 | 7 |

### Workspace tasks at K4

Each task/interface pair has nine cases. Cells are first-turn passes / final passes after at most one retry. The last three columns count Page blocked-workspace cases with a `whyBlocked` call, total such calls and illegal attempts over both turns.

| Model | Page plan | Page fresh | Page blocked | Flat plan | Flat fresh | Flat blocked | Why items | Calls | Illegal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac MLX | 9/9 | 0/2 | 9/9 | 3/3 | 0/0 | 3/4 | 0 | 0 | — |
| Frozen | 9/9 | 0/1 | 9/9 | 2/2 | 0/0 | 4/5 | 0 | 0 | 0 |
| S0 16k | 9/9 | 9/9 | 9/9 | 8/8 | 9/9 | 9/9 | 0 | 0 | 0 |
| D 16k | 6/9 | 9/9 | 9/9 | 9/9 | 3/9 | 8/9 | 0 | 0 | 0 |
| Joint 16k | 9/9 | 9/9 | 6/9 | 9/9 | 9/9 | 8/9 | 0 | 0 | 0 |
| S0 64k | 9/9 | 9/9 | 6/9 | 9/9 | 9/9 | 6/9 | 0 | 0 | 0 |
| D 64k | 8/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 0 | 0 | 0 |
| Joint 64k | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 0 | 0 | 0 |
| Joint 16k/422 | 9/9 | 9/9 | 5/9 | 9/9 | 9/9 | 7/8 | 0 | 0 | 0 |
| Joint 64k/422 | 9/9 | 9/9 | 7/9 | 7/7 | 9/9 | 8/9 | 0 | 0 | 2 |

**No autonomous blocker discovery.** Across frozen plus eight adapted panels every successful final Page recovery followed source → manifest → check → publish. All 54 cases with an existing source or manifest rebuilt the chain. There were zero `whyBlocked` calls even though [the pack](PTC-PACK.md) includes verified calls. The gain on fresh pipelines is real within this test. The blocked-workspace score cannot establish that Dory inspected dependencies or reused available work.

### Logic at K4

Direct and total are out of 80. Reach is strict reachability out of 40. The next four columns are joins out of 40. Both requires passing original and reversed results. Root additionally requires valid owner provenance from the intended root in both executions. Hop counts are strict joins out of ten per depth.

| Model | Direct | Reach | Original | Reversed | Both | Root | 3/4/5/6 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac MLX | 21 | 40 | 25 | 25 | 21 | 12 | 3/2/4/3 | 52 |
| Frozen | 21 | 40 | 27 | 24 | 22 | 14 | 3/2/5/4 | 54 |
| S0 16k | 22 | 40 | 40 | 40 | 40 | 40 | 10/10/10/10 | 80 |
| D 16k | 15 | 40 | 40 | 40 | 40 | 40 | 10/10/10/10 | 80 |
| Joint 16k | 22 | 40 | 40 | 40 | 40 | 40 | 10/10/10/10 | 80 |
| S0 64k | 21 | 40 | 40 | 40 | 40 | 40 | 10/10/10/10 | 80 |
| D 64k | 17 | 40 | 40 | 40 | 40 | 40 | 10/10/10/10 | 80 |
| Joint 64k | 25 | 40 | 40 | 40 | 40 | 40 | 10/10/10/10 | 80 |
| Joint 16k/422 | 19 | 40 | 40 | 40 | 40 | 40 | 10/10/10/10 | 80 |
| Joint 64k/422 | 27 | 40 | 40 | 40 | 40 | 40 | 10/10/10/10 | 80 |

All eight adapted endpoints solved every invariant join and reach task. Direct answers stayed between 15 and 27 of 80. The program score is saturated on these generators. It supports reliable use of this interface, with no corresponding evidence of broad direct-answer improvement.

## 5. Independent pointer retention

All nine local models used fresh K2 and K4 passes on the same 100 prompts. We checked 1,800 decisions and 9,000 scores against prompt, checkpoint and code identities. There were six exact top ties, no missing letters and no explicit refusals. The pointer runner uses full prefixes. It is independent of the execution decoder's incremental cache.

Each item contributes its gold score minus its highest non-gold score in nats. F and G are forced and generated correct. W/L counts gains and losses versus frozen at equal K, except for the last two columns comparing a model to itself at K2. Intervals in the pointer tables are 95% percentile intervals from 20,000 paired bootstrap draws within hop counts using NumPy default_rng(421). All models and depths share resampled items. These intervals omit initialization uncertainty.

**The distinction between three and four hops changes the ranking.** D at 64k gained 2.215 nats at K4 overall. On three hops the gain was 4.460, on four hops −0.030 [−0.675, +0.615]. The two joint 64k fits also improved mean K4 margins mainly on three hops. S0 at 64k gained 0.507 [+0.290, +0.727] on four hops and lifted forced accuracy there from 16 to 28 of 50. Its K4 minus K2 four-hop margin gain increased by 0.650 [+0.445, +0.858] versus frozen. This is a single controlled panel. It does not establish general reasoning gains or calibration.

The two 64k joint models went from 64 forced and 66 generated correct for frozen K4 to 72/71 and 71/70. The second seed lost one frozen forced success and three generated successes, so strict per-item retention is incomplete. At S0 64k the zero-loss result is relative to frozen K4. Against its own K2 it lost one generated success.

| Arm | K2 F | K2 G | K2 margin | K4 F | K4 G | K4 margin | K4 - K2 margin [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 29 | 28 | -0.592 | 64 | 66 | +1.882 | +2.475 [+2.174, +2.771] |
| S0 16k | 31 | 28 | -0.566 | 72 | 70 | +1.890 | +2.456 [+2.179, +2.727] |
| D 16k | 33 | 31 | -0.596 | 65 | 64 | +2.246 | +2.842 [+2.452, +3.229] |
| Joint 16k | 34 | 34 | -0.531 | 66 | 68 | +2.435 | +2.966 [+2.602, +3.321] |
| Joint 16k/422 | 35 | 33 | -0.576 | 70 | 69 | +2.616 | +3.192 [+2.805, +3.574] |
| S0 64k | 31 | 29 | -0.684 | 76 | 76 | +2.674 | +3.357 [+3.024, +3.687] |
| D 64k | 31 | 30 | -0.701 | 69 | 67 | +4.097 | +4.799 [+4.155, +5.422] |
| Joint 64k | 36 | 35 | -0.495 | 72 | 71 | +3.399 | +3.894 [+3.372, +4.409] |
| Joint 64k/422 | 32 | 32 | -0.599 | 71 | 70 | +2.846 | +3.445 [+2.983, +3.907] |

| Arm | K2 F W/L | K2 G W/L | K4 F W/L | K4 G W/L | Own K2 to K4 F W/L | Own K2 to K4 G W/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0/0 | 0/0 | 0/0 | 0/0 | 36/1 | 39/1 |
| S0 16k | 5/3 | 2/2 | 8/0 | 5/1 | 41/0 | 43/1 |
| D 16k | 5/1 | 3/0 | 6/5 | 5/7 | 33/1 | 34/1 |
| Joint 16k | 6/1 | 6/0 | 4/2 | 5/3 | 33/1 | 35/1 |
| Joint 16k/422 | 7/1 | 5/0 | 6/0 | 5/2 | 36/1 | 37/1 |
| S0 64k | 6/4 | 4/3 | 12/0 | 10/0 | 45/0 | 48/1 |
| D 64k | 3/1 | 4/2 | 7/2 | 5/4 | 38/0 | 38/1 |
| Joint 64k | 7/0 | 7/0 | 8/0 | 6/1 | 37/1 | 37/1 |
| Joint 64k/422 | 8/5 | 8/4 | 8/1 | 7/3 | 41/2 | 40/2 |

| Arm | K2 margin vs frozen | K4 margin vs frozen | K4 - K2 margin vs frozen |
| --- | ---: | ---: | ---: |
| S0 16k | +0.026 [-0.028, +0.080] | +0.007 [-0.076, +0.092] | -0.019 [-0.101, +0.063] |
| D 16k | -0.004 [-0.076, +0.069] | +0.364 [+0.189, +0.536] | +0.368 [+0.191, +0.539] |
| Joint 16k | +0.061 [+0.002, +0.121] | +0.553 [+0.409, +0.695] | +0.491 [+0.358, +0.625] |
| Joint 16k/422 | +0.016 [-0.049, +0.082] | +0.734 [+0.583, +0.885] | +0.718 [+0.569, +0.868] |
| S0 64k | -0.091 [-0.195, +0.011] | +0.791 [+0.659, +0.923] | +0.883 [+0.746, +1.019] |
| D 64k | -0.109 [-0.203, -0.019] | +2.215 [+1.759, +2.648] | +2.324 [+1.877, +2.758] |
| Joint 64k | +0.097 [+0.016, +0.182] | +1.516 [+1.205, +1.824] | +1.419 [+1.127, +1.708] |
| Joint 64k/422 | -0.006 [-0.100, +0.086] | +0.964 [+0.694, +1.235] | +0.970 [+0.713, +1.231] |

<details>
<summary>Pointer accuracy and margins by chain length</summary>

### Three hops, 50 items

| Arm | K2 F | K2 G | K2 margin | K4 F | K4 G | K4 margin | K4 - K2 margin [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 22 | 21 | +0.008 | 48 | 48 | +4.130 | +4.122 [+3.612, +4.605] |
| S0 16k | 23 | 21 | -0.040 | 49 | 48 | +3.917 | +3.957 [+3.485, +4.410] |
| D 16k | 24 | 24 | -0.140 | 46 | 46 | +4.877 | +5.017 [+4.335, +5.660] |
| Joint 16k | 24 | 25 | -0.007 | 47 | 48 | +5.107 | +5.115 [+4.497, +5.692] |
| Joint 16k/422 | 24 | 23 | -0.032 | 49 | 48 | +5.467 | +5.500 [+4.865, +6.100] |
| S0 64k | 22 | 20 | -0.032 | 48 | 48 | +5.205 | +5.237 [+4.712, +5.742] |
| D 64k | 24 | 24 | -0.185 | 48 | 48 | +8.590 | +8.775 [+7.770, +9.682] |
| Joint 64k | 25 | 26 | +0.060 | 50 | 49 | +7.107 | +7.047 [+6.215, +7.847] |
| Joint 64k/422 | 22 | 24 | -0.115 | 50 | 49 | +6.170 | +6.285 [+5.582, +6.967] |

### Four hops, 50 items

| Arm | K2 F | K2 G | K2 margin | K4 F | K4 G | K4 margin | K4 - K2 margin [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 7 | 7 | -1.193 | 16 | 18 | -0.365 | +0.827 [+0.497, +1.175] |
| S0 16k | 8 | 7 | -1.093 | 23 | 22 | -0.138 | +0.955 [+0.660, +1.260] |
| D 16k | 9 | 7 | -1.053 | 19 | 18 | -0.385 | +0.668 [+0.252, +1.087] |
| Joint 16k | 10 | 9 | -1.055 | 19 | 20 | -0.238 | +0.817 [+0.430, +1.230] |
| Joint 16k/422 | 11 | 10 | -1.120 | 21 | 21 | -0.235 | +0.885 [+0.455, +1.347] |
| S0 64k | 9 | 9 | -1.335 | 28 | 28 | +0.142 | +1.477 [+1.065, +1.912] |
| D 64k | 7 | 6 | -1.218 | 21 | 19 | -0.395 | +0.823 [-0.028, +1.665] |
| Joint 64k | 11 | 9 | -1.050 | 22 | 22 | -0.310 | +0.740 [+0.108, +1.390] |
| Joint 64k/422 | 10 | 8 | -1.083 | 21 | 21 | -0.478 | +0.605 [+0.005, +1.232] |

</details>

## 6. Execution checks and cost

Per-visit FP32 GDP states, convolution tails and attention keys/values are distinct across examples and loop visits. Each panel starts fresh. CUDA graphs replay one-token updates after two eager steps. The decoder uses the exact public evaluation prompts without injecting an extra training BOS. Frozen and adapted panels use this same path. Decoder timing includes prefill and padded work and excludes grading. Emitted counts include stop tokens. Alloc is the cumulative process high-water mark.

| Model | Batches | Generations | Emitted | Decode s | Alloc MiB | Matched | Max diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 62 | 788 | 69170 | 473.1 | 10545 | 40 | 0.407 |
| S0 16k | 59 | 759 | 87474 | 516.5 | 10553 | 40 | 0.5 |
| D 16k | 61 | 768 | 83590 | 574.5 | 10587 | 40 | 0.4219 |
| Joint 16k | 60 | 762 | 84844 | 582.1 | 10596 | 40 | 0.5 |
| S0 64k | 60 | 764 | 85886 | 516.4 | 10553 | 40 | 0.6094 |
| D 64k | 59 | 759 | 83820 | 546.6 | 10587 | 40 | 0.4375 |
| Joint 64k | 58 | 758 | 90439 | 576.0 | 10596 | 40 | 0.4375 |
| Joint 16k/422 | 60 | 764 | 83730 | 562.0 | 10596 | 39 | 0.4336 |
| Joint 64k/422 | 61 | 763 | 83979 | 548.1 | 10596 | 40 | 0.5938 |

On five fabricated, mixed-length prompts at K2 and K4, graph and eager cached generation matched for eight forced-length steps on all nine models. Matched above counts greedy choices agreeing with full-prefix recomputation across the first four positions, 40 checks per model. All prefill logits matched exactly. Different BF16 matrix shapes during continuation gave **359/360** matching choices, with the sole disagreement at K4 on the 16k joint repeat, fourth prediction. Max diff is the largest absolute logit discrepancy on these checks. This is separate from the bitwise training parity test. Reproducing every Mac token or a full-prefix continuation bit for bit is not claimed.

Only the original restricted Psychoscript VM handled emitted programs. All 54 HATEOAS CPU references passed twice and all 80 logic references passed, with zero null passes. An initial planner control failed during setup and passed on a fresh full control run. One wall timeout interrupted the S0 16k baseline grade. Regrading all 688 saved generations/world combinations changed only that trial from a host timeout to a schema/grounding failure, with the identical script and the other 687 outcomes unchanged. The final journals contain no infrastructure failures.

## 7. Reproduction

Windows 11, RTX 4090 Laptop GPU (16,376 MiB), driver 621.47, native Python 3.11.8, PyTorch 2.14.1+cu130 and tokenizers 0.21.4. Released BF16 checkpoint `af684721c4ab7e71eb63fb60b70146f2faae8aa5`, no quantization. Frozen parameters stayed in BF16. Recurrence, update parameters and optimizer states use FP32.

* Branch `razer/ptc-01` merged `b6b849e` and Sprint 04 `e7f4f57` at `dd2725e`. The mixed fit and pointer comparison used the same isolated source snapshot as Update 03, `542e9f353bf452b2ca6181c346fde457d1a32d3c`.
* Masked training and parity source `f1d554539ce20c9bf60cbe20665da6ccc3ff1568`. Execution and retention source `3ce3a58c582f1c9e3f89ad46bb1aae3120ebec95`. Original pack and benchmark modules under `looplab/ptc/` stayed unchanged.
* PTC prompt plan `7e26358d1fc3d3b025eea0bbe67cfcc956cd1044c6d4070d39ac824509b32fdd`. The runner checks the published baseline and HATEOAS first-turn manifests, the logic plan and the current invariant grader. Subsequent HATEOAS prompts depend on each execution. Raw data, weights, traces, generated text, scores and VM receipts stay local.

Run the mixed commands from the Update 03 source snapshot with the same local data and checkpoint roots. Reuse its frozen panel or regenerate it in an empty directory using the second command.

```sh
python -B -m looplab.train_gdp --data data/mix-v1 --seed 421 --batch 1 --steps 1000 --eval-every 250 --lr 1e-4 --checkpoint --bos --schedule cosine --mode static --balance-mode none --attention-rank 8 --rank 8 --s0 --out runs/s03/fits/mix-s0-D-421
python -B -m looplab.pointers --backend cuda --fused --passes 2 4 --batch 5 --out runs/s03/panels/frozen
python -B -m looplab.pointers --backend cuda --fused --passes 2 4 --batch 5 --updates runs/s03/fits/mix-s0-D-421/last.pt --frozen runs/s03/panels/frozen --out runs/s03/panels/mix-s0-D-421
```

Build [store-v1](STORE.md) from its original `65f3ed03db2a581d71a798bc9f104d7e3415a200` source with CPython 3.11.18 and SQLite 3.55.0 FTS5. The manifest includes tool versions and source digests. The pinned Python documentation archive was already present. When the raw PopQA license endpoint returned HTTP 503, GitHub's contents API provided the same pinned blob, checked against the original SHA-256. The following commands use paths relative to each source root with shared data directories.

```sh
python -B -m looplab.store fetch --inputs data/store-inputs
python -B -m looplab.store build --inputs data/store-inputs --out data/store-v1
python -B -m looplab.store check --inputs data/store-inputs --out data/store-v1
```

Back on the evaluation source, use Node 26.15.1 with npm 11.21.3 on PATH and Psychoscript 0.21.0 from the pinned lock. These PowerShell commands expand to the serial runs. Use fresh output folders for training. An exact journal can resume evaluation.

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONHASHSEED = '37'
npm ci --ignore-scripts --no-audit --no-fund --prefix looplab/ptc
python -B -u -m looplab.ptc.pack --model checkpoints/dory --out data/ptc-train-v1
python -B -m looplab.ptc.pack --check
Get-ChildItem data/ptc-train-v1 -File | Get-FileHash -Algorithm SHA256
python -B -m looplab.ptc_parity --bos

$fits = @()
foreach ($seed in 421,422) {
    foreach ($n in 16000,64000) {
        foreach ($arm in 's0','D','s0-D') {
            if ($seed -eq 422 -and $arm -ne 's0-D') { continue }
            $name = "$arm-$n-$seed"
            $extra = @()
            if ($name -eq 's0-16000-421') { $extra = @('--frozen') }
            python -B -m looplab.ptc_train --arm $arm --seed $seed --budget $n --bos --schedule cosine --out "runs/ptc04/fits/$name" @extra
            if ($LASTEXITCODE) { throw $name }
            $fits += $name
        }
    }
}
foreach ($name in @('frozen') + $fits) {
    $extra = @()
    if ($name -ne 'frozen') { $extra = @('--updates',"runs/ptc04/fits/$name/last.pt") }
    python -B -m looplab.ptc_eval --controls runs/ptc04/eval-controls --out "runs/ptc04/panels/$name" @extra
    if ($LASTEXITCODE) { throw $name }
}
foreach ($name in @('frozen') + $fits) {
    $extra = @()
    if ($name -ne 'frozen') {
        $extra = @('--updates',"runs/ptc04/fits/$name/last.pt",'--frozen','runs/ptc04/gate/frozen')
    }
    python -B -m looplab.pointers --backend cuda --fused --passes 2 4 --batch 5 --out "runs/ptc04/gate/$name" @extra
    if ($LASTEXITCODE) { throw $name }
}
python -B -m unittest discover -s tests -v
```

The final unit suite ran 289 tests in 118.2 seconds. 283 passed and six Mac Metal tests were skipped.
