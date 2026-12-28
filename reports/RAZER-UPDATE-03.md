# Razer update 03 · Learning the starting state alongside LoRA

**S0 + D had the lowest curve-v1 loss in all three seeds.** At 64k it averaged 2.95477 nats per target on positions 5–64. It beat D64 by 0.00823 nats and S0 + pass router by 0.00217. It took 11.62 minutes per fit, about half the time of the routed combination. The advantage persisted on positions 33–64.

**The mixed screen gives a different reason to keep static D.** S0, D and D64 finished within 0.00071 nats overall on 5–64. On 33–64, D beat S0 by 0.01125. Both unstacked routers trailed D on every field. The mixed screen covered five standalone arms at seed 421. The winning combination from curve-v1 has yet to be tested on mix-v1.

**Higher pointer accuracy can accompany a smaller margin.** S0 + D averaged 69.33 correct forced answers at K4 versus 64 frozen. Its K4 margin fell on three-hop questions and rose on four-hop questions. Curve-trained shared was the only three-seed arm with zero new forced K4 mistakes relative to frozen in every seed. The next comparison should include both text loss and depth retention.

All 20 fits stopped at 1,000 steps. **No 1M training was launched.** All results below use the real weights. Lower validation negative log likelihood (NLL) is better. Higher pointer margin is better.

## Curve-v1 · 128 development windows

All seven arms used seed 421 first. The prespecified selection rule repeated D64, shared, S0 + D and S0 + pass router at seeds 422 and 423. Comparisons use matched seeds only. S0 refers to the learned GDP starting state. D is the rank-8 static FFN and attention control. Pass router refers to `pass_router`.

The first four columns of losses are **5–64** and the second four are **33–64**. Frozen K4 scored 3.169581 and 2.898335, respectively. The appendix gives every seed separately.

| Arm | Seeds | 16k · 5–64 | 32k | 48k | 64k | 16k · 33–64 | 32k | 48k | 64k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 1 | 2.989462 | 2.970777 | 2.963828 | 2.964022 | 2.741961 | 2.725846 | 2.719118 | 2.719354 |
| D | 1 | 2.995544 | 2.973974 | 2.963743 | 2.963358 | 2.747378 | 2.727299 | 2.716759 | 2.716690 |
| D64 | 3 | 2.995200 | 2.972751 | 2.963694 | 2.962998 | 2.747175 | 2.726000 | 2.716535 | 2.715981 |
| Pass router | 1 | 3.002673 | 2.977922 | 2.968682 | 2.967315 | 2.755768 | 2.732146 | 2.722952 | 2.721771 |
| Shared | 3 | 3.002998 | 2.977621 | 2.968266 | 2.967217 | 2.756964 | 2.732236 | 2.722878 | 2.722133 |
| S0 + D | 3 | 2.982426 | 2.963171 | 2.954360 | 2.954772 | 2.734499 | 2.716942 | 2.708504 | 2.708734 |
| S0 + pass router | 3 | 2.985095 | 2.965614 | 2.957293 | 2.956941 | 2.737143 | 2.719820 | 2.711559 | 2.711195 |

**S0 alone had a head start that shrank.** It led D by 0.00608 on 5–64 at 16k, drew level by 48k and trailed by 0.00066 at 64k. Exactly half the windows favored S0 at the endpoint. On 33–64 it went from leading by 0.00542 to trailing by 0.00266. This reconciles a large effect early in training with much smaller endpoint differences.

**S0 added useful capacity to both LoRA designs.** At seed 421 adding S0 to D saved 0.00837 on 5–64. Adding it to pass router saved 0.01051. S0 + D's three individual gaps to D64 were −0.00797, −0.00853 and −0.00818. Its mean loss rose by 0.00041 from 48k to 64k while the routed combination improved by 0.00035. A crossover beyond this budget remains untested. The cosine schedule reached zero, so simply resuming these checkpoints would change the intended learning-rate history.

### Matched 64k differences

Negative favors the first arm. Wins count windows with lower 5–64 loss after averaging matched seeds. The intervals condition on those seeds. The 33–64 band is nested inside the primary band.

| First minus second | Seeds | 5–64 [95%] | Wins / 128 | 33–64 [95%] |
| --- | ---: | ---: | ---: | ---: |
| S0 + D − D64 | 3 | −0.00823 [−0.01265, −0.00380] | 83 | −0.00725 [−0.01240, −0.00213] |
| (S0 + D) − (S0 + pass router) | 3 | −0.00217 [−0.00330, −0.00107] | 77 | −0.00246 [−0.00403, −0.00093] |
| S0 + pass router − D64 | 3 | −0.00606 [−0.01076, −0.00135] | 81 | −0.00479 [−0.01020, +0.00067] |
| Shared − D64 | 3 | +0.00422 [+0.00182, +0.00669] | 53 | +0.00615 [+0.00273, +0.00961] |
| S0 − D | 1 | +0.00066 [−0.00483, +0.00615] | 64 | +0.00266 [−0.00375, +0.00933] |
| D64 − D | 1 | −0.00039 [−0.00132, +0.00053] | 63 | −0.00089 [−0.00227, +0.00049] |
| Pass router − Shared | 1 | +0.00091 [−0.00041, +0.00225] | 61 | +0.00090 [−0.00088, +0.00272] |
| Pass router − D64 | 1 | +0.00435 [+0.00203, +0.00668] | 50 | +0.00597 [+0.00273, +0.00930] |
| S0 + D − D | 1 | −0.00837 [−0.01294, −0.00383] | 85 | −0.00815 [−0.01329, −0.00304] |
| S0 + D − S0 | 1 | −0.00903 [−0.01165, −0.00645] | 95 | −0.01081 [−0.01480, −0.00709] |
| S0 + pass router − Pass router | 1 | −0.01051 [−0.01532, −0.00580] | 82 | −0.01057 [−0.01602, −0.00512] |

The original [FineWeb-Edu screen](PROTOCOL.md#which-model-advances-to-1m) suggested a practical margin of 0.005 over static. Neither unstacked router beat D64. The routed stack cleared that magnitude against D64, but its appropriate static counterpart, S0 + D, was better and faster. The protocol was written for other arms and an additional QA check. These numbers alone do not qualify a model for extension.

## Mix-v1 · four domains, 512 development windows

The prefix contains 250 training windows in each domain. The four domain columns below are mean 5–64 NLL on 128 windows each. The final two columns weight domains equally. Tool use means predicting ToolACE dialogue text. No tool execution was scored here.

| Arm | Prose | Math | Code | Tool use | All 5–64 | All 33–64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 3.130481 | 1.916404 | 2.126494 | 3.080307 | 2.563422 | 2.174521 |
| S0 | 2.728625 | 1.436882 | 1.957471 | 2.128194 | 2.062793 | 1.724564 |
| D | 2.721558 | 1.448105 | 1.966817 | 2.116327 | 2.063202 | 1.713316 |
| D64 | 2.725599 | 1.448679 | 1.967537 | 2.112189 | 2.063501 | 1.713517 |
| Pass router | 2.747732 | 1.470102 | 1.971451 | 2.133491 | 2.080694 | 1.727265 |
| Shared | 2.741513 | 1.463917 | 1.971899 | 2.129434 | 2.076691 | 1.722219 |

- **S0 versus D.** The aggregate 5–64 gap was −0.00041 [−0.00548, +0.00473]. S0's clearest gain was on math, −0.01122 [−0.01808, −0.00440]. Across domains its gap on 33–64 was +0.01125 [+0.00439, +0.01815]. Evaluating only the full 5–64 band would hide this difference.
- **D64 versus D.** The overall gap was +0.00030 [−0.00047, +0.00106]. D64 gained on tool text, −0.00414 [−0.00587, −0.00244]. The larger static FFN had little overall advantage.
- **Routing.** Shared trailed D by 0.01349 [+0.01085, +0.01617] and pass router trailed by 0.01749 [+0.01499, +0.02005]. Shared beat pass router by 0.00400 [0.00257, 0.00544]. This reverses their ordering in the earlier FFN-only study. The history, schedule, placement, scaling, balancing and stream changed together, so the reversal cannot identify the cause.

The first four columns are **5–64**, the next four **33–64**.

| Arm | 16k · 5–64 | 32k | 48k | 64k | 16k · 33–64 | 32k | 48k | 64k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 2.144829 | 2.091821 | 2.066619 | 2.062793 | 1.795128 | 1.750439 | 1.727749 | 1.724564 |
| D | 2.148869 | 2.092219 | 2.067247 | 2.063202 | 1.782841 | 1.737828 | 1.717274 | 1.713316 |
| D64 | 2.148024 | 2.093423 | 2.067461 | 2.063501 | 1.781393 | 1.738676 | 1.716860 | 1.713517 |
| Pass router | 2.179565 | 2.111105 | 2.085179 | 2.080694 | 1.807442 | 1.753543 | 1.731827 | 1.727265 |
| Shared | 2.176755 | 2.105993 | 2.080858 | 2.076691 | 1.804005 | 1.746961 | 1.726230 | 1.722219 |

## Independent depth and retention check

We ran the same 100 [pointer chains](POINTERS.md) on frozen Dory and every saved endpoint, 50 three-hop and 50 four-hop. Every K2 and K4 prediction used a fresh full-prefix computation at that depth with native prompts. K2 uses visits one and two with K2 conditioning. We used exactly matched prompt lengths in batches of up to five, never adding the text-training marker. All five combined choice scores per decision, prompt hashes and generated responses are retained locally.

**F** means a forced choice from the five scores. **G** means the parsed greedy response. Margin is gold log-sum-exp score minus the largest distractor score, in nats. Ties can yield a zero margin and a tie-broken letter. Counts are out of 100 and averaged over the same seeds as the loss tables. The frozen reference was run once.

| Stream and arm | Fits | K2 F | K2 G | K2 margin | K4 F | K4 G | K4 margin | K4 − K2 margin [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 1 | 29 | 28 | −0.592 | 64 | 66 | 1.882 | +2.475 [+2.174, +2.771] |
| Curve · S0 | 1 | 28 | 28 | −0.561 | 69 | 68 | 1.564 | +2.125 [+1.859, +2.387] |
| Curve · D | 1 | 29 | 27 | −0.596 | 67 | 67 | 1.194 | +1.790 [+1.575, +2.000] |
| Curve · D64 | 3 | 26.33 | 25.33 | −0.611 | 65.67 | 66 | 1.168 | +1.780 [+1.562, +1.993] |
| Curve · Pass router | 1 | 30 | 32 | −0.533 | 69 | 70 | 1.745 | +2.277 [+2.014, +2.535] |
| Curve · Shared | 3 | 28.67 | 29 | −0.538 | 69 | 68.67 | 1.710 | +2.248 [+1.982, +2.507] |
| Curve · S0 + D | 3 | 28.33 | 27 | −0.575 | 69.33 | 70.33 | 1.442 | +2.017 [+1.773, +2.257] |
| Curve · S0 + pass router | 3 | 28 | 27.67 | −0.555 | 70.67 | 70.33 | 1.579 | +2.134 [+1.865, +2.399] |
| Mix · S0 | 1 | 32 | 30 | −0.575 | 67 | 69 | 1.339 | +1.914 [+1.669, +2.156] |
| Mix · D | 1 | 28 | 28 | −0.776 | 64 | 66 | 0.804 | +1.580 [+1.374, +1.784] |
| Mix · D64 | 1 | 29 | 27 | −0.719 | 63 | 63 | 0.756 | +1.475 [+1.271, +1.680] |
| Mix · Pass router | 1 | 29 | 29 | −0.594 | 70 | 70 | 1.322 | +1.916 [+1.702, +2.128] |
| Mix · Shared | 1 | 32 | 30 | −0.549 | 69 | 68 | 1.354 | +1.902 [+1.672, +2.131] |

**The depth benefit persisted at every endpoint.** All 20 adapted checkpoints gained mean margin going from K2 to K4. All 20 had smaller gains than frozen's +2.475 nats. The same-budget K4 margins also fell in every fit. For example, D on mix-v1 exactly matched frozen K4's 64 forced and 66 generated successes but gained nine forced answers and lost nine others. Its K4 margin fell by 1.079 nats. The screen has no preregistered cutoff for an acceptable margin decrease.

**The two hop counts moved in different directions.** On curve-v1, S0 + D's K4 margin relative to frozen fell by 1.099 nats on three hops [−1.391, −0.813] while rising by 0.218 on four hops [+0.047, +0.385]. S0 + pass router showed the same pattern at −0.818 [−1.095, −0.562] and +0.212 [+0.064, +0.354]. Both averaged 49/50 forced three-hop answers at K4. Four-hop margins remained negative even at K4. A lower mean margin across the whole panel does not imply uniform damage to multi-hop lookup.

**Individual answers matter.** Shared corrected five forced K4 answers and lost none on each curve seed. It lost 1, 1 and 0 generated K4 answers in seed order. S0 + D lost 4, 3 and 4 previously correct forced answers in seed order. S0 + pass router lost two per seed. Going from their *own* K2 to K4, both stacked designs preserved all previously correct answers under both scoring rules, across all three seeds.

We verified 4,200 decisions and 21,000 combined choice scores. There were 12 exact ties for the highest score, no missing generated letters and no explicit refusals. We recomputed decisions, margins, flips and summary counts from local records, and checked the scorer, checkpoint, data and prompt fingerprints.

### Paired gains and losses

Each cell gives corrections / regressions. The first four columns compare an adapter with frozen Dory at the same budget. The last two compare K4 to K2 within that model. Gains and losses can cancel in accuracy. Fractions express mean counts over seeds.

| Stream and arm | K2 F | K4 F | K2 G | K4 G | K2→K4 F | K2→K4 G |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0/0 | 0/0 | 0/0 | 0/0 | 36/1 | 39/1 |
| Curve · S0 | 2/3 | 8/3 | 2/2 | 5/3 | 41/0 | 40/0 |
| Curve · D | 5/5 | 7/4 | 3/4 | 7/6 | 40/2 | 41/1 |
| Curve · D64 | 3.33/6 | 7/5.33 | 2.33/5 | 6/6 | 41.33/2 | 41.67/1 |
| Curve · Pass router | 1/0 | 5/0 | 4/0 | 4/0 | 40/1 | 39/1 |
| Curve · Shared | 2.67/3 | 5/0 | 2.33/1.33 | 3.33/0.67 | 41.33/1 | 40.67/1 |
| Curve · S0 + D | 3.33/4 | 9/3.67 | 3/4 | 7.33/3 | 41/0 | 43.33/0 |
| Curve · S0 + pass router | 1.67/2.67 | 8.67/2 | 2/2.33 | 7.67/3.33 | 42.67/0 | 42.67/0 |
| Mix · S0 | 6/3 | 8/5 | 3/1 | 7/4 | 36/1 | 40/1 |
| Mix · D | 10/11 | 9/9 | 10/10 | 8/8 | 39/3 | 41/3 |
| Mix · D64 | 11/11 | 9/10 | 9/10 | 9/12 | 37/3 | 37/1 |
| Mix · Pass router | 8/8 | 10/4 | 6/5 | 8/4 | 42/1 | 41/0 |
| Mix · Shared | 10/7 | 9/4 | 8/6 | 7/5 | 40/3 | 40/2 |

### Margin changes

Each of the first two columns compares the adapter to frozen at the indicated depth. The last subtracts frozen's K4−K2 margin change from the adapter's. A change near zero can coexist with shifts at both depths. The appendix separates the two hop counts.

| Stream and arm | K2 vs frozen [95%] | K4 vs frozen [95%] | Change in K4 − K2 [95%] |
| --- | ---: | ---: | ---: |
| Curve · S0 | +0.031 [−0.038, +0.101] | −0.319 [−0.469, −0.174] | −0.350 [−0.506, −0.201] |
| Curve · D | −0.004 [−0.114, +0.106] | −0.689 [−0.874, −0.504] | −0.685 [−0.874, −0.494] |
| Curve · D64 | −0.019 [−0.128, +0.091] | −0.714 [−0.896, −0.530] | −0.695 [−0.885, −0.505] |
| Curve · Pass router | +0.060 [−0.004, +0.126] | −0.138 [−0.231, −0.041] | −0.198 [−0.299, −0.094] |
| Curve · Shared | +0.055 [−0.009, +0.120] | −0.172 [−0.271, −0.072] | −0.227 [−0.331, −0.121] |
| Curve · S0 + D | +0.018 [−0.064, +0.101] | −0.440 [−0.608, −0.274] | −0.458 [−0.633, −0.288] |
| Curve · S0 + pass router | +0.038 [−0.028, +0.105] | −0.303 [−0.459, −0.156] | −0.341 [−0.497, −0.193] |
| Mix · S0 | +0.017 [−0.055, +0.090] | −0.544 [−0.700, −0.390] | −0.561 [−0.713, −0.416] |
| Mix · D | −0.184 [−0.353, −0.018] | −1.079 [−1.341, −0.814] | −0.895 [−1.153, −0.641] |
| Mix · D64 | −0.126 [−0.284, +0.027] | −1.126 [−1.386, −0.863] | −1.000 [−1.256, −0.750] |
| Mix · Pass router | −0.001 [−0.106, +0.100] | −0.560 [−0.738, −0.383] | −0.559 [−0.741, −0.375] |
| Mix · Shared | +0.044 [−0.064, +0.150] | −0.529 [−0.716, −0.340] | −0.573 [−0.769, −0.376] |

## Routing and compute

We captured the last training window before each validation, before optimizer and bias updates. Each cell averages 40 recurrent FFN visits and the available seeds. ESS is mean 1/(w₁² + w₂²), with 2 indicating equal mixture weights. Unused counts experts with no assignment on that visit. Entropy uses hard assignment frequencies in nats. Output cosine compares each nonzero pair of expert changes on up to four common probe tokens, after subtracting the frozen branch. BOS is excluded. These [diagnostics](RECIPES.md) apply only to routed arms.

| Stream and arm | Targets | ESS | Unused / 16 | Entropy | Output cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| Curve · Pass router | 16k | 1.538 | 3.650 | 1.816 | 0.240 |
| Curve · Pass router | 32k | 1.542 | 3.475 | 1.940 | 0.216 |
| Curve · Pass router | 48k | 1.518 | 2.200 | 2.087 | 0.213 |
| Curve · Pass router | 64k | 1.446 | 1.750 | 2.135 | 0.215 |
| Curve · Shared | 16k | 1.488 | 4.475 | 1.671 | 0.172 |
| Curve · Shared | 32k | 1.502 | 3.000 | 1.964 | 0.152 |
| Curve · Shared | 48k | 1.475 | 2.583 | 2.047 | 0.146 |
| Curve · Shared | 64k | 1.429 | 2.142 | 2.072 | 0.150 |
| Curve · S0 + pass router | 16k | 1.777 | 2.717 | 2.132 | 0.218 |
| Curve · S0 + pass router | 32k | 1.729 | 2.192 | 2.192 | 0.207 |
| Curve · S0 + pass router | 48k | 1.699 | 1.550 | 2.298 | 0.202 |
| Curve · S0 + pass router | 64k | 1.667 | 1.175 | 2.336 | 0.208 |
| Mix · Pass router | 16k | 1.437 | 3.975 | 1.701 | 0.219 |
| Mix · Pass router | 32k | 1.460 | 4.575 | 1.816 | 0.181 |
| Mix · Pass router | 48k | 1.523 | 3.375 | 1.982 | 0.172 |
| Mix · Pass router | 64k | 1.403 | 2.150 | 2.055 | 0.169 |
| Mix · Shared | 16k | 1.475 | 5.000 | 1.605 | 0.152 |
| Mix · Shared | 32k | 1.474 | 4.475 | 1.833 | 0.124 |
| Mix · Shared | 48k | 1.547 | 3.500 | 1.952 | 0.116 |
| Mix · Shared | 64k | 1.404 | 2.375 | 2.026 | 0.114 |

At 64k on curve-v1, S0 + pass router used more experts per visit and mixed more evenly than either unstacked router. That did not translate into a win over S0 + D. These are snapshots, so an unused expert need not be permanently inactive. The mixed stream cycles prose, math, code and tool use. Steps 250 and 750 sampled math, steps 500 and 1,000 tool use. These snapshots cannot estimate specialization by domain.

### Measured cost

Wall minutes average complete training processes, including model load, frozen checks, validation and saves. Rates divide pooled updates and targets by optimization time only. Peaks are maxima over fits in GiB. The first two are PyTorch allocated and reserved memory. The third is total device use sampled at 0.5 seconds, which can miss brief peaks. Clipped is the percentage of updates with pre-clip gradient norm above one.

| Stream and arm | Fits | Trainables | Steps/s | Targets/s | Wall min | Peak GiB, allocated / reserved / device | Clipped % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Curve · S0 | 1 | 2,162,688 | 2.020 | 129.30 | 9.77 | 8.23 / 8.37 / 8.64 | 100.0 |
| Curve · D | 1 | 11,796,480 | 1.705 | 109.15 | 11.44 | 8.34 / 8.48 / 8.75 | 92.1 |
| Curve · D64 | 3 | 80,609,280 | 1.686 | 107.93 | 11.60 | 9.36 / 9.49 / 9.76 | 49.5 |
| Curve · Pass router | 1 | 23,592,960 | 0.858 | 54.90 | 22.20 | 8.54 / 8.59 / 8.86 | 88.7 |
| Curve · Shared | 3 | 22,118,400 | 0.886 | 56.70 | 21.47 | 8.52 / 8.58 / 8.85 | 89.1 |
| Curve · S0 + D | 3 | 13,959,168 | 1.678 | 107.36 | 11.62 | 8.37 / 8.51 / 8.78 | 100.0 |
| Curve · S0 + pass router | 3 | 25,755,648 | 0.830 | 53.11 | 22.76 | 8.57 / 8.63 / 8.90 | 100.0 |
| Mix · S0 | 1 | 2,162,688 | 2.008 | 128.51 | 13.84 | 8.23 / 8.37 / 8.64 | 100.0 |
| Mix · D | 1 | 11,796,480 | 1.686 | 107.93 | 15.84 | 8.34 / 8.48 / 8.75 | 93.2 |
| Mix · D64 | 1 | 80,609,280 | 1.657 | 106.03 | 16.13 | 9.36 / 9.49 / 9.76 | 85.4 |
| Mix · Pass router | 1 | 23,592,960 | 0.875 | 56.02 | 28.85 | 8.54 / 8.59 / 8.86 | 90.3 |
| Mix · Shared | 1 | 22,118,400 | 0.923 | 59.08 | 27.49 | 8.52 / 8.63 / 8.90 | 90.5 |

The training processes took 5.80 hours together. The 512-window mixed validation costs more than the 128-window curve panel. All fits with S0 clipped at every step. That is a reason to measure separate gradient norms for GDP states and LoRA factors before attributing their joint effect to a specific mechanism.

Pointer scoring on frozen plus all 20 endpoints took 47.70 minutes in total. The highest sampled device use was 12.30 GiB for these longer prompts. Fit and pointer timings exclude the separate parity and unit checks.

## What to test next

1. **Retest S0 + D on mixed and longer text before extending training.** Pair it with D, S0 and S0 + pass router, hold the schedule fixed and use new documents. The [Mac's Sprint 02 check](https://github.com/macshonle/dory-loop-lab/blob/cfdf70584caafda1d3d2863a32714c4f8c56b7b3/reports/S0-DECAY.md) measured a 0.02203-nat S0 advantage over D-bos at positions 257–512 after only 32 updates. Our 1,000-step S0 result concerns 64-target windows. Whether stacking helps beyond the first 64 predictions remains open.
2. **Keep shared as the routed retention control.** The repeated text results favor S0 + D. Shared preserved more frozen decisions, and S0 + pass router had the highest average forced K4 accuracy among repeated arms. Repeat on fresh pointer chains with a prespecified tolerance for regressions and separate margin checks by hop. The [earlier Mac handoff](https://github.com/macshonle/dory-loop-lab/blob/d1f7e2bb42e0ffa969e6bb7b3dbf387d3d7ccf2f/reports/MAC-SPRINT-02.md) also mentions replay and separate. They were outside this screen.
3. **Check actual program behavior.** The [Mac's Sprint 03 experiments](https://github.com/macshonle/dory-loop-lab/blob/e2522a8f91098f8fecf35f444893deee1015cb49/reports/MAC-SPRINT-03.md) found 65/80 correct graph answers with programs versus 21/80 direct. The program arm included a worked example, an API and queryable facts. The [Sprint 04 handoff](https://github.com/macshonle/dory-loop-lab/blob/e7f4f57d10b129287c4bbef90a03fbc09067296b/reports/MAC-SPRINT-04.md) rescored the original programs at **52/80** when requiring both result orders and verified root evidence for joins. Use this stricter criterion. Compare frozen and the leading adapters with the same examples and evidence, counting schema compliance, correct writes and returned values separately. Lower tool-text loss alone cannot predict those outcomes.

### Response to the Mac's Sprint 04 handoff

The two interventions complement each other here. Calling their gains additive would overstate the result. At seed 421, S0 and D independently saved 0.20556 and 0.20622 nats against frozen. Their combination saved 0.21459. Much of the improvement overlaps.

The [verified program pack](https://github.com/macshonle/dory-loop-lab/blob/2ddd0902e0ac204e73e0c414737f642f89a81a49/reports/PTC-PACK.md) has 703 training programs with 64,059 active targets and 78 validation programs. Rebuild and verify its hashes locally before use. Reset state per program, mask retrieved material and use the first 82 active targets of row 176 at 16k or 102 of row 703 at 64k. The longest input through the stop token with BOS is 934 tokens. The new CUDA **inference** path covers that length. The current **backward** path is validated only through 65. Test the mask, memory and gradient parity on longer programs before timing any adapter comparison. The 64k text timings here cannot price that workload.

The later Mac reports were fetched during the run. The snapshot stayed at Sprint 01 throughout. No new Mac training or scoring logic entered this comparison.

## How to read the intervals

Each interval is a paired 95% percentile interval with 20,000 draws from NumPy `default_rng(421)`. For curve-v1 we paired identical windows and matched seeds, averaged within window over seeds and resampled 128 whole windows. For mix-v1 we resampled independently within fields, drawing 128 windows apiece except for code, where we drew 32 files and kept their four windows together. For pointer chains we resampled paired items within each hop count after averaging across matched seeds. Every contrast keeps arms and depths paired.

The intervals reflect sampling of these development examples. They exclude training-seed uncertainty, selection on the same data and multiplicity across comparisons. The tiny CPU tests check code only. We used one shared peak rate and one stream ordering, with rank scaling on only the specified arms. These controls remove several earlier ambiguities but cannot isolate routing from optimization, placement or trainable capacity.

## Appendix · per-seed curve trajectories

The first four columns are **5–64**, the next four **33–64**.

| Arm | Seed | 16k · 5–64 | 32k | 48k | 64k | 16k · 33–64 | 32k | 48k | 64k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 421 | 2.989462 | 2.970777 | 2.963828 | 2.964022 | 2.741961 | 2.725846 | 2.719118 | 2.719354 |
| D | 421 | 2.995544 | 2.973974 | 2.963743 | 2.963358 | 2.747378 | 2.727299 | 2.716759 | 2.716690 |
| D64 | 421 | 2.995373 | 2.972849 | 2.963862 | 2.962968 | 2.747234 | 2.726352 | 2.716919 | 2.715804 |
| D64 | 422 | 2.995488 | 2.972845 | 2.963663 | 2.963174 | 2.747694 | 2.725784 | 2.716517 | 2.716752 |
| D64 | 423 | 2.994740 | 2.972560 | 2.963557 | 2.962852 | 2.746598 | 2.725865 | 2.716170 | 2.715387 |
| Pass router | 421 | 3.002673 | 2.977922 | 2.968682 | 2.967315 | 2.755768 | 2.732146 | 2.722952 | 2.721771 |
| Shared | 421 | 3.002699 | 2.977372 | 2.967462 | 2.966403 | 2.756925 | 2.732058 | 2.721906 | 2.720870 |
| Shared | 422 | 3.002761 | 2.977770 | 2.968597 | 2.967789 | 2.756823 | 2.732554 | 2.723499 | 2.722639 |
| Shared | 423 | 3.003533 | 2.977721 | 2.968738 | 2.967459 | 2.757144 | 2.732095 | 2.723228 | 2.722891 |
| S0 + D | 421 | 2.981775 | 2.962946 | 2.954513 | 2.954993 | 2.733636 | 2.716082 | 2.708543 | 2.708539 |
| S0 + D | 422 | 2.983389 | 2.963733 | 2.954112 | 2.954648 | 2.735658 | 2.717986 | 2.708326 | 2.708923 |
| S0 + D | 423 | 2.982115 | 2.962834 | 2.954454 | 2.954675 | 2.734202 | 2.716757 | 2.708644 | 2.708741 |
| S0 + pass router | 421 | 2.984689 | 2.965342 | 2.957348 | 2.956801 | 2.736275 | 2.719431 | 2.711894 | 2.711199 |
| S0 + pass router | 422 | 2.985602 | 2.965666 | 2.957105 | 2.957034 | 2.737705 | 2.720124 | 2.711036 | 2.711447 |
| S0 + pass router | 423 | 2.984993 | 2.965835 | 2.957427 | 2.956987 | 2.737448 | 2.719904 | 2.711748 | 2.710938 |

## Appendix · pointer performance by hop count

Every pair gives K2 / K4, with counts out of 50. F and G are forced and generated accuracy counts. Margins use all five scores.

| Stream and arm | 3-hop F | 3-hop G | 3-hop margin | 4-hop F | 4-hop G | 4-hop margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 22/48 | 21/48 | 0.008 / 4.130 | 7/16 | 7/18 | −1.193 / −0.365 |
| Curve · S0 | 21/49 | 21/49 | −0.105 / 3.307 | 7/20 | 7/19 | −1.018 / −0.180 |
| Curve · D | 21/47 | 20/47 | −0.168 / 2.612 | 8/20 | 7/20 | −1.025 / −0.225 |
| Curve · D64 | 19/47 | 18.33/47 | −0.172 / 2.583 | 7.33/18.67 | 7/19 | −1.051 / −0.247 |
| Curve · Pass router | 23/49 | 24/49 | −0.010 / 3.685 | 7/20 | 8/21 | −1.055 / −0.195 |
| Curve · Shared | 22/49 | 21.67/48.33 | −0.027 / 3.626 | 6.67/20 | 7.33/20.33 | −1.048 / −0.205 |
| Curve · S0 + D | 20.33/49 | 20/49 | −0.127 / 3.031 | 8/20.33 | 7/21.33 | −1.022 / −0.147 |
| Curve · S0 + pass router | 21/49 | 20.67/49 | −0.093 / 3.312 | 7/21.67 | 7/21.33 | −1.016 / −0.153 |
| Mix · S0 | 22/46 | 22/46 | −0.128 / 2.910 | 10/21 | 8/23 | −1.023 / −0.233 |
| Mix · D | 17/48 | 17/48 | −0.385 / 1.985 | 11/16 | 11/18 | −1.168 / −0.378 |
| Mix · D64 | 17/47 | 16/46 | −0.350 / 1.872 | 12/16 | 11/17 | −1.088 / −0.360 |
| Mix · Pass router | 20/49 | 22/49 | −0.125 / 2.902 | 9/21 | 7/21 | −1.063 / −0.258 |
| Mix · Shared | 21/49 | 21/48 | −0.100 / 2.945 | 11/20 | 9/20 | −0.998 / −0.238 |

## What was held fixed

The Mac's [32-step S0 advantage](CONTROLS.md) of 0.07580 nats was measured with BOS **at evaluation** after unmarked training. This experiment trains and evaluates with BOS and uses a different optimizer schedule. It tests whether the advantage persists under the new recipe. A direct comparison with [Update 02](https://github.com/macshonle/dory-loop-lab/blob/581c60272a6fd2ab0c0b2bd32910166bbd751b0d/reports/RAZER-UPDATE-02.md) would change several variables together.

- All arms start fresh from unquantized BF16 Dory 2.0, revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5`. The recurrence, trainable parameters and AdamW moments use FP32. K4, one fixed window per update, 1,000 updates, 65,000 input tokens including BOS and 64,000 supervised next-token targets. BOS token 1 provides history. We discard its logit, omit its routing assignment from load statistics and retain all 64 original targets (`--mask-first 0`).
- The [Mac schedule](RECIPES.md) decays from 0.0001 on step 1 to zero on step 1,000 with no warmup. AdamW uses betas (0.9, 0.95), epsilon 1e−8, decay 0.1 and global norm clip 1. Routed models use top two of 16 experts and update selection bias by 0.001 from training loads. The bias changes selection only. There is no auxiliary loss. The bias still updates on the last step even when the optimizer rate reaches zero.
- D uses rank-8 FFN LoRA on all 40 recurrent visits. D64 uses rank 64 and scales both FFN projections by 1/√64. That rank matches the sum of 16 rank-4 experts per visit. The shared banks reuse those experts over four passes, so **D64 has more stored parameters** than either shared-bank arm. The two routed arms scale FFN updates by 1/√4. Shared calls one router per site on each visit. Pass router learns a separate router on each visit.
- All LoRA arms add independent, unscaled rank-8 updates to Q, K, V and O on each visit to P20, P27 and P34. S0 instead initializes 11 physical recurrent GDP sites with learned FP32 states, each 96 × 32 × 64. Every visit starts afresh from its site's state. Convolution still starts empty. The combined arms train both sets of parameters jointly.
- The two prebuilt development streams use the same row order for each arm and seed. On curve-v1, rank all seven arms at seed 421 by 64k loss on 5–64. Repeat the top three plus the best of D/D64, the two unstacked routers and the two combined arms, counting each arm once. This rule was fixed before training. S0 alone is deterministic under the fixed order, so changing the seed would test repeatability only. The five standalone mix-v1 fits use seed 421.

## Verification and reproducibility

The integration starts from CUDA `7acc510` and Mac Sprint 01 `10a00ce`, merged in `86f6feb`. The PyTorch controls are in `349958b`, CUDA extensions in `c000227` and pointer support in **`542e9f353bf452b2ca6181c346fde457d1a32d3c`**. Use the last commit for training and checkpoint loading. The code was copied to a local, hash-checked snapshot before the queue began. The RTX 4090 Laptop GPU has 16,376 MiB. We used Windows 11, driver 621.47, Python 3.11.8 and PyTorch 2.14.1+cu130.

**CUDA checks.** The serial GDP arithmetic and separate FP32 reductions are preserved. The new kernel reads an optional initial state and backpropagates into it. The training guard now allows 65 inputs. Longer batched sequences are inference-only. The 65-token recurrence with random nonzero S0 matched the reference byte for byte on outputs and all six input gradients. All seven real BF16 configurations matched over two updates on logits, losses, clipped gradients, parameters, moments, route diagnostics, buffers and two validation rows. The second update exercised nonzero states. These checks cover two steps. Full 64k unfused replicas were outside this study.

The Mac [pointer slice](POINTERS.md) has five prompts each at 623 and 764 tokens, tested at independent K1 and K4. CUDA reference and fused versions had identical score files, including 200 raw logits and 100 combined letter scores. Local CPU agreed with CUDA on 4/5 and 5/5 at K1, and 5/5 and 5/5 at K4. The maximum absolute score difference was 0.25 nats. The disagreeing item had a top-two gap of about 0.125 on each backend. This is a local CPU comparison. We did not compare against private MLX outputs. A freshly reloaded two-step S0 + pass router checkpoint reproduced validation and gave byte-identical reference and fused hidden states and last-token logits at K2 on five 623-token prompts and K4 on five 764-token prompts.

**Tests and streams.** Unit discovery passed 116 tests and skipped four Metal-only tests. An initial failure on Windows came from a one-ulp CPU difference in gate maximum and effective support after changing a projection's row count. The test now requires identical expert IDs and weights at fixed geometry and allows 2⁻²³ absolute error only for those two cross-shape summaries. CUDA equality checks remain bytewise. All five standalone mix tests passed. The [mixed build](MIX.md) matched the published hashes, including prefix `67cd8dfbe9abc27150b1ec1c6ade2cd37b51926abb15402f00048ba0880eabf7` and manifest `931cc8506d25149291acee3bed08db61bdcde428946ee4889518e371c3e73bb7`. An independent scan found zero shared eight-token spans across all four combinations of training and validation streams. The [curve-v1](BOUNDARY.md) manifest was `601dec52a1756a0304e2eba1f02a179469725ac4e972dc2eafb2cb83edec8c94`.

### Commands

Run from the integration tree with the pinned local checkpoint, QA panel and curve-v1 arrays already present. Use fresh output directories. The isolated data environment uses the repository's curve requirements. The following PowerShell commands show the underlying invocations. A local wrapper ran each GPU process serially and logged timing and memory.

```powershell
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -B -m looplab.mix --model checkpoints/dory
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -B -m looplab.mix --check
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -B -m unittest tests.test_mix -v
python -m unittest discover -s tests -v
python -B -m looplab.pointers --backend cuda --parity --out runs/s03/parity
python -B -m looplab.pointers --backend cuda --fused --parity --out runs/s03/parity-fast
python -B -u -c "import torch; torch.set_num_threads(4); from looplab.pointers import parity,Path; parity(Path('checkpoints/dory'),'cpu',Path('runs/s03/parity'))"
python -B -m looplab.check_gdp --bos --steps 2 --modes s0 --balance-mode none
python -B -m looplab.check_gdp --bos --steps 2 --modes static --attention-rank 8 --balance-mode none
python -B -m looplab.check_gdp --bos --steps 2 --modes static --attention-rank 8 --balance-mode none --rank 64 --rslora
python -B -m looplab.check_gdp --bos --steps 2 --modes shared pass_router --attention-rank 8 --rslora --balance-mode bias
python -B -m looplab.check_gdp --bos --steps 2 --modes static --attention-rank 8 --s0 --balance-mode none
python -B -m looplab.check_gdp --bos --steps 2 --modes pass_router --attention-rank 8 --s0 --rslora --balance-mode bias
python -B -m looplab.train_gdp --mode pass_router --rslora --attention-rank 8 --s0 --bos --schedule cosine --schedule-steps 1000 --steps 2 --balance-mode bias --valid-windows 2 --seed 421 --checkpoint --data data/curve-v1 --out runs/s03/smoke
```

The screen uses full validation sets. Each training directory preserves `last.pt` alongside its summary. To reproduce the extra per-window analyses at 16k, 32k and 48k, copy each intermediate summary before the next validation overwrites it. The trainer retains all four aggregate loss points automatically.

```powershell
$arms = [ordered]@{
  's0'             = '--mode s0 --balance-mode none'
  'D'              = '--mode static --balance-mode none --attention-rank 8 --rank 8'
  'D64'            = '--mode static --balance-mode none --attention-rank 8 --rank 64 --rslora'
  'pass_router'    = '--mode pass_router --balance-mode bias --attention-rank 8 --rank 4 --rslora'
  'shared'         = '--mode shared --balance-mode bias --attention-rank 8 --rank 4 --rslora'
  's0-D'           = '--mode static --balance-mode none --attention-rank 8 --rank 8 --s0'
  's0-pass_router' = '--mode pass_router --balance-mode bias --attention-rank 8 --rank 4 --rslora --s0'
}
$repeat = @('D64','shared','s0-D','s0-pass_router')
$fits = @()
foreach ($stream in 'curve','mix') {
  $seeds = if ($stream -eq 'curve') { 421,422,423 } else { 421 }
  foreach ($s in $seeds) {
    $names = if ($s -ne 421) { $repeat } elseif ($stream -eq 'mix') {
      's0','D','D64','pass_router','shared'
    } else { $arms.Keys }
    foreach ($a in $names) {
      $name = "$stream-$a-$s"
      $opts = $arms[$a].Split(' ')
      python -B -m looplab.train_gdp --data "data/$stream-v1" --seed $s --batch 1 --steps 1000 --eval-every 250 --lr 1e-4 --checkpoint --bos --schedule cosine @opts --out "runs/s03/fits/$name"
      if ($LASTEXITCODE) { throw $name }
      $fits += $name
    }
  }
}
$gate = '--backend','cuda','--fused','--passes','2','4','--batch','5'
python -B -m looplab.pointers @gate --out runs/s03/panels/frozen
if ($LASTEXITCODE) { throw 'frozen' }
foreach ($name in $fits) {
  python -B -m looplab.pointers @gate --updates "runs/s03/fits/$name/last.pt" --frozen runs/s03/panels/frozen --out "runs/s03/panels/$name"
  if ($LASTEXITCODE) { throw $name }
}
```
