# Mac attention pilot and Razer handoff

[Eight designs and priorities](PLAN.md#where-should-the-experts-go) · [BF16 startup gradients](STARTUP.md) · [Razer reference](RTX.md) · [Training controls](PROTOCOL.md#before-extending-a-recipe) · [Learning to learn](ADAPTATION.md)

## What the Razer can use now

**All four BF16 fits, paired text evaluations and the [384-question check](#forced-choice-transfer) are complete.** Adding static attention LoRA helped routed FFNs more than static FFNs on text, but static D still had lower loss than routed C. Frozen K3 led on the questions. The Razer can continue optimizing the GDP recurrence independently. These experiments make no changes to the reference PyTorch training path. They use the same pinned BF16 model and first 32 curve-v1 training windows. Compare effects within each platform because the numerical kernels and random generators differ.

For an active Windows worktree, read this branch without switching branches or merging into a performance experiment.

```powershell
git fetch origin
git show origin/mac/curve-v1:reports/ATTENTION.md
git show origin/mac/curve-v1:reports/STARTUP.md
git show origin/mac/curve-v1:reports/PLAN.md
```

If the recurrence changes, check full-model outputs, gradients and a short fit against the reference. Include the [startup diagnostic](STARTUP.md#replicating-the-measurement) if useful. Verify the size of the first prediction's gradient on routers separately from the rest of the trainable tensors. Measure the weighted balancing gradient separately from next-token loss.

## Attention helped both designs

**D, with static adapters on the FFNs and attention, gave the lowest loss.** C, with routed FFNs and static attention, benefited more from adding attention. This narrowed the original gap between routed and static designs by about one fifth. C still trailed D on 120 of 128 validation windows and even trailed A on average over predictions 5–64.

All values are mean negative log likelihood in nats per prediction. Lower is better. Each window contributes 64 targets. The no-marker and beginning-of-sequence (BOS) conditions both used batch eight and 65 input positions, padding on the right after all scored positions for the no-marker condition. BOS supplies one extra predecessor to every scored prediction. The model sees all context within a window.

| Arm | FFN / attention | Prediction 1 | 2–4 | **5–64** | 33–64 | All | 5–64 with BOS |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen K4 | Neither | 13.39030 | 4.73057 | 3.15029 | 2.88622 | 3.38436 | 3.16741 |
| A | Static / frozen | 11.32092 | 4.72018 | 3.13189 | 2.86903 | 3.33430 | 3.14867 |
| B | Routed / frozen | 11.62826 | 4.72958 | 3.14828 | 2.88448 | 3.35491 | 3.16579 |
| C | Routed / static | 11.14488 | 4.71397 | 3.13551 | 2.87355 | 3.33464 | 3.15169 |
| **D** | **Static / static** | **10.84422** | **4.70681** | **3.12249** | **2.86139** | **3.31741** | **3.13739** |

### How much did adding attention help?

Positive differences favor the indicated gain. Brackets are paired 95% percentile intervals over the same 128 windows, using 20,000 bootstrap draws and seed 421. We paired all arms before resampling. Intervals describe variation across these development documents at one fitted seed. They omit uncertainty about new training samples, model initializations and multiple comparisons.

| Predicted loss reduction on 5–64 | Original | With BOS at evaluation |
|---|---:|---:|
| Add attention to routed FFNs, B − C | 0.01278 [0.01112, 0.01445] | 0.01410 [0.01236, 0.01584] |
| Add attention to static FFNs, A − D | 0.00941 [0.00789, 0.01091] | 0.01128 [0.00973, 0.01284] |
| Extra gain for routed FFNs, (B − C) − (A − D) | 0.00337 [0.00184, 0.00490] | 0.00282 [0.00134, 0.00432] |
| Advantage of D over C, C − D | 0.01302 [0.01136, 0.01471] | 0.01430 [0.01272, 0.01588] |

The ordering persisted on targets 33–64. On the 116 interior windows alone the advantage of D over C on 5–64 was 0.01293 [0.01119, 0.01472]. The first prediction still accounted for 93.5% of B’s overall gain and 70.6% of C’s, compared with 64.6% for A and 59.4% for D. Comparing only overall loss would nearly tie C and A. BOS sensitivity here is a scoring control. These fits did not train with BOS.

Adding attention also adds 1,966,080 trainable values. The comparison measures the effect of adding that package to each design. A placement claim needs a control that spends those values elsewhere. Keep D as the primary static baseline for future attention experiments. The question results below give a reason to keep frozen Dory in every comparison.

## Forced-choice transfer

We used the same [384 questions and candidate letters](../QA.md) as the Razer. Each task has 96 questions. Frozen budgets used independent native calls, all adapters ran at K=4, and the answer head scored the candidate letters in FP32. Each row below used the same length-sorted batches. The last column counts answers corrected and lost against frozen K4.

| Arm | ARC-Easy | ARC-Challenge | BoolQ | PIQA | Total | Fixed / lost |
|---|---:|---:|---:|---:|---:|---:|
| Frozen K2 | 87 | 89 | 83 | 75 | 334 | 2 / 6 |
| Frozen K3 | 88 | 89 | 86 | 76 | **339** | 2 / 1 |
| Frozen K4 | 88 | 88 | 86 | 76 | 338 | — |
| A | 88 | 86 | 86 | 76 | 336 | 0 / 2 |
| B | 88 | 87 | 86 | 76 | 337 | 0 / 1 |
| C | 88 | 86 | 86 | 76 | 336 | 0 / 2 |
| D | 88 | 86 | 86 | 76 | 336 | 0 / 2 |

**The text gain did not carry over to these questions.** A, C and D chose identical answer letters on every item. C and D had different candidate logits on every item. Relative to frozen K4, the three fits lost the same two ARC-Challenge items. The frozen model's margins over the runner-up were 0.0236 and 0.0197 logits. B lost only the former. These few changes are too small to establish reliable harm or a general reasoning ranking.

Going from frozen K2 to K4 corrected six answers and lost two. No adapter recovered either loss. Of 332 items that both frozen budgets solved, B retained all 332 and the other three fits retained 331. This small repeated sample cannot establish a general recovery rate. The [Razer](RTX.md) had a different set of frozen scores. Keep each adapter paired with the baseline on its own platform.

[The saved attention components](ADAPTATION.md#what-the-first-fits-can-tell-us) were closely aligned across the two fits. The next transfer study asks whether this helps new FFNs adapt to new tasks. The current pilot measured joint fitting only.

## Training checks and cost

All four arms reproduced their zero-update reference logits exactly on the first training window, under both inference and differentiable recurrence. In C and D, the zero-initialized B factors for all 48 attention projections received nonzero gradients on step one. All four completed 32 updates and reproduced their end-of-fit logits after reloading the saved parameters.

| Arm | Trained values | Seconds for 32 steps | Targets/s | Peak MLX GiB |
|---|---:|---:|---:|---:|
| A | 9,830,400 | 50.3 | 40.7 | 9.14 |
| B | 80,609,280 | 56.3 | 36.4 | 10.52 |
| C | 82,575,360 | 73.1 | 28.0 | 10.58 |
| D | 11,796,480 | 51.0 | 40.2 | 9.47 |

The M1 Pro has 16 GiB of unified memory. These are single timing observations in order C, D, A, B. Time excludes loading, parity checks, saving and evaluation. Compilation, warm-up and other machine activity can affect the ordering.

## Design

Use full BF16 Dory 2.0 4B in MLX at four passes. Keep the dense backbone, loop conditioning and all eleven recurrent GDP blocks frozen. A and D use static rank-8 FFN updates. B and C use per-visit banks of 16 rank-4 FFN experts with learned top-two routing. C and D add static rank-8 query, key, value and output updates independently at P20, P27 and P34 on every pass. Store and evaluate FP32 adapters. The local MLX harness and fitted weights stay on the Mac.

Each fit uses seed 421, one 64-target window per update, no BOS at training, unit LoRA gain, AdamW at 0.0001 with betas (0.9, 0.95), epsilon 1e−8, decay 0.1 and global norm clipping at one. Routed fits add 0.01 times the balancing penalty. Each model sees 2,048 targets. The primary endpoint is mean loss on predictions 5–64 of 128 reused validation windows, with whole windows paired across arms. This is a one-seed development pilot.
