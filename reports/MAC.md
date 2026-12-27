# What the initial Dory experiments showed

These are exploratory summaries of separate MLX runs. The portable trainer changes the backbone precision, numerical kernels and random generator. It tests the same hypotheses with new fits. Compare differences within each experiment.

## Four passes and a fixed bank at each visit

The base was Dory 2.0 4B, mixed 6-bit. On 96 questions each from ARC-Easy, ARC-Challenge, BoolQ and PIQA, the one-, two-, three- and four-pass models got **314, 332, 340 and 339** of 384 correct. From two to four, eight wrong answers became right and one right answer became wrong. Only one example therefore tested the proposed rescue mechanism. An earlier native BF16 two-pass control scored 334. These are direct answer-letter scores.

Each arm trained at four passes on 32 Cosmopedia openings, 64 next-token targets per update, 2,048 total. One training seed, 421. The same 20 held-out openings gave 1,280 targets. Training used FP32 trainables and AdamW, then evaluation reloaded BF16 adapters. Each expert updates both projections in a squared-ReLU FFN. Routed arms use top two. Banks never span physical layers.

| Arm | Added MiB at BF16 | Held-out nats per target ↓ | Correct | Fixed / lost vs four |
|---|---:|---:|---:|---:|
| Frozen | 0 | 2.310 | 339 | — |
| Static, one rank 8 per pass | 18.75 | 2.231 | 339 | 0 / 0 |
| Separate 16 × rank 4 | 153.75 | 2.273 | 339 | 1 / 1 |
| Separate 32 × rank 2 | 157.50 | 2.296 | 338 | 0 / 1 |
| Shared 16 × rank 4 | 38.44 | 2.273 | 337 | 0 / 2 |
| Shared 16, router per pass | 41.25 | 2.278 | 338 | 0 / 1 |
| Shared 16, replay first choices | 38.44 | 2.278 | 340 | 2 / 1 |
| Pooled 64 × rank 4 | 153.75 | 2.271 | 340 | 1 / 0 |

**Static LoRA led on this text sample.** The pooled minus separate loss difference was −0.0016 nats per target, paired document interval [−0.0048, +0.0016]. No adapter repaired the two-to-four regression. Across 384 additional 24-target openings from code, law, medicine and science, 93.4–99.2% of each routed gain was in the first four predictions. Over positions 5–24, static improved loss by 0.0179, pooled by 0.0005. Document openings alone are a weak scaling criterion.

The larger 16 × rank 32 separate, 32 × rank 16 separate and 64 × rank 32 pooled designs passed initial-logit checks on the Mac. They were **not trained**. The seven trained arms above ran at about 33–36 targets/s with small ranks. A billion targets at those speeds would take 319–350 days per arm before evaluation.

## How much of one FFN should change?

A different experiment started with native BF16 matrices at P37 and the other layers frozen in mixed 6-bit. All four visits shared a change. The 16 updates covered 1,024 targets and used the same 20 held-out openings. The initial loss was **2.30648**. Comparisons between partial methods matched the first effective step RMS to 0.00001. Two seeds varied channel choices and initialization with training rows in the same order.

| P37 change | Trainable values | Mean nats per target ↓ |
|---|---:|---:|
| Random 160 channels | 983,040 | 2.30594 |
| Rank 32 | 983,040 | 2.30354 |
| Random 640 channels | 3,932,160 | 2.30285 |
| Rank 64 + 320 channels | 3,932,160 | 2.30227 |
| Rank 128 | 3,932,160 | 2.29902 |
| Both matrices in full, single reference | 75,497,472 | 2.29353 |

Rank 128 captured about 58% of the full reduction with 5.2% of the trainable values. The random-channel minus rank-128 difference was +0.00382 [0.00227, 0.00541]. The interval resamples 20 paired documents after averaging two seeds. It omits uncertainty across training samples. Learned channel selection remains open.

With a BF16 forward pass, keeping an FP32 master gave 2.29353, compared with 2.30694 when rounding the trainable weights back to BF16 every step. Compressing optimizer history to BF16 or a custom blockwise 8-bit representation with an FP32 master gave 2.29493 and 2.29499. The packed representation reduced persistent moments from 576 to 148.5 MiB but measured peak rose from 5.46 to 5.49 GiB. This was a storage experiment on optimizer history. No direct 8-bit weight training was tested.

## Portable implementation checks

* The [pinned checkpoint](../looplab/checkpoint.json) has 774 BF16 tensors and 4,116,202,816 scalar entries counted from the loaded tensors. Both shards and six ancillary files matched the manifest. Every pilot input and target ID reproduced the Mac streams. Fetching the five public QA sources reproduced the same 384 examples, tokenized prompts, candidate IDs and labels.
* Tiny FP32 model, same 774 tensors in MLX and PyTorch. Two six-token sequences at four budgets gave identical top tokens at 48 of 48 positions. The maximum absolute score difference was below 0.000015.
* Full BF16, Apple GPU MLX vs PyTorch CPU, last logits on token IDs `[1,112,1024,43,900,11]`. Cosines were 0.999589 at one pass and 0.999709 at four. Maximum absolute differences were 0.375 and 0.481. At one pass the best two IDs switched order. MLX scored 1010 at 15 and 11 at 14.9375, while PyTorch scored 1010 at 14.875 and 11 at 15. Both selected 1010 at four. The [probe](../looplab/probe.py) checks three MLX anchors and the top pair on each budget. It is a smoke test, with a deliberately loose tolerance of one logit.
* The CPU fixture exercised all eleven updates with real optimizer steps. Resume matched uninterrupted training on that fixture. No CUDA performance or accuracy measurement is included here.
* On the full BF16 checkpoint, the initial static rank-8 update reproduced the frozen 64-target logits exactly. The lengthy CPU backward pass for that window was interrupted. A shorter diagnostic used the first six token IDs of the first training and validation rows, giving five targets each. One four-pass CPU update with activation checkpointing finished with gradient norm 0.79557, changed validation loss from 4.99695 to 4.97783 and reloaded all 9,830,400 trainable coefficients from the saved state. This verifies the machinery only. Neither the single example nor CPU throughput predicts RTX results.
