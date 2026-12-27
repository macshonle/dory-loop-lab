# What do fresh experts add to Dory?

Dory Loop Lab  ·  Second technical review  ·  27 December 2026

We trained an attention adapter to help fresh experts learn a task. With eight labeled examples per task, the classifier averaged 68.29% with experts and 68.88% without them. How can we distinguish faster adaptation from better starting features?

Our goal is to make repeated passes through Dory more useful. Your first review flagged router startup, the first prediction after a reset and limited task diversity. We measured the first two directly and tried a small transfer experiment. We welcome criticism of the controls before longer runs.

### The eight-label test

We froze NVIDIA’s Dory 2.0 4B and ran its recurrent block four times. On the last pass we trained a reusable low-rank adapter (LoRA) on attention. For each new task, we fitted a regularized linear classifier (ridge), alone or with fresh LoRA experts in the next feed-forward layer. A router chooses experts for each token. Both classifiers read the same layer.

| Accuracy (%) | 4 labels | 8 labels | 16 labels | 32 labels | 64 labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged attention, classifier | 51.82 | 59.64 | 64.06 | 75.26 | 80.47 |
| Meta-trained attention, classifier | 67.64 | 68.88 | 73.31 | 75.72 | 78.78 |
| Same attention, classifier + experts | 67.12 | 68.29 | 73.18 | 75.78 | 78.97 |

Means across four synthetic task families. Each used four task instances with 24 held-out records each. Four training initializations reused these same 384 queries. Random guessing scores 25%.

### Three comparisons with different answers

With eight labels, the combination scored 4.23 points above the classifier on unchanged features given sixteen labels [-7.62, +17.19]. Holding the attention adapter fixed, the combination with eight labels trailed the classifier with sixteen by 5.01 points.

| Paired comparison at eight labels | Gap (points) | Descriptive 95% range |
| --- | ---: | ---: |
| Change attention, refit classifier | +9.24 | -4.82 to 26.56 |
| Add experts, hold attention fixed | -0.59 | -1.17 to 0.00 |
| Combination vs unchanged classifier | +8.66 | -5.92 to 26.56 |

All three comparisons above use eight labels per side. Intervals are descriptive 95% paired bootstrap ranges, using all 256 ordered resamples of four whole families. Seeds stay together. The intervals omit uncertainty about new kinds of tasks.

### The result most vulnerable to task choice

A post hoc check that omitted color mapping reduced the classifier’s gain after meta-training from +9.24 to +0.87 points. The eight-versus-sixteen advantage over unchanged attention reversed from +4.23 to -2.00 points. We have no estimate of how the ordering will change with longer training.

Reading guide   ·   [First review](REVIEW.md)   ·   [Meta-training methods](META.md)   ·   [Frozen Dory checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)

## What changed during adaptation?

Each meta-training episode supplied eight examples to learn from and eight separate questions to score. We carried attention changes and optimizer state across episodes. Experts and classifiers started fresh.

### One attention visit, two expert updates

Dory has 52 blocks. We ran the 24 middle blocks four times between 14 input and 14 output blocks. We cached its BF16 state after block 33 on the fourth pass, then recomputed blocks 34 and 35 in FP32. We classified the last prompt token after block 35.

**Across tasks.** We trained 163,840 rank-8 attention parameters at block 34 over 48 episodes, using 768 labeled records. The rules involved a repeated symbol, a remainder, the largest number’s position and a count of active flags. We kept the final update.

**Within a task.** At block 35 a fresh router picked two of 16 rank-4 experts. We took two gradient steps on a loss computed from a centered ridge classifier fitted to those same examples. After refitting ridge, the loss on the separate questions trained the attention adapter through both expert steps and the linear solves. The discrete expert choices stayed fixed during differentiation.

**At evaluation.** We froze attention and compared classifier alone with classifier plus fresh experts. The first planned fit scored 268/384 and 267/384 at eight labels. The experts fixed three answers and lost four. Three further initializations were exploratory. Experts improved accuracy in one of the four fits.

In one test family, color alone maps Animal=cat Color=black Site=12 to A, B, C or D. Other rules use weight bins, the position of the second-smallest number or two flags. Each group of four examples includes every label. Evaluation uses new rules and records. Examples and queries within each task share a template.

### How much could the record format explain?

| Accuracy at 8 labels (%) | Fields only | Unchanged | Meta-trained | Meta + experts |
| --- | ---: | ---: | ---: | ---: |
| Color mapping | 94.79 | 65.63 | 100.00 | 100.00 |
| Weight ranges | 25.00 | 36.46 | 45.31 | 44.01 |
| Ranking | 23.18 | 39.58 | 30.21 | 29.17 |
| Two flags | 100.00 | 96.88 | 100.00 | 100.00 |

The post hoc fields-only classifier averaged 60.74% without a language model. It fits ridge to literal fields seen in the examples, such as Color=gray. It ignores order and unseen values. This checks how far simple cues can go. It cannot show which cues Dory used.

**Did experts help during training?** Ridge scored 67.77% when we omitted experts throughout. Using experts only during meta-training added 1.11 points on average, ranging from -3.65 to +5.99 across initializations. With experts at test time, differentiating through their updates scored 0.13 points above stopping those gradients [-0.59, +0.98].

Methods   ·   [Task generator](../looplab/meta_tasks.py)   ·   [Literal fields](../looplab/field_overlap.py)   ·   [Differentiable ridge](https://arxiv.org/abs/1805.08136)   ·   [Feature reuse](https://arxiv.org/abs/1909.09157)

## Which classifier is the right control?

At 64 labels, the online classifier scored 48.96% alone and 64.06% with experts. Ridge on frozen features reached 80.21%. Which reference should determine whether the experts are worth their cost?

This experiment reads the final normalized state. Each of 10 recurrent feed-forward layers has 16 rank-4 experts per pass. Across 40 banks and routers we train 80.61 million parameters, selecting two experts per token. Here we add a router balancing loss with weight 0.01. The two-step study omitted it.

Across 48 fits we reused two instances per family, totaling 192 of the earlier 384 queries. The curves share unchanged attention and example order. The online classifiers start from identical weights. Dots mark measurements.

| Accuracy (%) | 4 | 8 | 16 | 24 | 32 | 40 | 48 | 56 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge, frozen input | 49.0 | 55.7 | 60.4 | 70.8 | 77.6 | 80.7 | 81.3 | 81.3 | 80.2 |
| Online + experts | 25.0 | 28.1 | 30.7 | 33.3 | 43.2 | 56.3 | 59.9 | 61.5 | 64.1 |
| Online head | 25.0 | 28.1 | 27.6 | 30.2 | 32.3 | 41.7 | 42.2 | 41.1 | 49.0 |

The gap with experts was **+15.10 points** [+1.04, +34.90] versus the online head and **-16.15 points** [-35.94, 0.00] versus ridge. Both ranges resample whole families. Online fits take one AdamW step per label. Ridge uses all examples together. Training objectives and optimization budgets differ.

**Where did the gain come from?** Of 29 net additional correct answers over the online head, 28 came from the two tasks the fields-only control solved perfectly at 64 labels. Color mapping contributed 22, two flags six, weight ranges one and ranking zero. This breakdown is post hoc.

### Do the output and attention choices matter?

| Expert objective | 8 labels | 32 labels | 64 labels | 64 FP32 | 64 tied |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full vocabulary | 25.00 | 32.20 | 51.30 | 50.00 | 15.63 |
| A–D only | 25.00 | 32.47 | 49.48 | 50.00 | 14.58 |
| Full + C attention | 25.00 | 32.29 | 51.30 | 50.00 | 15.63 |
| Full + D attention | 25.00 | 31.21 | 50.52 | 49.48 | 14.06 |

Each example supervises one answer token. Loss normalizes over the vocabulary or just A–D. Accuracy (%) splits credit across top ties among A–D. The last columns show accuracy after casting those four BF16 output rows and states to FP32, and the original tie rate (%). C and D reuse frozen attention from the text fits below.

In an earlier pilot on 96 queries, C led by four answers with alphabetical tie breaking and trailed by one in vocabulary order. This prompted fractional credit. The new comparison reuses the task templates and remains exploratory.

Record   ·   [Previous tie audit](TRANSFER.md)   ·   [Classifier implementation](../looplab/adaptation_probe.py)   ·   [Experimental design](META.md)

## What reached the router?

The router received a task gradient after one update. On the next seven updates the balancing term contributed a larger gradient. We still do not know how long that imbalance lasts.

### Two checks on the reset effect

**Startup.** Zero output factors initially make all expert paths identical. In one eight-window BF16 probe the first task gradient was zero for the router and nonzero for the expert output factors. On updates 2 to 8 the weighted balancing gradient was 4.05 to 57.04 times the task gradient in norm. The balancing loss had coefficient 0.01. Norms alone cannot show whether the gradients opposed each other.

**Beginning of sequence.** Holding weights fixed after the first update, we repeated seven windows at matched shape with and without a beginning-of-sequence (BOS) marker. The median ratio of the first prediction’s router gradient norm to that of the remaining 63 combined fell from 1.520 to 0.112. The marker also changes position and recurrent state. An attention sink remains one possible explanation.

### Static and routed updates on short text windows

On the Mac we trained for 32 updates of 64 targets each on FineWeb-Edu, with one initialization and no BOS. For each feed-forward network (FFN), static means a rank-8 low-rank update shared by every token at that visit. Routed means two rank-4 updates selected per token. C and D also add rank-8 changes to query, key, value and output projections at blocks 20, 27 and 34 on all four passes.

| Mac BF16, four passes | Trained (M) | Loss 5-64 | With BOS | QA / 384 |
| --- | ---: | ---: | ---: | ---: |
| Frozen Dory | 0 | 3.15029 | 3.16741 | 338 |
| A   Static FFN | 9.83 | 3.13189 | 3.14867 | 336 |
| B   Routed FFN | 80.61 | 3.14828 | 3.16579 | 337 |
| C   Routed FFN + attention | 82.58 | 3.13551 | 3.15169 | 336 |
| D   Static FFN + attention | 11.80 | 3.12249 | 3.13739 | 336 |

Mean negative log likelihood in nats over predictions 5 to 64 on 128 validation windows. Lower is better. The BOS column adds the marker only at evaluation. QA counts correct answers on 96 items each from ARC-Easy, ARC-Challenge, BoolQ and PIQA, separate from the synthetic queries.

D had lower loss than C on 120 of 128 windows, a mean gap of 0.01302 nats with a paired 95% document bootstrap interval of [0.01136, 0.01471]. Lower text loss did not improve QA here. Adding attention benefited both FFN designs, but also added 1.97 million trainable values. A placement claim needs a control that spends those parameters elsewhere.

**Cross-platform check.** Both 2,048-target BF16 pilots on the RTX 4090 laptop also favored static updates on later predictions. In 116 interior windows a pooled router’s first-prediction gain fell from 1.824 to 0.009 nats with a start marker. Neither platform’s scoring check establishes what would happen if we trained with the marker.

Evidence   ·   [Startup gradients](STARTUP.md)   ·   [A to D results](ATTENTION.md)   ·   [RTX laptop](RTX.md)   ·   [QA scoring](../QA.md)

## Which test would change your mind?

We would value a counterexample, an overlooked precedent or a cheaper control that would change which experiment we run next. Our immediate decision is how to spend a longer training budget.

### Four ways the current design could mislead us

1. **Are we learning the record layout?** The color field always occupies the same slot. Label permutations change the answer keys, but permuting the columns of a one-hot target simply permutes ridge predictions. We propose varying field order and distractors, then changing the rule while matching literal overlap. Which public task would best test transfer beyond these templates?

2. **Can two updates expose specialization?** Only the last prompt token reaches the adapted feed-forward block in the small test. Eight examples give 16 top-two assignments per step across 16 experts. Initialization leaves just one step with a possible router task signal. Would you first vary the number of steps at fixed labels, cross-fit the support loss or compare a learned router, a fixed random router and a single static update?

3. **What makes the optimization comparison fair?** Static and routed updates share a nominal active rank, but differ in storage, token exposure and update size. We propose equal tuning budgets, a higher-rank static control with comparable storage, separate factor learning rates and per-expert update norms. Which matching criterion matters most?

4. **What evidence would justify more tokens?** We propose testing BOS and early-target masking during training, then comparing prose alone with a mixture of prose, math, code and tool tasks. What minimum held-out effect and retention limit would warrant moving from 64,000 targets to one million?

### Scope and prior work

Our eventual question is whether token routing can make four passes more useful than two while preserving two-pass accuracy. That needs paired, independently configured depths on fresh problems and time per correct answer. These fixed-depth classification trials cannot establish a depth effect, a crossover point or a billion-token forecast.

In its dense-to-MoE example, the [Hugging Face handbook](https://huggingface-moe-blogpost.hf.space/) preserves active FFN width by choosing eight of 64 narrower experts. Our design retains the dense weights and adds low-rank paths. We cannot infer our speed or quality from that example or from [sparse upcycling](https://arxiv.org/abs/2212.05055). [MixLoRA](https://arxiv.org/abs/2404.15159) and [mixtures of LoRAs in recursive transformers](https://arxiv.org/abs/2512.12880) are closer architectural precedents. [MAML](https://proceedings.mlr.press/v70/finn17a.html) motivates testing performance after adaptation. We welcome work that already isolates these mechanisms.

**What we would most appreciate.** Please identify one claim you would challenge, one experiment you would cut or add, and one benchmark, paper or implementation that could settle the question. The linked repository contains aggregate measurements, task generators and CPU checks. The Mac training harness, model weights and per-item outputs remain local.

Audit trail   ·   [Protocol](PROTOCOL.md)   ·   [Research plan](PLAN.md)   ·   [Task checks](../tests/test_meta_tasks.py)   ·   [Ridge checks](../tests/test_adaptation_probe.py)
