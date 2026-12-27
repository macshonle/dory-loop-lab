# How to choose a Dory experiment worth scaling

**Decision.** Does top-two routing beat a strong static update on unseen text beyond the opening, or prevent losses on actual tasks, enough to pay for its cost? A second question is whether different passes benefit from different parameters. These can disagree. The [Mac measurements](MAC.md) make static LoRA the first control. They do not settle either question.

For a review of the hypotheses, start with the [research brief](REVIEW.md). The [proposed protocol](PROTOCOL.md) defines the primary 64k comparison and separate studies of knowledge, tool use and inference effort. This page covers implementation choices and resource limits.

## Compare the right things

Dory has 14 input blocks, 24 recurrent blocks and 14 output blocks. Four passes execute 124 block visits. The ten recurrent feed-forward networks at P16, P18, P21, P23, P25, P28, P30, P32, P35 and P37 receive 40 visits. Never change the pretrained loop conditioner, seam, state updater or budget during a four-pass fit. K2 has different conditioning from the second visit inside K4.

1. **Routing.** Compare static rank 8, separate 16 × rank 4, pooled 64 × rank 4 and shared 16 × rank 4. Use identical documents, updates and evaluation. Static matches the active rank of two rank-4 experts but stores fewer values. Separate and pooled match stored parameters, including routers. The pool scores more candidates and gets one router instead of four. Shared tests the cheap solution. Add pass-specific routers and replay to isolate the value of changing routing.
2. **Capacity.** Within one physical FFN compare tied rank 32 and 128, matched random channel changes, hybrid and full matrices. For a paired channel, change an up-projection row and its corresponding down-projection column. Five channels cost one unit of rank across the two matrices. Use first-step RMS matching as one comparison and an equal development learning-rate search as another. Full matrices are a high-capacity anchor at a different cost.
3. **Placement.** Compare the same intervention at P14, P16, P37 and P39. P14 feeds the recurring anchor, P39 sees the completed representation. The two inner FFNs get four visits each. Equal parameters do not imply equal computation. Before attributing gains to recurrence, add a control on a comparable ordinary decoder and a matched single-visit intervention.
4. **Adaptation speed.** Meta-learning becomes a separate test once ordinary curves are reproducible. Split by task, optimize on support examples, measure query performance at fixed adaptation costs on held-out tasks, and compare with continued training for the same compute. Do not infer learning-to-learn from one training curve.

A simple check on scale is the number of assignments per expert. If balanced, a separate 16-way top-two bank gets 256 assignments per expert at 2,048 targets, 8,000 at 64,000, and 125,000 at one million. Pooling 64 across four visits gives the same expectation. A shared 16-way bank gets four times that count. Repeated visits are correlated. Check actual usage and expert concentration across the entire stream before drawing conclusions. The reference trainer currently records detailed counts only for the last training batch of each saved endpoint.

## What can fit on the laptop?

[NVIDIA specifies 16 GB for the RTX 4090 Laptop GPU](https://www.nvidia.com/en-us/geforce/laptops/40-series/). Confirm the actual free memory before training. The BF16 base contains 8,232,405,632 tensor bytes. The trainer keeps FP32 updates, gradients and two FP32 AdamW moments. At steady state allow 16 bytes per trainable value **before** activations, rounded copies, optimizer workspaces, CUDA context and display use. The smaller BF16 column is the hypothetical added deployment payload alone.

| Design | Trained values | BF16 addition, MiB | Base + training tensors, GiB |
|---|---:|---:|---:|
| One FFN, rank 128 or matched channels | 3,932,160 | 7.50 | 7.73 |
| One FFN, both full matrices | 75,497,472 | 144.00 | 8.79 |
| Static rank 8 per visit | 9,830,400 | 18.75 | 7.81 |
| Shared 16 × rank 4 | 20,152,320 | 38.44 | 7.97 |
| Separate 16 or pooled 64 × rank 4 | 80,609,280 | 153.75 | 8.87 |
| Separate 16 or pooled 64 × rank 8 | 159,252,480 | 303.75 | 10.04 |
| Separate 16 or pooled 64 × rank 16 | 316,538,880 | 603.75 | 12.38 |
| Separate 16 or pooled 64 × rank 32 | 631,111,680 | 1,203.75 | 17.07 |
| Separate 32 × rank 16 | 633,077,760 | 1,207.50 | 17.10 |

For each bank count 30,720 × rank × experts plus 3,072 × experts for each router. Multiply by the number of distinct banks and routers across all ten physical FFNs as appropriate. The largest two designs alone exceed laptop capacity with this optimizer. Activation checkpointing cannot eliminate those tensors. Start with rank 4, then consider rank 8 if profiling permits. When raising per-expert rank, also raise the static control to twice that rank for the same active rank. Save the full bank experiment for a larger device or a separately validated memory-saving optimizer.

## Stages and stopping rules

| Stage | Proposed spend per arm and seed | Evidence to advance |
|---|---|---|
| Laptop validation | 2 steps, then 2,048 targets | Hashes and anchor logits check out, exact zero-update parity, finite gradients, successful resume, feasible memory and measured sustained speed. |
| Laptop screen | 64,000 targets, seeds 421–423 | Compare positions 5 onward on held-out varied offsets. Check held-out sources, downstream flips and cost. Promote a routed arm only for a credible trend beyond static or better retention at reasonable cost. |
| Recipe checks | Short matched fits before extending the original recipe | Compare [BOS and masking during training](PROTOCOL.md#before-extending-a-recipe) and balancing off versus on. Preserve the reference. |
| Mixed tasks | Separate proposed 64k series | [Compare joint and specialist fits](PROTOCOL.md#independent-mixed-task-screen) across four domains regardless of the prose result. |
| Longer curve | 1M targets, same prefixes and validation, finalists only | Check that improvements persist with independently tuned learning rates, longer windows, an untouched test source and more than one seed. |
| Cluster feasibility | Short single-GPU pilot, then 10M if warranted | Require an independent mixed-domain or task gain over a tuned static baseline. Reproduce laptop rankings, measure optimized throughput and price. Confirm results under a matched compute budget as well as matched tokens. |
| Large study | 100M, then consider 1B | Require a sustained advantage or a clear scaling crossover, verified data rights and filtering, and an explicit budget decision. |

The thresholds are a proposed plan. No 64k, 1M or 1B dataset is bundled. For a new run of the proposed comparison, build [the verified curve-v1 stream](BOUNDARY.md#build-the-development-stream) once. Preserve the original manifest for any existing series and keep series with different inputs separate. Compare learning rates with equal search effort. Keep documents, source proportions and train/dev assignments fixed across model seeds. At 64 targets per window and batch one, evaluate at step 1,000 and extend to 15,625. A longer window or batch change requires a fresh matched series. Preserve snapshots of the paired row scores at every comparison budget before resuming.

## Outcomes that would change the decision

* Report mean held-out nats per target after the first four predictions, full loss, first four, and results split by actual document offset. Keep full input context when excluding positions. Check if effects survive longer warm-up, code, math and prose from fresh sources. Use paired resampling over whole documents and report seed variation separately. Treat repeated validation as exploratory.
* In [forced-choice checks](../QA.md), quantify K2→K4 wins and losses, lost K2 successes recovered by the adapter, and newly broken stable answers. A small net win can hide regressions. Freeze an independent evaluation and acceptable harm margin before any noninferiority claim.
* Before paying for a large run, evaluate generated math and code on GSM8K, MATH-500, HumanEval and sanitized MBPP, plus reading comprehension such as RACE-high. Use isolated execution and expanded tests for code. Earlier, unrelated retrieval experiments used MBPP material. Keep this distinct from the LoRA stream and disclose reuse. These generation tests require further implementation. The [ELR appendix](https://arxiv.org/html/2610.12582v1#A2) motivates the sweep, but its research checkpoint differs from this release.
* Record peak allocated and reserved VRAM, wall time including evaluations and I/O, train targets/s after warm-up, storage, power constraints, and per-method search costs. A one-billion-target run at sustained aggregate speed S costs approximately 1,000,000,000 / (3,600 × S) hours times the hourly price of the **whole allocation**, plus evaluation, failures, storage and setup. Benchmark a single GPU first. Independent experiments can run on different GPUs without a distributed optimizer. The current trainer is single-device.
* If the portable GDP recurrence or Python expert dispatch dominates, profile first. Validate any fused path against the reference using outputs, gradients, balancing loss, expert counts and several fitted steps. Recheck all arms after changing numerical kernels. Do not extrapolate laptop TFLOPS to cluster efficiency.

## Research context

Speed estimates need local measurement. The replay result in [ELR Table 1](https://arxiv.org/pdf/2610.12582#page=8) concerns training a 30B mixture of experts. The shorter outputs in [NVIDIA's Dory 2.0 evaluation](https://research.nvidia.com/labs/nemotron/dory2.0/) are benchmark averages. Record time to first token, decode time, generated length and end-to-end time per success on the same device.

The closest precedents include [Improving Recursive Transformers with Mixture of LoRAs](https://arxiv.org/abs/2512.12880), [per-visit static LoRA](https://arxiv.org/abs/2410.20672), [MixLoRA](https://arxiv.org/abs/2404.15159), [looped MoE routers](https://arxiv.org/abs/2610.01153) and [elastic recurrence](https://arxiv.org/abs/2610.12582). For alternative parameterizations see [S²FT](https://arxiv.org/abs/2412.06289), [RoSA](https://arxiv.org/abs/2401.04679) and [rank-stabilized LoRA](https://arxiv.org/abs/2312.03732). A dense-to-MoE upcycling sweep such as [NVIDIA's study](https://arxiv.org/abs/2410.07524) does not establish a universal 64-expert optimum for frozen, recurrent FFNs.
